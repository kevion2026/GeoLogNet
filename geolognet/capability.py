"""Bounded token evidence and a recurrent, differentiable reasoning workspace.

No self-attention over the sequence, external memory service, code interpreter or
task-specific solver is used. Token evidence has a fixed candidate budget. The
workspace and tied deliberation cell carry state across tokens; the vocabulary
head only turns their resulting state into a next-token distribution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List

import torch
from torch import nn
from torch.nn import functional as F

from .configuration_geolognet import SparseGraphConfig


class TokenTraceIndex:
    """Three bounded address tables: token identity, token pair, semantic hash.

    Integer buckets select addresses before learned scoring. The semantic hash
    is a fixed random projection, deliberately not a supposedly trainable hard
    decision with no gradient. Collisions/evictions can miss relevant evidence;
    this index does not promise exhaustive recall.
    """

    def __init__(self, config, batch):
        self.buckets = config.trace_buckets
        self.slots = config.trace_bucket_slots
        self.budget = config.exact_read_tokens
        self.tables = [[[[] for _ in range(self.buckets)] for _ in range(3)]
                       for _ in range(batch)]
        self.previous = [None] * batch

    def _keys(self, batch, token, signature):
        previous = self.previous[batch]
        pair = token if previous is None else previous * 65599 + token
        return (token % self.buckets, pair % self.buckets, signature % self.buckets)

    def candidates(self, tokens, signatures, position):
        rows = []
        for batch, (token, signature) in enumerate(zip(tokens, signatures)):
            chosen = [position]
            keys = self._keys(batch, token, signature)
            # Follow earlier occurrences to their already-visible successor as well:
            # this is useful for multi-token names and repeated expression patterns.
            channels = []
            for channel in (1, 0, 2):
                hits = []
                for hit in reversed(self.tables[batch][channel][keys[channel]]):
                    hits.append(hit)
                    if hit + 1 < position:
                        hits.append(hit + 1)
                channels.append(hits)
            recent = list(range(position - 1, max(-1, position - self.budget), -1))
            channels.append(recent)
            # Interleave address families so a frequent punctuation token cannot
            # consume every slot before semantic or local evidence is considered.
            for slot in range(max((len(hits) for hits in channels), default=0)):
                for hits in channels:
                    if slot < len(hits):
                        chosen.append(hits[slot])
            if position:
                chosen.insert(1, 0)
            unique = list(dict.fromkeys(chosen))[:self.budget]
            rows.append(unique + [-1] * (self.budget - len(unique)))
        return rows

    def append(self, tokens, signatures, valid, position):
        for batch, (token, signature, shown) in enumerate(zip(tokens, signatures, valid)):
            if not shown:
                # Do not form a token-pair address across an explicitly masked gap.
                self.previous[batch] = None
                continue
            for channel, key in enumerate(self._keys(batch, token, signature)):
                bucket = self.tables[batch][channel][key]
                bucket.append(position)
                if len(bucket) > self.slots:
                    del bucket[0]
            self.previous[batch] = token


@dataclass
class WorkspaceState:
    fast: torch.Tensor
    slow: torch.Tensor
    keys: torch.Tensor
    values: torch.Tensor
    scope: torch.Tensor
    coverage: torch.Tensor
    segment_total: torch.Tensor
    segment_count: torch.Tensor
    index: TokenTraceIndex

    def detached(self):
        return WorkspaceState(self.fast.detach(), self.slow.detach(), self.keys.detach(),
            self.values.detach(), self.scope.detach(), self.coverage.detach(), self.segment_total.detach(),
            self.segment_count.detach(), self.index)


@dataclass
class WorkspaceCache:
    state: WorkspaceState
    evidence: torch.Tensor
    tokens: torch.Tensor
    mask: torch.Tensor
    projected_keys: torch.Tensor


@dataclass
class WorkspaceOutput:
    hidden: torch.Tensor
    copy_ids: torch.Tensor
    copy_weights: torch.Tensor
    copy_gate: torch.Tensor
    candidate_positions: torch.Tensor
    plan_weights: torch.Tensor
    state: WorkspaceState


def masked_weights(scores, allowed):
    empty = ~allowed.any(-1, keepdim=True)
    safe = scores.float().masked_fill(~allowed, float("-inf")).masked_fill(empty, 0)
    return safe.softmax(-1).masked_fill(~allowed, 0).to(scores.dtype)


class ReasoningWorkspace(nn.Module):
    """Read evidence, refine a latent state, then commit bindings and slow memory.

    Deliberation uses the same low-rank recurrent cell for every round. The token
    trace stores contextual vectors and original ids separately; the pointer head
    can therefore use a learned copy distribution without compressing ids into a
    mean. Neither the loop nor the copy path guarantees correct reasoning or code.
    """

    def __init__(self, config: SparseGraphConfig):
        super().__init__()
        self.config = config
        width, rank = config.hidden_size, config.deliberation_rank
        self.norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, rank, bias=False)
        self.evidence_key = nn.Linear(width, rank, bias=False)
        self.binding_key = nn.Linear(width, rank, bias=False)
        self.binding_value = nn.Linear(width, width, bias=False)
        self.slot_identity = nn.Parameter(torch.empty(config.workspace_slots, rank))
        self.plan_identity = nn.Parameter(torch.empty(config.plan_slots, rank))
        self.plan_key = nn.Linear(width, rank, bias=False)
        self.scope_action = nn.Linear(width, 3)
        self.scope_value = nn.Linear(width, width, bias=False)
        self.plan_advance = nn.Linear(width, 1)
        self.coverage_strength = nn.Parameter(torch.tensor(0.0))
        self.ingest = nn.GRUCell(width, width)
        self.refine_down = nn.Linear(6 * width, rank, bias=False)
        self.refine = nn.GRUCell(rank, rank)
        self.refine_up = nn.Linear(rank, width, bias=False)
        self.accept = nn.Linear(2 * width, 1)
        self.write_gate = nn.Linear(width, 1)
        self.slow_cell = nn.GRUCell(width, width)
        self.output = nn.Linear(4 * width, width, bias=False)
        self.output_gate = nn.Linear(width, 1)
        self.copy_gate = nn.Linear(width, 1)
        generator = torch.Generator().manual_seed(1987)
        self.register_buffer("hash_projection", torch.randn(width, 8, generator=generator)
                             / math.sqrt(width))
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.slot_identity, std=0.2)
        nn.init.normal_(self.plan_identity, std=0.2)
        nn.init.zeros_(self.output_gate.weight)
        nn.init.constant_(self.output_gate.bias, -1.4)
        nn.init.zeros_(self.copy_gate.weight)
        nn.init.constant_(self.copy_gate.bias, -2.2)
        nn.init.constant_(self.accept.bias, -0.5)
        nn.init.constant_(self.plan_advance.bias, -3.)
        with torch.no_grad():
            self.scope_action.bias.copy_(self.scope_action.bias.new_tensor([2., 0., 0.]))

    def empty_state(self, source):
        batch, width = source.shape[0], source.shape[-1]
        config = self.config
        return WorkspaceState(source.new_zeros(batch, width), source.new_zeros(batch, width),
            source.new_zeros(batch, config.workspace_slots, config.deliberation_rank),
            source.new_zeros(batch, config.workspace_slots, width),
            source.new_zeros(batch, config.scope_depth, width),
            source.new_zeros(batch, config.plan_slots), source.new_zeros(batch, width),
            source.new_zeros(batch, 1), TokenTraceIndex(config, batch))

    def signatures(self, source):
        with torch.no_grad():
            signs = (source.float() @ self.hash_projection.float()) >= 0
            bits = 2 ** torch.arange(8, device=source.device)
            return (signs.long() * bits).sum(-1)

    def step(self, source, ids, mask, plan, state, evidence, tokens, source_mask,
             *, position, token_values=None, signatures=None, projected_keys=None):
        """One causal step; ``evidence`` may include future storage, never future reads.

        ``token_values``/``signatures`` can be precomputed for a full sequence to avoid
        a device-to-host synchronisation for every position during prefill.
        """
        if token_values is None:
            token_values = ids.detach().cpu().tolist()
        if signatures is None:
            signatures = self.signatures(source).detach().cpu().tolist()
        rows = state.index.candidates(token_values, signatures, position)
        indices = torch.tensor(rows, dtype=torch.long, device=source.device)
        batch = torch.arange(source.shape[0], device=source.device)[:, None]
        safe = indices.clamp_min(0)
        candidates = evidence[batch, safe]
        copy_ids = tokens[batch, safe]
        allowed = (indices >= 0) & source_mask[batch, safe]
        normal = self.norm(source)
        fast = self.ingest(normal, state.fast)
        total = state.segment_total + fast * mask[:, None]
        count = state.segment_count + mask[:, None]
        # A differentiable preview makes an unfinished paragraph usable immediately;
        # only its boundary commit persists as the slower cross-segment state.
        slow_view = self.slow_cell(total / count.clamp_min(1), state.slow)
        scope_read = state.scope[:, 0]
        plan_keys = self.plan_key(plan) + self.plan_identity
        coverage_cost = F.softplus(self.coverage_strength) * state.coverage
        keys = (self.evidence_key(self.norm(candidates)) if projected_keys is None else
                projected_keys[batch, safe])
        latent = self.query(fast)
        scale = math.sqrt(self.config.deliberation_rank)
        for _ in range(self.config.deliberation_steps):
            query = self.query(self.norm(fast))
            weights = masked_weights((keys * query[:, None]).sum(-1) / scale, allowed)
            exact = (weights.unsqueeze(-1) * candidates).sum(1)
            binding_weights = ((state.keys + self.slot_identity) * query[:, None]).sum(-1)
            binding_weights = (binding_weights / scale).float().softmax(-1).to(source.dtype)
            bindings = (binding_weights.unsqueeze(-1) * state.values).sum(1)
            plan_scores = (plan_keys * query[:, None]).sum(-1) / scale - coverage_cost
            plan_weights = plan_scores.float().softmax(-1).to(source.dtype)
            intention = (plan_weights.unsqueeze(-1) * plan).sum(1)
            incoming = torch.cat((normal, exact, bindings, intention, slow_view, scope_read), dim=-1)
            latent = self.refine(F.silu(self.refine_down(incoming)), latent)
            proposal = torch.tanh(self.refine_up(latent))
            accept = self.accept(torch.cat((fast, proposal), dim=-1)).sigmoid()
            fast = fast + accept * proposal / math.sqrt(self.config.deliberation_steps)
        gate = self.output_gate(normal).sigmoid()
        update = self.output(torch.cat((fast, slow_view, intention, scope_read), dim=-1))
        hidden = source + gate * update
        copy_gate = self.copy_gate(self.norm(hidden)).sigmoid()
        copy_gate = copy_gate * allowed.any(-1, keepdim=True).to(copy_gate.dtype)
        write_key = self.binding_key(self.norm(fast))
        write_scores = ((state.keys + self.slot_identity) * write_key[:, None]).sum(-1) / scale
        write = write_scores.float().softmax(-1).to(source.dtype).unsqueeze(-1)
        write = write * self.write_gate(normal).sigmoid()[:, None] * mask[:, None, None]
        new_keys = state.keys + write * (write_key[:, None] - state.keys)
        new_values = state.values + write * (self.binding_value(fast)[:, None] - state.values)
        # A learned, bounded soft stack carries nesting without a tokenizer-specific
        # parser. Actions are keep/push/pop; no claim of exact syntax enforcement.
        actions = self.scope_action(normal).float().softmax(-1).to(source.dtype)
        pushed = torch.cat((self.scope_value(fast)[:, None], state.scope[:, :-1]), dim=1)
        popped = torch.cat((state.scope[:, 1:], torch.zeros_like(state.scope[:, :1])), dim=1)
        scope = (actions[:, 0, None, None] * state.scope + actions[:, 1, None, None] * pushed
                 + actions[:, 2, None, None] * popped)
        scope = torch.where(mask[:, None, None], scope, state.scope)
        coverage = state.coverage + (1 - state.coverage) * plan_weights * self.plan_advance(normal).sigmoid()
        coverage = torch.where(mask[:, None], coverage, state.coverage)
        commit = (position + 1) % self.config.slow_state_stride == 0
        # Periodic commits require no tokenizer-dependent newline ids. The slow state
        # is read on the next step, so a later segment never affects an earlier token.
        if commit:
            slow = torch.where(count > 0, slow_view, state.slow)
            total, count = torch.zeros_like(total), torch.zeros_like(count)
        else:
            slow = state.slow
        state.index.append(token_values, signatures, mask.detach().cpu().tolist(), position)
        updated = WorkspaceState(torch.where(mask[:, None], fast, state.fast), slow,
            new_keys, new_values, scope, coverage, total, count, state.index)
        return WorkspaceOutput(hidden, copy_ids, weights, copy_gate, indices, plan_weights, updated)

    def forward(self, source, ids, mask, plan, *, projected_keys=None):
        state = self.empty_state(source)
        if projected_keys is None:
            projected_keys = self.evidence_key(self.norm(source))
        token_rows = ids.detach().cpu().transpose(0, 1).tolist()
        hash_rows = self.signatures(source).detach().cpu().transpose(0, 1).tolist()
        outputs: List[WorkspaceOutput] = []
        for position in range(source.shape[1]):
            out = self.step(source[:, position], ids[:, position], mask[:, position],
                plan[:, position], state, source, ids, mask, position=position,
                token_values=token_rows[position], signatures=hash_rows[position],
                projected_keys=projected_keys)
            outputs.append(out)
            state = out.state
        return WorkspaceOutput(torch.stack([out.hidden for out in outputs], dim=1),
            torch.stack([out.copy_ids for out in outputs], dim=1),
            torch.stack([out.copy_weights for out in outputs], dim=1),
            torch.stack([out.copy_gate for out in outputs], dim=1),
            torch.stack([out.candidate_positions for out in outputs], dim=1),
            torch.stack([out.plan_weights for out in outputs], dim=1), state)

    @staticmethod
    def mix_copy_logits(logits, output):
        """A normalised neural mixture, with exact ids accumulated by scatter-add."""
        copy = torch.zeros_like(logits, dtype=torch.float32)
        copy.scatter_add_(-1, output.copy_ids, output.copy_weights.float())
        mass = copy.sum(-1, keepdim=True)
        # Half-precision read weights need not sum to exactly one after casting.
        # Re-normalise in FP32 before mixing, and fall back to vocabulary if empty.
        copy = copy / mass.clamp_min(torch.finfo(torch.float32).tiny)
        gate = output.copy_gate.float() * (mass > 0)
        mixed = (1 - gate) * logits.float().softmax(-1) + gate * copy
        return mixed.clamp_min(torch.finfo(torch.float32).tiny).log()
