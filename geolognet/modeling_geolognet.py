"""The model: sparse graph propagation with two-stage prompt reasoning.

The forward pass has the same contract as any causal LM — ``input_ids`` in, logits
out — but computes it differently. Instead of attending over the whole history, each
position selects a bounded number of earlier positions from a sparse candidate pool
and propagates its vector signal over those edges. Cost per token is therefore set by
the pool size, not by how much text has been written.

Stage one reasons over the prompt once per request: a GRU reads the prompt and two
rounds of sparse propagation mix information across it. Stage two runs per token: a
recurrent layer carries local order, neuron clusters add sparse capacity, and the
hierarchical memory supplies the long range. New configs also carry a bounded
token trace, recurrent bindings, a soft scope stack and tied deliberation updates.
The stop decision is a separate head
evaluated before the body distribution is normalised.
"""

from __future__ import annotations

import math
import bisect
import weakref
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .configuration_geolognet import SparseGraphConfig
from .discrete_propagation import (DiscretePropagation, DiscreteCache, DiscreteTrace,
                                   discrete_objective)
from .capability import ReasoningWorkspace, WorkspaceCache
from .local_activation import local_activation_weights
from .neural_memory import MemoryRead, NeuralBank, NeuralMemory
from .memory import HierarchicalMemory, RetrievalOutput, TwoHopRetriever, bounded_indices

LAYER_NORM_EPS = 1e-5


@dataclass
class MemorySnapshot:
    """Immutable session evidence for one request (local blocks are separate)."""

    vectors: torch.Tensor
    ends: Tuple[int, ...]
    bank: Optional[NeuralBank] = None


@dataclass
class DecoderCache:
    """Per-request decoder state. Positions are absolute within this request.

    Storage is preallocated up to the configured context limit, so appending a token
    never copies or re-encodes the existing prefix. Session positions use a separate
    monotonic offset and do not index the finite position-embedding table.
    """

    position: int
    reasoned: torch.Tensor
    idea_index: Optional[int]
    recurrent: Optional[torch.Tensor]
    local_buffers: List[torch.Tensor]
    total: torch.Tensor
    count: torch.Tensor
    prompt_state: Optional[torch.Tensor]
    reply_state: Optional[torch.Tensor]
    signals: torch.Tensor
    mask: torch.Tensor
    blocks: torch.Tensor
    block_valid: torch.Tensor
    block_total: torch.Tensor
    block_count: torch.Tensor
    snapshot: MemorySnapshot
    position_offset: int
    boundary_count: Optional[torch.Tensor] = None
    last_boundary: Optional[torch.Tensor] = None
    workspace: Optional[WorkspaceCache] = None
    # Stage-one state for per-position reasoning while decoding. ``reasoned`` holds only the
    # prompt's last position, which ``decode_step`` used to broadcast over the whole body; that made
    # generation a different function from training, measured 9.37 in the logits on the Paddle port
    # and 5.15e-02 here.
    reasoned_window: Optional[torch.Tensor] = None
    reasoned_prefix: Optional[torch.Tensor] = None
    reasoned_state: Optional[torch.Tensor] = None
    fixed_prompt: bool = False
    prompt_length: Optional[int] = None
    neural_bank: Optional[NeuralBank] = None
    memory_tail: Optional[torch.Tensor] = None
    token_tail: Optional[torch.Tensor] = None
    valid_tail: Optional[torch.Tensor] = None


@dataclass
class CausalLMOutput:
    """Everything a caller needs from one forward pass.

    ``logits`` are the body distribution; ``stop_probability`` is a separate scalar,
    so the two never trade mass against each other inside one softmax. ``plan_logits``
    is ``p(z | prompt)``, returned so generation can draw the branch from the same
    forward pass instead of recomputing it.
    """

    logits: torch.Tensor
    loss: Optional[torch.Tensor] = None
    stop_probability: Optional[torch.Tensor] = None
    hidden_states: Optional[torch.Tensor] = None
    retrieval: Optional[RetrievalOutput] = None
    plan: Optional[torch.Tensor] = None
    plan_logits: Optional[torch.Tensor] = None
    # The prompt representation is returned so generation can cache it instead of
    # running the stage-one reasoner for every generated token.
    reasoned: Optional[torch.Tensor] = None
    cache: Optional[DecoderCache] = None
    memory_read: Optional[MemoryRead] = None
    discrete_trace: Optional[DiscreteTrace] = None

    def __getitem__(self, key):
        # Tuple-style access, matching how a Transformers output object is used. The tuple
        # lists every field so ``out[i]`` cannot silently fall off the end while the
        # remaining attributes are still reachable.
        values = (self.logits, self.loss, self.stop_probability, self.hidden_states,
                  self.retrieval, self.plan, self.plan_logits, self.reasoned, self.cache)
        return values[key]


class SparseCandidatePool:
    """Which earlier positions a token may read.

    The pool is filled from four rules, in priority order: the immediately preceding
    tokens (local order), fixed stride positions (coarse coverage), the start of the
    text (the instruction rarely falls out of reach), and repeats of the token itself
    (following an earlier occurrence is how a rare phrase gets continued). Duplicates
    are removed and the result is padded to a fixed width.
    """

    def __init__(self, config: SparseGraphConfig):
        self.config = config
        self.size = config.pool_size
        self.window = config.local_window
        self.stride = max(1, config.stride_positions)

    def build(self, position: int) -> List[int]:
        """Candidate positions for the token at ``position`` (causal: all earlier).

        Position zero has nothing earlier to read, so it falls back to itself. Without
        that fallback the row is entirely padding, every candidate is masked, and the
        softmax over an all ``-inf`` row returns NaN — which then propagates through the
        whole batch instead of failing visibly.
        """
        pool: List[int] = []
        for step in range(1, self.window + 1):
            if position - step >= 0:
                pool.append(position - step)
        for step in range(1, self.size):
            target = position - step * self.stride
            if target < 0:
                break
            pool.append(target)
            if len(pool) >= self.size:
                break
        # Always keep the beginning: dropping it loses the instruction on long inputs.
        if position > 0:
            pool.append(0)
            pool.append(max(0, position // 4))
            pool.append(max(0, position // 2))
            pool.append(max(0, (position * 3) // 4))
        if not pool:
            pool.append(0)
        unique = list(dict.fromkeys(pool))
        unique = unique[:self.size]
        if position > 0 and 0 not in unique:
            # A full local/stride pool used to discard the start anchor appended above.
            # Reserve its slot explicitly so long prompts retain their instruction edge.
            unique[-1] = 0
        unique.extend([-1] * (self.size - len(unique)))
        return unique


class PromptReasoner(nn.Module):
    """Stage one: read the prompt once and hand a context vector to stage two."""

    def __init__(self, config: SparseGraphConfig):
        super().__init__()
        self.config = config
        width = config.hidden_size
        self.norm = nn.LayerNorm(width, eps=LAYER_NORM_EPS)
        self.recurrent = nn.GRU(width, width, batch_first=True)
        # One message projection per round, so each round can mix differently.
        self.rounds = nn.ModuleList([
            nn.Linear(2 * width, width) for _ in range(max(1, config.reasoning_rounds))])
        self.gate = nn.ModuleList([
            nn.Linear(2 * width, 1) for _ in range(max(1, config.reasoning_rounds))])
        self.reset_parameters()

    def reset_parameters(self):
        for module in list(self.rounds) + list(self.gate):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, hidden: torch.Tensor):
        """Mix the prompt across its own length; returns per-position states.

        The return value is the full sequence, not one pooled vector. Pooling here and
        broadcasting the result to every position would let a later token influence an
        earlier prediction: the causality probe measured exactly that leak, and it
        survived training because the model can exploit it rather than fail on it.

        Pooling across the prompt is the caller's job, and it must only ever pool the
        positions it is allowed to see.
        """
        sequence, _ = self.recurrent(self.norm(hidden))
        length = sequence.shape[1]
        neighbours = self._neighbour_table(length, sequence.device)
        state = sequence
        norms: List[float] = []
        active = torch.ones(state.shape[:2], dtype=torch.bool, device=state.device)
        for round_index, (message, gate) in enumerate(zip(self.rounds, self.gate)):
            gathered = state[:, neighbours]                        # [B, L, F, W]
            keys = state[:, :, None, :].expand_as(gathered)
            # Sparse mixing: only the fixed earlier neighbours participate, so this is
            # linear in the prompt length rather than quadratic.
            weight = torch.sigmoid(gate(torch.cat((keys, gathered), dim=-1)))
            mixed = (weight * message(torch.cat((keys, gathered), dim=-1))).mean(2)
            updated = state + mixed
            delta_by_position = (updated - state).abs().mean(-1)
            delta = float(delta_by_position.detach().mean())
            norms.append(delta)
            # A global mean-based early exit lets future tokens decide how many
            # rounds earlier tokens receive. Freeze each position independently.
            state = torch.where(active.unsqueeze(-1), updated, state)
            active = active & (delta_by_position >= self.config.reasoning_converge)
        return state, {"rounds": len(norms), "converged": not bool(active.any()), "deltas": norms}

    def rounds_of(self, hidden):
        """Per-round snapshots of the window a later position will read.

        ``[rounds + 1, B, fan, W]``: row ``r`` holds the last ``fan`` positions' states at the start
        of round ``r``, the final row being the settled result. Snapshots rather than final states
        is what makes the incremental form exact.
        """
        sequence, _ = self.recurrent(self.norm(hidden))
        fan = max(1, self.config.reasoning_fan_out)
        state = sequence
        rows = [self._window(state, fan)]
        active = torch.ones(state.shape[:2], dtype=torch.bool, device=state.device)
        neighbours = self._neighbour_table(state.shape[1], state.device)
        for message, gate in zip(self.rounds, self.gate):
            gathered = state[:, neighbours]
            keys = state[:, :, None, :].expand_as(gathered)
            pair = torch.cat((keys, gathered), dim=-1)
            updated = state + (torch.sigmoid(gate(pair)) * message(pair)).mean(2)
            delta_by_position = (updated - state).abs().mean(-1)
            state = torch.where(active.unsqueeze(-1), updated, state)
            active = active & (delta_by_position >= self.config.reasoning_converge)
            rows.append(self._window(state, fan))
        return torch.stack(rows, dim=0)

    @staticmethod
    def _window(state, fan):
        """The last ``fan`` positions, repeating the first when the sequence is shorter.

        Mirrors ``_neighbour_table`` at the start of a sequence, where every clamped index points at
        position 0; slicing only what exists gave an ``L``-row window and a 4.2e-01 step error.
        """
        length = state.shape[1]
        if length >= fan:
            return state[:, -fan:]
        return torch.cat((state[:, :1].expand(-1, fan - length, -1), state), dim=1)

    def gru_state(self, hidden):
        """Final GRU state, which a decoder must carry: restarting it per token changed the output
        by 1.571 and reached the logits through the plan term."""
        _, state = self.recurrent(self.norm(hidden))
        return state.detach()

    def step(self, rounds, fresh):
        """One position: returns its settled value and its value at the start of every round.

        ``history`` has ``rounds + 1`` entries. Entry 0 is the raw GRU output and entry ``k + 1`` is
        the state after round ``k``. The next position reads entry ``k`` in round ``k``, so returning
        only the settled value forced the decoder to guess and accumulated error.
        """
        fan = rounds.shape[2]
        width = rounds.shape[-1]
        batch = rounds.shape[1]
        state = fresh[:, 0]
        active = torch.ones([batch, 1], dtype=torch.bool, device=rounds.device)
        history = [state.unsqueeze(1)]
        for index, (message, gate) in enumerate(zip(self.rounds, self.gate)):
            row = rounds[index]
            keys = state.unsqueeze(1).expand(batch, fan, width)
            pair = torch.cat((keys, row), dim=-1)
            updated = state + (torch.sigmoid(gate(pair)) * message(pair)).mean(1)
            delta = (updated - state).abs().mean(-1, keepdim=True)
            state = torch.where(active, updated, state)
            active = active & (delta >= self.config.reasoning_converge)
            history.append(state.unsqueeze(1))
        return state.unsqueeze(1), torch.stack(history, dim=0)

    def extend_window(self, window, history):
        """Roll the window forward using the new position's per-round values.

        ``window`` is ``[rounds + 1, B, fan, W]`` and ``history`` is ``[rounds + 1, B, 1, W]`` from
        :meth:`step`. Row ``r`` takes ``history[r]``: row 0 needs the raw GRU output, which
        ``history[0]`` now is. Appending the post-round value to row 0 instead was one round too
        far and drifted every step after the first.
        """
        rows = []
        for index in range(window.shape[0]):
            rows.append(torch.cat((window[index][:, 1:], history[index]), dim=1))
        return torch.stack(rows, dim=0)

    def _neighbour_table(self, length: int, device) -> torch.Tensor:
        """Fixed fan-out neighbour indices for every prompt position."""
        fan = max(1, self.config.reasoning_fan_out)
        table = torch.zeros(length, fan, dtype=torch.long, device=device)
        for position in range(length):
            for slot in range(fan):
                table[position, slot] = max(0, position - 1 - slot)
        return table


class NeuronClusters(nn.Module):
    """Routed expert bank with three interchangeable layouts.

    The original layout gives every expert its own up/down pair. Measured on the default
    geometry that is 92,274,688 parameters — 87.8% of the model — while a token only
    computes 1.37% of it, so the weights dominate everything and the compute is trivial.
    Two alternatives are offered and compared:

    ``shared``   one dense shared pair, no routing. The cheapest baseline to beat.
    ``lowrank``  one shared pair (the general language transform) plus a per-expert
                 low-rank adapter and a gating nonlinearity, so each route keeps a
                 distinct transform for a small fraction of the parameters.

    All three return the same triple, so a caller cannot tell which one is installed and
    every ablation runs through identical code.

    ``expert_update="gated_rms"`` adds a SiLU inside the wide transform, fan-in
    initialisation, and a learned per-token gate on an RMS-normalised update. This
    prevents both a silent expert branch and unbounded residual-scale drift without
    increasing the number of active experts. ``legacy`` keeps the old function exactly.
    """

    def __init__(self, config: SparseGraphConfig):
        super().__init__()
        self.config = config
        self.layout = config.expert_layout
        if self.layout not in {"independent", "shared", "lowrank"}:
            raise ValueError(f"unknown expert_layout {self.layout!r}")
        self.count = config.cluster_count if self.layout != "shared" else 0
        self.active = (config.cluster_active if self.count else 0)
        self.active = min(self.active, self.count) if self.count else 0
        width, inner = config.hidden_size, config.cluster_width
        rank = max(1, config.expert_rank)
        self.norm = nn.LayerNorm(width, eps=LAYER_NORM_EPS)
        self.rank = rank

        if self.layout == "independent":
            self.router = nn.Linear(width, self.count)
            self.up = nn.Parameter(torch.empty(self.count, inner, width))
            self.down = nn.Parameter(torch.empty(self.count, width, inner))
            self.shared_up = self.shared_down = None
            self.adapter_a = self.adapter_b = None
        elif self.layout == "shared":
            self.router = None
            self.up = self.down = None
            self.shared_up = nn.Parameter(torch.empty(inner, width))
            self.shared_down = nn.Parameter(torch.empty(width, inner))
            self.adapter_a = self.adapter_b = None
        else:
            self.router = nn.Linear(width, self.count) if self.count else None
            # One shared pair carries the common transform; the adapters carry the
            # difference between routes. ``up``/``down`` are kept as None so an
            # ablation cannot accidentally read an independent bank.
            self.up = self.down = None
            self.shared_up = nn.Parameter(torch.empty(inner, width))
            self.shared_down = nn.Parameter(torch.empty(width, inner))
            # A: [E, rank, W] maps a token into the expert's rank-space;
            # B: [E, inner, rank] expands it back inside the shared basis.
            self.adapter_a = nn.Parameter(torch.empty(self.count, rank, width))
            self.adapter_b = nn.Parameter(torch.empty(self.count, inner, rank))
        # Only the independent layout has multiple wide slots to relay between; the shared
        # and low-rank layouts combine slots after the shared trunk, so a relay here would
        # be a parameter that never runs.
        self.relay = (nn.Linear(width, width, bias=False)
                      if self.count and config.cluster_relay and self.active > 1
                      and self.layout == "independent" else None)
        self.update_gate = (nn.Linear(width, 1)
                            if config.expert_update == "gated_rms"
                            and (self.count or self.layout == "shared") else None)
        self.reset_parameters()

    def reset_parameters(self):
        calibrated = self.config.expert_update == "gated_rms"
        width, inner = self.config.hidden_size, self.config.cluster_width
        up_std = 1.0 / math.sqrt(width) if calibrated else 0.02
        down_std = 1.0 / math.sqrt(inner) if calibrated else 0.002
        if self.update_gate is not None:
            nn.init.zeros_(self.update_gate.weight)
            fraction = self.config.expert_residual_init
            nn.init.constant_(self.update_gate.bias, math.log(fraction / (1 - fraction)))
        if calibrated and self.relay is not None:
            nn.init.orthogonal_(self.relay.weight, gain=0.1)
        if self.layout == "independent":
            nn.init.normal_(self.up, std=up_std)
            nn.init.normal_(self.down, std=down_std)
            nn.init.xavier_uniform_(self.router.weight)
            nn.init.zeros_(self.router.bias)
            return
        nn.init.normal_(self.shared_up, std=up_std)
        nn.init.normal_(self.shared_down, std=down_std)
        if self.router is not None:
            nn.init.xavier_uniform_(self.router.weight)
            nn.init.zeros_(self.router.bias)
        if self.adapter_a is not None:
            # Adapters start small so the initial model is a plain shared layer and the
            # comparison isolates what routing actually adds.
            nn.init.normal_(self.adapter_a, std=0.02)
            nn.init.zeros_(self.adapter_b)

    # ---- parameters ------------------------------------------------------
    def expert_parameter_count(self) -> int:
        """Parameters that exist only because of the expert layout.

        ``relay`` is included: it is created by the layout choices (count, active slots and
        the independent bank) and would not exist in a plain dense layer.
        """
        total = 0
        for value in (self.up, self.down, self.shared_up, self.shared_down,
                      self.adapter_a, self.adapter_b):
            if value is not None:
                total += value.numel()
        if self.router is not None:
            total += self.router.weight.numel() + self.router.bias.numel()
        if self.relay is not None:
            total += self.relay.weight.numel()
        if self.update_gate is not None:
            total += sum(parameter.numel() for parameter in self.update_gate.parameters())
        return total

    def _activation(self, hidden):
        return F.silu(hidden) if self.config.expert_update == "gated_rms" else hidden

    def _residual(self, hidden, mixed, normal):
        """Separate the update's direction from its token-dependent magnitude.

        The gate can learn arbitrarily close to zero: no minimum expert contribution
        is forced. FP32 statistics avoid underflow when the expert bank is half precision.
        Normalising per token preserves causality and full/incremental equivalence.
        """
        if self.update_gate is None:
            return hidden + mixed
        magnitude = hidden.float().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        inverse = mixed.float().square().mean(-1, keepdim=True).clamp_min(1e-8).rsqrt()
        gate = self.update_gate(normal).sigmoid().float()
        update = mixed.float() * inverse * magnitude * gate
        return hidden + update.to(hidden.dtype)

    def forward(self, hidden: torch.Tensor, context=None):
        """Apply the routed transform; returns signal, routes and a balance penalty."""
        incoming = hidden if context is None else hidden + context
        if self.layout == "shared":
            normal = self.norm(incoming)
            mixed = F.linear(self._activation(F.linear(normal, self.shared_up)), self.shared_down)
            return self._residual(hidden, mixed, normal), None, None
        if not self.count:
            return hidden, None, None
        normal = self.norm(incoming)
        probabilities = self.router(normal).softmax(-1)
        selected = probabilities.topk(self.active, dim=-1)
        average = probabilities.reshape(-1, self.count).mean(0)
        load_balance = ((average - 1.0 / self.count) ** 2).mean()
        flat = normal.reshape(-1, normal.shape[-1])
        routes = selected.indices.reshape(-1, self.active)
        # Renormalise over the *selected* routes. ``selected.values`` are the raw softmax
        # probabilities over all ``cluster_count`` routes, so with 64 experts the top-2 sum
        # to about 0.20 and dividing by ``active`` left the expert bank contributing ~0.1% of
        # the residual: 87.9% of the parameters were effectively silenced. Dividing by the
        # selected sum makes the chosen routes carry the full weight, which is what the
        # routing is supposed to express.
        weights = selected.values.reshape(-1, self.active)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-6)

        if self.layout == "independent":
            mixed = torch.zeros_like(flat)
            previous = None
            for slot in range(self.active):
                incoming = flat
                if previous is not None and self.relay is not None:
                    incoming = incoming + self.relay(previous)
                result = torch.zeros_like(flat)
                # Dispatch only matching rows, rather than multiplying every token through
                # every expert (or copying an entire expert bank for every token).
                for expert in routes[:, slot].unique().tolist():
                    rows = (routes[:, slot] == expert).nonzero(as_tuple=True)[0]
                    expanded = self._activation(F.linear(incoming[rows], self.up[expert]))
                    value = F.linear(expanded, self.down[expert])
                    # index_copy_ requires both operands to share a dtype. Under autocast
                    # `result` is FP32 (from zeros_like) while the linear below returns FP16,
                    # which raised "self and source expected to have the same dtype".
                    result = result.index_copy(0, rows, value.to(result.dtype))
                mixed = mixed + result * weights[:, slot:slot + 1]
                previous = result
            return self._residual(hidden, mixed.reshape_as(hidden), normal), selected.indices, load_balance

        # Shared trunk first: one transform every route pays for, then per-route
        # adapters inside the shared basis. This keeps the wide matrices shared and the
        # per-expert weights tiny, which is the whole point of the layout.
        trunk = F.linear(flat, self.shared_up)                    # [N, inner]

        # The dispatch is vectorised: one gather of the chosen adapters, one batched GEMM, one
        # scatter. The per-expert Python loop was 48 separate kernel launches at the default
        # geometry and dominated the step time on a GPU -- 16.19 s/step for batch 12 at context
        # 1024, where the arithmetic itself accounts for well under a second.
        #
        # ``routes`` is [N, active]; each row multiplies by the adapter, the tanh gate and the
        # shared down-projection of the route it picked, and the results are summed with the
        # route weights. That is the same arithmetic as the loop, in one pass.
        rows_count = flat.shape[0]
        mixed = torch.zeros_like(flat)
        for slot in range(self.active):
            chosen = routes[:, slot]                              # [N]
            # Gather the per-route adapter matrices for every row: [N, rank, D] and [N, inner, rank]
            # `adapter_a` is [E, rank, width] and `F.linear(x, A)` computes x @ A.T, so the
            # batched equivalent multiplies by the transpose of each row's matrix.
            adapter_a = self.adapter_a[chosen]                    # [N, rank, width]
            adapter_b = self.adapter_b[chosen]                    # [N, inner, rank]
            low = torch.bmm(flat.unsqueeze(1), adapter_a.transpose(1, 2)).squeeze(1)  # [N, rank]
            # Gating nonlinearity: without it the adapter is a pure low-rank linear map and could
            # be folded into the shared matrix, losing its purpose.
            delta = torch.bmm(torch.tanh(low).unsqueeze(1),
                              adapter_b.transpose(1, 2)).squeeze(1)      # [N, inner]
            expanded = self._activation(trunk + delta)
            result = F.linear(expanded, self.shared_down).to(mixed.dtype)
            mixed = mixed + result * weights[:, slot:slot + 1]
        return self._residual(hidden, mixed.reshape_as(hidden), normal), selected.indices, load_balance


class LocalLanguageBlock(nn.Module):
    """A small causal convolution stack for local phrasing, separate from the graph."""

    def __init__(self, config: SparseGraphConfig, kernel_sizes: Sequence[int] = (3, 5)):
        super().__init__()
        width = config.hidden_size
        self.config = config
        self.norm = nn.LayerNorm(width, eps=LAYER_NORM_EPS)
        self.convolutions = nn.ModuleList()
        for kernel in kernel_sizes:
            self.convolutions.append(nn.Conv1d(width, width, kernel, padding=kernel - 1, groups=1))
        self.projection = nn.Linear(width * len(kernel_sizes), width, bias=False)
        self.gate = nn.Linear(width, 1)
        with torch.no_grad():
            self.projection.weight.mul_(0.03)
            self.gate.weight.mul_(0.05)
            self.gate.bias.fill_(-2.0)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """``hidden`` is ``[B, L, W]``; convolution needs ``[B, W, L]``."""
        signal = self.norm(hidden)
        convolved = [conv(signal.transpose(1, 2))[..., :hidden.shape[1]].transpose(1, 2)
                     for conv in self.convolutions]
        mixed = self.projection(torch.cat(convolved, dim=-1))
        return hidden + torch.sigmoid(self.gate(hidden)) * mixed

    def empty_buffers(self, batch=1, device=None, dtype=None):
        return [torch.zeros(batch, conv.in_channels, conv.kernel_size[0] - 1,
                            device=device, dtype=dtype) for conv in self.convolutions]

    def step(self, hidden: torch.Tensor, buffers):
        """Evaluate one position with exactly the same causal convolution as forward."""
        signal = self.norm(hidden).transpose(1, 2)
        convolved, updated = [], []
        for conv, buffer in zip(self.convolutions, buffers):
            window = torch.cat((buffer, signal), dim=-1)
            convolved.append(F.conv1d(window, conv.weight, conv.bias).transpose(1, 2))
            updated.append(window[..., -(conv.kernel_size[0] - 1):])
        mixed = self.projection(torch.cat(convolved, dim=-1))
        return hidden + torch.sigmoid(self.gate(hidden)) * mixed, updated


class GeoLogNetForCausalLM(nn.Module):
    """Sparse graph causal language model.

    Aspects that matter for use as a library:

    * Constructing from a config is enough; there is no hidden global state.
    * ``forward`` follows the causal-LM contract and returns a dataclass with logits,
      an optional loss, and the separate stop probability.
    * ``generate`` is the only entry point that carries session state, and it takes
      that state in and returns it rather than mutating anything global.
    """

    config_class = SparseGraphConfig

    def __init__(self, config: SparseGraphConfig):
        super().__init__()
        if not isinstance(config, SparseGraphConfig):
            raise TypeError("config must be a SparseGraphConfig")
        config.validate()
        self.config = config
        width = config.hidden_size
        self.embedding = nn.Embedding(config.vocab_size, width, padding_idx=config.pad_token_id)
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()
        self.position_embedding = nn.Embedding(config.max_position_embeddings, width)
        if config.propagation_architecture == "discrete":
            # Do not even construct the legacy attention-style modules in this mode.
            self.discrete = DiscretePropagation(config)
            self.idea_embedding = nn.Embedding(config.idea_codes, width)
            self.idea_head = nn.Linear(width, config.idea_codes)
            self.output_norm = nn.LayerNorm(width)
            self.logit_scale = nn.Parameter(torch.tensor(1.0))
            self.lm_head = nn.Linear(width, config.vocab_size, bias=False)
            self.lm_head.weight = self.embedding.weight
            self.stop_head = nn.Linear(width, 1) if config.stop_head else None
            return
        self.pool = SparseCandidatePool(config)

        self.reasoner = PromptReasoner(config) if config.two_stage else None
        self.output_recurrent = (nn.GRU(width, width, num_layers=config.output_layers,
                                       batch_first=True) if config.output_recurrence else None)
        # Two residual layers: local order first, then sparse capacity plus a memory
        # readout. Each keeps its own residual, so an ablation can silence one alone.
        self.local_block = LocalLanguageBlock(config)
        self.clusters = NeuronClusters(config)
        self.layer_norms = nn.ModuleList([nn.LayerNorm(width, eps=LAYER_NORM_EPS)
                                          for _ in range(max(1, config.output_layers))])
        self.retriever = TwoHopRetriever(config)
        self.neural_memory = NeuralMemory(config) if config.structured_memory else None
        self._session_encodings = weakref.WeakKeyDictionary()
        self.memory_projection = nn.Linear(2 * width, width, bias=False)

        # Prompt and reply memories are separate: mixing them lets a long prompt
        # drown the article being written.
        self.prompt_memory = nn.GRU(width, width, batch_first=True) if config.long_memory else None
        self.reply_memory = nn.GRU(width, width, batch_first=True) if config.long_memory else None

        # Paragraph plan and the discrete idea variable. The idea is drawn once per
        # article, before the first body token, and re-read at every paragraph refresh.
        self.plan_projection = nn.Linear(width, width * config.plan_slots, bias=False)
        self.idea_embedding = nn.Embedding(config.idea_codes, config.idea_rank)
        self.idea_head = nn.Linear(width, config.idea_codes, bias=False)
        self.idea_down = nn.Linear(config.idea_rank, config.idea_rank, bias=False)
        self.idea_up = nn.Linear(config.idea_rank, width, bias=False)
        self.idea_strength = nn.Parameter(torch.tensor(1.0))
        self.paragraph_gain = nn.Parameter(torch.tensor(1.0))
        self.gate_norm = nn.LayerNorm(width, eps=LAYER_NORM_EPS)

        self.stop_head = nn.Sequential(nn.Linear(width + 4, 64), nn.SiLU(),
                                       nn.Linear(64, 1)) if config.stop_head else None

        # Body output. Tied with the embedding, which is both cheaper and a stronger
        # prior for a small model. The logit scale is a separate learnable scalar because
        # tying also ties the magnitude: with an embedding of std 0.02 and a normalised
        # hidden state of unit scale, the measured logit std was 0.23 against a 32768-token
        # vocabulary, so the initial distribution was almost uniform (loss ~= log V) and the
        # model took many epochs just to sharpen it. One scalar fixes the scale without
        # untieing the weights.
        self.output_norm = nn.LayerNorm(width, eps=LAYER_NORM_EPS)
        self.logit_scale = nn.Parameter(torch.tensor(1.0))
        self.lm_head = nn.Linear(width, config.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight
        self.workspace = ReasoningWorkspace(config) if config.capability_core else None
        self._init_weights()

    # ---- construction ----------------------------------------------------
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)
        with torch.no_grad():
            # The idea path must be audible from the first step. With the shared
            # ``std=0.02`` init every layer in this path multiplies the signal down, and
            # the measured result was a code vector of norm 1.0e-2 against hidden states
            # of norm 5.7: forced codes then produced identical greedy text, so the
            # variable looked implemented while doing nothing observable.
            #
            # Each stage is initialised for its own output scale instead: a unit-norm code
            # embedding, a near-identity low-rank projection, and an up-projection whose
            # rows have unit norm divided by sqrt(rank), which yields a unit-norm idea.
            self.idea_embedding.weight.normal_(std=0.5)
            torch.nn.init.orthogonal_(self.idea_down.weight)
            self.idea_up.weight.normal_(std=1.0 / max(1.0, self.config.idea_rank ** 0.5))
            self.idea_strength.fill_(1.0)
            # ``memory_projection`` mixes the sparse path and lifts session spans, so it
            # is left at its normal scale: shrinking it suppressed the session evidence.
            self.plan_projection.weight.mul_(0.05)
            # ``retriever`` built its own scale-aware weights in ``__init__``, but the
            # generic loop above visits every ``nn.Linear`` in the model and overwrote
            # them with std=0.02. Measured after that overwrite, the read residual was
            # norm 2.8e-3 against hidden states of norm 8.0 (0.04%), so session history
            # reached the graph but could never change a predicted token. Re-run its
            # own reset last so the readout keeps its intended scale.
            self.retriever.reset_parameters()
            # The expert bank has the same problem: its router is an nn.Linear and the
            # generic loop above rescales it after ``__init__`` set it. Re-run its own
            # reset so the routing distribution starts uniform over routes.
            self.clusters.reset_parameters()
            if self.workspace is not None:
                self.workspace.reset_parameters()
            if self.neural_memory is not None:
                self.neural_memory.copy_gate.weight.zero_()
                self.neural_memory.copy_gate.bias.fill_(-2.2)
            # Give the tied output head a usable initial scale. With an embedding of std
            # 0.02 and a unit-scale hidden state the raw logit std is ~0.23, which against a
            # 32768-token vocabulary is nearly uniform, so the first epochs are spent only
            # sharpening a flat distribution. The factor is measured rather than guessed:
            # the head is run once on a probe batch and the scale is set so the logit std
            # lands near 1, the scale a softmax needs to express a preference.
            self.logit_scale.fill_(1.0)
            with torch.inference_mode():
                probe_length = min(8, self.config.max_position_embeddings)
                probe = torch.randint(0, self.config.vocab_size, (2, probe_length),
                                      device=self.embedding.weight.device)
                hidden = self.embedding(probe) + self.position_embedding(
                    torch.arange(probe.shape[1], device=probe.device))[None]
                raw = self.lm_head(self.output_norm(hidden))
                spread = float(raw.std())
            if spread > 1e-6:
                # The cap only guards against a degenerate probe; it is high enough that a
                # small vocabulary (V=256 lands near the ceiling) still reaches std ~1.
                self.logit_scale.fill_(min(32.0, 1.0 / spread))
            if self.stop_head is not None:
                self.stop_head[-1].weight.mul_(0.05)

    # ---- helpers ---------------------------------------------------------
    def get_input_embeddings(self):
        return self.embedding

    def set_input_embeddings(self, embeddings):
        if (not isinstance(embeddings, nn.Embedding)
                or embeddings.num_embeddings != self.config.vocab_size
                or embeddings.embedding_dim != self.config.hidden_size):
            raise ValueError("embeddings must match the configured vocabulary and hidden size")
        self.embedding = embeddings
        self.tie_weights()

    def num_parameters(self, trainable_only: bool = True) -> int:
        """Count parameters, optionally only those that carry a gradient.

        ``trainable_only`` has to actually filter: returning the same total for both
        values makes the argument look supported while telling a caller nothing about
        how much of the model training touches.
        """
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def _prepare(self, input_ids: torch.Tensor, *, position: int = 0):
        squeezed = input_ids.dim() == 1
        if squeezed:
            input_ids = input_ids.unsqueeze(0)
        if input_ids.dim() != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must be a nonempty [batch, length] tensor")
        length = input_ids.shape[1]
        if position < 0 or position + length > self.config.max_position_embeddings:
            raise ValueError("input exceeds max_position_embeddings")
        positions = torch.arange(position, position + length, device=input_ids.device)
        hidden = self.dropout(self.embedding(input_ids) + self.position_embedding(positions)[None])
        return hidden, input_ids, squeezed

    @staticmethod
    def _masked_softmax(scores, allowed):
        # Never pass an all -inf row into softmax: replacing its output afterwards
        # hides forward NaNs but still leaves NaNs in the backward graph.
        empty = ~allowed.any(-1, keepdim=True)
        safe = scores.masked_fill(~allowed, float("-inf")).masked_fill(empty, 0)
        return safe.softmax(-1).masked_fill(~allowed, 0)

    def _sparse_mix(self, signal, pools, *, source=None, source_mask=None):
        """Propagate each position over its sparse candidates.

        The candidate tensor is ``[B, L, P, D]``. At the default geometry that is
        805,306,368 elements — 3.00 GiB in FP32 — and it is the single largest allocation
        in the model, so it is built in query chunks instead of all at once. The
        arithmetic is identical: each query's scores depend only on its own row of the
        pool, so chunking changes when the tensor exists, not what it contains.
        """
        source = signal if source is None else source
        batch, length = signal.shape[0], signal.shape[1]
        chunk = self.config.propagation_chunk
        if chunk <= 0 or chunk >= length:
            gathered = source[:, pools.clamp_min(0)]
            scores = (signal[:, :, None] * gathered).sum(-1) / math.sqrt(signal.shape[-1])
            allowed = (pools >= 0)[None].expand(batch, -1, -1)
            if source_mask is not None:
                allowed = allowed & source_mask[:, pools.clamp_min(0)]
            if self.config.readout_mode == 'local':
                # A winner and its neighbourhood, read directly. The softmax below would
                # spread the read over every candidate, which dilutes a candidate that
                # carries one specific value.
                weights = local_activation_weights(
                    scores.masked_fill(~allowed, float('-inf')),
                    keep=self.config.readout_keep,
                    expand=self.config.readout_expand, allowed=allowed,
                    positions=pools[None])
            else:
                weights = self._masked_softmax(scores, allowed)
            return (weights.unsqueeze(-1) * gathered).sum(2)

        pieces = []
        for start in range(0, length, chunk):
            stop = min(start + chunk, length)
            block_pools = pools[start:stop]
            picked = source[:, block_pools.clamp_min(0)]              # [B, c, P, D]
            block_scores = (signal[:, start:stop, None] * picked).sum(-1) / math.sqrt(
                signal.shape[-1])
            block_allowed = (block_pools >= 0)[None].expand(batch, -1, -1)
            if source_mask is not None:
                block_allowed = block_allowed & source_mask[:, block_pools.clamp_min(0)]
            if self.config.readout_mode == 'local':
                # A winner and its neighbourhood, read directly instead of averaged over
                # the whole pool.
                block_weights = local_activation_weights(
                    block_scores.masked_fill(~block_allowed, float('-inf')),
                    keep=self.config.readout_keep,
                    expand=self.config.readout_expand, allowed=block_allowed,
                    positions=block_pools[None])
            else:
                block_weights = self._masked_softmax(block_scores, block_allowed)
            pieces.append((block_weights.unsqueeze(-1) * picked).sum(2))
        return torch.cat(pieces, dim=1)

    def _paragraph_and_idea(self, reasoned: torch.Tensor, idea_index: Optional[torch.Tensor]):
        """Build the paragraph plan and the idea vector from the reasoned prompt.

        ``reasoned`` is ``[B, L, W]``: the per-position causal output of stage one. The
        plan is therefore per position as well, so no position can see a paragraph
        summary built from text it has not read yet.
        """
        batch, length, width = reasoned.shape
        plan = self.plan_projection(reasoned).view(batch, length, self.config.plan_slots, -1)
        logits = self.idea_head(reasoned)                                  # [B, L, codes]
        if idea_index is None:
            # Expected embedding under p(z|prompt): deterministic, which is what the
            # batched training path needs.
            code = logits.softmax(-1) @ self.idea_embedding.weight
        else:
            index = torch.as_tensor(idea_index, device=reasoned.device).reshape(-1)
            code = self.idea_embedding(index)                              # [K, rank]
            if code.shape[0] == 1 and batch > 1:
                code = code.expand(batch, -1)
            # One code per sample; broadcast over positions, never over samples.
            code = code[:, None, :].expand(batch, length, -1)
        low_rank = self.idea_down(code)
        idea = self.idea_strength * self.idea_up(torch.tanh(low_rank))
        plan = plan + idea.unsqueeze(2)
        return plan, idea, logits

    def sample_idea(self, logits: torch.Tensor, generator: Optional[torch.Generator] = None,
                    *, plan_id: Optional[int] = None, banned: Sequence[int] = ()) -> Tuple[int, float]:
        """Draw the discrete idea once, excluding already-seen codes.

        ``logits`` is ``[codes]`` or ``[B, L, codes]``; the last position is used, since
        the branch is chosen after reading the whole prompt and before the first body
        token.

        ``plan_id`` forces a code and wins over ``banned``: an explicit request is not
        a sample. Excluding codes is what makes "regenerate" produce a different
        article instead of returning the most probable one again.
        """
        if logits.dim() == 3:
            codes = logits[0, -1]
        elif logits.dim() == 2:
            codes = logits[-1]
        else:
            codes = logits
        codes = codes.reshape(-1)
        if plan_id is not None:
            if not 0 <= int(plan_id) < codes.numel():
                raise ValueError(f"plan_id must be between 0 and {codes.numel() - 1}")
            return int(plan_id), 1.0
        allowed = [i for i in range(codes.numel()) if i not in set(banned)]
        if not allowed:
            allowed = list(range(codes.numel()))
        subset = codes[torch.as_tensor(allowed, device=codes.device)]
        probabilities = subset.softmax(-1)
        choice = int(torch.multinomial(probabilities, 1, generator=generator).item())
        return allowed[choice], float(probabilities[choice])

    def _paragraph_clock(self, hidden: torch.Tensor, positions: torch.Tensor,
                         boundaries: Optional[torch.Tensor], *,
                         boundary_count=None, last_boundary=None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Report four progress features for the stop head.

        All four vary: two were previously constants (a zero and ``plan_slots``), which gave
        the stop head fixed inputs where it needed to know how far through the article it was.
        The features are, per position: absolute progress through the context, whether a
        paragraph boundary just fired, how far into the current paragraph this position is,
        and how many boundaries have fired so far.
        """
        if boundaries is None:
            refresh = torch.zeros_like(positions, dtype=torch.bool)
        else:
            refresh = torch.as_tensor(boundaries, device=positions.device, dtype=torch.bool)
            if refresh.dim() == 1:
                refresh = refresh.unsqueeze(0)
            if refresh.shape != positions.shape:
                raise ValueError("boundaries must match input_ids")
        limit = max(1.0, float(self.config.max_position_embeddings))
        absolute = positions.float() / limit
        updates = refresh.float()
        # Count refreshes up to and including this position, so the head can tell an early
        # paragraph from a late one.
        total_updates = updates.cumsum(-1, dtype=torch.float32)
        if boundary_count is not None:
            total_updates = total_updates + boundary_count
        # Position of the most recent boundary, so "inside paragraph" is measurable.
        boundary_index = torch.where(
            refresh, positions.float(),
            torch.zeros_like(absolute))
        latest = torch.cummax(boundary_index, dim=-1).values
        if last_boundary is not None:
            latest = torch.maximum(latest, last_boundary)
        inside = (positions.float() - latest) / limit
        progress = torch.stack([absolute, updates, inside, total_updates], dim=-1)
        return hidden, progress

    def encode_prompt(self, input_ids: torch.Tensor, *, attention_mask=None):
        """Run stage one once; the returned states can be reused by ``prefill``."""
        if self.config.propagation_architecture == "discrete":
            raw, ids, _ = self._prepare(input_ids)
            mask = ids != self.config.pad_token_id if attention_mask is None else attention_mask.bool().reshape_as(ids)
            z = raw.new_zeros(ids.shape[0], self.config.hidden_size)
            states = []
            for t in range(ids.shape[1]):
                fresh = self.discrete.local(raw[:, t], z)
                z = torch.where(mask[:, t, None], fresh, z)
                states.append(z)
            return torch.stack(states, 1)
        hidden, ids, _ = self._prepare(input_ids)
        mask = ((ids != self.config.pad_token_id) if attention_mask is None else
                attention_mask.to(device=ids.device, dtype=torch.bool))
        if mask.dim() == 1:
            mask = mask.unsqueeze(0)
        if mask.shape != ids.shape:
            raise ValueError("attention_mask must match input_ids")
        hidden = hidden.masked_fill(~mask.unsqueeze(-1), 0)
        return self.reasoner(hidden)[0] if self.reasoner is not None else hidden

    def _reasoned(self, hidden, reasoned_prefix, prompt_length):
        if reasoned_prefix is None:
            length = hidden.shape[1] if prompt_length is None else int(prompt_length)
            if not 1 <= length <= hidden.shape[1]:
                raise ValueError("prompt_length must be inside the input sequence")
            prefix = hidden[:, :length]
            prefix = self.reasoner(prefix)[0] if self.reasoner is not None else prefix
        else:
            prefix = reasoned_prefix
            if (prefix.dim() != 3 or prefix.shape[0] != hidden.shape[0]
                    or prefix.shape[2] != hidden.shape[2]
                    or not 1 <= prefix.shape[1] <= hidden.shape[1]):
                raise ValueError("reasoned_prefix must match the batch/width and fit in the input")
            prefix = prefix.to(hidden)
        tail = hidden.shape[1] - prefix.shape[1]
        if tail:
            return torch.cat((prefix, prefix[:, -1:].expand(-1, tail, -1)), dim=1)
        return prefix

    def snapshot_memory(self, memory, hidden):
        """Encode session evidence once per request, including an unfinished leaf.

        The evidence is projected into the hidden space rather than left as a raw
        embedding mean. A mean embedding has norm ~0.07 while hidden states here are ~8,
        so the readout could not move a prediction by any measurable amount: the session
        was being stored and then effectively ignored.
        """
        if memory is None or not memory.tokens:
            return MemorySnapshot(hidden.new_empty(hidden.shape[0], 0, hidden.shape[-1]), ())
        if memory.config.vocab_size != self.config.vocab_size:
            raise ValueError("session vocabulary does not match the model")
        if self.neural_memory is not None:
            return self._neural_snapshot(memory, hidden)
        vectors, ends = [], []
        spans = [(node.tokens, node.end) for node in memory.leaves]
        if memory.pending:
            spans.append((memory.pending, memory.next_position))
        for tokens, end in spans:
            ids = torch.as_tensor(tokens, dtype=torch.long, device=hidden.device)
            valid = ids != self.config.pad_token_id
            if bool(valid.any()):
                embedded = self.embedding(ids[valid]).mean(0)
                # Lift into the hidden scale with the projection the readout already uses,
                # so no extra parameter exists that only runs on the session path.
                lifted = self.memory_projection(
                    torch.cat((embedded, embedded), dim=-1))
                vectors.append(lifted)
                ends.append(int(end))
        if not vectors:
            return MemorySnapshot(hidden.new_empty(hidden.shape[0], 0, hidden.shape[-1]), ())
        return MemorySnapshot(torch.stack(vectors)[None].expand(hidden.shape[0], -1, -1),
                              tuple(ends))

    def _neural_snapshot(self, memory, hidden):
        # Encodings are reusable only for an unchanged model, device, dtype and
        # session. Training always builds a fresh graph, never a detached cache.
        versions = tuple((id(parameter), parameter._version) for parameter in self.parameters())
        model_stamp = (versions, hidden.device, hidden.dtype)
        stamp = (memory.next_position, len(memory.leaves), len(memory.pending),
                 memory.leaves[0].start if memory.leaves else -1,
                 model_stamp)
        cached = self._session_encodings.get(memory)
        reusable = not self.training and not torch.is_grad_enabled()
        if reusable and cached is not None and cached[0] == stamp:
            bank = cached[1]
        else:
            spans = [(node.tokens, node.end) for node in memory.leaves]
            if memory.pending:
                spans.append((tuple(memory.pending), memory.next_position))
            leaf = self.config.leaf_tokens
            # A session with a different leaf geometry needs an explicit conversion.
            if memory.config.leaf_tokens != leaf:
                raise ValueError("session leaf geometry does not match the model")
            ids = torch.zeros(1, len(spans), leaf, device=hidden.device, dtype=torch.long)
            valid = torch.zeros_like(ids, dtype=torch.bool)
            for index, (tokens, _) in enumerate(spans):
                ids[0, index, :len(tokens)] = torch.as_tensor(tokens, device=hidden.device)
                valid[0, index, :len(tokens)] = ids[0, index, :len(tokens)] != self.config.pad_token_id
            old_leaves = cached[3] if reusable and cached is not None and cached[2] == model_stamp else {}
            encoded_leaves = {}
            values = []
            for index, (tokens, end) in enumerate(spans):
                identity = (int(end), tuple(tokens))
                encoded = old_leaves.get(identity)
                if encoded is None:
                    source = self.embedding(ids[:, index:index + 1]).to(hidden.dtype)
                    encoded = self.neural_memory.encode(source, valid[:, index:index + 1])
                encoded_leaves[identity] = encoded
                values.append(encoded)
            keys, summaries, evidence = (torch.cat([value[i] for value in values], 1) for i in range(3))
            parent_keys, parent_summaries = self.neural_memory.parents(summaries, valid)
            bank = NeuralBank(keys, summaries, evidence, ids, valid,
                              tuple(end for _, end in spans), parent_keys, parent_summaries, len(spans))
            if reusable:
                self._session_encodings[memory] = (stamp, bank, model_stamp, encoded_leaves)
        if hidden.shape[0] != bank.keys.shape[0]:
            def expand(value):
                return value.expand(hidden.shape[0], *value.shape[1:])
            bank = NeuralBank(*(expand(getattr(bank, name)) for name in
                                ('keys', 'summaries', 'evidence', 'tokens', 'valid')),
                              bank.ends, expand(bank.parent_keys), expand(bank.parent_summaries), bank.count)
        return MemorySnapshot(bank.summaries.mean(2), bank.ends, bank)

    def _request_bank(self, signal, ids, mask, snapshot, offset):
        batch, length, width = signal.shape
        leaf = self.config.leaf_tokens
        complete = length // leaf * leaf
        bank = self.neural_memory.bank(
            signal[:, :complete].reshape(batch, -1, leaf, width),
            ids[:, :complete].reshape(batch, -1, leaf),
            mask[:, :complete].reshape(batch, -1, leaf),
            range(offset + leaf, offset + complete + 1, leaf))
        return self.neural_memory.join(snapshot.bank, bank)

    def _blocks(self, hidden, mask):
        batch, length, width = hidden.shape
        leaf = self.config.leaf_tokens
        complete = length // leaf * leaf
        values = hidden[:, :complete].reshape(batch, -1, leaf, width)
        weights = mask[:, :complete].reshape(batch, -1, leaf, 1).to(hidden.dtype)
        counts = weights.sum(2)
        blocks = (values * weights).sum(2) / counts.clamp_min(1)
        return blocks, counts.squeeze(-1) > 0

    def _running_memory(self, hidden, mask, prompt_length=None):
        if prompt_length is not None and self.prompt_memory is not None:
            boundary = int(prompt_length)
            def digest(values, selected):
                weights = selected.unsqueeze(-1).to(values.dtype)
                totals = (values * weights).cumsum(1)
                counts = weights.cumsum(1)
                running = totals / counts.clamp_min(1)
                shifted = torch.cat((torch.zeros_like(running[:, :1]), running[:, :-1]), 1)
                return shifted, totals[:, -1:], counts[:, -1:]
            prompt_input, _, _ = digest(hidden[:, :boundary], mask[:, :boundary])
            prompt, prompt_state = self.prompt_memory(prompt_input)
            if boundary < hidden.shape[1]:
                reply_input, total, count = digest(hidden[:, boundary:], mask[:, boundary:])
                reply, reply_state = self.reply_memory(reply_input)
                residual = torch.cat((prompt, prompt[:, -1:] + reply), 1)
            else:
                total = hidden.new_zeros(hidden.shape[0], 1, hidden.shape[-1])
                count = hidden.new_zeros(hidden.shape[0], 1, 1)
                reply_state = torch.zeros_like(prompt_state)
                residual = prompt
            return self.gate_norm(residual), total, count, prompt_state, reply_state
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        totals = (hidden * weights).cumsum(1)
        counts = weights.cumsum(1)
        prompt_state = reply_state = None
        if self.prompt_memory is None:
            residual = torch.zeros_like(hidden)
        else:
            running = totals / counts.clamp_min(1)
            shifted = torch.cat((torch.zeros_like(running[:, :1]), running[:, :-1]), dim=1)
            prompt_view, prompt_state = self.prompt_memory(shifted)
            reply_view, reply_state = self.reply_memory(shifted)
            residual = self.gate_norm(prompt_view + reply_view)
        return residual, totals[:, -1:], counts[:, -1:], prompt_state, reply_state

    def block_memory(self, hidden, mask):
        return self._running_memory(hidden, mask)[0]

    def _read_candidates(self, query, candidates, allowed):
        """Bounded learned readout shared by the full forward and one-token decoding.

        ``retrieval_read_spans`` limits how many candidates are actually pooled. An
        earlier version normalised over every valid candidate, so the budget was honoured
        for scoring but not for the read: measured with ``retrieval_read_spans=2`` the
        readout still pooled up to 3 candidates and would have pooled more given a longer
        history. The top-k mask is applied before the softmax so the selected set is both
        the scored set and the read set.
        """
        batch, length, cap, width = candidates.shape
        keys = candidates.reshape(batch * length, cap, 1, width)
        scores = self.retriever.score_nodes(query.reshape(-1, width), keys)
        scores = scores.reshape(batch, length, cap)
        budget = min(self.config.retrieval_read_spans, cap)
        if 0 < budget < cap:
            # Rank only over the legal candidates. Taking the top-k from unmasked scores let
            # padding and uncommitted slots with high raw scores win a place, after which
            # ``allowed & mask`` could empty an entire row: the readout then returned exactly
            # zero for that position with no error and no NaN. Measured on the default
            # geometry, 30 of 64 rows (47%) contributed nothing.
            masked = scores.masked_fill(~allowed, float("-inf"))
            keep = masked.topk(budget, dim=-1).indices
            mask = torch.zeros_like(allowed)
            mask.scatter_(-1, keep, True)
            # A row with fewer legal candidates than the budget must keep all of them; the
            # intersection would otherwise drop the row entirely. ``topk`` cannot return
            # fewer than ``budget`` entries, so this is handled explicitly.
            enough = allowed.sum(-1, keepdim=True) >= budget
            allowed = torch.where(enough, allowed & mask, allowed)
        if self.config.readout_mode == 'local':
            weights = local_activation_weights(
                scores.masked_fill(~allowed, float('-inf')),
                keep=self.config.readout_keep,
                expand=0, allowed=allowed)
        else:
            weights = self._masked_softmax(scores, allowed)
        read = (weights.unsqueeze(-1) * candidates).sum(2)
        confidence = weights.max(-1, keepdim=True).values
        if not self.config.two_hop:
            return self.retriever.summary(read) * confidence
        best = weights.argmax(-1)
        evidence = torch.gather(candidates, 2,
                                best[..., None, None].expand(-1, -1, 1, width)).squeeze(2)
        trigger = self.retriever.should_trigger(query, evidence).unsqueeze(-1)
        updated = self.retriever.update_query(query, evidence)
        second = self.retriever.score_nodes(updated.reshape(-1, width), keys)
        second_weights = self._masked_softmax(second.reshape(batch, length, cap), allowed)
        refined = (second_weights.unsqueeze(-1) * candidates).sum(2)
        span = self.retriever.span_score(torch.cat((refined, query), dim=-1)).sigmoid()
        first = self.retriever.summary(read)
        joined = self.retriever.fuse(torch.cat((read, self.retriever.summary(refined)), dim=-1))
        return (first + trigger * (joined * span - first)) * confidence

    def _bounded_read(self, hidden, blocks, block_valid, snapshot, *, position=0,
                      position_offset=0):
        batch, length, width = hidden.shape
        cap = self.config.retrieval_max_spans
        external_count = len(snapshot.ends)
        rows = []
        # Select integer indices before gathering vectors or computing learned scores.
        # Prefix-visible counts come from arithmetic / binary search, never an O(n)
        # per-position walk over all blocks.
        for local in range(position, position + length):
            external_visible = bisect.bisect_right(snapshot.ends, position_offset + local)
            current_visible = min(local // self.config.leaf_tokens, blocks.shape[1])
            chosen = bounded_indices(external_visible + current_visible, cap)
            chosen = [idx if idx < external_visible else
                      external_count + idx - external_visible for idx in chosen]
            rows.append(chosen + [-1] * (cap - len(chosen)))
        indices = torch.as_tensor(rows, device=hidden.device, dtype=torch.long)
        available = indices >= 0
        external_ids = indices.clamp(0, max(0, external_count - 1))
        local_ids = (indices - external_count).clamp(0, max(0, blocks.shape[1] - 1))
        external = (snapshot.vectors[:, external_ids] if external_count else
                    hidden.new_zeros(batch, length, cap, width))
        local = (blocks[:, local_ids] if blocks.shape[1] else
                 hidden.new_zeros(batch, length, cap, width))
        is_external = indices < external_count
        candidates = torch.where(is_external[None, ..., None], external, local)
        valid = torch.ones(batch, length, cap, dtype=torch.bool, device=hidden.device)
        if blocks.shape[1]:
            valid = torch.where(is_external[None], valid, block_valid[:, local_ids])
        valid = valid & available[None]
        # Choose the fallback per query, including batch items with no valid blocks.
        # A sequence-wide decision made early logits change when a later block committed,
        # and made cached decoding disagree with a full pass across that boundary.
        empty = ~valid.any(-1)
        fallback_slot = torch.zeros_like(valid)
        fallback_slot[..., 0] = empty
        candidates = torch.where(fallback_slot.unsqueeze(-1), hidden.unsqueeze(2), candidates)
        valid = valid | fallback_slot
        return self._read_candidates(hidden, candidates, valid)

    def retrieve_context(self, hidden, mask, *, memory=None, position_offset=None):
        offset = (memory.next_position if memory is not None else 0) if position_offset is None else position_offset
        blocks, valid = self._blocks(hidden, mask)
        return self.block_memory(hidden, mask) + self._bounded_read(
            hidden, blocks, valid, self.snapshot_memory(memory, hidden), position_offset=offset)

    def _finish_signal(self, signal, progress):
        for norm in self.layer_norms:
            signal = norm(signal)
        logits = self.lm_head(self.dropout(self.output_norm(signal))) * self.logit_scale
        stop = None
        if self.stop_head is not None:
            stop = self.stop_head(torch.cat((signal, progress.to(signal)), dim=-1)).sigmoid().squeeze(-1)
        return signal, logits, stop

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None,
                *, attention_mask: Optional[torch.Tensor] = None,
                idea_index: Optional[torch.Tensor] = None,
                boundaries: Optional[torch.Tensor] = None,
                prompt_length: Optional[int] = None,
                reasoned_prefix: Optional[torch.Tensor] = None,
                memory: Optional[HierarchicalMemory] = None,
                position_offset: Optional[int] = None,
                use_cache: bool = False, return_dict: bool = True,
                action_labels=None, teacher_force_actions: bool = False,
                scan_mode: bool = False, hard_action_overrides=None):
        """Causal LM forward. ``prompt_length`` fixes the stage-one boundary.

        Without a prompt boundary every position has its own causal plan, suitable for
        plain LM training. Supply the prompt length for article training and comparison
        with generation, whose plan is fixed after the prompt. Cache creation is for
        inference only; ``decode_step`` advances it without rerunning this method.
        """
        if self.config.propagation_architecture == "discrete":
            if boundaries is not None:
                raise ValueError("discrete plans use hard actions, not legacy paragraph boundaries")
            return self._discrete_forward(input_ids, labels=labels, attention_mask=attention_mask,
                    idea_index=idea_index, prompt_length=prompt_length, memory=memory,
                    position_offset=position_offset, use_cache=use_cache, return_dict=return_dict,
                    action_labels=action_labels, teacher_force_actions=teacher_force_actions,
                    scan_mode=scan_mode, hard_action_overrides=hard_action_overrides)
        if action_labels is not None or teacher_force_actions or scan_mode or hard_action_overrides is not None:
            raise ValueError("hard action controls require propagation_architecture='discrete'")
        if use_cache and (self.training or labels is not None):
            raise ValueError("use_cache requires eval mode without labels")
        hidden, ids, squeezed = self._prepare(input_ids)
        mask = ((ids != self.config.pad_token_id) if attention_mask is None else
                attention_mask.to(device=ids.device, dtype=torch.bool))
        if mask.dim() == 1:
            mask = mask.unsqueeze(0)
        if mask.shape != ids.shape:
            raise ValueError("attention_mask must match input_ids")
        # Mask before any recurrent or convolutional computation. Masking only retrieval
        # allowed padding content to leak through the reasoner and output GRU.
        hidden = hidden.masked_fill(~mask.unsqueeze(-1), 0)
        offset = (memory.next_position if memory is not None else 0) if position_offset is None else position_offset
        if offset < 0:
            raise ValueError("position_offset cannot be negative")
        reasoned = self._reasoned(hidden, reasoned_prefix, prompt_length)
        plan, _, plan_logits = self._paragraph_and_idea(reasoned, idea_index)
        if self.output_recurrent is None:
            recurrent, recurrent_state = torch.zeros_like(hidden), None
        else:
            recurrent, recurrent_state = self.output_recurrent(hidden)
        local_input = hidden + recurrent
        signal = self.local_block(local_input)
        signal, _, load_balance = self.clusters(
            signal, context=plan.mean(2) if self.workspace is not None else None)
        # Memory reads the residual stream, not the raw embedding. Passing ``hidden`` meant
        # every leaf block, parent merge and cross-request snapshot stored a mean of input
        # embeddings, so retrieval could only ever match surface similarity and never "what
        # this passage is about". ``decode_step`` accumulates the same source, which is what
        # keeps the incremental path equivalent to this one.
        boundary = (prompt_length if prompt_length is not None else
                    reasoned_prefix.shape[1] if reasoned_prefix is not None else None)
        running, total, count, prompt_state, reply_state = self._running_memory(signal, mask, boundary)
        blocks, block_valid = self._blocks(signal, mask)
        snapshot = self.snapshot_memory(memory, signal)
        # The unfinished tail must be accumulated from the same vector ``_blocks`` reads, so a
        # block finished partly by prefill and partly by decoding holds one consistent
        # quantity. Seeding it from the post-readout residual instead made the cached blocks
        # differ from a full forward by 2.07 and broke incremental equivalence.
        tail_source = signal
        memory_read = None
        bank = None
        if self.neural_memory is not None:
            bank = self._request_bank(signal, ids, mask, snapshot, offset)
            memory_read = self.neural_memory.read(signal, bank, self.retriever,
                                                  range(offset, offset + ids.shape[1]))
            signal = signal + running + memory_read.hidden
        else:
            signal = signal + running + self._bounded_read(
                signal, blocks, block_valid, snapshot, position_offset=offset)
        positions = torch.arange(ids.shape[1], device=ids.device)[None].expand(ids.shape[0], -1)
        _, progress = self._paragraph_clock(signal, positions, boundaries)
        signal = signal + self.paragraph_gain * self.paragraph_projection(plan, ids.shape[1])
        # The cache stores this exact vector so a block finished across prefill and decoding
        # holds one consistent quantity. Sampling after the sparse mix instead made the
        # cached blocks differ from a full forward by 2.07 and broke equivalence at the
        # second decode step.
        before_mix = signal
        pools = torch.as_tensor([self.pool.build(i) for i in range(ids.shape[1])],
                                dtype=torch.long, device=ids.device)
        mixed = self._sparse_mix(signal, pools, source_mask=mask)
        signal = signal + self.memory_projection(torch.cat((signal, mixed), dim=-1))
        workspace_source = signal
        workspace_output = None
        if self.workspace is not None:
            workspace_keys = self.workspace.evidence_key(self.workspace.norm(signal))
            workspace_output = self.workspace(signal, ids, mask, plan, projected_keys=workspace_keys)
            signal = workspace_output.hidden
        signal, logits, stop = self._finish_signal(signal, progress)
        if workspace_output is not None:
            logits = self.workspace.mix_copy_logits(logits, workspace_output)
        if memory_read is not None:
            logits = ReasoningWorkspace.mix_copy_logits(logits, memory_read)
        loss = self.loss(logits, labels.unsqueeze(0) if labels is not None and labels.dim() == 1
                         else labels, stop, load_balance) if labels is not None else None
        cache = None
        if use_cache:
            batch, length, width = hidden.shape
            maximum = self.config.max_position_embeddings
            stored = hidden.new_zeros(batch, maximum, width)
            stored[:, :length] = before_mix.detach()
            stored_mask = torch.zeros(batch, maximum, dtype=torch.bool, device=hidden.device)
            stored_mask[:, :length] = mask
            block_store = hidden.new_zeros(batch, maximum // self.config.leaf_tokens, width)
            block_store[:, :blocks.shape[1]] = blocks.detach()
            valid_store = torch.zeros(batch, block_store.shape[1], dtype=torch.bool, device=hidden.device)
            valid_store[:, :blocks.shape[1]] = block_valid
            normal = self.local_block.norm(local_input).transpose(1, 2)
            buffers = []
            for conv in self.local_block.convolutions:
                count_local = conv.kernel_size[0] - 1
                buffers.append(F.pad(normal, (max(0, count_local - length), 0))[..., -count_local:].detach())
            tail_start = length // self.config.leaf_tokens * self.config.leaf_tokens
            tail_mask = mask[:, tail_start:, None].to(hidden.dtype)
            cache = DecoderCache(
                length, reasoned[:, -1:].detach(), idea_index,
                recurrent_state.detach() if recurrent_state is not None else None, buffers,
                total.detach(), count.detach(),
                prompt_state.detach() if prompt_state is not None else None,
                reply_state.detach() if reply_state is not None else None,
                stored, stored_mask, block_store, valid_store,
                (tail_source[:, tail_start:] * tail_mask).sum(1).detach(),
                tail_mask.sum(1).detach(),
                MemorySnapshot(snapshot.vectors.detach(), snapshot.ends, snapshot.bank), offset,
                progress[:, -1:, 3].detach(),
                (positions[:, -1:].float() - progress[:, -1:, 2]
                 * self.config.max_position_embeddings).detach())
            if self.reasoner is not None:
                # What a step needs to reason about the next position: per-round window snapshots,
                # the settled prefix, and the reasoner's GRU state.
                cache.fixed_prompt = prompt_length is not None or reasoned_prefix is not None
                if not cache.fixed_prompt:
                    cache.reasoned_window = self.reasoner.rounds_of(hidden).detach()
                    cache.reasoned_state = self.reasoner.gru_state(hidden)
            else:
                cache.fixed_prompt = prompt_length is not None or reasoned_prefix is not None
            cache.prompt_length = (int(prompt_length) if prompt_length is not None else
                                   reasoned_prefix.shape[1] if reasoned_prefix is not None else None)
            if bank is not None:
                external_count = snapshot.bank.count if snapshot.bank is not None else 0
                cache.neural_bank = self.neural_memory.reserve(
                    bank, external_count + maximum // self.config.leaf_tokens)
                leaf = self.config.leaf_tokens
                cache.memory_tail = hidden.new_zeros(batch, leaf, width)
                cache.token_tail = torch.zeros(batch, leaf, device=ids.device, dtype=ids.dtype)
                cache.valid_tail = torch.zeros(batch, leaf, device=ids.device, dtype=torch.bool)
                tail_length = length - tail_start
                cache.memory_tail[:, :tail_length] = tail_source[:, tail_start:]
                cache.token_tail[:, :tail_length] = ids[:, tail_start:]
                cache.valid_tail[:, :tail_length] = mask[:, tail_start:]
            if workspace_output is not None:
                evidence = hidden.new_zeros(batch, maximum, width)
                evidence[:, :length] = workspace_source.detach()
                tokens = torch.zeros(batch, maximum, dtype=ids.dtype, device=ids.device)
                tokens[:, :length] = ids
                keys = hidden.new_zeros(batch, maximum, self.config.deliberation_rank)
                keys[:, :length] = workspace_keys.detach()
                cache.workspace = WorkspaceCache(workspace_output.state.detached(), evidence,
                                                  tokens, stored_mask.clone(), keys)
        return CausalLMOutput(
            logits=logits.squeeze(0) if squeezed else logits, loss=loss,
            stop_probability=stop.squeeze(0) if squeezed and stop is not None else stop,
            hidden_states=signal, plan=plan, plan_logits=plan_logits,
            reasoned=reasoned, cache=cache, memory_read=memory_read) if return_dict else logits

    def _discrete_version(self):
        return tuple((id(p), p._version, str(p.device), p.dtype) for p in self.parameters())

    def _discrete_forward(self, input_ids, labels=None, *, attention_mask=None,
                          idea_index=None, prompt_length=None, memory=None,
                          position_offset=None, use_cache=False, return_dict=True,
                          action_labels=None, teacher_force_actions=False,
                          scan_mode=False, cache=None, hard_action_overrides=None):
        if use_cache and (self.training or labels is not None):
            raise ValueError("use_cache requires eval mode without labels")
        if teacher_force_actions and not self.training:
            raise ValueError("teacher forcing is training-only")
        start = cache.position if cache is not None else 0
        raw, ids, squeezed = self._prepare(input_ids, position=start)
        if cache is not None:
            if not isinstance(cache, DiscreteCache) or cache.owner != id(self):
                raise ValueError("cache belongs to another model or architecture")
            if cache.version != self._discrete_version():
                raise ValueError("stale discrete cache: rebuild after model/device/dtype changes")
            if ids.shape != (len(cache.states), 1):
                raise ValueError("decode_step expects one token per cached batch item")
        if prompt_length is not None and not 1 <= prompt_length <= ids.shape[1]:
            raise ValueError("prompt_length must fall within input_ids")
        mask = (ids != self.config.pad_token_id) if attention_mask is None else attention_mask.to(ids.device).bool()
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        if mask.shape != ids.shape:
            raise ValueError("attention_mask must match input_ids")
        offset = ((memory.next_position if memory is not None else 0)
                  if position_offset is None else position_offset)
        if offset < 0:
            raise ValueError("position_offset cannot be negative")
        rebuild_tokens = 0
        if cache is None:
            states = [self.discrete.empty_state(raw) for _ in range(ids.shape[0])]
            # Session import is an explicitly reported O(history) rebuild. It uses
            # the SAME encoder and hard transition, never the old memory readout.
            if memory is not None and memory.tokens:
                for state in states:
                    for token, position in zip(memory.tokens, memory.positions):
                        if token == self.config.pad_token_id or position >= offset:
                            continue
                        tid = ids.new_tensor(token)
                        pos = ids.new_tensor(position % self.config.max_position_embeddings)
                        evidence = self.embedding(tid) + self.position_embedding(pos)
                        self.discrete.step(evidence, token, position, state, prompt=False)
                        rebuild_tokens += 1
            cache = DiscreteCache(states, prompt_length=prompt_length, idea_index=idea_index,
                                  version=self._discrete_version(), owner=id(self),
                                  position_offset=offset, scan_mode=scan_mode)
        traces, hidden_rows, logit_rows, stops = [], [], [], []
        for batch, state in enumerate(cache.states):
            trace_row, hidden_row, logits_row, stop_row = [], [], [], []
            for t in range(ids.shape[1]):
                position = start+t
                if not bool(mask[batch, t]):
                    h = raw[batch, t]*0
                    copy_token, step = None, None
                else:
                    idea = None
                    if cache.idea_index is not None:
                        chosen = torch.as_tensor(cache.idea_index, device=ids.device).reshape(-1)
                        code = chosen[0] if chosen.numel() == 1 else chosen[batch]
                        idea = self.idea_embedding(code)
                    h, copy_token, step = self.discrete.step(
                        raw[batch, t], int(ids[batch, t]), position+cache.position_offset,
                        state, prompt=(cache.prompt_length is None or position < cache.prompt_length),
                        labels=(action_labels or {}).get((batch, position)),
                        teacher_force=teacher_force_actions, scan=cache.scan_mode, idea=idea,
                        action_overrides=(hard_action_overrides or {}).get((batch, position)))
                logits = self.lm_head(self.output_norm(h))*self.logit_scale
                if copy_token is not None:
                    # Mode classification mixes generation with ONE hard source;
                    # it never weights a collection of historical vectors/tokens.
                    gate = self.discrete.copy_gate(h).float().squeeze(-1)
                    generate_logp = F.log_softmax(logits.float(), -1) + F.logsigmoid(-gate)
                    copy_logp = torch.full_like(generate_logp, -torch.inf)
                    copy_logp[copy_token] = F.logsigmoid(gate)
                    logits = torch.logaddexp(generate_logp, copy_logp)
                hidden_row.append(h)
                logits_row.append(logits)
                stop_row.append(self.stop_head(h).sigmoid().squeeze(-1) if self.stop_head is not None else h.sum()*0)
                trace_row.append(step)
            traces.append(trace_row)
            hidden_rows.append(torch.stack(hidden_row))
            logit_rows.append(torch.stack(logits_row))
            stops.append(torch.stack(stop_row))
        logits, hidden = torch.stack(logit_rows), torch.stack(hidden_rows)
        stop = torch.stack(stops) if self.stop_head is not None else None
        trace = DiscreteTrace(traces, rebuild_tokens=rebuild_tokens)
        loss = None
        if labels is not None:
            labels = labels.unsqueeze(0) if labels.ndim == 1 else labels
            if labels.shape != ids.shape:
                raise ValueError("labels must match input_ids")
            labels = labels.to(ids.device).clone()
            labels.masked_fill_(~mask, -100)
            # A masked query cannot predict the following token either.
            labels[:, 1:].masked_fill_(~mask[:, :-1], -100)
            loss = discrete_objective(logits, labels, trace, self.config)
            if stop is not None and labels.shape[1] > 1:
                shown = labels[:, 1:] != -100
                if bool(shown.any()):
                    loss = loss + F.binary_cross_entropy(
                        stop[:, :-1][shown].float().clamp(1e-6, 1-1e-6),
                        (labels[:, 1:][shown] == self.config.eos_token_id).float())
        cache.position = start+ids.shape[1]
        return CausalLMOutput(logits=logits.squeeze(0) if squeezed else logits, loss=loss,
                    stop_probability=stop.squeeze(0) if squeezed and stop is not None else stop,
                    hidden_states=hidden, reasoned=hidden,
                    cache=cache if use_cache else None, discrete_trace=trace) if return_dict else logits

    @torch.inference_mode()
    def prefill(self, input_ids, *, idea_index=None, reasoned_prefix=None, memory=None,
                position_offset=None, attention_mask=None, boundaries=None, prompt_length=None,
                scan_mode=False):
        """Build a cache for a causal stream or a fixed-prompt request.

        No boundary means ordinary LM continuation. Set ``prompt_length`` (or
        supply ``reasoned_prefix``) to freeze the initial prompt plan while the
        workspace and reply state keep updating. Generation sets this explicitly.
        """
        return self(input_ids, idea_index=idea_index, reasoned_prefix=reasoned_prefix,
                    prompt_length=prompt_length, memory=memory,
                    position_offset=position_offset, attention_mask=attention_mask,
                    boundaries=boundaries, use_cache=True, scan_mode=scan_mode)

    @torch.inference_mode()
    def decode_step(self, input_ids, cache: DecoderCache, *, boundaries=None, attention_mask=None):
        """Consume one token, carrying GRUs, convolution windows and sparse states."""
        if self.config.propagation_architecture == "discrete":
            return self._discrete_forward(input_ids, attention_mask=attention_mask, cache=cache,
                                           use_cache=True)
        if self.training:
            raise ValueError("decode_step requires eval mode")
        if cache.position >= self.config.max_position_embeddings:
            # Fail with the reason and the fix rather than a bare shape error from deep
            # inside the embedding table, which is what a caller saw when the cache ran
            # past the configured context.
            raise ValueError(
                f"decoder cache is full: position {cache.position} reached "
                f"max_position_embeddings {self.config.max_position_embeddings}; "
                "raise the limit to decode further from this prompt")
        hidden, ids, squeezed = self._prepare(input_ids, position=cache.position)
        if ids.shape != (cache.signals.shape[0], 1):
            raise ValueError("decode_step expects one token per cached batch item")
        position = cache.position
        mask = ((ids != self.config.pad_token_id) if attention_mask is None else
                attention_mask.to(device=ids.device, dtype=torch.bool))
        if mask.dim() == 1:
            mask = mask.unsqueeze(0)
        if mask.shape != ids.shape:
            raise ValueError("attention_mask must match input_ids")
        hidden = hidden.masked_fill(~mask.unsqueeze(-1), 0)
        # Honour the same boundary as forward: a fixed prompt reuses its initial
        # plan; a boundary-free LM stream continues its causal reasoner.
        if cache.fixed_prompt:
            reasoned_step, reasoned_history = cache.reasoned, None
        elif cache.reasoned_window is not None and self.reasoner is not None:
            # Continue the reasoner's GRU from the cached state; restarting it per token gave a
            # ``fresh`` vector 1.571 away from a full pass.
            fresh, cache.reasoned_state = self.reasoner.recurrent(
                self.reasoner.norm(hidden), cache.reasoned_state)
            cache.reasoned_state = cache.reasoned_state.detach()
            reasoned_step, reasoned_history = self.reasoner.step(
                cache.reasoned_window, fresh)
        else:
            # No stage one (``two_stage=False``): the full pass passes ``hidden`` through per
            # position, so the step must use this token's own hidden rather than the cached last
            # prompt position. Broadcasting here mismatched the per-position forward by 6.9e-04 in
            # the ablation sweep — the same class of defect as the broadcast reasoning above, on the
            # path that skips the reasoner.
            reasoned_step, reasoned_history = hidden, None
        plan, _, plan_logits = self._paragraph_and_idea(reasoned_step, cache.idea_index)
        if self.output_recurrent is None:
            recurrent = torch.zeros_like(hidden)
        else:
            recurrent, cache.recurrent = self.output_recurrent(hidden, cache.recurrent)
        signal, cache.local_buffers = self.local_block.step(hidden + recurrent, cache.local_buffers)
        signal, _, _ = self.clusters(
            signal, context=plan.mean(2) if self.workspace is not None else None)
        running = torch.zeros_like(hidden)
        if self.prompt_memory is not None:
            digest = cache.total / cache.count.clamp_min(1)
            if cache.fixed_prompt:
                prompt = cache.prompt_state[-1][:, None]
            else:
                prompt, cache.prompt_state = self.prompt_memory(digest, cache.prompt_state)
            reply, cache.reply_state = self.reply_memory(digest, cache.reply_state)
            running = self.gate_norm(prompt + reply)
        completed = position // self.config.leaf_tokens
        # Accumulate and read from the same pre-readout residual that ``forward`` uses for
        # ``_blocks``; using the post-readout vector here made the cached blocks differ from a
        # full forward's and broke incremental equivalence from the second step.
        memory_source = signal
        memory_read = None
        if self.neural_memory is not None:
            memory_read = self.neural_memory.read(signal, cache.neural_bank, self.retriever,
                                                  [cache.position_offset + position])
            signal = signal + running + memory_read.hidden
        else:
            signal = signal + running + self._bounded_read(
                memory_source, cache.blocks[:, :completed], cache.block_valid[:, :completed],
                cache.snapshot, position=position, position_offset=cache.position_offset)
        positions = torch.full_like(ids, position)
        _, progress = self._paragraph_clock(
            signal, positions, boundaries, boundary_count=cache.boundary_count,
            last_boundary=cache.last_boundary)
        cache.boundary_count = progress[:, -1:, 3]
        cache.last_boundary = (positions.float() - progress[..., 2]
                               * self.config.max_position_embeddings)
        signal = signal + self.paragraph_gain * self.paragraph_projection(plan, 1)
        cache.signals[:, position:position + 1] = signal
        cache.mask[:, position:position + 1] = mask
        pools = torch.as_tensor([self.pool.build(position)], dtype=torch.long, device=ids.device)
        mixed = self._sparse_mix(signal, pools, source=cache.signals, source_mask=cache.mask)
        signal = signal + self.memory_projection(torch.cat((signal, mixed), dim=-1))
        workspace_output = None
        if self.workspace is not None:
            if cache.workspace is None:
                raise ValueError("cache is missing its reasoning workspace")
            work = cache.workspace
            work.evidence[:, position:position + 1] = signal
            work.tokens[:, position:position + 1] = ids
            work.mask[:, position:position + 1] = mask
            work.projected_keys[:, position:position + 1] = self.workspace.evidence_key(
                self.workspace.norm(signal))
            workspace_output = self.workspace.step(signal[:, 0], ids[:, 0], mask[:, 0],
                plan[:, 0], work.state, work.evidence, work.tokens, work.mask, position=position,
                projected_keys=work.projected_keys)
            work.state = workspace_output.state
            signal = workspace_output.hidden[:, None]
        signal, logits, stop = self._finish_signal(signal, progress)
        if workspace_output is not None:
            logits = self.workspace.mix_copy_logits(logits[:, 0], workspace_output)[:, None]
        if memory_read is not None:
            logits = ReasoningWorkspace.mix_copy_logits(logits, memory_read)
        weights = mask.unsqueeze(-1).to(memory_source.dtype)
        # Accumulate from ``memory_source`` — the pre-readout residual — because that is what
        # ``forward`` feeds to ``_blocks`` and what seeds the cache. Accumulating the
        # post-readout vector put a different quantity in the cache than a full pass stores.
        cache.total.add_(memory_source * weights)
        cache.count.add_(weights)
        cache.block_total.add_((memory_source * weights).squeeze(1))
        cache.block_count.add_(weights.squeeze(1))
        if self.neural_memory is not None:
            slot = position % self.config.leaf_tokens
            cache.memory_tail[:, slot] = memory_source[:, 0]
            cache.token_tail[:, slot] = ids[:, 0]
            cache.valid_tail[:, slot] = mask[:, 0]
        if cache.reasoned_window is not None and reasoned_history is not None:
            # Roll the window so the next position reads this one, per round.
            cache.reasoned_window = self.reasoner.extend_window(
                cache.reasoned_window, reasoned_history).detach()
        cache.position += 1
        if cache.position % self.config.leaf_tokens == 0:
            cache.blocks[:, completed] = cache.block_total / cache.block_count.clamp_min(1)
            cache.block_valid[:, completed] = cache.block_count.squeeze(-1) > 0
            cache.block_total.zero_()
            cache.block_count.zero_()
            if self.neural_memory is not None:
                self.neural_memory.append(cache.neural_bank, cache.memory_tail, cache.token_tail,
                                           cache.valid_tail, cache.position_offset + cache.position)
                cache.memory_tail.zero_()
                cache.token_tail.zero_()
                cache.valid_tail.zero_()
        return CausalLMOutput(
            logits=logits.squeeze(0) if squeezed else logits,
            stop_probability=stop.squeeze(0) if squeezed and stop is not None else stop,
            hidden_states=signal, plan=plan, plan_logits=plan_logits,
            reasoned=cache.reasoned, cache=cache, memory_read=memory_read)

    def paragraph_projection(self, plan, length):
        summary = plan.mean(2) if plan.dim() == 4 else plan.mean(1)[:, None]
        return summary if summary.shape[1] == length else summary[:, :1].expand(-1, length, -1)

    def loss(self, logits: torch.Tensor, labels: torch.Tensor,
             stop_probability: Optional[torch.Tensor], load_balance: Optional[torch.Tensor]):
        """Cross-entropy on the body plus a separate binary loss on the stop event.

        The stop label is not a competing entry in the body softmax: it is its own
        Bernoulli decision, so a correct continuation is never penalised for the fact
        that the article might end soon.
        """
        if labels.shape != logits.shape[:2]:
            raise ValueError("labels must match input_ids")
        shift_logits = logits[:, :-1].reshape(-1, logits.shape[-1])
        shift_labels = labels[:, 1:].reshape(-1)
        if not bool((shift_labels != -100).any()):
            # Empty supervision occurs for a one-token example or an all-prompt batch.
            # mean cross-entropy over an empty set is NaN, which poisons the optimizer.
            return logits.sum() * 0
        body = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
        if stop_probability is not None and stop_probability.shape[1] > 1:
            # Align with the shifted labels: predicting whether the *next* token ends
            # the article, judged at the position before it.
            predicted = stop_probability[:, :-1]
            target = (labels[:, 1:] == self.config.eos_token_id).to(predicted.dtype)
            shown = labels[:, 1:] != -100
            if shown.any():
                # Clamp before selecting so no element can leave [0, 1] under any
                # masking, which is what made the previous version fail at runtime.
                # FP16/BF16 round 1 - 1e-5 back to 1.0; clamp and take logarithms
                # in FP32 so a saturated probability cannot introduce log(0).
                safe = predicted.float().clamp(1e-5, 1 - 1e-5)
                positives = target[shown].sum()
                negatives = shown.sum() - positives
                # The stop event is rare: on a chat corpus it was 1.15% of answer tokens, a
                # 1-in-86 rate. An unweighted BCE is dominated by the negative side, and the
                # measured result was a stop head whose probability never exceeded 2e-4, so
                # generation could not end on its own and always ran to the budget. The
                # positive side is therefore weighted by the negative/positive ratio, which
                # puts both classes on equal footing. ``binary_cross_entropy`` has no
                # ``pos_weight`` argument, so the weighting is written out.
                weight = 1.0
                if 0 < float(positives) < float(negatives):
                    weight = min(50.0, float(negatives / positives))
                weight_t = torch.as_tensor(weight, dtype=safe.dtype, device=safe.device)
                picked = safe[shown]
                truth = target[shown]
                weighted = -(weight_t * truth * picked.log()
                             + (1 - truth) * (1 - picked).log())
                body = body + weighted.mean()
        if load_balance is not None and self.config.expert_balance_weight:
            # The weight comes from the config rather than being hard-coded, so routing
            # pressure can be turned down or off (0) instead of being a magic constant.
            body = body + self.config.expert_balance_weight * load_balance
        return body

    # ---- persistence -----------------------------------------------------
    def save_pretrained(self, directory):
        from pathlib import Path

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.config.save_pretrained(directory)
        state = self.state_dict()
        # The output head is tied to the embedding, so both names point at the same
        # storage. safetensors refuses that (it would duplicate the tensor on disk), so
        # the alias is dropped and restored on load by ``tie_weights``.
        state = {key: value for key, value in state.items() if key != "lm_head.weight"}
        try:
            from safetensors.torch import save_file
            save_file({key: value.contiguous() for key, value in state.items()},
                      str(directory / "model.safetensors"))
            alternate = directory / "pytorch_model.bin"
        except ImportError as exc:
            # ``safetensors.torch`` also fails to import when one of *its* requirements is missing -- numpy
            # is not declared by the CPU torch wheel, so a plain ``pip install`` environment regularly lands
            # here. Swallowing that as "optional dependency absent" would silently change the on-disk format
            # and, worse, silently decide which file ``from_pretrained`` then trusts, so the degradation is
            # reported together with the module that actually caused it.
            warnings.warn(f"writing pytorch_model.bin instead of model.safetensors ({exc})", RuntimeWarning)
            torch.save(state, directory / "pytorch_model.bin")
            alternate = directory / "model.safetensors"
        # If optional dependencies changed since the previous save, a stale alternate file must not
        # win from_pretrained's priority and silently restore old weights. Removing it is the tidy
        # answer, but a filesystem may refuse to honour a delete: Windows reports success while the
        # removal merely stays pending on a handle held by an antivirus or indexer scan, and some
        # filtered volumes never remove the entry at all. Correctness therefore cannot rest on the
        # unlink working, so the loader also prefers the newer of the two files (see from_pretrained)
        # and this cleanup is best effort.
        self._drop_stale(alternate)
        return directory

    @staticmethod
    def _drop_stale(path):
        """Try to delete a weights file left by a save made under different optional dependencies.

        Failures are swallowed on purpose: the loader's freshness rule already prevents a surviving
        stale file from being read, and refusing to save would punish users whose filesystem is the
        reason the file is still there.
        """
        try:
            if path.is_file():
                path.unlink()
        except OSError:
            pass

    def tie_weights(self):
        """Re-point the output head at the embedding after loading."""
        self.lm_head.weight = self.embedding.weight
        return self

    @classmethod
    def from_pretrained(cls, directory, **kwargs):
        """Load a config plus weights from a directory written by ``save_pretrained``."""
        from pathlib import Path

        directory = Path(directory)
        config = SparseGraphConfig.from_pretrained(directory)
        model = cls(config)
        weights = directory / "model.safetensors"
        binary = directory / "pytorch_model.bin"
        # safetensors is the preferred format, but only when it is the file that was written last.
        # A save that ran without safetensors installed leaves the older file behind if its removal
        # does not take effect, and trusting the format over the timestamp would then reload weights
        # that a later training run had already replaced.
        if weights.is_file() and binary.is_file() and binary.stat().st_mtime > weights.stat().st_mtime:
            weights = None
        if weights is not None and weights.is_file():
            try:
                from safetensors.torch import load_file
            except ImportError as exc:
                raise ImportError(f"{weights} needs the safetensors reader, which is unavailable here "
                    f"({exc}); re-save with pytorch_model.bin or install the missing module") from exc
            state = load_file(str(weights))
        elif (directory / "pytorch_model.bin").is_file():
            # weights_only: a checkpoint is data, not code. Loading a plain torch.save payload
            # unpickles arbitrary objects, so an untrusted .bin file would execute on load. Every
            # other from_pretrained in this package already restricts itself to tensors.
            state = torch.load(directory / "pytorch_model.bin", map_location="cpu",
                weights_only=True)
        else:
            raise FileNotFoundError(f"no weights found in {directory}")
        missing, unexpected = model.load_state_dict(state, strict=False)
        # ``lm_head.weight`` is absent by design; re-tie it rather than treat the gap
        # as a mismatch.
        model.tie_weights()
        missing = [name for name in missing if name != "lm_head.weight"]
        if kwargs.get("strict") and (missing or unexpected):
            raise ValueError(f"state dict mismatch: {missing=} {unexpected=}")
        if kwargs.get("eval", True):
            model.eval()
        return model
