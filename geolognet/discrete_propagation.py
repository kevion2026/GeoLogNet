"""Hard-address causal neural propagation. No history-weighted readout.

Python address metadata is intentionally separate from differentiable node contents.
This reference implementation prioritises an auditable dependency graph over speed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Node:
    raw: torch.Tensor
    processed: torch.Tensor
    token: int
    position: int
    jumps: tuple = ()


@dataclass(frozen=True)
class Tree:
    summary: torch.Tensor
    size: int
    address: int = -1
    children: tuple = ()


@dataclass
class HardState:
    recurrent: torch.Tensor
    prompt: torch.Tensor
    reply: torch.Tensor
    nodes: list = field(default_factory=list)
    roots: dict = field(default_factory=dict)
    identity: dict = field(default_factory=dict)
    semantic: dict = field(default_factory=dict)
    bindings: list = field(default_factory=list)
    protected: list = field(default_factory=list)
    plans: list = field(default_factory=list)
    stack: list = field(default_factory=list)
    scan_cursor: int = 0
    status: int = 0  # normal, underflow, overflow, protected write
    local_tail: tuple = ()
    binding_last_used: dict = field(default_factory=dict)

    def fork(self):
        """Independent metadata; immutable tensors/nodes may share graph storage.

        Transitions never update tensors in-place. Trials must use this fork and
        restore RNG separately (see isolated_trial), never commit into the caller.
        """
        return HardState(self.recurrent, self.prompt, self.reply, list(self.nodes),
                         dict(self.roots), {k: list(v) for k, v in self.identity.items()},
                         {k: list(v) for k, v in self.semantic.items()},
                         list(self.bindings), list(self.protected), list(self.plans),
                         [(v, list(b), list(p)) for v, b, p in self.stack],
                         self.scan_cursor, self.status, self.local_tail,
                         dict(self.binding_last_used))


@dataclass
class DiscreteCache:
    states: list
    position: int = 0
    prompt_length: Optional[int] = None
    idea_index: Optional[int] = None
    version: tuple = ()
    owner: int = 0
    position_offset: int = 0
    scan_mode: bool = False


@dataclass
class Action:
    name: str
    chosen: int
    log_prob: torch.Tensor
    supervised_loss: Optional[torch.Tensor] = None
    sampled: bool = False


@dataclass
class StepTrace:
    actions: list = field(default_factory=list)
    addresses: list = field(default_factory=list)  # (block, channel, node address)
    route_steps: int = 0
    descriptors_read: int = 0
    token_nodes_read: int = 0
    edges_executed: int = 0
    blocks_executed: int = 0
    scan_coverage: list = field(default_factory=list)
    commits: int = 0
    index_writes: int = 0
    status: int = 0
    value: Optional[torch.Tensor] = None


@dataclass
class DiscreteTrace:
    steps: list  # [batch][time], None for masked tokens
    task_loss: Optional[torch.Tensor] = None
    policy_loss: Optional[torch.Tensor] = None
    value_loss: Optional[torch.Tensor] = None
    action_loss: Optional[torch.Tensor] = None
    rebuild_tokens: int = 0


class HardController:
    """Records score-function gradients; never pretends indexing is differentiable.

    Labels map event names to one action or a set of legal actions. Teacher forcing
    is explicit and training-only. Without it labels never influence the path.
    """
    def __init__(self, training, trace, labels=None, teacher_force=False):
        self.training, self.trace = training, trace
        self.labels = labels or {}
        self.teacher_force = teacher_force

    def choose(self, name, logits, valid=None):
        if valid is not None:
            allowed = torch.zeros_like(logits, dtype=torch.bool)
            allowed[valid] = True
            logits = logits.masked_fill(~allowed, -torch.inf)
        logp = F.log_softmax(logits.float(), -1)
        legal = self.labels.get(name)
        supervised = None
        if legal is not None:
            legal = [legal] if isinstance(legal, int) else list(legal)
            if not legal or any(i < 0 or i >= logits.numel() or
                                not torch.isfinite(logp[i]) for i in legal):
                raise ValueError(f"invalid action label for {name}: {legal}")
            supervised = -torch.logsumexp(logp[legal], 0)
        forced = self.teacher_force and legal is not None
        if forced:
            chosen = legal[int(logp[legal].argmax())]
        elif self.training:
            chosen = int(torch.distributions.Categorical(logits=logits.float()).sample())
        else:
            chosen = int(logits.argmax())
        self.trace.actions.append(Action(name, chosen, logp[chosen], supervised,
                                         self.training and not forced))
        return chosen


class DiscretePropagation(nn.Module):
    """Bounded hard routes, exact messages, hard slots and causal processed writes."""
    # entry types: recent, identity, binding, semantic, tree, jump, scan
    def __init__(self, config):
        super().__init__()
        self.config = config
        d, c = config.hidden_size, config.discrete_channels
        self.local = nn.GRUCell(d, d)
        self.local_convolution = nn.Conv1d(d, d, 3, groups=d, bias=False)
        self.prompt_update = nn.GRUCell(d, d)
        self.reply_update = nn.GRUCell(d, d)
        self.parent = nn.GRUCell(d, d)
        self.leaf_summary = nn.Linear(2*d, config.summary_slots*d)
        self.entry = nn.ModuleList([nn.Linear(d, 7) for _ in range(c)])
        self.branch = nn.ModuleList([nn.Linear((config.summary_slots+1)*d, 3) for _ in range(c)])
        self.successor = nn.Linear(d, 2)
        self.root = nn.ModuleList([nn.Linear(d, config.max_position_embeddings.bit_length() + 16)
                                   for _ in range(c)])
        self.offset = nn.ModuleList([nn.Linear(d, max(config.local_window,
                                                      config.trace_bucket_slots,
                                                      config.workspace_slots)) for _ in range(c)])
        self.address_code = nn.Linear(d, config.trace_buckets)
        self.message = nn.ModuleList([nn.Sequential(nn.Linear(3*d + 2, d), nn.SiLU(),
                                                     nn.Linear(d, d)) for _ in range(c)])
        self.update = nn.GRUCell((c+5)*d, d)
        self.expert_router = nn.Linear(d, max(1, config.cluster_count))
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d, config.expert_rank), nn.SiLU(),
                          nn.Linear(config.expert_rank, d))
            for _ in range(max(1, config.cluster_count))])
        self.binding_action = nn.Linear(d, 5)  # keep/write/free/protect/unprotect
        self.binding_slot = nn.Linear(d, config.workspace_slots)
        self.binding_update = nn.GRUCell(d, d)
        self.scope_action = nn.Linear(d, 3)  # keep/push/pop
        self.plan_action = nn.Linear(d, 3)  # keep/write/complete
        self.plan_slot = nn.Linear(d, config.plan_slots)
        self.plan_update = nn.GRUCell(d, d)
        self.plan_read = nn.Linear(d, config.plan_slots)
        self.binding_read = nn.Linear(d, config.workspace_slots)
        self.copy_source = nn.Linear(d, config.discrete_edge_budget)
        self.copy_gate = nn.Linear(d, 1)
        nn.init.constant_(self.copy_gate.bias, -2.2)
        self.norm = nn.LayerNorm(d)
        self.value = nn.Linear(d, 1)
        self.status_embedding = nn.Embedding(4, d)

    def empty_state(self, reference):
        z = reference.new_zeros(self.config.hidden_size)
        return HardState(z, z, z, bindings=[None]*self.config.workspace_slots,
                         protected=[False]*self.config.workspace_slots,
                         plans=[None]*self.config.plan_slots)

    def _pick(self, controller, name, head, z, available):
        return controller.choose(name, head(z), available)

    def _route(self, state, z, token, channel, prefix, ctl, trace):
        cfg = self.config
        if not state.nodes or trace.route_steps >= cfg.discrete_route_budget:
            return None
        # Address metadata access does not open neural descriptors. Lists are bounded.
        valid = [0, 4, 6]
        if state.identity.get(token):
            valid.append(1)
        if any(x is not None for x in state.bindings):
            valid.append(2)
        if state.semantic:
            valid.append(3)
        if state.nodes[-1].jumps:
            valid.append(5)
        entry = ctl.choose(prefix+'.entry', self.entry[channel](z), valid)
        trace.route_steps += 1
        if entry == 4:
            levels = list(state.roots)
            level = self._pick(ctl, prefix+'.root', self.root[channel], z, levels)
            tree = state.roots[level]
            parents = []
            while trace.route_steps < cfg.discrete_route_budget:
                trace.descriptors_read += 1
                trace.route_steps += 1
                if not tree.children:
                    return tree.address
                choices = [0, 1] + ([2] if parents else [])
                branch = ctl.choose(prefix+f'.branch{trace.route_steps}',
                                    self.branch[channel](torch.cat((z, tree.summary.flatten()))), choices)
                if branch == 2:
                    tree = parents.pop()
                else:
                    parents.append(tree)
                    tree = tree.children[branch]
            return None
        if entry == 0:
            addresses = list(range(max(0, len(state.nodes)-cfg.local_window), len(state.nodes)))
        elif entry == 1:
            addresses = state.identity[token]
            # Following a repeated identity is useful for names/values; offset is hard.
        elif entry == 2:
            slots = [i for i, b in enumerate(state.bindings) if b is not None]
            slot = self._pick(ctl, prefix+'.binding', self.binding_slot, z, slots)
            state.binding_last_used[slot] = len(state.nodes)
            return state.bindings[slot][0]
        elif entry == 3:
            bucket = ctl.choose(prefix+'.semantic', self.address_code(z), list(state.semantic))
            addresses = state.semantic[bucket]
        elif entry == 5:
            addresses = state.nodes[-1].jumps
        else:
            address = state.scan_cursor % len(state.nodes)
            state.scan_cursor = address + 1
            trace.scan_coverage.append(address)
            return address
        offset = self._pick(ctl, prefix+'.offset', self.offset[channel], z,
                            list(range(len(addresses))))
        address = addresses[offset]
        if entry == 1 and address+1 < len(state.nodes):
            successor = ctl.choose(prefix+'.successor', self.successor(z))
            address += successor
        return address

    def _slots(self, state, z, ctl):
        action = ctl.choose('scope.action', self.scope_action(z))
        state.status = 0
        if action == 1:
            if len(state.stack) >= self.config.scope_depth:
                state.status = 2
            else:
                state.stack.append((z, list(state.bindings), list(state.protected)))
        elif action == 2:
            if state.stack:
                _, state.bindings, state.protected = state.stack.pop()
            else:
                state.status = 1
        action = ctl.choose('binding.action', self.binding_action(z))
        if action:
            slot = ctl.choose('binding.slot', self.binding_slot(z))
            old = state.bindings[slot]
            if action in (1, 2) and state.protected[slot]:
                state.status = 3
            elif action == 1:
                value = self.binding_update(z, old[1] if old else torch.zeros_like(z))
                state.bindings[slot] = (len(state.nodes), value)
                state.binding_last_used[slot] = len(state.nodes)
            elif action == 2:
                state.bindings[slot] = None
            else:
                state.protected[slot] = action == 3
        action = ctl.choose('plan.action', self.plan_action(z))
        if action:
            slot = ctl.choose('plan.slot', self.plan_slot(z))
            old = state.plans[slot]
            state.plans[slot] = (self.plan_update(z, old if old is not None else
                                               torch.zeros_like(z)) if action == 1 else None)

    def step(self, raw, token, position, state, *, prompt=True, labels=None,
             teacher_force=False, scan=False, idea=None):
        cfg = self.config
        trace = StepTrace()
        ctl = HardController(self.training, trace, labels, teacher_force)
        tail = ([torch.zeros_like(raw)]*2 + list(state.local_tail) + [raw])[-3:]
        local = self.local_convolution(torch.stack(tail, -1).unsqueeze(0))[0, :, 0]
        state.local_tail = tuple(tail[-2:])
        z = self.local(raw + local + self.status_embedding.weight[state.status], state.recurrent)
        if idea is not None:
            z = z + idea
        trace.value = self.value(z.detach()).squeeze(-1)
        # One hard plan and binding read, no probability-weighted slot pooling.
        plans = [i for i, v in enumerate(state.plans) if v is not None]
        binds = [i for i, v in enumerate(state.bindings) if v is not None]
        p = state.plans[ctl.choose('plan.read', self.plan_read(z), plans)] if plans else torch.zeros_like(z)
        b = torch.zeros_like(z)
        if binds:
            slot = ctl.choose('binding.read', self.binding_read(z), binds)
            b = state.bindings[slot][1]
            state.binding_last_used[slot] = len(state.nodes)
        scope = state.stack[-1][0] if state.stack else torch.zeros_like(z)
        read_addresses = []
        for block in range(cfg.discrete_blocks):
            channels = []
            for channel in range(cfg.discrete_channels):
                message = torch.zeros_like(z)
                if trace.edges_executed < cfg.discrete_edge_budget:
                    if scan and state.nodes and trace.route_steps < cfg.discrete_route_budget:
                        address = state.scan_cursor % len(state.nodes)
                        state.scan_cursor = address + 1
                        trace.scan_coverage.append(address)
                        trace.route_steps += 1
                    else:
                        address = self._route(state, z, token, channel,
                                              f'b{block}.c{channel}', ctl, trace)
                    if address is not None:
                        node = state.nodes[address]
                        distance = raw.new_tensor([math.log1p(max(0, position-node.position)),
                                                   float(node.position < position)])
                        # Exact raw evidence and already processed conclusions BOTH enter reasoning.
                        message = self.message[channel](torch.cat((node.raw, node.processed,
                                                                    z, distance)))
                        trace.addresses.append((block, channel, address))
                        trace.edges_executed += 1
                        trace.token_nodes_read += 1
                        read_addresses.append(address)
                channels.append(message)
            z = self.update(torch.cat(channels + [p, b, scope, state.prompt, state.reply]), z)
            expert = ctl.choose(f'b{block}.expert', self.expert_router(z))
            z = z + self.experts[expert](z)
            trace.blocks_executed += 1
        state.recurrent = z
        self._slots(state, z, ctl)
        if prompt:
            state.prompt = self.prompt_update(z, state.prompt)
        else:
            state.reply = self.reply_update(z, state.reply)
        copy_token = None
        if read_addresses:
            source = ctl.choose('copy.source', self.copy_source(z), list(range(len(read_addresses))))
            copy_token = state.nodes[read_addresses[source]].token
        # Semantic encoder is a hard action and is versioned together with the model.
        bucket = ctl.choose('index.write', self.address_code(z))
        address = len(state.nodes)
        state.nodes.append(Node(raw, z, token, position,
                                tuple(dict.fromkeys(read_addresses))[:cfg.trace_bucket_slots]))
        for table, key in ((state.identity, token), (state.semantic, bucket)):
            table[key] = (table.get(key, []) + [address])[-cfg.trace_bucket_slots:]
            trace.index_writes += 1
        summaries = self.leaf_summary(torch.cat((raw, z))).reshape(cfg.summary_slots, -1)
        tree, level = Tree(summaries, 1, address), 0
        trace.commits += 1
        while level in state.roots:
            left = state.roots.pop(level)
            # Ordered recurrent merge; no learned-query summary pooling.
            summary = self.parent(tree.summary, left.summary)
            tree = Tree(summary, left.size + tree.size, children=(left, tree))
            trace.commits += 1
            level += 1
        state.roots[level] = tree
        trace.status = state.status
        return self.norm(z), copy_token, trace

    def isolated_trial(self, raw, token, position, state, **kwargs):
        """Fork the same causal snapshot and restore CPU/CUDA RNG after a trial."""
        devices = [raw.device.index or 0] if raw.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            trial = state.fork()
            output = self.step(raw, token, position, trial, **kwargs)
        return output, trial


def discrete_objective(logits, labels, trace, config):
    """Actual LM return-to-go, detached advantage and an action-independent baseline.

    Summing future losses credits writes/stack/index actions used at later tokens.
    Ignored labels contribute no reward. No compute reward or fabricated path labels.
    """
    if labels.shape != logits.shape[:2]:
        raise ValueError('labels must match input_ids')
    zero = logits.sum()*0
    if logits.shape[1] < 2:
        trace.task_loss = trace.policy_loss = trace.value_loss = trace.action_loss = zero
        return zero
    shown = labels[:, 1:] != -100
    nll = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), labels[:, 1:],
                          ignore_index=-100, reduction='none')
    count = shown.sum().clamp_min(1)
    task = nll.sum()/count
    returns = nll.detach().flip(1).cumsum(1).flip(1)
    policy, values, supervision = [], [], []
    for batch, steps in enumerate(trace.steps):
        for t, step in enumerate(steps):
            if step is None:
                continue
            supervision.extend(a.supervised_loss for a in step.actions
                               if a.supervised_loss is not None)
            if t >= returns.shape[1] or not bool(shown[batch, t:].any()):
                continue
            sampled = [a.log_prob for a in step.actions if a.sampled]
            if sampled:
                # Minimise loss: high downstream NLL decreases action probability.
                advantage = returns[batch, t] - step.value.detach()
                policy.append(advantage * torch.stack(sampled).sum())
                values.append((step.value - returns[batch, t]).square())
    pg = torch.stack(policy).sum()/count if policy else zero
    value = torch.stack(values).mean() if values else zero
    action = torch.stack(supervision).mean() if supervision else zero
    trace.task_loss, trace.policy_loss = task, pg
    trace.value_loss, trace.action_loss = value, action
    return task + config.discrete_policy_weight*pg + config.discrete_value_weight*value + action
