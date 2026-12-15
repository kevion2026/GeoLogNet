"""Mixed-logic (AND/OR) proof propagation on the shared recurrent executor.

Binary transitive relations fit one active relation at a time, so
``IterativeProofReasoner`` can carry its state as ``(subject, object, relation)``.
Horn rules cannot: ``A; B; A&B>C; C>D |- D`` needs the WHOLE derived set, because a
rule becomes applicable only once every antecedent it needs is already known.

This module therefore carries a monotone knowledge set as the state and runs forward
chaining through the same executor. Three invariants hold, and the tests enforce them:

* The router returns integer addresses ONLY. It receives the current knowledge set and
  two role-separated subtree descriptors; it never receives the goal symbol, a relation
  kind, a rule's direction or any GLN hidden vector.
* Satisfaction is computed by the GLN from per-symbol channels. No Python expression of
  the form ``all(a in known for a in antecedents)`` exists on the inference path, so the
  conjunction is genuinely a neural decision rather than a scripted one.
* ``state_key`` is the full semantic state (knowledge set plus goal). A key that dropped
  the set would let the executor's duplicate detection merge different logical states,
  which is the failure mode ``docs/propagation-framework.md`` warns about.

``not_proved`` means this learned search produced no proof. It is never a certificate of
non-entailment, and ``budget_exhausted`` stays a distinct outcome. A ``proved`` verdict still has
to be consistent with the state the model itself committed: finishing without the goal symbol in
the knowledge set is reported as ``control_error``, not as a proof. Asking to backtrack an empty
stack is a different case: there is no move to make, so the executor refuses it, counts it in
``trace.refused_backtracks`` and ends as ``not_proved`` instead of reporting an error that is not
one --- an exhausted search did answer the question.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from .propagation_framework import (ControlDecision, PropagationAction, PropagationBudget,
    PropagationProposal, PropagationSession, PropagationTrace, RecurrentPropagationFramework)

ATOM, AND_RULE, OR_RULE = 0, 1, 2
KINDS = (ATOM, AND_RULE, OR_RULE)
CONTROL_NAMES = ('continue', 'proved', 'backtrack', 'not_proved')
# Which numbers the control flags carry.
#   ratio     [lookup, stack>0, stack/max_stack, streak, rounds, unread/nodes]      (2026-12-12 runs)
#   remaining [lookup, stack>0, unread/nodes, streak, rounds, unread>0]
# ``unread>0`` is what the stop decision turns on: a smooth fraction cannot express the boundary at
# exactly zero, so a head trained on the ratio alone stops with one premise left. The slot it takes
# over is the stack fraction, which the measured policy does not need (``stack>0`` already says a
# backtrack exists); carrying the stack fraction as well was tried, and it cost control errors on
# problems with dead premises without removing the budget failures it was meant to prevent.
CONTROL_EXHAUSTION = ('ratio', 'remaining')
# Who picks the routing destinations: the pair score each forward, the score frozen at its untrained
# values, or a subset drawn once from a uniform permutation. See ``MixedLogicConfig.route_topology``.
ROUTE_TOPOLOGIES = ('learned', 'frozen', 'random')
# How the destination-side aggregate is scaled before the context MLP. See ``route_incoming_norm``.
ROUTE_INCOMING_NORMS = ('none', 'mean', 'rms')
# How the routed context writes back into a slot's state. See ``route_rewrite``.
ROUTE_REWRITES = ('gru', 'bounded')
ROUTE_EPS = 1e-6
# Descriptor columns, per symbol. Column 1 counts a symbol appearing as a rule CONSEQUENT.
# Without that column a subtree holding `A&B>C` and one holding `C>A&B` look identical, so
# the router cannot separate "a rule that yields what I need" from "a rule that consumes it"
# and mixed-logic routing has no gradient to follow. ``router_roles=1`` keeps exactly that
# conflated histogram for ablation runs.
ANTCEDENT_ROLE, CONSEQUENT_ROLE, ATOM_ROLE = 0, 1, 2
router_role_labels = ('antecedent', 'consequent', 'atom')
DESCRIPTOR_ROLES = len(router_role_labels)
# Channels per symbol row: knowledge membership, antecedent 1, antecedent 2, consequent.
TRANSITION_CHANNELS = 4
# Structural metadata only. Satisfaction counts live in the channels, never here.
TRANSITION_METADATA = 5


@dataclass
class MixedLogicConfig:
    symbols: int = 26
    gln_width: int = 32
    message_rounds: int = 2
    router_width: int = 8
    router_heads: int = 2
    router_layers: int = 1
    router_roles: int = 3
    max_reads: int = 64
    max_route_actions: int = 512
    max_rounds: int = 128
    max_stack: int = 32
    control_exhaustion: str = 'ratio'
    # Algebra-capable mode. The core is permutation-equivariant over symbols: a symbol's identity
    # reaches it only through the four role channels, so without an identity embedding the network
    # literally cannot name *which* symbol a conclusion is -- it can only echo the channel that
    # already marks it. These three switches give the conclusion head something to compute over.
    symbol_identity: int = 0        # per-symbol learned embedding width; 0 keeps the old model
    value_channels: int = 0         # per-symbol magnitude features; 0 keeps the 4-channel input
    # Learned neuron-level forwarding, still without attention: a pair is scored by an MLP over the
    # two endpoints' own processed states (no query-key dot product), and a source keeps its top-k
    # targets by hard selection instead of renormalising every edge into a convex combination.
    route_rounds: int = 0           # 0 = fixed sum-pooling only, the original behaviour
    route_width: int = 8            # width of the state a neuron offers for forwarding
    route_fanout: int = 4           # destinations each source neuron may forward to
    # Which decides the destination *set*. `learned` is the published mechanism: top-k over the pair
    # score, so the set changes with the input. The other two hold the set fixed and keep only the
    # gate weights trainable, which is what separates "routing selects" from "routing averages":
    # `frozen` pins the set the untrained kernel picked on its first batch, `random` pins a set drawn
    # from a uniform permutation. If a fixed set scores as well as a learned one, dynamism is not
    # what the routing rounds contribute.
    route_topology: str = 'learned'
    route_topology_seed: int = 0    # dedicated draw for `random`, so the subset is reproducible
    # Destination-side competition: cap how many sources may feed one slot. With no cap, a hub can
    # absorb the whole fan-out budget and most slots never receive anything, so their `route_recv`
    # gets no gradient at all. 0 = uncapped, the published behaviour.
    route_inbound_cap: int = 0
    # Scale of the aggregate the context MLP reads. The published kernel sums the gated sends with no
    # normalisation, and measures say that is where the traffic dies: on the released routing
    # checkpoint `route_ctx` outputs RMS 30.7-40.8 against a slot state of RMS 0.71-0.78
    # (tools/probe_route_rewrite.py), so the context arrives ~45x larger than the state it is meant
    # to inform and the GRUCell's gates saturate on it. `mean` divides each destination's sum by its
    # gate mass; `rms` rescales the whole aggregate to unit RMS per transition, keeping the relative
    # shape of the traffic. `none` is the released behaviour.
    route_incoming_norm: str = 'none'
    # How the context writes back into a slot. `gru` concatenates [state || context] into a GRUCell,
    # which cannot tell a saturated input from a large one: only 1.2% of the difference between
    # routing normally and deleting every edge survives into the state, so the released checkpoint
    # answers the same 34 held-out questions either way. `bounded` writes
    # ``state + sigmoid(accept(state)) * tanh(context)`` instead: the slot decides how much it accepts,
    # `tanh` bounds what arrives, and no common-mode magnitude can push the state past either.
    route_rewrite: str = 'gru'
    consequent_input: bool = True   # False hides the conclusion channel, killing the copy path
    commit_predicted: bool = False  # True commits GLN's own conclusion instead of the node's

    def __post_init__(self):
        if self.control_exhaustion not in CONTROL_EXHAUSTION:
            raise ValueError(f'control_exhaustion must be one of {CONTROL_EXHAUSTION}')
        if self.route_topology not in ROUTE_TOPOLOGIES:
            raise ValueError(f'route_topology must be one of {ROUTE_TOPOLOGIES}')
        if self.route_incoming_norm not in ROUTE_INCOMING_NORMS:
            raise ValueError(f'route_incoming_norm must be one of {ROUTE_INCOMING_NORMS}')
        if self.route_rewrite not in ROUTE_REWRITES:
            raise ValueError(f'route_rewrite must be one of {ROUTE_REWRITES}')
        for name, value in asdict(self).items():
            if name in ('control_exhaustion', 'route_topology', 'symbol_identity',
                        'value_channels', 'route_rounds', 'route_inbound_cap',
                        'route_topology_seed', 'consequent_input', 'commit_predicted',
                        'route_incoming_norm', 'route_rewrite'):
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('symbol_identity', 'value_channels', 'route_rounds', 'route_inbound_cap',
                     'route_topology_seed'):
            width = getattr(self, name)
            if type(width) is not int or width < 0:
                raise ValueError(f'{name} must be a non-negative integer')
        if self.route_rounds and self.route_fanout > self.symbols:
            raise ValueError('route_fanout cannot exceed the number of symbol slots')
        if self.route_inbound_cap > self.symbols:
            raise ValueError('route_inbound_cap cannot exceed the number of symbol slots')
        if self.route_topology != 'learned' and not self.route_rounds:
            raise ValueError('route_topology only applies to a routing kernel; set route_rounds > 0')
        if not self.route_rounds and (self.route_incoming_norm != 'none'
                                      or self.route_rewrite != 'gru'):
            raise ValueError('route_incoming_norm and route_rewrite only apply to a routing '
                             'kernel; set route_rounds > 0')
        if self.commit_predicted and self.consequent_input:
            raise ValueError('commit_predicted requires consequent_input=False, otherwise the '
                             'network is asked to commit a value it was handed')
        if self.router_width % self.router_heads:
            raise ValueError('router_width must divide across router_heads')
        if self.router_roles not in (1, DESCRIPTOR_ROLES):
            raise ValueError('router_roles must be 1 (ablated) or the full role count')
        if self.symbols < 3:
            raise ValueError('mixed logic needs at least three symbols')


@dataclass(frozen=True)
class LogicNode:
    """One premise: a bare atom, or a rule with two antecedents and a consequent.

    AND requires both antecedents; OR requires either. Rules keep their arity as slots so
    the GLN reads a complete node instead of recovering structure from a compressed token.
    """
    kind: int
    antecedents: tuple = ()
    consequent: int = -1

    def validate(self, config):
        if type(self.kind) is not int or self.kind not in KINDS:
            raise ValueError('node kind must be ATOM, AND_RULE or OR_RULE')
        if type(self.consequent) is not int or not 0 <= self.consequent < config.symbols:
            raise ValueError('consequent must be an in-range symbol')
        if self.kind == ATOM:
            if self.antecedents:
                raise ValueError('an atom has no antecedents')
            return
        if (type(self.antecedents) is not tuple or len(self.antecedents) != 2 or
                any(type(a) is not int or not 0 <= a < config.symbols for a in self.antecedents)):
            raise ValueError('a rule needs exactly two in-range antecedent symbols')


@dataclass(frozen=True)
class Knowledge:
    """The proof state: what is derivable so far, plus the goal this session pursues.

    Frozen and hashable, so it doubles as its own ``state_key``. The goal is part of the
    identity rather than an ambient variable: two sessions over the same knowledge with
    different goals must not share duplicate-state bookkeeping.
    """
    known: frozenset = frozenset()
    goal: int = 0


@dataclass
class MixedKernelOutput:
    applicable_logits: torch.Tensor
    consequent_logits: torch.Tensor


class MixedGLNKernel(nn.Module):
    """Neural Horn satisfaction. Fixed aggregation over symbol rows, no attention.

    Row ``i`` carries ``(known_i, antecedent1_i, antecedent2_i, consequent_i)``. Summing a
    learned per-row feature over rows yields the count of satisfied antecedents, and the
    head thresholds that count differently for AND and OR using the structural kind flags.
    So "both conjuncts present" is a computation this network performs, not a Python test.

    With ``route_rounds > 0`` a row may additionally forward its processed state to the
    ``route_fanout`` rows it scores highest. That routing is still not attention: edge scores
    come from an MLP over the two endpoint states, never a query-key product, and the selected
    edges are used unnormalised, so a row can broadcast to several targets instead of mixing
    them into one convex blend.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        w = config.gln_width
        self.coordinate_width = TRANSITION_CHANNELS + getattr(config, 'value_channels', 0)
        self.message = nn.Sequential(nn.Linear(self.coordinate_width, w), nn.SiLU(),
                                     nn.Linear(w, w), nn.SiLU())
        # Which symbol a slot *is*, as opposed to which role it plays. Absent by design elsewhere:
        # the head then has no way to prefer one conclusion over another and can only echo the
        # channel that names it.
        self.identity = (nn.Sequential(nn.Embedding(config.symbols, config.symbol_identity),
                                       nn.Linear(config.symbol_identity, w, bias=False))
                         if config.symbol_identity else None)
        self.context = nn.Sequential(nn.Linear(w+TRANSITION_METADATA, w), nn.SiLU(),
                                     nn.Linear(w, w))
        self.update = nn.GRUCell(2*w, w)
        # Neuron-level forwarding. `route_score` sees an ordered pair of processed states and answers
        # "should this neuron hand its result to that one"; top-k keeps the answer sparse and no edge
        # weights are normalised, so a source may forward to several targets and a target may receive
        # from several sources. Still no attention: the pair is concatenated, never multiplied, so the
        # score is not symmetric in (source, destination) and cannot be read as a query-key product.
        routing = config.route_rounds > 0
        rw = config.route_width
        self.route_send = nn.Linear(w, rw) if routing else None
        self.route_recv = nn.Linear(w, rw) if routing else None
        self.route_score = (nn.Sequential(nn.Linear(2 * rw, rw), nn.SiLU(), nn.Linear(rw, 1))
                            if routing else None)
        self.route_ctx = (nn.Sequential(nn.Linear(rw + TRANSITION_METADATA, w), nn.SiLU(),
                             nn.Linear(w, w)) if routing else None)
        # The two write rules use disjoint parameters: the published GRUCell reads
        # [state || context], the bounded rule reads the state alone to decide how much context to
        # accept. Allocating both and ignoring one would inflate the released arm's parameter count,
        # and the default must keep the published state_dict key-for-key.
        self.route_update = (nn.GRUCell(2 * w, w) if routing and config.route_rewrite == 'gru'
                             else None)
        self.route_accept = (nn.Linear(w, w) if routing and config.route_rewrite == 'bounded'
                             else None)
        # Held-constant destination sets for the control arms. uint8 rather than bool so the saved
        # checkpoint round-trips through every serializer the library accepts. Only the fixed-set
        # arms get buffers: the published `learned` checkpoint must keep loading with exactly the
        # keys it was written with. `frozen` cannot be drawn at construction -- the set it pins is
        # the one the untrained score field selects on real inputs, so its buffer stays zeroed until
        # the first forward pass fills it.
        self.register_buffer('route_mask', None)
        self.register_buffer('route_mask_ready', None)
        if routing and config.route_topology != 'learned':
            slots, rounds = config.symbols, config.route_rounds
            fanout = min(config.route_fanout, slots)
            mask = torch.zeros(rounds, slots, slots, dtype=torch.uint8)
            ready = torch.zeros(1, dtype=torch.uint8)
            if config.route_topology == 'random':
                draw = torch.Generator().manual_seed(config.route_topology_seed)
                for step in range(rounds):
                    for source in range(slots):
                        mask[step, source, torch.randperm(slots, generator=draw)[:fanout]] = 1
                ready.fill_(1)
            self.route_mask = mask
            self.route_mask_ready = ready
        self.applicable_head = nn.Sequential(nn.Linear(w+TRANSITION_METADATA, w), nn.SiLU(),
                                             nn.Linear(w, 2))
        self.consequent_head = nn.Sequential(nn.Linear(w+TRANSITION_METADATA, w), nn.SiLU(),
                                             nn.Linear(w, 1))
        self.compare_message = nn.Sequential(nn.Linear(2, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU())
        self.compare_head = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 2))
        # Four discrete controls, learned on GLN's own comparison plus execution metadata.
        # Not a Transformer head: halting is reasoning, not retrieval.
        self.propagation_control = nn.Sequential(nn.Linear(8, w), nn.SiLU(), nn.Linear(w, 4))

    def selection(self, logits, step=0):
        """The hard edge set this kernel would honour for these scores: [batch, source, destination].

        Shared with `tools/probe_route_topology.py` so the reported topology is the one executed, not
        a re-derivation that can drift from it. Source side: the fixed-set arms use their buffer,
        `learned` takes each source's top-k. Destination side: `route_inbound_cap` keeps the strongest
        senders per slot, so a hub cannot absorb the whole fan-out budget.
        """
        fanout = min(self.config.route_fanout, logits.shape[-1])
        pinned = self.route_mask is not None
        ready = pinned and int(self.route_mask_ready.item()) == 1
        if pinned and not ready:
            # Freezing pass: record what the current, still-untrained score field selects, averaged
            # over the batch so one input cannot decide the topology, and route this pass normally.
            with torch.no_grad():
                picks = self.route_mask[step]
                picks.zero_()
                picks.scatter_(-1, logits.mean(0).topk(fanout, -1).indices, True)
        if ready:
            keep = self.route_mask[step].to(logits.device).bool()[None].expand_as(logits)
        else:
            keep = torch.zeros_like(logits, dtype=torch.bool)
            keep.scatter_(-1, logits.topk(fanout, -1).indices, True)
        cap = self.config.route_inbound_cap
        if cap:
            ranked = logits.masked_fill(~keep, float('-inf'))
            chosen = torch.zeros_like(keep)
            chosen.scatter_(-1, ranked.transpose(-1, -2).topk(min(cap, keep.shape[-2]), -1).indices,
                            True)
            keep = keep & chosen.transpose(-1, -2)      # drop picks that were never offered
        return keep

    def write_back(self, hidden, routed):
        """Apply the routed context to every slot under the configured write rule.

        `gru` is the released rule: a GRUCell reading [state || context]. On the published weights the
        context arrives ~45x larger than the state it informs, 43-52% of its update gates sit outside
        (0.02, 0.98), and only 1.2% of the difference between routing normally and deleting every edge
        reaches the state (`tools/probe_route_rewrite.py`), so the rewrite runs off its own bias and
        the selection cannot be seen from the answers.

        `bounded` writes ``state + sigmoid(accept(state)) * tanh(context)``: the slot decides how much
        it accepts, `tanh` bounds what arrives, so the term is neither swamped by common-mode magnitude
        nor saturable past its own sign. Deleting the traffic then removes the term instead of leaving
        an equally saturated one behind.
        """
        if self.route_update is not None:
            return self.route_update(torch.cat((hidden, routed), -1).flatten(0, 1),
                                     hidden.flatten(0, 1)).reshape_as(hidden)
        return hidden + torch.sigmoid(self.route_accept(hidden)) * torch.tanh(routed)

    def forward(self, coordinates, metadata):
        if coordinates.ndim != 3 or coordinates.shape[1:] != (self.config.symbols, self.coordinate_width):
            raise ValueError(f'transition coordinates must be [batch,symbols,{self.coordinate_width}]')
        if metadata.shape != (coordinates.shape[0], TRANSITION_METADATA):
            raise ValueError('transition metadata must be [batch,5]')
        messages = self.message(coordinates)
        if self.identity is not None:
            slots = torch.arange(coordinates.shape[1], device=coordinates.device)
            messages = messages + self.identity(slots)[None]
        scale = self.config.symbols ** 0.5
        context = self.context(torch.cat((messages.sum(1)/scale, metadata), -1))
        hidden = messages
        for _ in range(self.config.message_rounds):
            inputs = torch.cat((messages, context[:, None].expand_as(messages)), -1)
            hidden = self.update(inputs.flatten(0, 1), hidden.flatten(0, 1)).reshape_as(messages)
        if self.route_score is not None:
            slots = self.config.symbols
            freezing = (self.route_mask is not None
                        and int(self.route_mask_ready.item()) == 0)
            for step in range(self.config.route_rounds):
                send = self.route_send(hidden)          # what each neuron offers
                recv = self.route_recv(hidden)          # what each neuron accepts
                pair = torch.cat((send[:, :, None, :].expand(-1, -1, slots, -1),
                                 recv[:, None, :, :].expand(-1, slots, -1, -1)), -1)
                logits = self.route_score(pair).squeeze(-1)      # [batch, source, destination]
                keep = self.selection(logits, step)              # hard set, never renormalised
                gates = torch.sigmoid(logits) * keep
                incoming = (gates.unsqueeze(-1) * send[:, :, None, :]).sum(1)   # per destination
                norm = self.config.route_incoming_norm
                if norm == 'mean':
                    incoming = incoming / gates.sum(1).clamp_min(ROUTE_EPS).unsqueeze(-1)
                elif norm == 'rms':
                    incoming = incoming / incoming.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(
                        ROUTE_EPS)
                routed = self.route_ctx(torch.cat((incoming, metadata[:, None]
                    .expand(-1, slots, -1)), -1))
                hidden = self.write_back(hidden, routed)
            if freezing:
                self.route_mask_ready.fill_(1)          # topology captured, now held constant
        summary = hidden.sum(1)/scale
        rows = torch.cat((hidden, metadata[:, None].expand(-1, self.config.symbols, -1)), -1)
        return MixedKernelOutput(self.applicable_head(torch.cat((summary, metadata), -1)),
                                 self.consequent_head(rows).squeeze(-1))

    def compare(self, coordinates):
        """Does this knowledge set already contain the goal? Sees the goal; the router does not."""
        if coordinates.ndim != 3 or coordinates.shape[1:] != (self.config.symbols, 2):
            raise ValueError('comparison coordinates must be [batch,symbols,2]')
        message = self.compare_message(coordinates)
        return self.compare_head(message.sum(1)/self.config.symbols ** 0.5)


class MixedAddressTransformer(nn.Module):
    """Left/right/no-address descent over role-separated subtree descriptors.

    Input is a fixed ``[batch, symbols, 1 + 2*DESCRIPTOR_ROLES]`` tensor: current
    knowledge, then the two opened children's role histograms. It is independent of the
    number of stored nodes, and it carries no goal symbol, no rule direction and no
    answer, so reaching a rule is a retrieval decision rather than a solved lookup.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        w = config.router_width
        self.input = nn.Linear(1+2*DESCRIPTOR_ROLES, w)
        layer = nn.TransformerEncoderLayer(w, config.router_heads, 2*w, dropout=0.,
            activation='gelu', batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, config.router_layers,
                                                 enable_nested_tensor=False)
        self.norm = nn.LayerNorm(w)
        self.address_action = nn.Linear(w, 3)

    def forward(self, coordinates):
        if coordinates.ndim != 3 or coordinates.shape[1:] != (self.config.symbols,
                                                              1+2*DESCRIPTOR_ROLES):
            raise ValueError('router must receive [batch,symbols,1+2*router_roles] descriptors '
                             '('+'/'.join(router_role_labels)+')')
        hidden = self.transformer(self.input(coordinates))
        return self.address_action(self.norm(hidden).mean(1))


@dataclass
class MixedProofTrace(PropagationTrace):
    """Domain telemetry alongside the executor's shared counters."""
    descriptor_reads: int = 0
    node_reads: int = 0
    kernel_calls: int = 0
    comparison_calls: int = 0
    router_attention_pairs: int = 0
    index_nodes_built: int = 0
    index_nodes_updated: int = 0
    rejected_streak: int = 0
    derived: list = field(default_factory=list)
    attempts: list = field(default_factory=list)
    origin: dict = field(default_factory=dict)


@dataclass
class MixedProofResult:
    status: str  # proved / not_proved / budget_exhausted / control_error
    knowledge: Knowledge
    trace: MixedProofTrace


@dataclass(frozen=True)
class _IndexNode:
    descriptor: torch.Tensor
    first: int
    address: int = -1
    children: tuple = ()
    active: int = 0


@dataclass(frozen=True)
class _MixedContext:
    nodes: tuple
    goal: int
    owner: int
    version: tuple
    random_routes: bool = False
    disable_gln: bool = False
    generator_state: object = None


def checkpoint_override_conflicts(stored: 'MixedLogicConfig', overrides) -> list:
    """Why `overrides` cannot be applied to a checkpoint written with `stored`, in plain words.

    Splits the routing switches by what they disturb. `route_incoming_norm` and `route_inbound_cap`
    are arithmetic on edges that already exist, and on a `learned` kernel `route_rounds` and
    `route_fanout` reuse the same five modules for every round, so those four leave every tensor in
    place. The rest either adds or removes parameters (`route_rounds` between zero and non-zero, the
    write rule, the topology's mask buffer) or resizes one (`route_width`), which a strict load cannot
    absorb and a lenient one would answer by silently reinitialising.
    """
    known = {field.name for field in fields(MixedLogicConfig)}
    reasons = []
    for name, value in sorted(overrides.items()):
        if name not in known:
            reasons.append(f'{name!r} is not a configuration field')
        elif name in ('route_incoming_norm', 'route_inbound_cap'):
            continue
        elif name == 'route_rounds':
            if (stored.route_rounds > 0) != (int(value) > 0):
                reasons.append(f'route_rounds={value} would {"add" if int(value) else "remove"} the '
                    'forwarding parameters instead of reusing them')
            elif stored.route_topology != 'learned':
                reasons.append(f'route_rounds is the length of the {stored.route_topology} mask '
                    'buffer, so it is fixed once that arm is written')
        elif name == 'route_fanout':
            if stored.route_topology != 'learned':
                reasons.append(f'route_fanout is baked into the {stored.route_topology} mask buffer; '
                    'only a learned kernel can change its out-degree after training')
        elif name == 'route_width':
            reasons.append('route_width resizes the send/receive/score/context projections')
        elif name == 'route_rewrite':
            reasons.append('route_rewrite changes which write-rule parameters exist')
        elif name == 'route_topology':
            reasons.append('route_topology adds or removes the mask buffer')
        elif name.startswith('route_'):
            reasons.append(f'{name} changes the routing parameter set')
        else:
            reasons.append(f'{name} changes parameter shapes')
    return reasons


class MixedProofReasoner(nn.Module):
    """Forward-chaining mixed-logic reasoner on the domain-independent executor.

    The executor in ``propagation_framework`` is reused untouched: this class only supplies
    the adapter protocol (control, retrieve, validate, infer, remove, commit, state_key).
    Adding a new rule family therefore extends state, descriptors and heads here rather
    than duplicating a second execution loop.
    """
    def __init__(self, config=None):
        super().__init__()
        self.config = config or MixedLogicConfig()
        self.gln = MixedGLNKernel(self.config)
        self.router = MixedAddressTransformer(self.config)
        self.framework = RecurrentPropagationFramework()
        # The magnitude table is part of the model, not of the caller's context. Left as a plain
        # attribute it would sit outside state_dict, so save_pretrained would write a checkpoint
        # that silently loses every numeric feature on reload and the head would then score against
        # an all-zero table. Registering makes it travel with the weights.
        if self.config.value_channels:
            self.register_buffer('symbol_values', torch.zeros(self.config.symbols,
                self.config.value_channels))

    # ---- tensors ---------------------------------------------------------
    def _device(self):
        return next(self.parameters()).device

    def _one_hot(self, value):
        return F.one_hot(torch.tensor(value, device=self._device()), self.config.symbols).float()

    def _value_channels(self):
        """Optional per-symbol magnitude features. Absent (zero width) keeps the old 4-channel input."""
        if not getattr(self.config, 'value_channels', 0):
            return None
        table = getattr(self, 'symbol_values', None)
        if table is None or not bool(table.any()):
            raise ValueError('value_channels is set but symbol_values holds no magnitudes; refusing '
                'to score conclusions against an all-zero table')
        return table.to(self._device())

    def transition_inputs(self, state, node):
        """Per-symbol channels plus structural metadata. Never receives the goal."""
        known = torch.zeros(self.config.symbols, device=self._device())
        for symbol in state.known:
            known[symbol] = 1.
        if node is None:
            rows = torch.zeros(self.config.symbols, self.gln.coordinate_width-1, device=self._device())
            metadata = torch.zeros(TRANSITION_METADATA, device=self._device())
        else:
            left = self._one_hot(node.antecedents[0]) if len(node.antecedents) > 0 else \
                torch.zeros_like(known)
            right = self._one_hot(node.antecedents[1]) if len(node.antecedents) > 1 else \
                torch.zeros_like(known)
            # Hiding this column is what turns the conclusion head from an echo into a predictor:
            # the answer is no longer present anywhere in the input.
            conclusion = (self._one_hot(node.consequent) if self.config.consequent_input
                else torch.zeros_like(known))
            rows = torch.stack((left, right, conclusion), -1)
            metadata = torch.tensor([float(node.kind == ATOM), float(node.kind == AND_RULE),
                float(node.kind == OR_RULE), float(len(node.antecedents) > 0),
                float(len(node.antecedents) > 1)], device=self._device())
        coords = torch.cat((known[:, None], rows), -1)
        values = self._value_channels()
        if values is not None:
            coords = torch.cat((coords, values), -1)
        return coords[None], metadata[None]

    def comparison_inputs(self, state):
        return torch.stack((self._knowledge_vector(state), self._one_hot(state.goal)), -1)[None]

    def control_features(self, state, session):
        """The exact head input and comparison logits a control decision is made from.

        Training collects its control labels through this method instead of rebuilding the feature
        vector, so a supervised row cannot drift from the row the executor feeds the head;
        ``MixedProofAdapter.control`` calls the same code. The last flag is the fraction of
        premises still unreadable, which is the only exhaustion signal the head can see.
        """
        comparison = self.gln.compare(self.comparison_inputs(state))
        index = session.workspace.remaining_index
        nodes = len(session.context.nodes) or 1
        trace = session.trace
        remaining = index.active if index is not None else 0
        failed = float(session.lookup_failed or session.repeated_state)
        streak, rounds = min(trace.rejected_streak, 8)/8, trace.rounds/self.config.max_rounds
        if self.config.control_exhaustion == 'remaining':
            values = [[failed, float(len(session.stack) > 0), remaining/nodes, streak, rounds,
                float(remaining > 0)]]
        else:
            values = [[failed, float(len(session.stack) > 0),
                len(session.stack)/self.config.max_stack, streak, rounds, remaining/nodes]]
        return torch.cat((comparison.softmax(-1), comparison.new_tensor(values)), -1), comparison

    def _knowledge_vector(self, state):
        known = torch.zeros(self.config.symbols, device=self._device())
        for symbol in state.known:
            known[symbol] = 1.
        return known

    # ---- parameter/model guards -----------------------------------------
    def _execution_version(self):
        return (tuple(sorted(asdict(self.config).items())),
                tuple((id(p), p._version, str(p.device), p.dtype) for p in self.parameters()))

    def _validate_session(self, session):
        if self.training:
            raise ValueError('reasoning requires eval mode')
        if (not isinstance(session, PropagationSession) or
                not isinstance(session.context, _MixedContext)):
            raise TypeError('session is not a mixed-logic execution')
        if session.context.owner != id(self):
            raise ValueError('session belongs to a different model')
        if session.context.version != self._execution_version():
            raise ValueError('stale reasoning session: model parameters/configuration/device/dtype changed')

    # ---- index -----------------------------------------------------------
    def _build(self, nodes, trace, start=0, end=None):
        end = len(nodes) if end is None else end
        trace.index_nodes_built += 1
        if end-start == 1:
            return _IndexNode(self._descriptor(nodes[start]), start, address=start, active=1)
        middle = (start+end)//2
        left = self._build(nodes, trace, start, middle)
        right = self._build(nodes, trace, middle, end)
        return _IndexNode(left.descriptor+right.descriptor, start, children=(left, right),
                          active=left.active+right.active)

    def _descriptor(self, node):
        table = torch.zeros(self.config.symbols, DESCRIPTOR_ROLES)
        if self.config.router_roles == 1:
            # Ablation: one conflated histogram. `A&B>C` and `C>A&B` then look identical, so
            # a subtree cannot be localised by what it produces.
            for symbol in node.antecedents:
                table[symbol, ANTCEDENT_ROLE] += 1.
            table[node.consequent, ANTCEDENT_ROLE] += 1.
            return table
        if node.kind == ATOM:
            table[node.consequent, ATOM_ROLE] = 1.
        else:
            for symbol in node.antecedents:
                table[symbol, ANTCEDENT_ROLE] += 1.
            table[node.consequent, CONSEQUENT_ROLE] = 1.
        return table

    def _remove(self, tree, address, trace):
        trace.index_nodes_updated += 1
        if not tree.children:
            return _IndexNode(torch.zeros_like(tree.descriptor), tree.first, address=tree.address)
        left, right = tree.children
        if address < right.first:
            left = self._remove(left, address, trace)
        else:
            right = self._remove(right, address, trace)
        return _IndexNode(left.descriptor+right.descriptor, tree.first, children=(left, right),
                          active=left.active+right.active)

    def _leaf(self, tree, address):
        while tree.children:
            tree = tree.children[0] if address < tree.children[1].first else tree.children[1]
        return tree

    def select_address(self, tree, knowledge, trace, *, random_routes=False, generator=None,
                       session=None):
        """Descend by role histograms and return one integer address.

        The goal symbol is not an argument, so the router cannot aim at the answer; it can
        only aim at subtrees whose rules connect to what is already known.
        """
        if tree is None or not tree.active:
            return None
        while tree.children:
            if session is not None and not session.charge_route():
                trace.route_exhausted = True
                return None
            left, right = tree.children
            features = torch.cat((knowledge[:, None], left.descriptor, right.descriptor), -1)[None]
            trace.descriptor_reads += 2
            if session is None:
                trace.route_actions += 1
            if random_routes:
                action = int(torch.randint(2, (), generator=generator))
            else:
                action = int(self.router(features).argmax(-1)[0])
                trace.router_attention_pairs += (self.config.symbols**2*self.config.router_heads
                                                 * self.config.router_layers)
            if action == 2:
                return None
            tree = tree.children[action]
        # An exhausted leaf is not opened; whether its content helps stays a GLN judgement.
        return tree.address if tree.active else None

    # ---- execution -------------------------------------------------------
    @torch.inference_mode()
    def start_reasoning(self, nodes, goal, *, random_routes=False, disable_gln=False,
                        forced_addresses=None, generator=None, deduplicate_states=True):
        """Create a model-bound session. No satisfaction, conclusion or verdict is computed."""
        if self.training:
            raise ValueError('reasoning requires eval mode')
        goal_value = int(goal)
        if type(goal) is not int or not 0 <= goal_value < self.config.symbols:
            raise ValueError('goal must be an in-range symbol')
        nodes = tuple(nodes)
        for node in nodes:
            node.validate(self.config)
        trace = MixedProofTrace()
        index = self._build(nodes, trace) if nodes else None
        generator_state = None
        if random_routes:
            seed = int(torch.randint(2**31, (), generator=generator))
            generator_state = torch.Generator().manual_seed(seed).get_state().clone()
        context = _MixedContext(nodes, goal_value, id(self), self._execution_version(),
                               random_routes, disable_gln, generator_state)
        budget = PropagationBudget(self.config.max_reads, self.config.max_route_actions,
                                  self.config.max_rounds, self.config.max_stack)
        initial = Knowledge(frozenset(), goal_value)
        return self.framework.start(MixedProofAdapter(self), initial, index, context,
            budget=budget, trace=trace, deduplicate_states=deduplicate_states,
            diagnostic_addresses=forced_addresses)

    @torch.inference_mode()
    def advance_reasoning(self, session, rounds=1):
        self._validate_session(session)
        return self.framework.advance(MixedProofAdapter(self), session, rounds)

    def reasoning_result(self, session):
        self._validate_session(session)
        if not session.done:
            raise ValueError('reasoning is still running; advance the session before requesting a result')
        status = {'completed': 'proved', 'stopped': 'not_proved'}.get(session.status, session.status)
        if status == 'proved' and session.context.disable_gln:
            status = 'not_proved'
        state = session.workspace.state
        if status == 'proved' and state.goal not in state.known:
            # The control head claimed completion while the model's own knowledge set has no
            # goal symbol. That is a disagreement between two GLN outputs, so it is reported as
            # a control failure instead of a proof or a quiet not_proved.
            status = 'control_error'
        return MixedProofResult(status, state, session.trace)

    @torch.inference_mode()
    def run_reasoning(self, session):
        self.advance_reasoning(session, rounds=None)
        return self.reasoning_result(session)

    @torch.inference_mode()
    def reason(self, nodes, goal, **kwargs):
        """Convenience wrapper over the same executor used by stepped/pauseable runs."""
        return self.run_reasoning(self.start_reasoning(nodes, goal, **kwargs))

    def prove(self, nodes, goal):
        """Text-facing helper: True only for an actually completed proof."""
        return self.reason(nodes, goal).status == 'proved'

    # ---- weights ---------------------------------------------------------
    def save_pretrained(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path/'mixed_logic_config.json').write_text(
            json.dumps(asdict(self.config), indent=2)+'\n', encoding='utf-8')
        torch.save(self.state_dict(), path/'mixed_logic_model.pt')

    @classmethod
    def from_pretrained(cls, path, **overrides):
        """Load a checkpoint, optionally changing the switches that cost no parameters.

        The forwarding kernel is shared across rounds: `route_send`, `route_recv`, `route_score`,
        `route_ctx` and the write rule are applied again each step instead of being re-allocated, so
        on a `learned` kernel `route_rounds` and `route_fanout` buy depth and out-degree for free.
        `route_incoming_norm` and `route_inbound_cap` only rescale or prune edges that are already
        there. Those four are accepted here.

        Everything else changes the set of parameters or a tensor shape -- `route_width`, the write
        rule, the topology (the fixed-set arms carry a mask buffer), and turning routing on or off --
        so it is refused with the reason instead of being quietly reinitialised by a lenient load.
        `checkpoint_override_conflicts` is the checklist; the key-set comparison that follows is the
        backstop if that checklist is ever incomplete.
        """
        path = Path(path)
        stored = MixedLogicConfig(**json.loads(
            (path/'mixed_logic_config.json').read_text(encoding='utf-8')))
        conflicts = checkpoint_override_conflicts(stored, overrides)
        if conflicts:
            raise ValueError('cannot apply ' + ', '.join(sorted(overrides)) + ' to '
                f'{path.name}: ' + '; '.join(conflicts))
        settings = asdict(stored)
        settings.update(overrides)
        model = cls(MixedLogicConfig(**settings))
        state = torch.load(path/'mixed_logic_model.pt', map_location='cpu', weights_only=True)
        expected, found = set(model.state_dict()), set(state)
        if expected != found:
            missing, unexpected = sorted(expected - found), sorted(found - expected)
            raise ValueError(f'{path.name} does not carry the parameters this configuration needs '
                f'(missing {missing}, unexpected {unexpected}); overrides '
                f'{sorted(overrides)} changed the parameter set')
        model.load_state_dict(state)
        return model.eval()


class MixedProofAdapter:
    """Supplies the seven adapter hooks; the executor owns the loop and the accounting."""

    def __init__(self, model: MixedProofReasoner):
        self.model = model

    def state_key(self, state):
        # Full semantic state, so a repeated knowledge set under a different goal is not
        # silently merged, and the same knowledge reached twice is recognised.
        return state

    def control(self, session):
        model, state = self.model, session.workspace.state
        trace = session.trace
        trace.comparison_calls += 1
        head_input = model.control_features(state, session)[0]
        logits = model.gln.propagation_control(head_input)
        action = int(logits.argmax(-1)[0])
        return ControlDecision(PropagationAction(action), float(logits.softmax(-1)[0, action]),
                              CONTROL_NAMES[action])

    def retrieve(self, session):
        if session.workspace.remaining_index is None:
            return None
        context = session.context
        generator = None
        if context.random_routes:
            generator = torch.Generator()
            generator.set_state(context.generator_state)
        address = self.model.select_address(session.workspace.remaining_index,
            self.model._knowledge_vector(session.workspace.state), session.trace,
            random_routes=context.random_routes, generator=generator, session=session)
        if generator is not None:
            session.context = replace(context, generator_state=generator.get_state().clone())
        return address

    def validate_address(self, session, address):
        if not 0 <= address < len(session.context.nodes):
            raise ValueError('address must refer to a visible premise')
        leaf = self.model._leaf(session.workspace.remaining_index, address)
        if leaf.address != address or not leaf.active:
            raise ValueError('address has already been excluded in this workspace')

    def infer(self, session, address):
        """GLN decides satisfaction and the derived symbol from the channels it reads."""
        model, trace, state, context = self.model, session.trace, session.workspace.state, session.context
        node = context.nodes[address]  # the only information crossing from lookup into GLN
        coordinates, metadata = model.transition_inputs(state, node)
        output = model.gln(coordinates, metadata)
        trace.node_reads += 1
        trace.kernel_calls += 1
        applicable = bool(output.applicable_logits.argmax(-1)[0]) and not context.disable_gln
        derived = int(output.consequent_logits.argmax(-1)[0])
        trace.attempts.append(dict(round=trace.rounds-1, address=address, kind=node.kind,
            applicable=applicable, predicted=node.consequent if applicable else -1, derived=derived,
            active_node=session.workspace.predecessor))
        if not applicable:
            return self._reject(trace, state)
        if model.config.commit_predicted:
            # The network owns the transformation: the symbol it names is what enters the knowledge
            # set, and the rule's own consequent field is never consulted. Correctness is judged
            # afterwards by an outside checker, not by agreement with the node.
            if derived in state.known:
                return self._reject(trace, state)
            return PropagationProposal(True, Knowledge(frozenset(set(state.known) | {derived}),
                                                     state.goal))
        if derived != node.consequent:
            # A conclusion the premises do not support is not committed. This is a shape
            # check on the model's own output, not a symbolic solver: the model decides
            # whether anything follows, and a mismatch simply yields no progress.
            return self._reject(trace, state)
        if node.consequent in state.known:
            return self._reject(trace, state)
        return PropagationProposal(True, Knowledge(frozenset(set(state.known) | {node.consequent}),
                                                 state.goal))

    @staticmethod
    def _reject(trace, state):
        # Consecutive rejections are the only signal that nothing productive is left; the
        # executor resets nothing here, so the GLN sees its own track record.
        trace.rejected_streak += 1
        return PropagationProposal(False, state)

    def remove(self, session, index, address):
        return self.model._remove(index, address, session.trace)

    def commit(self, session, address, state):
        trace = session.trace
        trace.rejected_streak = 0
        node = session.context.nodes[address]
        node_id = len(session.context.nodes)+len(trace.derived)
        added = sorted(state.known - session.workspace.state.known)
        # Causal sources: the selected rule plus the nodes that established each antecedent.
        # Multi-source provenance is why AND cannot be recorded as a two-edge binary step.
        sources = [address] + [trace.origin[symbol] for symbol in node.antecedents
                              if symbol in trace.origin]
        for symbol in added:
            trace.origin.setdefault(symbol, node_id)
        trace.derived.append(dict(id=node_id, known=sorted(state.known), added=added,
            kind=node.kind, sources=sources, created_step=trace.rounds-1))
        return node_id
