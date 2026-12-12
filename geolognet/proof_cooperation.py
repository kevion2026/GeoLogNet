"""Structured neural proof execution with an address-only Transformer.

This is a formal-domain GLN variant, not the token LM's existing weights. Facts
are complete (subject, relation, object) nodes. The only router -> GLN interface
is an integer node address. No router hidden vector, weight, endpoint, relation
direction, proof verdict or predicted conclusion enters the neural proof kernel.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ProofConfig:
    symbols: int = 26
    gln_width: int = 32
    message_rounds: int = 2
    router_width: int = 8
    router_heads: int = 2
    router_layers: int = 1
    max_reads: int = 12
    max_route_actions: int = 96

    def __post_init__(self):
        for name, value in asdict(self).items():
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if self.router_width % self.router_heads:
            raise ValueError('router_width must divide across router_heads')


@dataclass(frozen=True)
class ProofFact:
    subject: int
    object: int
    relation: int = 0  # 0: symmetric equality; 1: directed reachability

    def validate(self, config):
        if (type(self.subject) is not int or type(self.object) is not int or
                not 0 <= self.subject < config.symbols or not 0 <= self.object < config.symbols or
                type(self.relation) is not int or self.relation not in (0, 1)):
            raise ValueError('fact requires in-range symbols and relation 0 or 1')


@dataclass
class KernelOutput:
    subject_logits: torch.Tensor
    object_logits: torch.Tensor
    applicable_logits: torch.Tensor


class GLNProofKernel(nn.Module):
    """Fixed-aggregation neural messages + recurrent updates. NO attention.

    Symbol coordinates share weights, making renaming equivariance explicit.
    This is an inductive prior, not evidence that abstract identity was learned
    from an unrestricted text vocabulary. No Python variable-match rule computes
    the conclusion or whether a directed premise is applicable.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        w = config.gln_width
        self.message = nn.Sequential(nn.Linear(4, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU())
        self.context = nn.Sequential(nn.Linear(w+5, w), nn.SiLU(), nn.Linear(w, w))
        self.update = nn.GRUCell(2*w, w)
        self.subject_head = nn.Linear(w, 1)
        self.object_head = nn.Linear(w, 1)
        self.applicable_head = nn.Sequential(nn.Linear(w+5, w), nn.SiLU(), nn.Linear(w, 2))
        # A separate GLN comparison head decides whether its own conclusion
        # establishes the original query. The router never receives that target.
        self.compare_message = nn.Sequential(nn.Linear(4, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU())
        self.compare_head = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 2))

    def forward(self, coordinates, metadata):
        """[B,S,4]=(current.subject,current.object,read.subject,read.object).

        metadata=[task_EQ,task_DIR,read_EQ,read_DIR,read_available]. No target
        answer or final query object is accepted by this transition interface.
        """
        if coordinates.ndim != 3 or coordinates.shape[1:] != (self.config.symbols, 4):
            raise ValueError('coordinates must have shape [batch,symbols,4]')
        if metadata.shape != (coordinates.shape[0], 5):
            raise ValueError('metadata must have shape [batch,5]')
        messages = self.message(coordinates)
        degree_scale = math.sqrt(self.config.symbols)
        context = self.context(torch.cat((messages.sum(1)/degree_scale, metadata), -1))
        hidden = messages
        for _ in range(self.config.message_rounds):
            inputs = torch.cat((messages, context[:, None].expand_as(messages)), -1)
            hidden = self.update(inputs.flatten(0, 1), hidden.flatten(0, 1)).reshape_as(messages)
        summary = hidden.sum(1)/degree_scale
        return KernelOutput(self.subject_head(hidden).squeeze(-1), self.object_head(hidden).squeeze(-1),
                            self.applicable_head(torch.cat((summary, metadata), -1)))

    def compare(self, coordinates):
        """Compare a GLN-derived ordered relation with a query; no router state."""
        if coordinates.ndim != 3 or coordinates.shape[1:] != (self.config.symbols, 4):
            raise ValueError('comparison coordinates must be [batch,symbols,4]')
        message = self.compare_message(coordinates)
        return self.compare_head(message.sum(1)/math.sqrt(self.config.symbols))


class AddressOnlyTransformer(nn.Module):
    """Returns logits for left/right/no-address on two local subtree descriptors.

    It sees only symbol incidence counts, not subject/object order, relation
    type, proof target, GLN hidden states or a variable output head. A fixed
    S-coordinate input is independent of the number of stored fact nodes.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        w = config.router_width
        self.input = nn.Linear(3, w)
        layer = nn.TransformerEncoderLayer(w, config.router_heads, 2*w, dropout=0.,
            activation='gelu', batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, config.router_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(w)
        self.address_action = nn.Linear(w, 3)

    def forward(self, coordinates):
        if coordinates.ndim != 3 or coordinates.shape[1:] != (self.config.symbols, 3):
            raise ValueError('router must receive only [batch,symbols,3] local address features')
        hidden = self.transformer(self.input(coordinates))
        return self.address_action(self.norm(hidden).mean(1))


@dataclass(frozen=True)
class _IndexNode:
    descriptor: torch.Tensor
    first: int
    address: int = -1
    children: tuple = ()
    active: int = 0


@dataclass
class ProofTrace:
    route_actions: int = 0
    descriptor_reads: int = 0
    fact_reads: int = 0
    kernel_calls: int = 0
    comparison_calls: int = 0
    router_attention_pairs: int = 0
    index_nodes_built: int = 0
    index_facts_encoded: int = 0
    index_nodes_updated: int = 0
    derived: list = field(default_factory=list)
    attempts: list = field(default_factory=list)
    route_exhausted: bool = False
    read_budget_exhausted: bool = False


@dataclass
class ProofResult:
    status: str  # proved / not_proved / budget_exhausted; not_proved != certified false
    conclusion: ProofFact
    trace: ProofTrace


class SparseProofReasoner(nn.Module):
    """Address Transformer + independently supervised GLN proof transitions."""
    def __init__(self, config=None):
        super().__init__()
        self.config = config or ProofConfig()
        self.gln = GLNProofKernel(self.config)
        self.router = AddressOnlyTransformer(self.config)

    def _identity(self, value):
        return F.one_hot(torch.tensor(value, device=next(self.parameters()).device), self.config.symbols).to(next(self.parameters()).dtype)

    def transition_inputs(self, current, premise, relation):
        left, right = self._identity(current.subject), self._identity(current.object)
        zero = torch.zeros_like(left)
        x = torch.stack((left, right, self._identity(premise.subject) if premise else zero,
                         self._identity(premise.object) if premise else zero), -1)[None]
        metadata = x.new_tensor([[float(relation == 0), float(relation == 1),
                                float(premise is not None and premise.relation == 0),
                                float(premise is not None and premise.relation == 1), float(premise is not None)]])
        return x, metadata

    def _build(self, facts, trace, start=0, end=None):
        end = len(facts) if end is None else end
        trace.index_nodes_built += 1
        if end-start == 1:
            trace.index_facts_encoded += 1
            f = facts[start]
            return _IndexNode(self._identity(f.subject)+self._identity(f.object), start, address=start, active=1)
        middle = (start+end)//2
        left = self._build(facts, trace, start, middle)
        right = self._build(facts, trace, middle, end)
        return _IndexNode(left.descriptor+right.descriptor, start, children=(left, right), active=left.active+right.active)

    def _remove(self, tree, address, trace):
        trace.index_nodes_updated += 1
        if not tree.children:
            return _IndexNode(torch.zeros_like(tree.descriptor), tree.first, address=tree.address)
        left, right = tree.children
        if address < right.first:
            left = self._remove(left, address, trace)
        else:
            right = self._remove(right, address, trace)
        return _IndexNode(left.descriptor+right.descriptor, tree.first, children=(left, right), active=left.active+right.active)

    def select_address(self, tree, frontier, trace, *, random_routes=False, generator=None):
        """No target/direction/answer argument; the result is only an address."""
        while tree.children:
            if trace.route_actions >= self.config.max_route_actions:
                trace.route_exhausted = True
                return None
            left, right = tree.children
            features = torch.stack((self._identity(frontier), left.descriptor, right.descriptor), -1)[None]
            trace.descriptor_reads += 2
            trace.route_actions += 1
            if random_routes:
                action = int(torch.randint(2, (), generator=generator))
            else:
                action = int(self.router(features).argmax(-1)[0])
                trace.router_attention_pairs += self.config.symbols**2*self.config.router_heads*self.config.router_layers
            if action == 2:
                return None
            tree = tree.children[action]
        # A dead leaf is not opened as a fact; any match decision remains learned.
        if not tree.active:
            return None
        return tree.address

    def _matches(self, current, query, trace):
        features = torch.stack((self._identity(current.subject), self._identity(current.object),
                                self._identity(query.subject), self._identity(query.object)), -1)[None]
        trace.comparison_calls += 1
        return bool(self.gln.compare(features).argmax(-1)[0])

    @torch.inference_mode()
    def reason(self, facts, query, *, random_routes=False, disable_gln=False,
               forced_addresses=None, generator=None):
        """Inference accepts facts/query only; teacher addresses are explicit diagnostics.

        not_proved records an unsuccessful learned search, NEVER a certificate of
        non-entailment. Cycles/ambiguous branches can require backtracking not yet
        provided by this single-workspace reference implementation.
        """
        if self.training:
            raise ValueError('reason requires eval mode')
        query.validate(self.config)
        for f in facts:
            f.validate(self.config)
        trace = ProofTrace()
        # Initial goal workspace, not a learned proof node or accepted conclusion.
        current = ProofFact(query.subject, query.subject, query.relation)
        # Zero-hop reflexive queries are accepted only by GLN's learned comparison,
        # never by a Python symbol-equality rule or a Transformer decision.
        if not disable_gln and self._matches(current, query, trace):
            return ProofResult('proved', current, trace)
        if not facts:
            return ProofResult('not_proved', current, trace)
        tree = self._build(facts, trace)
        consumed = set()
        addresses = iter(forced_addresses) if forced_addresses is not None else None
        predecessor = None
        for step in range(self.config.max_reads):
            if addresses is not None:
                address = next(addresses, None)
                if address is not None and (type(address) is not int or not 0 <= address < len(facts) or address in consumed):
                    raise ValueError('diagnostic addresses must be distinct visible fact addresses')
            else:
                address = self.select_address(tree, current.object, trace, random_routes=random_routes, generator=generator)
            if address is None:
                return ProofResult('budget_exhausted' if trace.route_exhausted else 'not_proved', current, trace)
            consumed.add(address)
            trace.fact_reads += 1
            premise = facts[address]  # the ONLY data passed from routing to GLN
            x, metadata = self.transition_inputs(current, premise, query.relation)
            prediction = self.gln(x, metadata)
            trace.kernel_calls += 1
            applicable = bool(prediction.applicable_logits.argmax(-1)[0]) and not disable_gln
            trace.attempts.append(dict(address=address, applicable=applicable))
            tree = self._remove(tree, address, trace)
            if not applicable:
                continue
            current = ProofFact(int(prediction.subject_logits.argmax(-1)[0]),
                                int(prediction.object_logits.argmax(-1)[0]), query.relation)
            node_id = len(facts)+len(trace.derived)
            trace.derived.append(dict(id=node_id, subject=current.subject, object=current.object,
                relation=current.relation, sources=([predecessor] if predecessor is not None else [])+[address],
                created_step=step))
            predecessor = node_id
            if self._matches(current, query, trace):
                return ProofResult('proved', current, trace)
        trace.read_budget_exhausted = True
        return ProofResult('budget_exhausted', current, trace)

    def save_pretrained(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path/'proof_config.json').write_text(json.dumps(asdict(self.config), indent=2)+'\n')
        torch.save(self.state_dict(), path/'proof_model.pt')

    @classmethod
    def from_pretrained(cls, path):
        path = Path(path)
        model = cls(ProofConfig(**json.loads((path/'proof_config.json').read_text())))
        model.load_state_dict(torch.load(path/'proof_model.pt', map_location='cpu', weights_only=True))
        return model.eval()
