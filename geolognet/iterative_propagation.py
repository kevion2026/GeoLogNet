"""Repeated GLN proof propagation with learned GLN halting and backtracking.

The Transformer still returns addresses ONLY. GLN produces intermediate facts,
compares its state with the goal, and chooses continue/proved/backtrack/unproved.
Python executes the chosen operation and enforces resource limits; it does not
calculate applicability, conclusions, goal equality or an entailment answer.
"""
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from torch import nn

from .proof_cooperation import (ProofConfig, ProofFact, ProofResult, ProofTrace,
                                 SparseProofReasoner)
from .propagation_framework import (ControlDecision, PropagationAction, PropagationBudget,
    PropagationProposal, PropagationSession, PropagationTrace, RecurrentPropagationFramework)

CONTINUE, PROVED, BACKTRACK, UNPROVED = (int(PropagationAction.CONTINUE), int(PropagationAction.FINISH),
                                      int(PropagationAction.BACKTRACK), int(PropagationAction.STOP))
CONTROL_NAMES = ('continue', 'proved', 'backtrack', 'not_proved')


@dataclass
class IterativeProofConfig(ProofConfig):
    max_reads: int = 64
    max_route_actions: int = 512
    max_rounds: int = 128
    max_stack: int = 32


class GLNPropagationControl(nn.Module):
    """Learned GLN control; receives GLN comparison and execution metadata.

    Metadata's first flag means no new work: lookup failure OR a repeated exact
    workspace ID. The cache supplies no logical conclusion. No Transformer hidden state, predicted branch, routing logits, gold proof,
    target labels, graph closure or externally computed match bit is accepted.
    """
    def __init__(self, width):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(6, width), nn.SiLU(), nn.Linear(width, 4))

    def forward(self, comparison_logits, metadata):
        if comparison_logits.ndim != 2 or comparison_logits.shape[-1] != 2:
            raise ValueError('control requires GLN comparison logits [batch,2]')
        if metadata.shape != (comparison_logits.shape[0], 4):
            raise ValueError('control metadata must be [batch,4]')
        return self.network(torch.cat((comparison_logits.softmax(-1), metadata), -1))


@dataclass
class IterativeProofTrace(ProofTrace, PropagationTrace):
    """Domain telemetry plus the common framework's execution counters."""


@dataclass(frozen=True)
class _ProofContext:
    facts: tuple
    query: ProofFact
    owner: int
    version: tuple
    random_routes: bool = False
    disable_gln: bool = False
    generator_state: object = None


class ProofPropagationAdapter:
    """Connect GLN inference and address-only retrieval to the common executor."""
    def __init__(self, model):
        self.model = model

    def state_key(self, state):
        return state.subject, state.object, state.relation

    def control(self, session):
        context, workspace = session.context, session.workspace
        logits = self.model.control_logits(workspace.state, context.query,
            session.lookup_failed or session.repeated_state, len(session.stack),
            session.trace.rounds, session.trace)
        action = int(logits.argmax(-1)[0])
        return ControlDecision(PropagationAction(action), float(logits.softmax(-1)[0, action]), CONTROL_NAMES[action])

    def retrieve(self, session):
        if session.workspace.remaining_index is None:
            return None
        context = session.context
        generator = None
        if context.random_routes:
            generator = torch.Generator()
            generator.set_state(context.generator_state)
        address = self.model.select_address(session.workspace.remaining_index,
            session.workspace.state.object, session.trace, random_routes=context.random_routes,
            generator=generator)
        if generator is not None:
            session.context = replace(context, generator_state=generator.get_state().clone())
        return address

    def validate_address(self, session, address):
        if not 0 <= address < len(session.context.facts):
            raise ValueError('address must refer to a visible fact')
        index = session.workspace.remaining_index
        while index is not None and index.children:
            index = index.children[0] if address < index.children[1].first else index.children[1]
        if index is None or index.address != address or not index.active:
            raise ValueError('address has already been excluded in this workspace')

    def remove(self, session, index, address):
        return self.model._remove(index, address, session.trace)

    def infer(self, session, address):
        context, trace, workspace = session.context, session.trace, session.workspace
        premise = context.facts[address]  # the only information crossing from lookup into GLN
        x, metadata = self.model.transition_inputs(workspace.state, premise, context.query.relation)
        output = self.model.gln(x, metadata)
        trace.fact_reads += 1
        trace.kernel_calls += 1
        accepted = bool(output.applicable_logits.argmax(-1)[0]) and not context.disable_gln
        trace.attempts.append(dict(round=trace.rounds-1, address=address, applicable=accepted,
                                   active_node=workspace.predecessor))
        state = ProofFact(int(output.subject_logits.argmax(-1)[0]),
                          int(output.object_logits.argmax(-1)[0]), context.query.relation) if accepted else None
        return PropagationProposal(accepted, state)

    def commit(self, session, address, state):
        trace = session.trace
        node_id = len(session.context.facts)+len(trace.derived)
        predecessor = session.workspace.predecessor
        trace.derived.append(dict(id=node_id, subject=state.subject, object=state.object,
            relation=state.relation, sources=([predecessor] if predecessor is not None else [])+[address],
            created_step=trace.rounds-1))
        return node_id


class IterativeProofReasoner(SparseProofReasoner):
    def __init__(self, config=None):
        super().__init__(config or IterativeProofConfig())
        if not isinstance(self.config, IterativeProofConfig):
            raise TypeError('iterative model requires IterativeProofConfig')
        # A GLN child module, not an action head on the Transformer.
        self.gln.propagation_control = GLNPropagationControl(self.config.gln_width)
        self.propagation_framework = RecurrentPropagationFramework()

    def control_logits(self, current, query, lookup_failed, depth, round_index, trace):
        features = torch.stack((self._identity(current.subject), self._identity(current.object),
                                self._identity(query.subject), self._identity(query.object)), -1)[None]
        comparison = self.gln.compare(features)
        trace.comparison_calls += 1
        metadata = comparison.new_tensor([[float(lookup_failed), float(depth > 0),
                                            depth/self.config.max_stack, round_index/self.config.max_rounds]])
        return self.gln.propagation_control(comparison, metadata)

    def _execution_version(self):
        return (tuple(sorted(asdict(self.config).items())),
                tuple((id(p), p._version, str(p.device), p.dtype) for p in self.parameters()))

    def _validate_session(self, session):
        if self.training:
            raise ValueError('reasoning requires eval mode')
        if not isinstance(session, PropagationSession) or not isinstance(session.context, _ProofContext):
            raise TypeError('session is not a GLN proof execution')
        if session.context.owner != id(self):
            raise ValueError('session belongs to a different model')
        if session.context.version != self._execution_version():
            raise ValueError('stale reasoning session: model parameters/configuration/device/dtype changed')

    @torch.inference_mode()
    def start_reasoning(self, facts, query, *, random_routes=False, disable_gln=False,
                        forced_addresses=None, generator=None, deduplicate_states=True):
        """Create a model-bound session; no conclusion is computed at construction."""
        if self.training:
            raise ValueError('reasoning requires eval mode')
        query.validate(self.config)
        facts = tuple(facts)
        for fact in facts:
            fact.validate(self.config)
        trace = IterativeProofTrace()
        index = self._build(facts, trace) if facts else None
        generator_state = None
        if random_routes:
            seed = int(torch.randint(2**31, (), generator=generator))
            generator_state = torch.Generator().manual_seed(seed).get_state().clone()
        context = _ProofContext(facts, query, id(self), self._execution_version(),
                                random_routes, disable_gln, generator_state)
        budget = PropagationBudget(self.config.max_reads, self.config.max_route_actions,
                                   self.config.max_rounds, self.config.max_stack)
        return self.propagation_framework.start(ProofPropagationAdapter(self),
            ProofFact(query.subject, query.subject, query.relation), index, context,
            budget=budget, trace=trace, deduplicate_states=deduplicate_states,
            diagnostic_addresses=forced_addresses)

    @torch.inference_mode()
    def advance_reasoning(self, session, rounds=1):
        """Advance shared-parameter propagation; a running session can be resumed/forked."""
        self._validate_session(session)
        return self.propagation_framework.advance(ProofPropagationAdapter(self), session, rounds)

    def reasoning_result(self, session):
        self._validate_session(session)
        if not session.done:
            raise ValueError('reasoning is still running; advance the session before requesting a result')
        status = {'completed':'proved', 'stopped':'not_proved'}.get(session.status, session.status)
        if status == 'proved' and session.context.disable_gln:
            status = 'not_proved'
        return ProofResult(status, session.workspace.state, session.trace)

    @torch.inference_mode()
    def run_reasoning(self, session):
        self.advance_reasoning(session, rounds=None)
        return self.reasoning_result(session)

    @torch.inference_mode()
    def reason(self, facts, query, *, random_routes=False, disable_gln=False,
               forced_addresses=None, generator=None, deduplicate_states=True):
        """Convenience API using the same foundation as stepped/pauseable execution."""
        session = self.start_reasoning(facts, query, random_routes=random_routes,
            disable_gln=disable_gln, forced_addresses=forced_addresses, generator=generator,
            deduplicate_states=deduplicate_states)
        return self.run_reasoning(session)

    @classmethod
    def from_step_model(cls, model, **budget_changes):
        """Explicit migration: copy trained inference/routing; new GLN control is untrained."""
        values = asdict(model.config)
        for name in ('max_reads', 'max_route_actions'):
            values.pop(name)
        values.update(budget_changes)
        result = cls(IterativeProofConfig(**values))
        missing, unexpected = result.gln.load_state_dict(model.gln.state_dict(), strict=False)
        if unexpected or any(not name.startswith('propagation_control.') for name in missing):
            raise ValueError('incompatible step model')
        result.router.load_state_dict(model.router.state_dict())
        return result

    def save_pretrained(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path/'iterative_proof_config.json').write_text(json.dumps(asdict(self.config), indent=2)+'\n')
        torch.save(self.state_dict(), path/'iterative_proof_model.pt')

    @classmethod
    def from_pretrained(cls, path):
        path = Path(path)
        model = cls(IterativeProofConfig(**json.loads((path/'iterative_proof_config.json').read_text())))
        model.load_state_dict(torch.load(path/'iterative_proof_model.pt', map_location='cpu', weights_only=True))
        return model.eval()
