"""Domain-independent execution foundation for recurrent sparse propagation.

This module knows nothing about equality, tokens, neural layers or entailment.
A GLN adapter supplies control decisions and state transitions; a routing adapter
may supply only integer addresses. The framework executes, counts and suspends
those operations. It NEVER computes a domain conclusion or supplies a fallback
policy when a learned control decision is wrong.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Hashable, Optional, Protocol


class PropagationAction(IntEnum):
    CONTINUE = 0
    FINISH = 1
    BACKTRACK = 2
    STOP = 3


@dataclass(frozen=True)
class PropagationBudget:
    max_reads: int = 64
    max_route_actions: int = 512
    max_rounds: int = 128
    max_stack: int = 32

    def __post_init__(self):
        for name in ('max_reads', 'max_route_actions', 'max_rounds', 'max_stack'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')


@dataclass(frozen=True)
class ControlDecision:
    action: PropagationAction
    confidence: float
    label: Optional[str] = None

    def __post_init__(self):
        if isinstance(self.action, bool):
            raise ValueError('control action must be a PropagationAction')
        object.__setattr__(self, 'action', PropagationAction(self.action))
        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError('control confidence must be finite and in [0,1]')
        if self.label is not None and not isinstance(self.label, str):
            raise TypeError('control label must be a string or None')


@dataclass(frozen=True)
class PropagationProposal:
    accepted: bool
    state: Any = None

    def __post_init__(self):
        if type(self.accepted) is not bool:
            raise TypeError('proposal.accepted must be a bool, not a routing payload')


@dataclass(frozen=True)
class PropagationWorkspace:
    state: Any
    predecessor: Optional[int]
    path_index: Any
    remaining_index: Any


@dataclass
class PropagationTrace:
    reads: int = 0
    route_actions: int = 0
    route_exhausted: bool = False
    rounds: int = 0
    control_calls: int = 0
    backtracks: int = 0
    peak_stack_depth: int = 0
    read_budget_exhausted: bool = False
    round_budget_exhausted: bool = False
    stack_budget_exhausted: bool = False
    controls: list = field(default_factory=list)
    final_node: Optional[int] = None
    duplicate_states: int = 0
    refused_backtracks: int = 0


@dataclass
class PropagationSession:
    """One execution, resumable between rounds without changing its lifetime budget.

    States, indexes and context must be immutable/persistent. fork() shares these
    objects while copying the stack, seen-ID set and telemetry. This is an in-memory
    execution snapshot; model adapters are responsible for checking weight versions.
    """
    budget: PropagationBudget
    workspace: PropagationWorkspace
    context: Any
    trace: PropagationTrace
    stack: list = field(default_factory=list)
    seen_states: set = field(default_factory=set)
    lookup_failed: bool = False
    repeated_state: bool = False
    deduplicate_states: bool = True
    diagnostic_addresses: Optional[tuple] = None
    address_cursor: int = 0
    status: str = 'running'

    @property
    def done(self):
        return self.status != 'running'

    def fork(self):
        return PropagationSession(self.budget, self.workspace, self.context, copy.deepcopy(self.trace),
            list(self.stack), set(self.seen_states), self.lookup_failed, self.repeated_state,
            self.deduplicate_states, self.diagnostic_addresses, self.address_cursor, self.status)

    def charge_route(self, actions=1):
        """Reserve routing work BEFORE opening descriptors; False means do not read."""
        if type(actions) is not int or actions < 1:
            raise ValueError('route charge must be a positive integer')
        if self.trace.route_actions+actions > self.budget.max_route_actions:
            self.trace.route_exhausted = True
            return False
        self.trace.route_actions += actions
        return True


class PropagationAdapter(Protocol):
    """Adapter contract. All state keys and indexes must describe the full domain state.

    retrieve charges trace.route_actions before opening each branch and respects
    session.budget.max_route_actions. It may return only an integer address/None.
    infer is the GLN computation path and never receives routing hidden vectors.
    commit appends an immutable, causally sourced node and returns its integer ID.
    """
    def control(self, session: PropagationSession) -> ControlDecision: ...
    def retrieve(self, session: PropagationSession) -> Optional[int]: ...
    def validate_address(self, session: PropagationSession, address: int) -> None: ...
    def infer(self, session: PropagationSession, address: int) -> PropagationProposal: ...
    def remove(self, session: PropagationSession, index: Any, address: int) -> Any: ...
    def commit(self, session: PropagationSession, address: int, state: Any) -> int: ...
    def state_key(self, state: Any) -> Hashable: ...


class RecurrentPropagationFramework:
    """One shared execution loop for every compatible GLN domain adapter."""

    def step(self, adapter: PropagationAdapter, session: PropagationSession):
        return self.advance(adapter, session, rounds=1)

    def run(self, adapter: PropagationAdapter, session: PropagationSession):
        return self.advance(adapter, session, rounds=None)

    def start(self, adapter: PropagationAdapter, state, index, context=None, *,
              budget=None, trace=None, deduplicate_states=True, diagnostic_addresses=None):
        budget = PropagationBudget() if budget is None else budget
        if not isinstance(budget, PropagationBudget):
            raise TypeError('budget must be PropagationBudget')
        if type(deduplicate_states) is not bool:
            raise TypeError('deduplicate_states must be a bool')
        trace = trace if trace is not None else PropagationTrace()
        workspace = PropagationWorkspace(state, None, index, index)
        return PropagationSession(budget, workspace, context, trace,
            seen_states={adapter.state_key(state)}, deduplicate_states=deduplicate_states,
            diagnostic_addresses=tuple(diagnostic_addresses) if diagnostic_addresses is not None else None)

    @staticmethod
    def _finish(session, status):
        session.status = status
        session.trace.final_node = session.workspace.predecessor
        return session

    def advance(self, adapter: PropagationAdapter, session: PropagationSession, rounds=None):
        """Execute up to rounds more rounds, or run to a terminal state if None.

        Reaching this call's round allowance leaves status=running. Lifetime budget
        exhaustion is a distinct terminal result and never becomes a domain answer.
        """
        if rounds is not None and (type(rounds) is not int or rounds < 1):
            raise ValueError('rounds must be None or a positive integer')
        if not isinstance(session, PropagationSession):
            raise TypeError('advance requires a PropagationSession')
        advanced = 0
        while not session.done and (rounds is None or advanced < rounds):
            trace, budget = session.trace, session.budget
            if trace.rounds >= budget.max_rounds:
                trace.round_budget_exhausted = True
                return self._finish(session, 'budget_exhausted')
            decision = adapter.control(session)
            if not isinstance(decision, ControlDecision):
                raise TypeError('control must return ControlDecision')
            round_index = trace.rounds
            trace.rounds += 1
            trace.control_calls += 1
            advanced += 1
            trace.controls.append(dict(round=round_index,
                action=decision.label or decision.action.name.lower(), confidence=decision.confidence,
                depth=len(session.stack), lookup_failed=session.lookup_failed,
                repeated_state=session.repeated_state, active_node=session.workspace.predecessor))
            if decision.action == PropagationAction.FINISH:
                return self._finish(session, 'completed')
            if decision.action == PropagationAction.STOP:
                return self._finish(session, 'stopped')
            if decision.action == PropagationAction.BACKTRACK:
                if not session.stack:
                    # There is no state to go back to, so the learned policy asked for a move this
                    # executor cannot make. That refusal used to end the run as ``control_error``,
                    # which threw away an answer the run was able to give: an exhausted search is
                    # ``not_proved``, the same status an explicit STOP produces. The illegal move
                    # is counted instead of performed, so a nonzero ``refused_backtracks`` still
                    # says the policy is wrong about this state rather than hiding it as a stop.
                    trace.refused_backtracks += 1
                    return self._finish(session, 'stopped')
                session.workspace = session.stack.pop()
                trace.backtracks += 1
                session.lookup_failed = session.repeated_state = False
                continue

            if trace.reads >= budget.max_reads:
                trace.read_budget_exhausted = True
                return self._finish(session, 'budget_exhausted')
            if trace.route_actions > budget.max_route_actions:
                trace.route_exhausted = True
                return self._finish(session, 'budget_exhausted')
            if session.diagnostic_addresses is not None:
                position = session.address_cursor
                address = session.diagnostic_addresses[position] if position < len(session.diagnostic_addresses) else None
                session.address_cursor += 1
            else:
                address = adapter.retrieve(session)
            if trace.route_exhausted or trace.route_actions > budget.max_route_actions:
                trace.route_exhausted = True
                return self._finish(session, 'budget_exhausted')
            if address is None:
                session.lookup_failed = True
                continue
            if type(address) is not int:
                raise TypeError('routing may return only an integer address or None')
            adapter.validate_address(session, address)
            remaining = adapter.remove(session, session.workspace.remaining_index, address)
            trace.reads += 1
            proposal = adapter.infer(session, address)
            if not isinstance(proposal, PropagationProposal):
                raise TypeError('GLN inference must return PropagationProposal')
            workspace = session.workspace
            parent = PropagationWorkspace(workspace.state, workspace.predecessor, workspace.path_index, remaining)
            if not proposal.accepted:
                session.workspace = parent
                session.lookup_failed = False
                continue
            if len(session.stack) >= budget.max_stack:
                trace.stack_budget_exhausted = True
                return self._finish(session, 'budget_exhausted')
            node_id = adapter.commit(session, address, proposal.state)
            if type(node_id) is not int:
                raise TypeError('committed node must have an integer ID')
            child_index = adapter.remove(session, workspace.path_index, address)
            session.stack.append(parent)
            trace.peak_stack_depth = max(trace.peak_stack_depth, len(session.stack))
            session.workspace = PropagationWorkspace(proposal.state, node_id, child_index, child_index)
            key = adapter.state_key(proposal.state)
            session.repeated_state = session.deduplicate_states and key in session.seen_states
            trace.duplicate_states += int(session.repeated_state)
            session.seen_states.add(key)
            session.lookup_failed = False
        if not session.done and session.trace.rounds >= session.budget.max_rounds:
            session.trace.round_budget_exhausted = True
            self._finish(session, 'budget_exhausted')
        return session
