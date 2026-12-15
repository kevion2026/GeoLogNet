"""Unbounded-in-principle proof depth for the mixed-logic reasoner, via a lemma ledger.

Why depth needs memory rather than a bigger budget
--------------------------------------------------
One ``MixedProofReasoner.run_reasoning`` call cannot reason arbitrarily deep, and raising
``max_reads``/``max_rounds`` does not fix it: the state is a set of symbols drawn from the
checkpoint's ``config.symbols`` letters (26 by default) and knowledge only grows, so a single forward
chain is capped near that many steps. The budget only decides how long a run wanders before it stops;
the ceiling is the symbol table.

So this module does what chain-of-thought does for a language model: each execution round handles a
slice of the job and carries its result forward. ``DeepMixedProver`` repeatedly asks the trained
reasoner for **one segment** -- a sub-problem shaped exactly like the 1-8 hop chains the network was
trained on -- and writes each segment's conclusions into a :class:`LemmaLedger`. The next segment
reads them back as premises. Depth is then bounded by how many lemmas the memory block holds
(``capacity``, 8192 slots by default) and by wall-clock, not by the symbol table: a 64-hop chain over
129 distinct symbols is 8 segments of 8 hops, and the same code path would handle 640 hops if you were
willing to wait. That is the "theoretical" part -- unbounded in construction, finite in practice.

Nothing here retrains or touches the network. Two extra properties are worth naming:

* **Soundness is not delegated to the model.** Each lemma stores the rule and premises it was
  justified by, and :func:`verify_certificate` re-derives the goal with a plain symbolic closure. The
  neural verdict is a proposal; ``DeepProof.proved`` is true only when the verifier agrees. This closes
  the "trace is auditable but never verified" caveat in ``docs/mixed-logic-20261212.md``.
* **Symbols are rebound per segment.** The deep problem uses arbitrary integer ids; each segment
  projects the symbols it touches onto letters, so the network never has to represent an id outside its
  table, while the ledger keeps ``symbol 74`` in one segment the same fact as ``symbol 74`` in the next.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .configuration_geolognet import SparseGraphConfig
from .memory import HierarchicalMemory
from .mixed_logic import AND_RULE, ATOM, OR_RULE, LogicNode, MixedProofReasoner

__all__ = ['MixedMemoryConfig', 'Lemma', 'SegmentReport', 'DeepProof', 'LemmaLedger',
    'DeepMixedProver', 'verify_certificate', 'chain_problem']

DEEP_STATUSES = ('proved', 'already_given', 'segment_failed', 'too_wide', 'no_progress',
    'depth_limit', 'memory_full')


@dataclass(frozen=True)
class MixedMemoryConfig:
    """Knobs of the deep prover. ``max_depth`` is the only ceiling, and 0 means none."""

    #: derivations one segment must complete; the network was trained on 1-8 hop chains
    segment_hops: int = 8
    #: cap on certified lemmas; 0 leaves depth bounded only by ``capacity`` and time
    max_depth: int = 0
    #: lemma slots in the backing memory block (one leaf commit plus relation edges each)
    capacity: int = 8192
    #: letters a segment may occupy; cannot exceed the checkpoint's symbol table
    segment_letters: int = 26

    def __post_init__(self):
        for name in ('segment_hops', 'max_depth', 'capacity', 'segment_letters'):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f'{name} must be an int, got {value!r}')
        if self.segment_hops < 1:
            raise ValueError('segment_hops must be at least 1')
        if self.max_depth < 0:
            raise ValueError('max_depth must be 0 (unbounded) or positive')
        if self.capacity < 1:
            raise ValueError('capacity must be positive')
        if self.segment_letters < 2:
            raise ValueError('segment_letters must be at least 2')

    def theoretical_depth(self) -> int:
        """Certified derivations this configuration can reach: segments memory can hold."""
        return self.segment_hops * (self.capacity if not self.max_depth
            else min(self.max_depth, self.capacity))


@dataclass(frozen=True)
class Lemma:
    """One certified intermediate conclusion, with the exact rule and premises behind it."""

    symbol: int
    kind: int
    premises: Tuple[int, int]
    rule_id: int
    segment: int
    position: int
    reads: int = 0
    rounds: int = 0

    def describe(self) -> str:
        operator = {AND_RULE: '&', OR_RULE: '|'}.get(self.kind, '?')
        return f'{self.premises[0]}{operator}{self.premises[1]}>{self.symbol}'


@dataclass
class SegmentReport:
    """What one call into the trained reasoner did, in the counters that document cost."""

    index: int
    target: int
    rules: Tuple[int, ...]
    depth: int
    nodes: int
    letters: int
    status: str
    reads: int
    route_actions: int
    descriptor_reads: int
    rounds: int
    backtracks: int
    rejections: int
    kernel_calls: int
    control_calls: int
    peak_stack: int
    known: Tuple[int, ...]


@dataclass
class DeepProof:
    """The verdict, the segments that produced it, and the certificate they rest on."""

    status: str
    goal: int
    segments: List[SegmentReport] = field(default_factory=list)
    lemmas: List[Lemma] = field(default_factory=list)
    verified: bool = False
    failures: List[str] = field(default_factory=list)
    memory_stats: Dict[str, int] = field(default_factory=dict)

    @property
    def certified(self) -> int:
        return len(self.lemmas)

    @property
    def proved(self) -> bool:
        """True only when the model finished *and* the symbolic verifier agrees."""
        return self.status == 'proved' and self.verified

    @property
    def cost(self) -> Dict[str, int]:
        return {key: sum(getattr(row, key) for row in self.segments)
            for key in ('reads', 'route_actions', 'descriptor_reads', 'rounds', 'backtracks',
                'rejections', 'kernel_calls', 'control_calls')}

    def as_dict(self) -> Dict[str, object]:
        return dict(status=self.status, goal=self.goal, certified=self.certified,
            verified=self.verified, proved=self.proved, failures=list(self.failures),
            cost=self.cost, memory=dict(self.memory_stats),
            segments=[dict(vars(row), rules=list(row.rules), known=list(row.known))
                for row in self.segments],
            lemmas=[dict(symbol=row.symbol, kind=row.kind, premises=list(row.premises),
                rule_id=row.rule_id, segment=row.segment, reads=row.reads, rounds=row.rounds,
                justification=row.describe()) for row in self.lemmas])


class LemmaLedger:
    """Memory-block store of certified lemmas, on the project's hierarchical memory.

    Each lemma is written twice: as committed leaf tokens (so the store's hierarchy and eviction apply
    to a proof as it grows) and as a ``proved_by`` relation edge, which is versioned -- a superseded
    fact is closed rather than deleted, so :meth:`justification` can still answer "what was certified
    at position p" after later segments have run.
    """

    def __init__(self, config: MixedMemoryConfig = MixedMemoryConfig(),
            memory: Optional[HierarchicalMemory] = None):
        self.config = config
        self.memory = memory or HierarchicalMemory(SparseGraphConfig(), capacity=config.capacity)
        self.lemmas: Dict[int, Lemma] = {}
        self.edges: List[object] = []
        # Completed segments, counted across every run that shares this ledger, so segment numbers stay
        # unique when a proof is extended later. Insertion order of ``lemmas`` is already the global
        # certification order, which is what the verifier has to walk.
        self.segments = 0

    @property
    def proven(self) -> Set[int]:
        return set(self.lemmas)

    @property
    def position(self) -> int:
        """Latest position the store has reached, the clock :meth:`justification` queries by."""
        return max(self.memory.next_position - 1, 0)

    def record(self, lemma: Lemma) -> Lemma:
        if lemma.symbol in self.lemmas:
            return self.lemmas[lemma.symbol]
        if len(self.lemmas) >= self.memory.capacity:
            raise MemoryError(f'lemma ledger reached capacity {self.memory.capacity}')
        # Each token advances the store's own clock, which must increase monotonically; that is the
        # session time a proof wants anyway, since a lemma certified earlier stays visible at every
        # later position. The relation edge is stamped with the span's start so it and the tokens
        # commit to the same moment.
        start = self.memory.next_position
        for token in (lemma.kind, lemma.premises[0], lemma.premises[1], lemma.symbol,
                lemma.rule_id, lemma.segment):
            self.memory.add(int(token))
        committed = self.memory.commit()
        self.edges.append(self.memory.add_relation(f'lemma:{lemma.symbol}', 'proved_by',
            lemma.describe(), start, node_id=-1 if committed is None else committed))
        self.lemmas[lemma.symbol] = replace(lemma, position=start)
        return self.lemmas[lemma.symbol]

    def justification(self, symbol: int, position: Optional[int] = None) -> List[str]:
        position = self.position if position is None else position
        return [edge.obj for edge in self.memory.relations_at(position)
            if edge.subject == f'lemma:{symbol}']

    def stats(self) -> Dict[str, int]:
        value = dict(self.memory.stats())
        value.update(lemmas=len(self.lemmas), edges=len(self.edges), position=self.position)
        return value


def rule_fingerprint(rule: Sequence[int]) -> Tuple[int, ...]:
    return tuple(int(value) for value in rule)


def verify_certificate(atoms: Set[int], rules: List[Tuple[int, int, int, int]],
        lemmas: Sequence[Lemma], goal: int) -> bool:
    """Re-derive ``goal`` from the certificate with a plain closure, trusting no neural output.

    Accepted only when every recorded lemma cites a rule that really is in the problem, with premises
    available when it was recorded, and the goal ends up derivable.
    """
    available = {int(value) for value in atoms}
    for lemma in lemmas:
        if not 0 <= lemma.rule_id < len(rules):
            return False
        if rule_fingerprint((lemma.kind, *lemma.premises, lemma.symbol)) != rule_fingerprint(
                rules[lemma.rule_id]):
            return False
        if not all(int(premise) in available for premise in lemma.premises):
            return False
        available.add(int(lemma.symbol))
    return int(goal) in available


def chain_problem(hops: int, *, kind: int = AND_RULE) -> Tuple[List[int], List[Tuple[int, int, int, int]], int]:
    """A ``hops``-deep chain over arbitrary ids: ``0`` given, each step consumes one fresh side atom.

    Touches ``2 * hops + 1`` symbols, so past 12 hops the problem no longer fits in one 26-letter
    segment -- the ceiling this module exists to get around.
    """
    if hops < 1:
        raise ValueError('hops must be positive')
    if kind not in (AND_RULE, OR_RULE):
        raise ValueError('chain kind must be AND_RULE or OR_RULE')
    atoms, rules = [0], []
    for step in range(hops):
        side, conclusion = 2 * step + 2, 2 * step + 3
        atoms.append(side)
        rules.append((kind, conclusion - 2 if step else 0, side, conclusion))
    return atoms, rules, rules[-1][3]


class DeepMixedProver:
    """Runs the trained reasoner segment after segment, carrying certified facts in memory.

    The network itself is untouched: every call sees an ordinary ``LogicNode`` tuple over letters and
    never represents a symbol outside its table. The loop plus the ledger is what makes depth additive
    across rounds instead of bounded inside one.
    """

    def __init__(self, model: MixedProofReasoner, config: MixedMemoryConfig = MixedMemoryConfig()):
        if not isinstance(model, MixedProofReasoner):
            raise ValueError('DeepMixedProver drives a MixedProofReasoner')
        self.model = model.eval()
        self.config = config
        if config.segment_letters > model.config.symbols:
            raise ValueError(f'segment_letters {config.segment_letters} exceeds the checkpoint '
                f'symbol table {model.config.symbols}')

    def plan(self, atoms: Set[int], rules: List[Tuple[int, int, int, int]], goal: int,
            proven: Set[int]) -> Optional[List[int]]:
        """Rule indices the goal depends on, in dependency order; ``None`` if it cannot be closed.

        Only rules reachable *from* the goal are considered, so unrelated premises cost nothing; a
        premise nobody supplies (not given, not producible) makes the plan impossible.
        """
        by_conclusion: Dict[int, int] = {}
        for index, rule in enumerate(rules):
            by_conclusion.setdefault(rule[3], index)
        available = atoms | proven
        needed: List[int] = []
        seen_rules: Set[int] = set()
        seen_symbols, pending = {goal}, [goal]
        while pending:
            symbol = pending.pop()
            if symbol in available:
                continue  # in hand (given or a stored lemma), so its producers are not needed
            index = by_conclusion.get(symbol)
            if index is None:
                return None
            if index in seen_rules:
                continue
            seen_rules.add(index)
            needed.append(index)
            for premise in rules[index][1:3]:
                if premise not in seen_symbols:
                    seen_symbols.add(premise)
                    pending.append(premise)
        ordered, ready, remaining = [], set(available), list(reversed(needed))
        while remaining:
            picked = next((position for position, index in enumerate(remaining)
                if all(premise in ready for premise in rules[index][1:3])), None)
            if picked is None:
                return None
            index = remaining.pop(picked)
            ordered.append(index)
            ready.add(rules[index][3])
        return ordered

    def segment_nodes(self, rules: List[Tuple[int, int, int, int]], batch: List[int],
            available: Set[int]) -> Tuple[List[LogicNode], Dict[int, int], int]:
        """Project one slice of the plan onto letters: atoms for what is in hand, then the rules."""
        chain = [rules[index] for index in batch]
        touched = {symbol for rule in chain for symbol in rule[1:]}
        bound = sorted(touched & available) + sorted(touched - available)
        if len(bound) > self.config.segment_letters:
            return [], {}, len(bound)
        binding = {symbol: letter for letter, symbol in enumerate(bound)}
        nodes = [LogicNode(ATOM, (), binding[symbol])
            for symbol in sorted(touched & available, key=lambda symbol: binding[symbol])]
        for kind, left, right, consequent in chain:
            nodes.append(LogicNode(kind, (binding[left], binding[right]), binding[consequent]))
        return nodes, binding, binding[chain[-1][3]]

    def missing_premises(self, atoms: Set[int], rules: List[Tuple[int, int, int, int]], goal: int,
            proven: Set[int]) -> List[int]:
        """Symbols the goal's dependency cone needs that neither the givens nor memory supply.

        :meth:`plan` only answers yes/no, so this names *which* link is broken -- the difference
        between "cannot close" and "symbol 999 has no producer", which is what a deep chain needs to be
        debugged from the ledger.
        """
        by_conclusion = {}
        for index, rule in enumerate(rules):
            by_conclusion.setdefault(rule[3], index)
        available, blockers, seen, pending = atoms | proven, set(), {goal}, [goal]
        while pending:
            symbol = pending.pop()
            if symbol in available:
                continue
            index = by_conclusion.get(symbol)
            if index is None:
                blockers.add(symbol)
                continue
            for premise in rules[index][1:3]:
                if premise not in seen:
                    seen.add(premise)
                    pending.append(premise)
        return sorted(blockers)

    def prove(self, atoms: Sequence[int], rules: Sequence[Sequence[int]], goal: int,
            ledger: Optional[LemmaLedger] = None) -> DeepProof:
        """Certify ``goal`` from ``atoms`` under ``rules``, spending as many segments as it takes."""
        rules = [tuple(int(value) for value in rule) for rule in rules]
        for index, rule in enumerate(rules):
            if len(rule) != 4 or rule[0] not in (ATOM, AND_RULE, OR_RULE):
                raise ValueError(f'rule {index}: expected (kind, left, right, consequent), got {rule!r}')
            if rule[0] == ATOM and rule[1] != rule[2]:
                raise ValueError(f'rule {index}: an atom must repeat its symbol, got {rule!r}')
        ledger = ledger or LemmaLedger(self.config)
        goal = int(goal)
        given = {int(value) for value in atoms}
        # Segment numbers continue across runs that share a ledger, so ``base`` freezes the count this
        # call starts from rather than reading a counter that grows inside the loop.
        base = ledger.segments
        proof = DeepProof(status='no_progress', goal=goal)
        if goal in given or goal in ledger.proven:
            proof.status, proof.verified = 'already_given', True
            proof.memory_stats = ledger.stats()
            return proof
        available = given | ledger.proven
        while True:
            if self.config.max_depth and len(ledger.lemmas) >= self.config.max_depth:
                proof.status = 'depth_limit'
                break
            order = self.plan(given, rules, goal, available)
            if order is None:
                blockers = self.missing_premises(given, rules, goal, available)
                proof.failures.append(f'goal {goal} cannot be closed: symbols {blockers} are supplied '
                    'by no rule and given by no atom')
                proof.status = 'no_progress'
                break
            outstanding = [index for index in order if rules[index][3] not in ledger.proven]
            if not outstanding:
                proof.status = 'proved'
                break
            # One segment takes the longest ignitable prefix of what is left, up to segment_hops rules.
            batch, hand = [], set(available)
            for index in outstanding:
                if len(batch) >= self.config.segment_hops:
                    break
                if not all(premise in hand for premise in rules[index][1:3]):
                    continue
                batch.append(index)
                hand.add(rules[index][3])
            if not batch:
                proof.failures.append('no outstanding rule is ignitable from what memory holds')
                proof.status = 'no_progress'
                break
            if len(batch) < min(len(outstanding), self.config.segment_hops):
                proof.failures.append(f'segment stalled at {len(batch)} of {len(outstanding)} rules; '
                    'the plan is not linearly ignitable')
            nodes, binding, letter = self.segment_nodes(rules, batch, available)
            if not nodes:
                proof.failures.append(f'segment needs {letter} symbols, segment_letters='
                    f'{self.config.segment_letters}')
                proof.status = 'too_wide'
                break
            # `segment_nodes` emits one atom per symbol already in hand, then one node per planned
            # rule in batch order, so a rule's node address is this offset plus its position.
            atom_nodes = len(nodes) - len(batch)
            result = self.model.reason(tuple(nodes), letter)
            trace, knowledge = result.trace, result.knowledge
            report = SegmentReport(index=base + len(proof.segments),
                target=rules[batch[-1]][3], rules=tuple(batch), depth=len(batch), nodes=len(nodes), letters=len(binding),
                status=result.status, reads=trace.reads, route_actions=trace.route_actions,
                descriptor_reads=trace.descriptor_reads, rounds=trace.rounds,
                backtracks=trace.backtracks,
                rejections=sum(1 for row in trace.attempts if not row['applicable']),
                kernel_calls=trace.kernel_calls, control_calls=trace.control_calls,
                peak_stack=trace.peak_stack_depth,
                known=tuple(sorted(int(value) for value in knowledge.known)))
            proof.segments.append(report)
            if report.status != 'proved' or letter not in report.known:
                proof.failures.append(f'segment {report.index} for symbol {report.target} ended '
                    f'{report.status} after {report.reads} reads / {report.rounds} rounds')
                proof.status = 'segment_failed'
                break
            # A rule only becomes a lemma if the trace shows the network committing that rule's
            # consequent *from that rule's own node*. Under `commit_predicted` the model names its own
            # conclusion and the rule's consequent is never consulted, so a segment can end `proved`
            # on symbols the certificate would have had to borrow from the rule set -- recording them
            # anyway would credit the network with a derivation it never made.
            committed: Dict[int, Set[int]] = {}
            for row in trace.derived:
                if row.get('sources') and row.get('added'):
                    committed.setdefault(int(row['sources'][0]), set()).update(
                        int(symbol) for symbol in row['added'])
            unsupported = [index for position, index in enumerate(batch)
                if binding[rules[index][3]] not in committed.get(atom_nodes + position, set())]
            if unsupported:
                proof.failures.append(f'segment {report.index} ended {report.status} without '
                    f'committing rules {unsupported}; the certificate cannot cite conclusions the '
                    'network did not derive')
                proof.status = 'segment_failed'
                break
            try:
                for index in batch:
                    kind, left, right, consequent = rules[index]
                    last = index == batch[-1]
                    ledger.record(Lemma(symbol=consequent, kind=kind, premises=(left, right),
                        rule_id=index, segment=report.index, position=ledger.position,
                        reads=report.reads if last else 0, rounds=report.rounds if last else 0))
            except MemoryError as error:
                # The store is the only ceiling left, so a full memory is reported as its own status
                # rather than as a reasoning failure: everything certified so far stays valid.
                proof.failures.append(str(error))
                proof.status = 'memory_full'
                break
            ledger.segments += 1
            available = given | ledger.proven
            if goal in available:
                proof.status = 'proved'
                break
        # Insertion order is certification order, which is the sequence a verifier must replay.
        proof.lemmas = list(ledger.lemmas.values())
        proof.memory_stats = ledger.stats()
        proof.verified = verify_certificate(given, rules, proof.lemmas, goal)
        if proof.status == 'proved' and not proof.verified:
            proof.failures.append('the symbolic verifier rejected the certificate')
            proof.status = 'segment_failed'
        return proof
