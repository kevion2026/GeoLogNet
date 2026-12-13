"""Does a very small parameter budget already give the deep prover *algebraic* transformations?

Minimal formal language, real arithmetic
---------------------------------------
A state is one linear equation ``a*x + b = c``, written in the project's clause language; a licensed
transformation is an atom, so every step is the same binary AND Horn rule the network was trained on:

    add(k)   a*x + b = c  ->  a*x + (b+k) = c+k
    sub(k)   a*x + b = c  ->  a*x + (b-k) = c-k
    mul(k)   a*x + b = c  ->  (ak)*x + bk = ck
    div(k)   a*x + b = c  ->  (a/k)*x + b/k = c/k      only when k divides a, b and c

The goal is the canonical form ``x = s`` (``a=1, b=0``). A 12-step solve is written as

    E0;sub-6;E0&sub-6>E1;div3;E1&div3>E2;...?E12:

which is 25 distinct symbols -- more than the 26-letter table can hold in one run past 12 steps, so the
deep prover's segment loop plus the lemma ledger is what carries it.

What this does and does not claim
---------------------------------
The network never sees an equation. Clause names are mapped to integer ids in order of appearance, so
algebraic content cannot reach the weights: what is under test is whether a checkpoint trained only on
random Horn chains can *drive* an algebra-shaped derivation (long chain, dead-end branches, legal but
useless detours) at a fraction of the parameters. Correctness is settled independently by
:func:`algebra_check`, which replays every certified step as integer arithmetic and requires the final
state to be ``x = s``. A problem counts ``strict`` only when the structural certificate, the arithmetic
replay, and the canonical form all agree -- so this measures a working algebra *system*, not algebra
*knowledge* inside 563 parameters.

    python -m tools.algebra_transfer --models outputs/mixed-logic-depth-control-20261212/seed-0
    python -m tools.algebra_transfer --models outputs/mixed-logic-tiny-1691-20261212/seed-0 --steps 2,3,4,6
    python -m tools.algebra_transfer --random-widths 32,16,8,4      # untrained controls
    python -m tools.algebra_transfer --text "E0;sub6;E0&sub6>E1;?E1:"
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from geolognet.mixed_logic import AND_RULE, MixedProofReasoner
from geolognet.mixed_memory import (DeepMixedProver, DeepProof, LemmaLedger, MixedMemoryConfig)

State = Tuple[int, int, int]  # a*x + b = c, meaning a*x + b = c
SOLUTIONS = (-7, -3, -2, 2, 3, 5, 6, 11)


@dataclass(frozen=True)
class Op:
    """One licensed transformation; ``apply`` returns ``None`` when the step is not legal."""

    name: str
    kind: str
    value: int
    family: str = 'linear'

    def apply(self, state) -> Optional[State]:
        if self.family == 'pow':
            return self.pow_apply(state)
        a, b, c = state
        if self.kind == 'add':
            return (a, b + self.value, c + self.value)
        if self.kind == 'sub':
            return (a, b - self.value, c - self.value)
        if self.kind == 'mul':
            return (a * self.value, b * self.value, c * self.value)
        if self.kind == 'div':
            if self.value == 0 or any(v % self.value for v in (a, b, c)):
                return None
            return (a // self.value, b // self.value, c // self.value)
        raise ValueError(f'unknown operation kind {self.kind!r}')

    def pow_apply(self, exponent: int):
        """x^e under the licensed step: multiply/divide by x^k, or raise to the k-th power."""
        if self.kind == 'plus':
            return exponent + self.value
        if self.kind == 'minus':
            return exponent - self.value if exponent >= self.value else None
        if self.kind == 'times':
            return exponent * self.value
        raise ValueError(f'unknown exponent kind {self.kind!r}')


def op_name(kind: str, value: int) -> str:
    """Clause-language-safe name: no minus sign, so the text parser can read it back."""
    return f'{kind}{value}' if value >= 0 else f'{kind}n{-value}'


def show(state) -> str:
    """Human-readable equation, used only in reports; the model sees ids."""
    if isinstance(state, int):
        return f'x^{state}'
    a, b, c = state
    left = 'x' if a == 1 else f'{a}x'
    if b > 0:
        left += f'+{b}'
    elif b < 0:
        left += f'{b}'
    return f'{left}={c}'


def is_canonical(state: State) -> bool:
    return state[0] == 1 and state[1] == 0


def legal_ops(state: State) -> List[Op]:
    """Ops worth offering from ``state``: the two that make progress plus detours and dead ends."""
    a, b, c = state
    ops: List[Op] = []
    if b:
        ops.append(Op(op_name('sub', b), 'sub', b))
    if a != 1 and all(v % a == 0 for v in (a, b, c)):
        ops.append(Op(op_name('div', a), 'div', a))
    for factor in (2, 3):
        if all(v % factor == 0 for v in (a, b, c)):
            ops.append(Op(op_name('div', factor), 'div', factor))
    ops.append(Op(op_name('add', 1), 'add', 1))  # legal algebra, usually a detour
    ops.append(Op(op_name('sub', 1), 'sub', 1))
    ops.append(Op(op_name('mul', 2), 'mul', 2))  # legal but only ever makes the numbers bigger
    return ops


def solve_path(start: State, limit: int = 10) -> List[Op]:
    """Shortest legal sequence taking ``start`` to any canonical equation (BFS over states)."""
    if is_canonical(start):
        return []
    seen, frontier = {start}, [(start, [])]
    while frontier:
        following = []
        for state, path in frontier:
            for op in legal_ops(state):
                moved = op.apply(state)
                if moved is None or moved in seen:
                    continue
                if is_canonical(moved):
                    return path + [op]
                if len(path) + 1 >= limit:
                    continue
                seen.add(moved)
                following.append((moved, path + [op]))
        frontier = following
    raise ValueError(f'no legal path to a canonical equation from {show(start)}')


def make_pow(rng: random.Random, steps: int) -> Dict[str, object]:
    """Exponent-law chain: ``x^e`` rewritten ``steps`` times, each step a licensed power rule.

    The chain depth is the point -- a 24-step exponent derivation cannot be one segment, so the lemma
    ledger carries it, while each step stays ordinary algebra: x^a * x^k = x^(a+k), x^a / x^k =
    x^(a-k), (x^a)^k = x^(a*k).
    """
    states, ops = [rng.randint(2, 6)], []
    for index in range(steps):
        kind = rng.choice(['plus', 'minus', 'times'])
        value = rng.choice([2, 3, 4]) if kind != 'times' else rng.choice([2, 3])
        moved = Op(op_name(kind, value), kind, value, family='pow').apply(states[-1])
        if moved is None or moved == states[-1]:
            kind, value = 'plus', 2
            moved = states[-1] + 2
        ops.append(Op(f'{op_name(kind, value)}_{index}', kind, value, family='pow'))
        states.append(moved)
    return dict(solution=states[-1], start=states[0], forward=ops, states=states, family='pow')


def make_problem(rng: random.Random, steps: int, family: str = 'linear') -> Dict[str, object]:
    """Push ``x = s`` away through ``steps`` non-repeating legal operations, then solve it again.

    Depth note (measured, not assumed): over the licensed operations every reachable equation is at
    most two steps from a canonical form -- ``sub``/``add`` to clear ``b``, then ``div`` to clear
    ``a``. So this family measures *rule selection under distractors*, not chain length; the
    ``pow`` family below is the one whose depth grows without bound.
    """
    if family == 'pow':
        return make_pow(rng, steps)
    while True:
        state = (1, 0, rng.choice(SOLUTIONS))
        visited = {state}
        for _ in range(steps):
            options = [Op(op_name('add', k), 'add', k) for k in (-4, -3, -2, 2, 3, 4)]
            options += [Op(op_name('sub', k), 'sub', k) for k in (2, 3)]
            options += [Op(op_name('mul', m), 'mul', m) for m in (2, 3)]
            rng.shuffle(options)
            for op in options:
                moved = op.apply(state)
                if moved is not None and moved not in visited:
                    visited.add(moved)
                    state = moved
                    break
        forward = solve_path(state)
        if is_canonical(state) or len(forward) < (2 if steps >= 2 else 1) or len(forward) > steps + 2:
            continue
        states = [state]
        for op in forward:
            states.append(op.apply(states[-1]))
        return dict(solution=states[-1][2], start=state, forward=forward, states=states,
            family='linear')


def compile_problem(problem: Dict[str, object], rng: random.Random, distractors: int):
    """Emit (atoms, rules, goal, ids, state_of, op_of) in ``mixed_memory`` integer-id form."""
    ids: Dict[str, int] = {}
    state_of: Dict[int, State] = {}
    op_of: Dict[int, Op] = {}

    def sid(name: str, state: Optional[State] = None, op: Optional[Op] = None) -> int:
        if name not in ids:
            ids[name] = len(ids)
        if state is not None:
            state_of[ids[name]] = state
        if op is not None:
            op_of[ids[name]] = op
        return ids[name]

    states, forward = problem['states'], problem['forward']
    # Premises are only the starting equation and the licensed operations: every derived equation and
    # dead-end state appears exclusively as a rule consequent, or the prover would (rightly) answer
    # ``already_given``.
    atoms = [sid('E0', states[0])]
    rules = []
    for index, op in enumerate(forward):
        atoms.append(sid(op.name, op=op))
        rules.append((AND_RULE, ids[f'E{index}'], ids[op.name],
            sid(f'E{index + 1}', states[index + 1])))
    # Dead-end branches: legal arithmetic that leads nowhere, to test rule selection under noise.
    sources = sorted({f'E{index}' for index in range(len(states) - 1)})
    for extra in range(distractors if sources else 0):
        source = rng.choice(sources)
        dvalue = rng.choice([2, 3, 5, 7])
        dkind = rng.choice(['add', 'sub'])
        family = problem.get('family', 'linear')
        if family == 'pow':
            dkind = rng.choice(['plus', 'minus', 'times'])
            detour = Op(op_name(f'p{dkind}{extra}', dvalue), dkind, dvalue, family='pow')
        else:
            detour = Op(op_name(f'detour{extra}{dkind}', dvalue), dkind, dvalue)
        reached = detour.apply(state_of[ids[source]])
        if reached is None or reached == state_of[ids[source]] or reached == states[-1]:
            continue  # a branch that already lands on the answer would not be a dead end
        atoms.append(sid(detour.name, op=detour))
        rules.append((AND_RULE, ids[source], ids[detour.name], sid(f'D{extra}', reached)))
    goal = ids[f'E{len(states) - 1}']
    return atoms, rules, goal, ids, state_of, op_of


def clauses(problem: Dict[str, object], ids: Dict[str, int]) -> str:
    """Render the honest solution path as ``mixed_memory`` clause text (ops are premises too)."""
    rows = [f'E{index}' for index in range(len(problem['states']))]
    parts = [rows[0]]
    for index, op in enumerate(problem['forward']):
        parts.append(op.name)
        parts.append(f'{rows[index]}&{op.name}>{rows[index + 1]}')
    parts.append(f'?{rows[-1]}:')
    return ';'.join(parts)


def algebra_check(lemmas: Sequence[object], atoms: Sequence[int], state_of: Dict[int, State],
        op_of: Dict[int, Op], goal: int, problem: Dict[str, object]) -> Dict[str, object]:
    """Replay every certified lemma as arithmetic; independent of the network and of the prover."""
    known: Dict[int, State] = {symbol: state_of[symbol] for symbol in atoms if symbol in state_of}
    steps, illegal = 0, []
    for lemma in lemmas:
        source, operation = lemma.premises
        if source not in known or operation not in op_of:
            illegal.append(f'step for {lemma.symbol} has no equation or no operation in hand')
            continue
        moved = op_of[operation].apply(known[source])
        steps += 1
        if moved is None:
            illegal.append(f'{show(known[source])} --{op_of[operation].name}--> illegal')
            continue
        if lemma.symbol in known and known[lemma.symbol] != moved:
            illegal.append(f'symbol {lemma.symbol} already means {show(known[lemma.symbol])}, '
                f'step claims {show(moved)}')
            continue
        known[lemma.symbol] = moved
    reached = known.get(goal)
    if problem.get('family') == 'pow':
        canonical = reached == problem['states'][-1] and steps > 0
    else:
        canonical = bool(reached) and is_canonical(reached) and reached[2] == problem['solution']
    return dict(steps=steps, legal=not illegal and steps > 0, canonical=canonical,
        failures=illegal[:3], final=show(reached) if reached is not None else None,
        expect=show(problem['states'][-1]))


def probe(model: MixedProofReasoner, atoms, rules, goal, config: MixedMemoryConfig,
        ledger: Optional[LemmaLedger] = None) -> DeepProof:
    return DeepMixedProver(model, config).prove(atoms, rules, goal, ledger=ledger)


def summarise(label: str, params: Dict[str, int], cells: List[Dict[str, object]], steps: int):
    strict = sum(1 for cell in cells if cell['strict']) / max(len(cells), 1)
    structural = sum(1 for cell in cells if cell['structural']) / max(len(cells), 1)
    reads = sum(cell['reads'] for cell in cells) / max(len(cells), 1)
    segments = sum(cell['segments'] for cell in cells) / max(len(cells), 1)
    print(f'  {label:<26} gln {params["gln"]:>5} router {params["router"]:>4} | steps '
        f'{steps:>2} | strict {strict:.3f} structural {structural:.3f} '
        f'reads {reads:>6.1f} segments {segments:>4.1f}', flush=True)
    return dict(model=label, params=dict(params), steps=steps, problems=len(cells),
        strict=round(strict, 3), structural=round(structural, 3), reads=round(reads, 2),
        segments=round(segments, 2), cells=cells)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--models', nargs='*',
        default=['outputs/mixed-logic-depth-control-20261212/seed-0'])
    parser.add_argument('--random-widths', default='',
        help='untrained controls, e.g. "32,16,8,4" at router width 8/8/4/2')
    parser.add_argument('--steps', default='2,3,4,6,10')
    parser.add_argument('--family', choices=('linear', 'pow'), default='pow')
    parser.add_argument('--problems', type=int, default=12)
    parser.add_argument('--distractors', type=int, default=1)
    parser.add_argument('--segment', type=int, default=8)
    parser.add_argument('--no-memory', action='store_true', help='max_depth=1, so long solves must fail')
    parser.add_argument('--seed', type=int, default=20261212)
    parser.add_argument('--text', help='just parse and check one clause-language problem')
    parser.add_argument('--json', default='')
    args = parser.parse_args(argv)

    rng = random.Random(args.seed)
    config = MixedMemoryConfig(segment_hops=args.segment, max_depth=1 if args.no_memory else 0)
    step_list = [int(v) for v in args.steps.split(',') if v.strip()]
    rows = []

    if args.text:
        from tools.deep_mixed_logic import parse_deep_problem
        atoms, rules, goal = parse_deep_problem(args.text)
        print(f'parsed {len(atoms)} atoms, {len(rules)} rules, goal {goal}')
        return 0

    def sweep(loader, label, params):
        model = loader()
        for steps in step_list:
            cells = []
            for _ in range(args.problems):
                problem = make_problem(rng, steps, args.family)
                atoms, rules, goal, ids, state_of, op_of = compile_problem(problem, rng,
                    args.distractors)
                start = time.perf_counter()
                proof = probe(model, atoms, rules, goal, config)
                semantic = algebra_check(proof.lemmas, atoms, state_of, op_of, goal, problem)
                cells.append(dict(strict=bool(proof.proved and semantic['legal']
                    and semantic['canonical']), structural=proof.proved,
                    legal=semantic['legal'], canonical=semantic['canonical'],
                    status=proof.status, reads=proof.cost['reads'], segments=len(proof.segments),
                    certified=proof.certified, depth=len(problem['forward']),
                    seconds=round(time.perf_counter() - start, 3),
                    failures=(proof.failures + semantic['failures'])[:2],
                    path=[show(state) for state in problem['states']],
                    text=clauses(problem, ids),
                    ops=[op.name for op in problem['forward']], final=semantic['final']))
            rows.append(summarise(label, params, cells, steps))

    for path in args.models:
        loaded = MixedProofReasoner.from_pretrained(path)
        params = dict(gln=sum(p.numel() for p in loaded.gln.parameters()),
            router=sum(p.numel() for p in loaded.router.parameters()))
        sweep(lambda path=path: MixedProofReasoner.from_pretrained(path), path.split('/')[-2], params)

    for width in [int(v) for v in args.random_widths.split(',') if v.strip()]:
        from geolognet.mixed_logic import MixedLogicConfig
        router_width = 8 if width >= 16 else 4 if width >= 8 else 2
        fresh = MixedLogicConfig(gln_width=width, router_width=router_width)
        built = MixedProofReasoner(fresh).eval()
        params = dict(gln=sum(p.numel() for p in built.gln.parameters()),
            router=sum(p.numel() for p in built.router.parameters()))
        sweep(lambda built=built: built, f'untrained-width{width}', params)

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(dict(config=asdict(config),
            distractors=args.distractors, seed=args.seed, rows=rows), indent=2), encoding='utf-8')
        print(f'wrote {args.json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
