"""Train AND/OR (Horn) propagation through the shared recurrent executor.

Four stages, so each component is credited on its own:

1. GLN satisfaction/derivation heads and the goal-comparison head on one FIXED problem set,
   gated at >=98% before anything downstream is trusted.
2. The same heads on the whole training pool, gate >=95%.
3. Address-only router with the GLN frozen. A per-parameter assertion proves router training
   moved no GLN weight.
4. The four-control head with the GLN body and router frozen, same assertion in reverse.

Offline least-fixed-point labelling lives HERE and is never imported by
``geolognet.mixed_logic``. At inference the model sees premises plus what it has derived: the
goal symbol is not a router input, and "both conjuncts are present" is a GLN computation over
its own channels rather than a Python test.

``--ablate-roles`` rebuilds the model with ``router_roles=1``, i.e. a consequent/antecedent
conflated descriptor histogram, so the cost of dropping the role split is measured instead of
asserted. ``tools.eval_mixed_logic`` compares that checkpoint with the role-separated ones;
whatever the ablation does NOT degrade is reported as-is rather than hidden.

Two things the first mixed-logic round lacked, added here:

* **Depth curriculum.** ``make_problem`` links 3-5 rules at random, so its entailed chains are
  usually one or two hops deep; the executor never had to order eight serial rule reads, and one
  premature read of a rule consumes that premise forever. ``chain_split`` generates explicit
  serial chains for every depth in ``--depths`` (positive and negative), and the held-out set is
  scored per hop count so length extrapolation is visible instead of averaged away.
* **On-policy control labels.** ``control_batch`` labels states from the TEACHER chain, whose
  flags are constants (no lookup failure, empty stack, monotone round count) and which therefore
  never contains a state the real run gets stuck in. ``onpolicy_control_batch`` instead runs the
  frozen model, takes the head input from ``MixedProofReasoner.control_features`` — the same
  tensor the executor feeds the head — and labels it from observables only. ``--control-source
  teacher`` restores the old stage so the earlier measurements stay reproducible.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from geolognet import (AND_RULE, ATOM, ControlDecision, Knowledge, LogicNode, OR_RULE,
    MixedLogicConfig, MixedProofAdapter, MixedProofReasoner, MixedProofTrace, PropagationAction)
from geolognet.mixed_logic import (CONTROL_NAMES, ROUTE_INCOMING_NORMS, ROUTE_REWRITES,
    ROUTE_TOPOLOGIES)

FAMILIES = ('and', 'or', 'mixed')


def satisfied(node, known):
    """Supervision-time rule semantics. The deployed model never calls this."""
    if node.kind == ATOM:
        return True
    if node.kind == AND_RULE:
        return node.antecedents[0] in known and node.antecedents[1] in known
    return node.antecedents[0] in known or node.antecedents[1] in known


def productive(node, known):
    """A read worth taking: the rule fires and its conclusion is not already known."""
    return satisfied(node, known) and node.consequent not in known


def chain(nodes, goal):
    """Supervised read order: productive premises first, then every remaining premise.

    Returns ``(order, states, useful, entailed)`` where ``states[i]`` is what is known BEFORE
    ``order[i]`` is read. Dead premises stay in the order so the model must learn rejection and
    stopping, not only successful derivation.
    """
    known, order, read, useful, states = set(), [], set(), [], []
    while len(order) < len(nodes):
        nxt = next((i for i in range(len(nodes)) if i not in read and productive(nodes[i], known)),
                   None)
        if nxt is None:
            nxt = next(i for i in range(len(nodes)) if i not in read)
        hit = productive(nodes[nxt], known)
        states.append(frozenset(known))
        read.add(nxt)
        order.append(nxt)
        useful.append(hit)
        if hit:
            known.add(nodes[nxt].consequent)
    return tuple(order), tuple(states), tuple(useful), goal in known


def make_problem(rng, symbols, family):
    """Atoms plus rules over a symbol window, with a goal that may be unreachable."""
    pool = rng.sample(range(symbols), rng.randint(5, min(symbols, 9)))
    nodes = [LogicNode(ATOM, (), s) for s in pool[:rng.randint(2, 3)]]
    derived = {n.consequent for n in nodes}
    for _ in range(rng.randint(3, 5)):
        kind = rng.choice((AND_RULE, OR_RULE)) if family == 'mixed' else \
            (AND_RULE if family == 'and' else OR_RULE)
        left = rng.choice(sorted(derived)) if derived and rng.random() < .7 else rng.choice(pool)
        right, consequent = rng.choice(pool), rng.randrange(symbols)
        if consequent in derived or consequent in (left, right):
            continue
        nodes.append(LogicNode(kind, (left, right), consequent))
        derived.add(consequent)
    if len(nodes) < 4:
        return None
    goal = rng.choice(sorted(derived)) if rng.random() < .5 else rng.randrange(symbols)
    return (tuple(nodes), goal)


def problem_key(nodes, goal):
    """Exact content identity, used to keep one problem out of two splits."""
    text = f'{goal}|' + ';'.join(f'{n.kind}:{n.antecedents}:{n.consequent}' for n in nodes)
    return hashlib.sha256(text.encode()).hexdigest()


def bucket(key):
    """Deterministic split slot; the fixed/varied division never depends on draw order."""
    return int(key[:8], 16) % 5


def make_split(seed, count, symbols, family, exclude=()):
    rng = random.Random(seed)
    seen, problems, collisions, guard = set(exclude), [], 0, 0
    while len(problems) < count and guard < count*60:
        guard += 1
        problem = make_problem(rng, symbols, family)
        if problem is None:
            continue
        key = problem_key(*problem)
        if key in seen:
            collisions += 1
            continue
        seen.add(key)
        problems.append(problem)
    return problems, collisions


SYMBOLS = 26


def kind_for(rng, family):
    if family == 'and':
        return AND_RULE
    if family == 'or':
        return OR_RULE
    return rng.choice((AND_RULE, OR_RULE))


NEGATIVE_STYLES = ('drop-rule', 'missing-atom', 'decoy-rule')


def build_problem(rng, family, depth, distractors=0, entailed=True, symbols=SYMBOLS, style=None):
    """``depth`` chained rules whose conclusions feed the next hop, plus optional dead premises.

    Negatives cut the chain at the FINAL hop, which is the only place a single deletion is
    sound for either rule kind: an OR hop in the middle still fires from its own atom input, so
    deleting an upstream rule does not stop the derivation. ``chain_split``/``group`` re-check
    every label with the offline least-fixed-point checker.

    Moved here from ``tools.eval_mixed_logic`` so training can be taught the serial chains the
    stress groups already measure; the draw order is unchanged, so the old evaluation groups
    reproduce bit for bit. ``style`` pins the negative construction (``None`` keeps the original
    random draw); the ``decoy-rule`` form is the one that names the goal symbol without entailing
    it, which is the state a control head most often mistakes for a proof.
    """
    room = rng.sample(range(symbols), 2*depth+3+3*distractors)
    atoms, derived = room[:depth+1], room[depth+1:2*depth+1]
    nodes = [LogicNode(ATOM, (), symbol) for symbol in atoms]
    for hop in range(depth):
        kind = kind_for(rng, family)
        left = atoms[hop] if hop == 0 else derived[hop-1]
        nodes.append(LogicNode(kind, (left, atoms[hop+1]), derived[hop]))
    for offset in range(distractors):
        block = room[2*depth+1+3*offset:2*depth+4+3*offset]
        nodes.append(LogicNode(ATOM, (), block[0]))
        nodes.append(LogicNode(kind_for(rng, family), tuple(block[:2]), block[2]))
    goal = derived[-1]
    if not entailed:
        style = style or rng.choice(NEGATIVE_STYLES)
        last = len(nodes)-1 if distractors == 0 else next(
            index for index, node in enumerate(nodes) if node.consequent == goal and node.kind)
        if style == 'drop-rule':
            nodes = [node for index, node in enumerate(nodes) if index != last]
        elif style == 'missing-atom':
            # The goal rule survives but loses one conjunct, and that symbol is not derivable
            # from anything else in the problem.
            nodes[last] = LogicNode(AND_RULE, nodes[last].antecedents, goal)
            missing = nodes[last].antecedents[1]
            nodes = [node for node in nodes
                     if not (node.kind == ATOM and node.consequent == missing)]
        else:
            # Decoy negative: the rule that names the goal stays in the problem, but its two
            # inputs are symbols nothing derives, so the visible proof attempt must fail.
            left, right = room[2*depth+1+3*distractors:2*depth+3+3*distractors]
            nodes[last] = LogicNode(AND_RULE, (left, right), goal)
    return (tuple(nodes), goal)


def max_distractors(depth, symbols=SYMBOLS):
    """Dead premises still need fresh symbols, and the symbol table is finite."""
    return (symbols - 2*depth - 3)//3


def chain_split(seed, count, family, depth, symbols, *, distractors=0, exclude=(),
    styles=NEGATIVE_STYLES):
    """One (family, depth) cell of explicit serial chains, alternating positive and negative.

    Negative styles cycle instead of being drawn, so every cell contains all three ways a chain can
    be broken; the ``decoy-rule`` form in particular keeps a rule that names the goal, which is the
    shape most likely to trick a control head into declaring a proof. Content identity is the same
    ``problem_key`` used by the random-link pool, so a chain problem can never sit in both splits.
    """
    rng = random.Random(seed)
    distractors = max(0, min(distractors, max_distractors(depth, symbols)))
    seen, problems, guard, negatives = set(exclude), [], 0, 0
    while len(problems) < count and guard < count*60:
        guard += 1
        entailed = len(problems) % 2 == 0
        problem = build_problem(random.Random(rng.randrange(2**31)), family, depth, distractors,
            entailed, symbols, style=None if entailed else styles[negatives % len(styles)])
        if chain(*problem)[3] != entailed:
            raise AssertionError(f'generator disagreed with the offline label at depth {depth}')
        key = problem_key(*problem)
        if key in seen:
            continue
        seen.add(key)
        problems.append(problem)
        negatives += int(not entailed)
    return problems


def state_of(known, goal):
    return Knowledge(frozenset(known), goal)


def final_state(nodes, order, states, useful):
    return set(states[-1]) | ({nodes[order[-1]].consequent} if useful[-1] else set())


def meta_of(node):
    return torch.tensor([float(node.kind == ATOM), float(node.kind == AND_RULE),
        float(node.kind == OR_RULE), float(len(node.antecedents) > 0),
        float(len(node.antecedents) > 1)])


def transition_batch(model, problems):
    """Rows are (state, unread premise) pairs: teaches rejection as well as derivation."""
    rows, metas, consequents, kinds, labels = [], [], [], [], []
    for nodes, goal in problems:
        order, states, useful, _ = chain(nodes, goal)
        for step, known in enumerate(states):
            for index in sorted(set(range(len(nodes)))-set(order[:step])):
                node = nodes[index]
                rows.append(model.transition_inputs(state_of(known, goal), node)[0])
                metas.append(meta_of(node))
                consequents.append(node.consequent)
                kinds.append(node.kind)
                labels.append(float(productive(node, known)))
        closing = final_state(nodes, order, states, useful) if order else set()
        for index in sorted(set(range(len(nodes)))-set(order)):
            rows.append(model.transition_inputs(state_of(closing, goal), nodes[index])[0])
            metas.append(meta_of(nodes[index]))
            consequents.append(nodes[index].consequent)
            kinds.append(nodes[index].kind)
            labels.append(0.)
    return (torch.cat(rows), torch.stack(metas), torch.tensor(consequents),
            torch.tensor(kinds), torch.tensor(labels))


def compare_batch(model, problems):
    rows, labels = [], []
    for nodes, goal in problems:
        order, states, useful, entailed = chain(nodes, goal)
        for known in states:
            rows.append(model.comparison_inputs(state_of(known, goal))[0])
            labels.append(int(goal in known))
        rows.append(model.comparison_inputs(state_of(final_state(nodes, order, states, useful),
            goal))[0])
        labels.append(int(entailed))
    return torch.stack(rows), torch.tensor(labels)


def router_batch(model, problems):
    """One row per tree decision: knowledge plus the two child role histograms."""
    features, labels = [], []
    for nodes, goal in problems:
        order, states, _, _ = chain(nodes, goal)
        trace = MixedProofTrace()
        root = model._build(tuple(nodes), trace)
        for step, address in enumerate(order):
            tree = root
            while tree.children:
                left, right = tree.children
                choice = 0 if address < right.first else 1
                knowledge = torch.zeros(model.config.symbols)
                for symbol in states[step]:
                    knowledge[symbol] = 1.
                features.append(torch.cat((knowledge[:, None], left.descriptor, right.descriptor), -1)[None])
                labels.append(choice)
                tree = (left, right)[choice]
            if tree.address != address or not tree.active:
                raise ValueError('supervised address is not an open leaf')
            root = model._remove(root, address, trace)
    return torch.cat(features), torch.tensor(labels)


def control_flags(contract, *, stack_depth, max_stack, streak, rounds, max_rounds, unread, nodes,
    failed=False):
    """The six runtime flags, rebuilt for a teacher-chain state.

    Mirrors ``MixedProofReasoner.control_features`` slot for slot, because the teacher labels are
    only meaningful if they sit on the same feature vector the head will be executed with.
    """
    if contract == 'remaining':
        return [float(failed), float(stack_depth > 0), unread/nodes, streak/8, rounds/max_rounds,
            float(unread > 0)]
    return [float(failed), float(stack_depth > 0), stack_depth/max_stack, streak/8,
        rounds/max_rounds, unread/nodes]


def control_batch(model, problems, contract='ratio'):
    """Labels use only what the executor exposes: comparison, streak, rounds, unread count.

    "Stop" is never supervised on whether the remaining premises HAPPEN to be useless, which
    the model cannot see. It stops when the goal is known, or once every premise has been
    tried and rejected; the rejection streak is the observable evidence for the latter.

    Kept for the comparison column, with two caveats a reader should not miss. The states are the
    teacher's, so no row here contains a failed lookup or a repeated state the real run gets stuck
    in, and the round and stack counters are the chain's own indices rather than an executed run.
    The flags now follow ``control_exhaustion`` instead of the constant zeros the first round used,
    which means `--control-source teacher` under this code is the *corrected* teacher stage, not a
    bit-for-bit replay of the 2026-12-12 checkpoints.
    """
    rows, flags, labels = [], [], []
    config = model.config
    for nodes, goal in problems:
        order, states, useful, entailed = chain(nodes, goal)
        for step, known in enumerate(states):
            unread = set(range(len(nodes)))-set(order[:step])
            if goal in known:
                action = 1
            elif unread:
                action = 0
            else:
                action = 3
            streak = 0
            for hit in reversed(useful[:step]):
                if hit:
                    break
                streak += 1
            rows.append(model.comparison_inputs(state_of(known, goal))[0])
            flags.append(control_flags(contract, stack_depth=sum(useful[:step]),
                max_stack=config.max_stack, streak=min(streak, 8), rounds=step,
                max_rounds=config.max_rounds, unread=len(unread), nodes=len(nodes)))
            labels.append(action)
            if action == 1:
                break
        else:
            rows.append(model.comparison_inputs(state_of(final_state(nodes, order, states, useful),
                goal))[0])
            flags.append(control_flags(contract, stack_depth=sum(useful), max_stack=config.max_stack,
                streak=min(len(useful), 8), rounds=len(useful), max_rounds=config.max_rounds,
                unread=0, nodes=len(nodes), failed=True))
            labels.append(1 if entailed else 3)
    return torch.stack(rows), torch.tensor(flags), torch.tensor(labels)


def control_label(known, goal, *, stack_depth, active_leaves, lookup_failed, repeated_state):
    """The only decision a control row can honestly carry, from flags the head is actually given.

    ``goal in known`` is the same test ``reasoning_result`` uses to veto a spurious FINISH, so
    supervising on it makes the head agree with the result mapping instead of fighting it. Nothing
    here knows whether the unread premises WOULD have been useful, so the exits are the two things
    the executor can report: this branch has nothing left to read (go back if there is somewhere to
    go, otherwise stop), and the router found no address to try. A repeated state stops the run
    outright: backtracking into a branch whose conclusions the session has already seen is the
    ping-pong that burns the read and round budgets, and no premise count distinguishes it from
    honest search.
    """
    if goal in known:
        return 1
    if repeated_state:
        return 3
    if lookup_failed or active_leaves <= 0:
        return 2 if stack_depth else 3
    return 0


class _PersistentAdapter(MixedProofAdapter):
    """Behaviour policy for control collection: it never ends a rollout on its own.

    An untrained head terminates most runs within two rounds, so collecting only along the head's own
    greedy decisions records almost nothing but "continue" rows and would teach the very runaway
    policy this stage exists to remove. This adapter walks the real executor through the states a
    persistent search reaches; the label written down still comes from ``control_label``, i.e. only
    from what the head itself will be able to see.
    """

    def control(self, session):
        return ControlDecision(PropagationAction.CONTINUE, 1., 'continue')


@torch.no_grad()
def onpolicy_control_batch(model, problems, *, max_events, mode='forced'):
    """Collect (head input, label) rows from the states a real run reaches.

    Each row is taken at the same point of a round as ``MixedProofAdapter.control`` and through the
    same ``control_features`` call, so a supervised tensor and the executed tensor cannot drift.
    ``mode='forced'`` walks the tree with the persistent adapter and stops recording a problem once
    its terminal decision appears; ``mode='greedy'`` follows the trained head instead and also
    reports the statuses that run actually produced.

    ``start_reasoning`` refuses train mode on purpose, so this switches to eval for the duration
    instead of relying on whatever an earlier evaluation happened to leave behind: with no chain
    problems in the report the eval that used to set the mode is skipped, and collection would crash
    mid-stage.
    """
    was_training = model.training
    model.eval()
    try:
        return _collect_control_rows(model, problems, max_events=max_events, mode=mode)
    finally:
        model.train(was_training)


def _collect_control_rows(model, problems, *, max_events, mode):
    adapter = _PersistentAdapter(model) if mode == 'forced' else None
    rows, labels, buckets, stats = [], [], [], dict(terminal={}, statuses={}, capped=0, rounds=0)
    for nodes, goal in problems:
        session = model.start_reasoning(nodes, goal)
        events, terminal = 0, 'capped'
        while not session.done and events < max_events:
            state, index = session.workspace.state, session.workspace.remaining_index
            head_input = model.control_features(state, session)[0]
            active = index.active if index is not None else 0
            label = control_label(set(state.known), goal, stack_depth=len(session.stack),
                active_leaves=active, lookup_failed=session.lookup_failed,
                repeated_state=session.repeated_state)
            rows.append(head_input[0].clone().cpu())
            labels.append(label)
            buckets.append(min(active, 8))
            events += 1
            if label and mode == 'forced':
                terminal = CONTROL_NAMES[label]
                break
            if mode == 'forced':
                model.framework.advance(adapter, session, rounds=1)
            else:
                model.advance_reasoning(session, rounds=1)
        if session.done:
            status = model.reasoning_result(session).status
            stats['statuses'][status] = stats['statuses'].get(status, 0)+1
        if mode == 'forced':
            if terminal == 'capped':
                stats['capped'] += 1
            else:
                stats['terminal'][terminal] = stats['terminal'].get(terminal, 0)+1
        stats['rounds'] += events
    stats['rows'] = len(rows)
    stats['problems'] = len(problems)
    stats['mean_events'] = round(stats['rounds']/(len(problems) or 1), 3)
    histogram = Counter(buckets)
    stats['active_histogram'] = {str(key): histogram[key] for key in sorted(histogram)}
    return rows, labels, buckets, stats


def balance_labels(rows, labels, seed, *, per_class=None, buckets=None):
    """Equalise the control classes, and within `continue` equalise the remaining-premise count.

    Two separate skews are corrected. ``continue`` outnumbers the terminal classes about 20:1, so
    the rare decisions are repeated rather than dropped; and a plain subsample of ``continue`` keeps
    its natural shape, where runs with many premises left are over-represented. A head trained on
    that shape learns "few premises left, so stop" instead of "no premises left, so stop", which is
    exactly how a depth-2 positive loses its last rule. Bucketing the kept rows by remaining premise
    count makes the exhaustion boundary the only thing the ratio feature can predict.
    """
    counts = Counter(labels)
    sizes = sorted(counts.values())
    target = per_class or max(min(sizes), int(statistics.median(sizes)))
    rng = random.Random(seed)
    picked, kept = [], []
    for action in sorted(counts):
        index = [row for row, value in enumerate(labels) if value == action]
        if buckets is not None and action == 0:
            groups = {}
            for row in index:
                groups.setdefault(buckets[row], []).append(row)
            share = max(1, target//len(groups))
            for key in sorted(groups):
                pool = groups[key]
                taken = (rng.sample(pool, share) if len(pool) >= share
                    else pool+[rng.choice(pool) for _ in range(share-len(pool))])
                kept.append((key, len(pool), len(taken)))
                picked += taken
        else:
            picked += (rng.sample(index, target) if len(index) >= target
                else index+[rng.choice(index) for _ in range(target-len(index))])
    rng.shuffle(picked)
    return [rows[i] for i in picked], [labels[i] for i in picked], dict(
        raw={CONTROL_NAMES[action]: counts[action] for action in sorted(counts)},
        per_class=target, rows=len(picked),
        continue_buckets={str(key): {'raw': raw, 'kept': kept} for key, raw, kept in sorted(kept)})


def transition_pass(model, batch, device):
    coords, meta, consequents, kinds, labels = (t.to(device) for t in batch)
    out = model.gln(coords, meta)
    target = labels > .5
    loss = F.cross_entropy(out.applicable_logits, target.long())
    picked = out.consequent_logits.argmax(-1)
    if target.any():
        loss = loss + .25*F.cross_entropy(out.consequent_logits[target], consequents[target])
    stats = dict(applic=float((out.applicable_logits.argmax(-1) == target.long()).float().mean()),
        consequent=float((picked[target] == consequents[target]).float().mean())
        if target.any() else 1.,
        rejected=float((out.applicable_logits.argmax(-1)[~target] == 0).float().mean())
        if (~target).any() else 1.)
    for kind, name in ((AND_RULE, 'and'), (OR_RULE, 'or')):
        pick = (kinds == kind) & target
        stats[f'{name}_derivable'] = float((picked[pick] == consequents[pick]).float().mean()) \
            if pick.any() else 1.
    return loss, stats


def compare_pass(model, batch, device):
    coords, labels = batch[0].to(device), batch[1].to(device)
    out = model.gln.compare(coords)
    return F.cross_entropy(out, labels), dict(
        compare=float((out.argmax(-1) == labels).float().mean()))


def router_pass(model, batch, device):
    features, labels = batch[0].to(device), batch[1].to(device)
    logits = model.router(features)
    return F.cross_entropy(logits, labels), dict(
        top1=float((logits.argmax(-1) == labels).float().mean()))


def control_pass(model, batch, device):
    coords, flags, labels = (t.to(device) for t in batch)
    comparison = model.gln.compare(coords)
    logits = model.gln.propagation_control(torch.cat((comparison.softmax(-1), flags), -1))
    return F.cross_entropy(logits, labels), dict(
        top1=float((logits.argmax(-1) == labels).float().mean()))


def onpolicy_control_pass(model, batch, device, weight=None):
    """Stage 4 variant on collected head inputs: the comparison forward already happened.

    ``weight`` scales the ``proved`` class in the loss. Declaring a proof the model has not actually
    reached is the expensive error in this design (it becomes a ``control_error`` and reads as a
    false completion), while stopping late only costs rounds, so the class can be priced differently
    without touching the labels.
    """
    inputs, labels = batch[0].to(device), batch[1].to(device)
    logits = model.gln.propagation_control(inputs)
    loss = F.cross_entropy(logits, labels, weight=weight) if weight is not None else \
        F.cross_entropy(logits, labels)
    return loss, dict(
        top1=float((logits.argmax(-1) == labels).float().mean()),
        proved=float((logits.argmax(-1)[labels == 1] == 1).float().mean())
        if (labels == 1).any() else 1.,
        false_finish=int(((logits.argmax(-1) == 1) & (labels != 1)).sum()))


def chunks(*tensors, size, shuffle):
    order = torch.randperm(tensors[0].shape[0]) if shuffle else torch.arange(tensors[0].shape[0])
    return [tuple(t[i] for t in tensors) for i in order.split(size)]


def optimise(name, optimizer, passes, epochs, log, gate=1.01):
    """One stage. Stops after two consecutive epochs whose every tracked rate clears `gate`.

    The sustained requirement avoids crediting a single lucky epoch, and the returned rates
    are the last epoch's, so a reported gate is the state the next stage actually consumed.
    """
    mean, held = {}, 0
    for epoch in range(epochs):
        losses, values = [], []
        for part in passes:
            loss, value = part()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_value_(optimizer.param_groups[0]['params'], 1.)
            optimizer.step()
            losses.append(float(loss.detach()))
            values.append(value)
        mean = {k: sum(v[k] for v in values if k in v)/max(1, sum(k in v for v in values))
                for k in {key for v in values for key in v}}
        held = held+1 if min(mean.values()) >= gate else 0
        if (epoch+1) % 10 == 0 or epoch + 1 == epochs or held:
            log(f'  {name} epoch {epoch+1}/{epochs}: loss {sum(losses)/len(losses):.4f} '
                f'{ {k: round(v, 4) for k, v in sorted(mean.items())} }')
        if held >= 2:
            log(f'  {name}: gate {gate} held for two epochs at {epoch+1}')
            break
    return {k: round(v, 4) for k, v in sorted(mean.items())}


SLIM_KEYS = ('n', 'strict_success', 'clean_success', 'positive_recall', 'false_proof_rate',
    'proved', 'negative_stops', 'negative_errors', 'budget_exhausted', 'control_errors', 'reads',
    'route_actions', 'rounds', 'rejections', 'backtracks', 'exhausted_reads', 'exhausted_routes',
    'exhausted_rounds', 'exhausted_stack')


def slim(value):
    """The columns worth repeating in a depth table, in one agreed order."""
    return {key: value[key] for key in SLIM_KEYS}


def evaluate(model, problems, device):
    """Score a problem list. ``chain`` supplies the offline label; the model never sees it.

    Two success rates are reported, not one. ``strict_success`` credits a negative unless the run
    falsely proved it or ended in an execution error; a negative that merely ran out of budget is
    still credited, since failing to find a proof is not a wrong answer. ``clean_success`` only
    credits an explicit ``not_proved`` verdict, which is the harder standard: the executor had to
    decide to stop. Neither is a non-entailment certificate.
    """
    model.to(device).eval()
    rows = dict(positives=0, negatives=0, positive_proved=0, false_proofs=0, proved=0,
        negative_stops=0, negative_errors=0, budget_exhausted=0, control_errors=0, reads=0,
        route_actions=0, descriptor_reads=0, rounds=0, backtracks=0, rejections=0,
        exhausted_reads=0, exhausted_routes=0, exhausted_rounds=0, exhausted_stack=0,
        refused_backtracks=0)
    for nodes, goal in problems:
        result = model.reason(nodes, goal)
        trace, entailed = result.trace, chain(nodes, goal)[3]
        rows['positives'] += int(entailed)
        rows['negatives'] += int(not entailed)
        rows['proved'] += int(result.status == 'proved')
        rows['positive_proved'] += int(entailed and result.status == 'proved')
        rows['false_proofs'] += int(not entailed and result.status == 'proved')
        rows['negative_stops'] += int(not entailed and result.status == 'not_proved')
        rows['negative_errors'] += int(not entailed and result.status == 'control_error')
        rows['budget_exhausted'] += int(result.status == 'budget_exhausted')
        rows['control_errors'] += int(result.status == 'control_error')
        rows['refused_backtracks'] += trace.refused_backtracks
        for key in ('reads', 'route_actions', 'descriptor_reads', 'rounds', 'backtracks'):
            rows[key] += getattr(trace, key)
        rows['exhausted_reads'] += int(trace.read_budget_exhausted)
        rows['exhausted_routes'] += int(trace.route_exhausted)
        rows['exhausted_rounds'] += int(trace.round_budget_exhausted)
        rows['exhausted_stack'] += int(trace.stack_budget_exhausted)
        rows['rejections'] += sum(1 for attempt in trace.attempts if not attempt['applicable'])
    n = rows['positives']+rows['negatives'] or 1
    per_query = ('reads', 'route_actions', 'descriptor_reads', 'rounds', 'backtracks', 'rejections')
    return dict(n=n,
        strict_success=round((rows['positive_proved']+rows['negatives']-rows['false_proofs']
            -rows['negative_errors'])/n, 4),
        clean_success=round((rows['positive_proved']+rows['negative_stops'])/n, 4),
        positive_recall=round(rows['positive_proved']/(rows['positives'] or 1), 4),
        false_proof_rate=round(rows['false_proofs']/(rows['negatives'] or 1), 4),
        **{k: round(rows[k]/n, 3) if k in per_query else rows[k] for k in rows})


def main():
    parser = argparse.ArgumentParser(description='Train mixed-logic Horn propagation.')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--problems', type=int, default=40)
    parser.add_argument('--held', type=int, default=40)
    parser.add_argument('--gln-epochs', type=int, default=240)
    parser.add_argument('--router-epochs', type=int, default=150)
    parser.add_argument('--control-epochs', type=int, default=100,
        help='stage 4 budget, split evenly between the forced and the greedy on-policy pass')
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--lr', type=float, default=3e-3)
    parser.add_argument('--gln-width', type=int, default=32,
        help='GLN channel width; the parameter mass is quadratic in it, so 8 gives a ~11x smaller model')
    parser.add_argument('--router-width', type=int, default=8,
        help='router channel width, must divide across --router-heads')
    parser.add_argument('--router-heads', type=int, default=2)
    parser.add_argument('--message-rounds', type=int, default=2)
    parser.add_argument('--symbols', type=int, default=26,
        help='symbol table size; also caps one-run chain depth at (symbols-1)//2 hops')
    parser.add_argument('--ablate-roles', action='store_true')
    parser.add_argument('--depths', type=int, nargs='*', default=tuple(range(1, 9)),
        help='serial-chain depths added to the training pool; empty disables the curriculum')
    parser.add_argument('--chain-per-cell', type=int, default=8,
        help='problems per (family, depth) cell in the training pool')
    parser.add_argument('--chain-held-per-cell', type=int, default=6,
        help='problems per (family, depth) cell in the held-out set')
    parser.add_argument('--chain-distractors', type=int, default=2,
        help='dead premises added to every other depth cell, capped by the symbol table')
    parser.add_argument('--control-source', choices=('on-policy', 'teacher'), default='on-policy')
    parser.add_argument('--control-flags', choices=('ratio', 'remaining'), default='remaining',
        help='sixth control flag: unread-premise fraction, or the boolean that any premise is left')
    parser.add_argument('--control-balance', type=int, default=0,
        help='rows per control class; 0 equalises at the median class size')
    parser.add_argument('--control-proved-weight', type=float, default=0.5,
        help='loss weight on the proved class; the default prices a false completion higher than a '
             'late one (docs/mixed-logic-control-20261212.md reports what 1.0 costs)')
    parser.add_argument('--control-events', type=int, default=24,
        help='max control rows collected from one on-policy run')
    parser.add_argument('--output', default='outputs/mixed-logic-20261212')
    parser.add_argument('--resume', default='',
        help='checkpoint root to load stages 1-3 from, training only the control head')
    parser.add_argument('--route-rounds', type=int, default=0,
        help='neuron self-routing rounds per message round; 0 keeps the original sum-pooling kernel, '
             'and a positive value trains the routing block end to end with everything else')
    parser.add_argument('--route-fanout', type=int, default=4,
        help='destinations each source neuron may forward to when routing is on')
    parser.add_argument('--route-width', type=int, default=8,
        help='width of the state a neuron offers for forwarding; resizes the kernel, so it is not '
             'interchangeable with a checkpoint trained at another width')
    parser.add_argument('--route-topology', choices=ROUTE_TOPOLOGIES, default='learned')
    parser.add_argument('--route-incoming-norm', choices=ROUTE_INCOMING_NORMS, default='none',
        help='scale the destination-side aggregate before the context MLP')
    parser.add_argument('--route-inbound-cap', type=int, default=0,
        help='max sources per destination; 0 leaves the fan-out uncapped')
    parser.add_argument('--route-rewrite', choices=ROUTE_REWRITES, default='gru')
    parser.add_argument('--measurements', default='')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    device = torch.device(args.device)
    log = lambda message='': print(message, flush=True)

    torch.manual_seed(args.seed)
    config = MixedLogicConfig(gln_width=args.gln_width, router_width=args.router_width,
        router_heads=args.router_heads, message_rounds=args.message_rounds, symbols=args.symbols,
        router_roles=1 if args.ablate_roles else 3, control_exhaustion=args.control_flags,
        route_rounds=args.route_rounds, route_fanout=args.route_fanout,
        route_width=args.route_width, route_topology=args.route_topology,
        route_incoming_norm=args.route_incoming_norm, route_inbound_cap=args.route_inbound_cap,
        route_rewrite=args.route_rewrite)
    model = MixedProofReasoner(config).to(device)
    report = dict(seed=args.seed, ablate_roles=args.ablate_roles, config=asdict(config),
        params=dict(gln=sum(p.numel() for p in model.gln.parameters()),
            router=sum(p.numel() for p in model.router.parameters())))
    log(f'mixed logic seed {args.seed}, router_roles={config.router_roles}: {report["params"]}')

    training, heldout, data = [], {}, {}
    for family in FAMILIES:
        train_problems, collisions = make_split(args.seed, args.problems, config.symbols, family)
        test_problems, _ = make_split(args.seed+101, args.held, config.symbols, family,
            exclude={problem_key(*p) for p in train_problems})
        training += train_problems
        heldout[family] = test_problems
        data[family] = dict(train=len(train_problems), held=len(test_problems),
            duplicates=collisions)
        log(f'  {family}: {len(train_problems)} train, {len(test_problems)} held '
            f'({collisions} duplicates dropped)')
    chains, chain_held, held_by_depth = [], [], {}
    if args.chain_per_cell and args.depths:
        # Chains are generated last so the random-link pool keeps exactly the content the earlier
        # round trained on; every key stays unique across train and both held-out sets.
        used = {problem_key(*p) for p in training}
        used |= {problem_key(*p) for group in heldout.values() for p in group}
        for family in FAMILIES:
            for depth in args.depths:
                distractors = args.chain_distractors if depth % 2 else 0
                cell = chain_split(args.seed+307, args.chain_per_cell, family, depth,
                    config.symbols, distractors=distractors, exclude=used)
                used |= {problem_key(*p) for p in cell}
                held = chain_split(args.seed+413, args.chain_held_per_cell, family, depth,
                    config.symbols, distractors=distractors, exclude=used)
                used |= {problem_key(*p) for p in held}
                chains += cell
                chain_held += held
                held_by_depth.setdefault(depth, []).extend(held)
        training += chains
        log(f'  depth curriculum: {len(chains)} chain problems over depths '
            f'{min(args.depths)}-{max(args.depths)}, {len(chain_held)} held')
    fixed = [p for p in training if bucket(problem_key(*p)) in (0, 1)]
    report['data'] = dict(data, fixed=len(fixed), pool=len(training), chains=len(chains),
        chain_held=len(chain_held), depths=list(args.depths),
        chain_per_cell=args.chain_per_cell, chain_held_per_cell=args.chain_held_per_cell,
        chain_distractors=args.chain_distractors)

    def gln_stage(problems, epochs, tag, gate):
        transition = transition_batch(model, problems)
        compare = compare_batch(model, problems)
        optimizer = torch.optim.AdamW(model.gln.parameters(), lr=args.lr)
        passes = [(lambda t=t: transition_pass(model, t, device)) for t in
                  chunks(*transition, size=args.batch, shuffle=True)]
        passes += [(lambda c=c: compare_pass(model, c, device)) for c in
                   chunks(*compare, size=args.batch, shuffle=True)]
        return optimise(tag, optimizer, passes, epochs, log, gate)

    if args.resume:
        # Stage 4 on its own: loading a finished GLN+router keeps the data pool identical and makes
        # the control-head question cheap enough to iterate on.
        resumed = Path(args.resume)/f'seed-{args.seed}'
        loaded = MixedProofReasoner.from_pretrained(resumed)
        shapes = lambda value: {k: v for k, v in asdict(value).items()
                                if k != 'control_exhaustion'}
        if shapes(loaded.config) != shapes(config):
            raise ValueError(f'resumed config differs: {asdict(loaded.config)} vs {asdict(config)}')
        if loaded.config.control_exhaustion != config.control_exhaustion:
            log(f'  note: control flag contract {loaded.config.control_exhaustion} -> '
                f'{config.control_exhaustion}; stages 1-3 never read that flag')
        model.load_state_dict(loaded.state_dict())
        del loaded
        report['resumed_from'] = str(resumed)
        report['fixed_gate'] = report['varied_gate'] = report['router'] = 'skipped (resumed)'
        log(f'  resumed GLN+router from {resumed}; stages 1-3 skipped')
    else:
        report['fixed_gate'] = gate = gln_stage(fixed, args.gln_epochs, 'fixed GLN', .98)
        if min(gate.values()) < .98:
            raise ValueError(f'fixed-set GLN gate unmet: {gate}')
        report['varied_gate'] = mean = gln_stage(training, args.gln_epochs, 'varied GLN', .95)
        if min(mean.values()) < .95:
            raise ValueError(f'varied-set GLN gate unmet: {mean}')

        model.router.requires_grad_(True)
        before = {name: p.detach().clone() for name, p in model.gln.named_parameters()}
        router_data = chunks(*router_batch(model, training), size=args.batch, shuffle=True)
        optimizer = torch.optim.AdamW(model.router.parameters(), lr=args.lr)
        report['router'] = optimise('router', optimizer,
            [(lambda p=p: router_pass(model, p, device)) for p in router_data],
            args.router_epochs, log, .98)
        if not all(torch.equal(before[name], p) for name, p in model.gln.named_parameters()):
            raise AssertionError('router training modified GLN')

    model.requires_grad_(False)
    model.gln.propagation_control.requires_grad_(True)
    frozen = {name: p.detach().clone() for name, p in model.router.named_parameters()}
    frozen.update({name: p.detach().clone() for name, p in model.gln.named_parameters()
                   if not name.startswith('propagation_control')})

    def depth_scores():
        return {str(depth): slim(evaluate(model, problems, device))
                for depth, problems in sorted(held_by_depth.items())}

    if held_by_depth:
        # Same problems, same budgets, only the control head differs: the gap between these two
        # blocks is the control head's contribution, not the GLN's or the router's.
        report['held_by_depth_untrained_head'] = depth_scores()
    if args.control_source == 'on-policy':
        # Two passes: walk the tree with a persistent policy to meet the terminal states at all,
        # then re-collect along the head's own decisions, which is the distribution it is graded on.
        passes, half = {}, max(1, args.control_epochs//2)
        weight = None if args.control_proved_weight == 1.0 else torch.tensor(
            [1., args.control_proved_weight, 1., 1.], device=device)
        report['control_proved_weight'] = args.control_proved_weight
        for mode in ('forced', 'greedy'):
            rows, labels, buckets, stats = onpolicy_control_batch(model, training,
                max_events=args.control_events, mode=mode)
            rows, labels, balance = balance_labels(rows, labels, args.seed,
                per_class=args.control_balance or None, buckets=buckets)
            if len(set(labels)) < 2:
                raise ValueError(f'on-policy collection degenerate ({mode}): {balance["raw"]}')
            data = chunks(torch.stack(rows), torch.tensor(labels), size=args.batch, shuffle=True)
            optimizer = torch.optim.AdamW(model.gln.propagation_control.parameters(), lr=args.lr)
            passes[mode] = optimise(f'control head/{mode}', optimizer,
                [(lambda p=p: onpolicy_control_pass(model, p, device, weight)) for p in data],
                half, log, .98)
            stats['balance'] = balance
            passes[f'stats_{mode}'] = stats
            log(f'  {mode}: {stats["rows"]} rows {balance["raw"]} terminal {stats["terminal"]}')
        report['control_collection'] = dict(source='on-policy', problems=len(training),
            max_events=args.control_events, rows=passes['stats_forced']['rows'],
            passes={mode: passes[mode] for mode in ('forced', 'greedy')},
            stats={mode: passes[f'stats_{mode}'] for mode in ('forced', 'greedy')})
        report['control'] = dict(passes['greedy'], source='on-policy',
            passes={mode: passes[mode] for mode in ('forced', 'greedy')})
    else:
        teacher = control_batch(model, training, config.control_exhaustion)
        report['control_collection'] = dict(source='teacher', problems=len(training),
            raw_events=int(teacher[0].shape[0]),
            labels={CONTROL_NAMES[action]: int((teacher[2] == action).sum()) for action in (0, 1, 2, 3)})
        control_data = chunks(*teacher, size=args.batch, shuffle=True)
        optimizer = torch.optim.AdamW(model.gln.propagation_control.parameters(), lr=args.lr)
        report['control'] = optimise('control head', optimizer,
            [(lambda p=p: control_pass(model, p, device)) for p in control_data],
            args.control_epochs, log, .98)
    live = dict(model.router.named_parameters())
    live.update({name: p for name, p in model.gln.named_parameters() if name in frozen})
    if not all(torch.equal(frozen[name], p) for name, p in live.items()):
        raise AssertionError('control training modified the router or the GLN body')

    report['held'] = {family: evaluate(model, problems, device)
                      for family, problems in heldout.items()}
    report['all_held'] = evaluate(model, [p for group in heldout.values() for p in group], device)
    log(f'held overall: {report["all_held"]}')
    if held_by_depth:
        report['held_by_depth'] = depth_scores()
        log('held by depth (clean_success / control_errors): ' + ' '.join(
            f'{d}: {v["clean_success"]:.3f}/{v["control_errors"]}'
            for d, v in report['held_by_depth'].items()))
    if chain_held:
        report['held_chains'] = slim(evaluate(model, chain_held, device))
    out = Path(args.output)/f'seed-{args.seed}'
    model.save_pretrained(out)
    (out/'report.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    if args.measurements:
        target = Path(args.measurements)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    log(f'saved {out}')
    return report


if __name__ == '__main__':
    main()
