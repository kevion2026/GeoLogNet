"""Formal logic benchmark for the actual built-in Transformer-routed GLN.

No relation-tree helper or symbolic answer module runs in model inference.
Ground truth comes from independent graph/least-fixed-point semantics OFFLINE.
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from geolognet import GeoLogNetForCausalLM, SparseGraphConfig
from geolognet.discrete_tasks import tree_path_labels
from tools.experiment_equality import conditional_supervision


LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
TRAIN_LETTERS, UNSEEN_LETTERS = LETTERS[:18], LETTERS[18:]
FAMILIES = ('equality', 'directed', 'and', 'or')
PAD, EOS, EQUAL, IMPLIES, AND, OR, END, QUERY, ANSWER, YES, NO = range(11)
FAMILY_IDS = dict(zip(FAMILIES, range(11, 15)))
SYMBOL = {s: 16+i for i, s in enumerate(LETTERS)}
VOCAB_SIZE = 42


def solve(family, facts, query):
    """Offline labelling semantics; never called by predict/evaluate/model."""
    if family in ('equality', 'directed'):
        seen, frontier = set(), [query[0]]
        while frontier:
            current = frontier.pop()
            if current in seen:
                continue
            seen.add(current)
            for fact in facts:
                left, _, right = fact
                if current == left:
                    frontier.append(right)
                if family == 'equality' and current == right:
                    frontier.append(left)
        return query[-1] in seen
    known = {f[0] for f in facts if len(f) == 1}
    while True:
        before = len(known)
        for f in facts:
            if len(f) == 3 and f[0] in known:
                known.add(f[-1])
            elif len(f) == 5:
                condition = (f[0] in known and f[2] in known) if f[1] == '&' else (f[0] in known or f[2] in known)
                if condition:
                    known.add(f[-1])
        if len(known) == before:
            return query[0] in known


def serialize(family, facts, query):
    operators = {'=': EQUAL, '>': IMPLIES, '&': AND, '|': OR}
    ids, sources = [FAMILY_IDS[family], END], []
    for fact in facts:
        ids.extend(SYMBOL[c] if c in SYMBOL else operators[c] for c in fact)
        sources.append(len(ids)-1)
        ids.append(END)
    ids.append(QUERY)
    ids.extend(SYMBOL[c] if c in SYMBOL else operators[c] for c in query)
    ids.append(ANSWER)
    text = f'@{family};' + ';'.join(''.join(f) for f in facts) + ';?' + ''.join(query) + ':'
    return ids, sources, text


def example(rng, family, hops=2, *, symbols=TRAIN_LETTERS, split='train', pattern='normal', distractors=1):
    required = hops+4
    if len(symbols) < required:
        raise ValueError('not enough distinct variables')
    while True:
        names = rng.sample(list(symbols), required)
        partition = int(hashlib.sha256(''.join(sorted(names)).encode()).hexdigest(), 16) % 5
        if split not in ('train', 'validation', 'test') or partition == {'train': 2, 'validation': 0, 'test': 1}[split] or (split == 'train' and partition >= 2):
            break
    chain = names[:hops+1]
    guard, other, unreachable = names[-3:]
    if family in ('equality', 'directed'):
        facts = [(a, '=' if family == 'equality' else '>', b) for a, b in zip(chain[:-1], chain[1:])]
        if family == 'equality':
            facts = [(f[2], '=', f[0]) if rng.random() < .5 else f for f in facts]
        facts.append((other, '=' if family == 'equality' else '>', unreachable))
        truth = bool(rng.randrange(2))
        if family == 'directed' and pattern == 'reverse':
            query = (chain[0], '>', chain[-1]) if truth else (chain[-1], '>', chain[0])
        else:
            query = (chain[0], '=' if family == 'equality' else '>', chain[-1] if truth else unreachable)
            if family == 'equality' and rng.random() < .5:
                query = query[::-1]
        if pattern == 'cycle':
            facts.append((chain[-1], '=' if family == 'equality' else '>', chain[0]))
    else:
        op = '&' if family == 'and' else '|'
        facts = [(chain[0],), (chain[0], op, guard, '>', chain[1])]
        if family == 'and':
            facts.append((guard,))
        facts.extend((a, '>', b) for a, b in zip(chain[1:-1], chain[2:]))
        facts.append((other, '>', unreachable))
        truth = bool(rng.randrange(2))
        query = (chain[-1] if truth else unreachable,)
        if pattern == 'missing_premise':
            query = (chain[-1],)
            if not truth:
                facts = [(other,) if f == (chain[0],) else f for f in facts]
        if pattern == 'cycle':
            facts.append((chain[-1], '>', chain[0]))
        if family == 'or' and rng.random() < .5:
            # One premise suffices on either side of OR, unlike AND.
            facts[1] = (guard, op, chain[0], '>', chain[1])
    for _ in range(max(0, distractors-1)):
        facts.append((other, '=' if family == 'equality' else '>', unreachable))
    rng.shuffle(facts)
    ids, sources, text = serialize(family, facts, query)
    actual = solve(family, facts, query)
    if actual != truth:
        raise AssertionError((family, pattern, facts, query, actual, truth))
    return dict(family=family, hops=hops, facts=facts, query=query, text=text,
        input_ids=ids, target=YES if truth else NO, truth=truth, sources=sources,
        pattern=pattern, variables=names)


def balanced(rng, size, **options):
    rows = []
    for truth in [True, False]*(size//2):
        while True:
            e = example(rng, **options)
            if e['truth'] == truth:
                rows.append(e)
                break
    rng.shuffle(rows)
    return rows


def build_test(size=32, seed=71399, split='test'):
    rng, groups = random.Random(seed), {}
    for family in FAMILIES:
        for name, settings in [
            ('new_combinations', dict()),
            ('unseen_symbols', dict(symbols=UNSEEN_LETTERS, split='unseen')),
            ('chain_3', dict(hops=3)), ('chain_4', dict(hops=4)),
            ('distractors_4', dict(distractors=4)),
            ('cycles', dict(pattern='cycle')),
        ]:
            options = dict(family=family, hops=2, split=split)
            options.update(settings)
            groups[f'{family}/{name}'] = balanced(rng, size, **options)
    groups['directed/reverse'] = balanced(rng, size, family='directed', pattern='reverse', split=split)
    for family in ('and', 'or'):
        groups[f'{family}/missing_premise'] = balanced(rng, size, family=family, pattern='missing_premise', split=split)
    return groups


def guidance(config, e):
    """Read premise endpoints in TEXT order, irrespective of answer/query proof.

    All ordinary token actions are formal execution conventions. This reduces
    irrelevant discrete search but does not supply a symbolic proof to inference.
    """
    actions = {}
    for t in range(len(e['input_ids'])):
        events = {'scope.action': 0, 'binding.action': 0, 'plan.action': 0,
                  'index.write': 0, 'copy.source': 0}
        for block in range(config.discrete_blocks):
            events[f'b{block}.expert'] = 0
            for channel in range(config.discrete_channels):
                if t:
                    events[f'b{block}.c{channel}.entry'] = 0
                    events[f'b{block}.c{channel}.offset'] = min(t, config.local_window)-1
        actions[(0, t)] = events
    actions[(0, len(e['input_ids'])-1)].update(tree_path_labels(config, len(e['input_ids'])-1, e['sources']))
    return actions


@torch.inference_mode()
def evaluate(model, groups, *, guided=False, no_reads=False):
    from unittest.mock import patch
    from geolognet.discrete_propagation import HardController
    import contextlib
    model.eval()
    results = {}
    original = HardController.choose
    def forced(controller, name, logits, valid=None):
        controller.teacher_force = True
        return original(controller, name, logits, valid)
    for group, rows in groups.items():
        records = []
        for e in rows:
            manager = (patch.object(HardController, 'choose', forced) if guided else
                       patch.object(model.discrete, '_route', return_value=None) if no_reads
                       else contextlib.nullcontext())
            with manager:
                out = model(torch.tensor([e['input_ids']]), action_labels=guidance(model.config, e) if guided else None)
            logits = out.logits[0, -1].float()
            prediction = int(logits.argmax())
            trace = out.discrete_trace.steps[0]
            for t, step in enumerate(trace):
                assert step.route_steps <= model.config.discrete_route_budget
                assert step.edges_executed <= model.config.discrete_edge_budget
                assert step.router_max_context <= model.discrete.router.max_context_tokens
                assert all(a < t for _, _, a in step.addresses)
            record = dict(text=e['text'], expected=e['target'], prediction=prediction,
                correct=prediction == e['target'], probability=float(logits[[NO, YES]].softmax(-1)[1]),
                nll=float(F.cross_entropy(logits[None], torch.tensor([e['target']]))),
                premise_recall=len({a for _, _, a in trace[-1].addresses}&set(e['sources']))/len(e['sources']),
                addresses=trace[-1].addresses,
                router_calls=sum(s.router_calls for s in trace),
                router_attention_pairs=sum(s.router_attention_pairs for s in trace),
                token_reads=sum(s.token_nodes_read for s in trace))
            records.append(record)
        results[group] = dict(n=len(records), accuracy=sum(r['correct'] for r in records)/len(records),
            binary_accuracy=sum((r['probability'] >= .5) == (r['expected'] == YES) for r in records)/len(records),
            nll=sum(r['nll'] for r in records)/len(records), records=records)
    return results


def train(args):
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    tests = build_test(args.test_examples)
    validation = {f'{f}/validation': balanced(random.Random(512+i), 8, family=f, split='validation')
                  for i, f in enumerate(FAMILIES)}
    (args.output/'test_set.json').write_text(json.dumps(tests, indent=2)+'\n')
    (args.output/'validation_set.json').write_text(json.dumps(validation, indent=2)+'\n')
    test_texts = {e['text'] for group in tests.values() for e in group}
    for seed in args.seeds:
        torch.manual_seed(seed)
        rng = random.Random(seed)
        config = SparseGraphConfig(propagation_architecture='discrete', discrete_router='transformer',
            vocab_size=VOCAB_SIZE, hidden_size=args.width, max_position_embeddings=128,
            cluster_count=2, expert_rank=8, discrete_channels=1, discrete_blocks=args.blocks,
            discrete_edge_budget=args.blocks, discrete_route_budget=96, summary_slots=2,
            router_width=args.router_width, router_history=4, router_descriptor_tokens=6,
            local_window=4, stop_head=False)
        model = GeoLogNetForCausalLM(config)
        with torch.no_grad():
            model.discrete.copy_gate.weight.zero_()
            model.discrete.copy_gate.bias.fill_(-30)
        model.discrete.copy_gate.requires_grad_(False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        checkpoint_path = args.output/f'resume-{seed}.pt'
        if args.resume and not checkpoint_path.exists():
            raise FileNotFoundError(f'no resumable state for seed {seed}: {checkpoint_path}')
        resume = torch.load(checkpoint_path, map_location='cpu', weights_only=False) if args.resume else None
        report = resume['report'] if resume else dict(seed=seed, config=config.to_dict(), parameters=model.num_parameters(),
            arguments=vars(args)|{'output':str(args.output)}, history=[], validations=[], examples_seen=0,
            untrained=evaluate(model, validation), test_provenance='fixed before any training, never used for selection')
        seen, training_rows, started = set(), [], time.perf_counter()
        first_update, previous_seconds = 0, 0.
        if resume:
            if resume['config'] != config.to_dict():
                raise ValueError('resume configuration differs from saved model')
            for key in ('steps', 'batch_size', 'lr', 'action_weight', 'policy_weight'):
                if report['arguments'][key] != getattr(args, key):
                    raise ValueError(f'resume training argument differs: {key}')
            model.load_state_dict(resume['model'])
            optimizer.load_state_dict(resume['optimizer'])
            rng.setstate(resume['rng'])
            torch.set_rng_state(resume['torch_rng'])
            seen, training_rows = set(resume['seen']), resume['training_rows']
            first_update, previous_seconds = resume['next_update'], resume['elapsed']
            print(json.dumps(dict(seed=seed, resumed_update=first_update)), flush=True)
        def save_resume(next_update):
            payload = dict(config=config.to_dict(), model=model.state_dict(), optimizer=optimizer.state_dict(),
                report=report, rng=rng.getstate(), torch_rng=torch.get_rng_state(), seen=sorted(seen),
                training_rows=training_rows, next_update=next_update,
                elapsed=previous_seconds+time.perf_counter()-started)
            temporary = checkpoint_path.with_suffix('.tmp')
            torch.save(payload, temporary)
            temporary.replace(checkpoint_path)
        for update in range(first_update, args.steps):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            force_ratio = max(0., 1-(update/args.steps-.4)/.4)
            family = FAMILIES[(update*args.batch_size) % len(FAMILIES)]
            running, action_losses, correct = 0., 0., 0
            for i in range(args.batch_size):
                family = FAMILIES[(update*args.batch_size+i) % len(FAMILIES)]
                e = example(rng, family, hops=1 if update < args.steps*.15 else rng.choice((1, 2)),
                            pattern='missing_premise' if family in ('and', 'or') and rng.random()<.25 else
                                    'reverse' if family == 'directed' and rng.random()<.25 else 'normal')
                assert e['text'] not in test_texts
                seen.add(e['text'])
                training_rows.append(dict(text=e['text'], target=e['target']))
                ids = torch.tensor([e['input_ids']+[e['target']]])
                labels = torch.full_like(ids, -100)
                labels[0, -1] = e['target']
                force = rng.random() < force_ratio
                with conditional_supervision():
                    out = model(ids, labels=labels, action_labels=guidance(config, e), teacher_force_actions=force)
                trace = out.discrete_trace
                objective = trace.task_loss + args.action_weight*trace.action_loss
                if not force and args.policy_weight:
                    objective = objective + args.policy_weight*trace.policy_loss + .01*trace.value_loss
                if not torch.isfinite(objective):
                    raise RuntimeError('nonfinite objective')
                (objective/args.batch_size).backward()
                running += float(trace.task_loss.detach())/args.batch_size
                action_losses += float(trace.action_loss.detach())/args.batch_size
                correct += int(out.logits[0, -2].argmax()) == e['target']
                report['examples_seen'] += 1
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            record = dict(update=update+1, family=family, answer_loss=running, action_loss=action_losses,
                accuracy=correct/args.batch_size, teacher_ratio=min(1., force_ratio), gradient_norm=float(norm),
                seconds=previous_seconds+time.perf_counter()-started)
            report['history'].append(record)
            if update % 20 == 0 or update+1 == args.steps:
                print(json.dumps(dict(seed=seed, **record)), flush=True)
            if (update+1) % args.checkpoint_every == 0:
                save_resume(update+1)
            if (args.output/'PAUSE').exists():
                save_resume(update+1)
                print(json.dumps(dict(seed=seed, paused_update=update+1)), flush=True)
                return
            if (update+1) % args.validate_every == 0 or update+1 == args.steps:
                result = evaluate(model, validation)
                report['validations'].append(dict(update=update+1,
                    metrics={k:{a:b for a,b in v.items() if a!='records'} for k,v in result.items()}))
                model.save_pretrained(args.output/f'seed-{seed}'/'latest')
                (args.output/f'partial-{seed}.json').write_text(json.dumps(report, indent=2)+'\n')
                print(json.dumps(dict(seed=seed, update=update+1, validation={k:v['accuracy'] for k,v in result.items()})), flush=True)
                save_resume(update+1)
        report['training_and_validation_seconds'] = previous_seconds+time.perf_counter()-started
        report['unique_prompts'] = len(seen)
        model.save_pretrained(args.output/f'seed-{seed}'/'final')
        report['autonomous'] = evaluate(model, tests)
        diagnostic = {k:v[:4] for k,v in tests.items() if k.endswith('new_combinations')}
        report['guided_diagnostic'] = evaluate(model, diagnostic, guided=True)
        report['no_reads_diagnostic'] = evaluate(model, diagnostic, no_reads=True)
        (args.output/f'train-{seed}.json').write_text(json.dumps(training_rows, indent=2)+'\n')
        (args.output/f'report-{seed}.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(dict(seed=seed, final={k:v['accuracy'] for k,v in report['autonomous'].items()})), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--width', type=int, default=24)
    parser.add_argument('--router-width', type=int, default=16)
    parser.add_argument('--blocks', type=int, default=3)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--action-weight', type=float, default=.3)
    parser.add_argument('--policy-weight', type=float, default=0.)
    parser.add_argument('--validate-every', type=int, default=100)
    parser.add_argument('--test-examples', type=int, default=16)
    parser.add_argument('--checkpoint-every', type=int, default=10)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if min(args.steps,args.batch_size,args.width,args.blocks,args.validate_every,args.checkpoint_every) < 1 or args.test_examples<2 or args.test_examples%2:
        parser.error('sizes must be positive and test-examples must be positive even >=2')
    train(args)


if __name__ == '__main__':
    main()
