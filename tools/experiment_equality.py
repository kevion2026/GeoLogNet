"""Reproducible formal equality experiment on the library's hard-path model.

No symbolic solver runs inside the model. Connected components only label examples.
All held-out and training distributions are saved; oracle reads are diagnostic only.
"""
import argparse
import contextlib
import hashlib
import json
import random
import time
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from geolognet import GeoLogNetForCausalLM, SparseGraphConfig
from geolognet.discrete_propagation import HardController
from geolognet.discrete_tasks import tree_path_labels


ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
HELDOUT = 'EFWXYZ'
TRAIN = ''.join(c for c in ALPHABET if c not in HELDOUT)
VOCAB = ['<pad>', '<eos>', '=', ';', '?', ':', 'T', 'F'] + list(ALPHABET)
# F as output is distinct from the variable F (ID 13).
SYMBOL = {s: 8+i for i, s in enumerate(ALPHABET)}
TRUE, FALSE = 6, 7


def encode(facts, query, truth):
    ids, sources = [], []
    for left, right in facts:
        ids.extend([SYMBOL[left], 2, SYMBOL[right], 3])
        sources.append(len(ids)-2)
    ids.extend([4, SYMBOL[query[0]], 2, SYMBOL[query[1]], 5])
    text = ''.join(f'{a}={b};' for a, b in facts) + f'?{query[0]}={query[1]}:'
    return dict(input_ids=ids+[TRUE if truth else FALSE], target=TRUE if truth else FALSE,
                text=text, facts=facts, query=query, truth=truth, sources=sources)


def encode_completion(facts, start, target, path):
    # Formal task convention: output the opposite terminal endpoint of the unique
    # chain containing start, not an arbitrary logically equivalent variable.
    example = encode(facts, (start, target), True)
    # Remove the proposed endpoint: the model must actually produce it.
    example['input_ids'] = example['input_ids'][:-3] + [SYMBOL[target]]
    example['target'] = SYMBOL[target]
    example['text'] = ''.join(f'{a}={b};' for a, b in facts) + f'?{start}='
    example['task'] = 'complete'
    # Training provenance follows the unique chain. Facts may be reversed/shuffled.
    example['sources'] = []
    for previous, current in zip(path[:-1], path[1:]):
        index = next(i for i, f in enumerate(facts) if set(f) == {previous, current})
        example['sources'].append(index*4 + (0 if facts[index][0] == current else 2))
    return example


def make_example(rng, *, symbols=TRAIN, hops=2, split='train', shuffle=True, task='verify'):
    # A connected chain plus a disconnected two-node component. All query symbols
    # occur in the premises, equally often across positive and negative examples.
    while True:
        names = rng.sample(list(symbols), hops+3)
        chain, unrelated = names[:hops+1], names[hops+1:]
        partition = int(hashlib.sha256(''.join(sorted(chain)).encode()).hexdigest(), 16) % 5
        if split not in ('train', 'combo') or (partition == 0) == (split == 'combo'):
            break
    facts = list(zip(chain[:-1], chain[1:])) + [tuple(unrelated)]
    # Random orientation tests equality symmetry rather than directed copying.
    facts = [(b, a) if rng.random() < .5 else (a, b) for a, b in facts]
    if shuffle:
        rng.shuffle(facts)
    if task == 'complete':
        if rng.random() < .5:
            chain = chain[::-1]
        return encode_completion(facts, chain[0], chain[-1], chain)
    truth = rng.random() < .5
    query = (chain[0], chain[-1] if truth else unrelated[rng.randrange(2)])
    if rng.random() < .5:
        query = query[::-1]
    return encode(facts, query, truth)


def guidance(config, example):
    """Formal execution curriculum, never derives a label from the answer.

    Read the premises in textual order, regardless of query/truth. Control actions
    are keep; choose one expert and bucket consistently to remove irrelevant tasks.
    Query paths are hard tree walks. Evaluation normally receives none of this.
    """
    labels = {}
    for t in range(len(example['input_ids'])):
        events = {'scope.action': 0, 'binding.action': 0, 'plan.action': 0,
                  'index.write': 0, 'copy.source': 0}
        for b in range(config.discrete_blocks):
            events[f'b{b}.expert'] = 0
            for c in range(config.discrete_channels):
                if t:
                    events[f'b{b}.c{c}.entry'] = 0
                    events[f'b{b}.c{c}.offset'] = min(t, config.local_window)-1
        labels[(0, t)] = events
    query_t = len(example['input_ids'])-2
    labels[(0, query_t)].update(tree_path_labels(config, query_t, example['sources']))
    return labels


@contextlib.contextmanager
def conditional_supervision():
    """Drop descendant path labels after a sampled deviation from the teacher path.

    An offset label for a recent-window entry is NOT an offset label for a semantic
    bucket. Keep the parent decision's CE; never apply labels to another state.
    """
    original = HardController.choose
    def choose(controller, name, logits, valid=None):
        target = controller.labels.get(name)
        chosen = original(controller, name, logits, valid)
        legal = [target] if isinstance(target, int) else target
        if legal is not None and chosen not in legal:
            if name.endswith('.entry'):
                prefix = name.rsplit('.', 1)[0]+'.'
                controller.labels = {k: v for k, v in controller.labels.items()
                                     if not k.startswith(prefix) or k == name}
            elif name.endswith('.root') or '.branch' in name:
                prefix = name.rsplit('.', 1)[0]+'.branch'
                controller.labels = {k: v for k, v in controller.labels.items()
                                     if not k.startswith(prefix) or k == name}
        return chosen
    with patch.object(HardController, 'choose', choose):
        yield


def build_sets(size, seed, task='verify'):
    rng = random.Random(seed)
    groups = {}
    for name, options in [
        ('new_combinations', dict(split='combo')),
        ('new_symbols', dict(symbols=HELDOUT, split='unseen')),
        ('longer_chain_3', dict(hops=3, split='combo')),
        ('longer_chain_4', dict(hops=4, split='combo')),
    ]:
        group = [make_example(rng, task=task, **options) for _ in range(size)]
        # Balanced counterfactual queries for every fixed set of facts.
        for i in range(0, size-1, 2):
            if task == 'complete':
                break
            source = group[i]
            a, b = source['query']
            facts = source['facts']
            adjacency = {s: set() for f in facts for s in f}
            for x, y in facts:
                adjacency[x].add(y)
                adjacency[y].add(x)
            component, frontier = set(), [a]
            while frontier:
                node = frontier.pop()
                if node not in component:
                    component.add(node)
                    frontier.extend(adjacency[node]-component)
            candidates = sorted((set(adjacency)-component) if source['truth'] else component-{a})
            group[i+1] = encode(facts, (a, rng.choice(candidates)), not source['truth'])
        groups[name] = group
    groups['literal_examples'] = [
        encode([('A', 'B'), ('B', 'C')], ('A', 'C'), True),
        encode([('Z', 'E'), ('E', 'F')], ('Z', 'F'), True),
        encode([('Z', 'E'), ('Y', 'F')], ('Z', 'F'), False),
        encode([('E', 'Z'), ('F', 'E')], ('F', 'Z'), True),
    ]
    if task == 'complete':
        groups['literal_examples'] = [
            encode_completion([('A', 'B'), ('B', 'C')], 'A', 'C', ['A', 'B', 'C']),
            encode_completion([('Z', 'E'), ('E', 'F')], 'Z', 'F', ['Z', 'E', 'F']),
            encode_completion([('Z', 'E'), ('Y', 'F')], 'Z', 'E', ['Z', 'E']),
            encode_completion([('F', 'E'), ('W', 'X'), ('E', 'Z')], 'Z', 'F', ['Z', 'E', 'F']),
        ]
    return groups


@torch.no_grad()
def evaluate(model, groups, modes=('autonomous', 'guided', 'no_graph_reads'), seed=123):
    original = HardController.choose
    model.eval()
    results = {}
    for mode in modes:
        by_group = {}
        for name, examples in groups.items():
            records = []
            for index, example in enumerate(examples):
                action_labels = guidance(model.config, example)
                def forced(controller, event, logits, valid=None):
                    controller.teacher_force = True
                    return original(controller, event, logits, valid)
                manager = (patch.object(HardController, 'choose', forced) if mode == 'guided' else
                           patch.object(model.discrete, '_route', return_value=None)
                           if mode == 'no_graph_reads' else contextlib.nullcontext())
                ids = torch.tensor([example['input_ids'][:-1]])
                # Only a prefix is supplied; the target token is never a forward input.
                torch.manual_seed(seed+index)
                with manager:
                    out = model(ids, action_labels=action_labels if mode == 'guided' else None)
                logits = out.logits[0, -1].float()
                prediction = int(logits.argmax())
                step = out.discrete_trace.steps[0][-1]
                read = [a for _, _, a in step.addresses]
                assert step.route_steps <= model.config.discrete_route_budget
                assert step.edges_executed <= model.config.discrete_edge_budget
                assert all(a < ids.shape[1]-1 for a in read)
                records.append(dict(text=example['text'], target=example['target'],
                    prediction=prediction, correct=prediction == example['target'],
                    predicted_truth_probability=(float(logits[[FALSE, TRUE]].softmax(0)[1])
                                                 if example.get('task') != 'complete' else None),
                    nll=float(F.cross_entropy(logits[None], torch.tensor([example['target']]))),
                    query_reads=read, premise_recall=len(set(read)&set(example['sources']))/len(example['sources']),
                    route_steps=sum(s.route_steps for s in out.discrete_trace.steps[0]),
                    edges_executed=sum(s.edges_executed for s in out.discrete_trace.steps[0])))
            by_group[name] = dict(n=len(records), accuracy=sum(r['correct'] for r in records)/len(records),
                mean_nll=sum(r['nll'] for r in records)/len(records),
                premise_recall=sum(r['premise_recall'] for r in records)/len(records), records=records)
        results[mode] = by_group
    return results


def run(args):
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    groups = build_sets(args.test_examples, 90210, task=args.task)
    (args.output/'test_set.json').write_text(json.dumps(groups, indent=2)+'\n', encoding='utf-8')
    reports = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        rng = random.Random(seed)
        config = SparseGraphConfig(propagation_architecture='discrete', vocab_size=len(VOCAB),
            discrete_router='linear',
            hidden_size=args.width, max_position_embeddings=64, cluster_count=2, expert_rank=8,
            discrete_channels=1, discrete_blocks=3, discrete_edge_budget=3,
            discrete_route_budget=32, summary_slots=2, local_window=4, stop_head=False)
        model = GeoLogNetForCausalLM(config)
        # Truth classification cannot benefit from historical-token copying.
        # Keep the library unchanged: disable this mode by a frozen gate bias.
        if args.task == 'verify':
            with torch.no_grad():
                model.discrete.copy_gate.weight.zero_()
                model.discrete.copy_gate.bias.fill_(-30)
            model.discrete.copy_gate.requires_grad_(False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        report = dict(seed=seed, config=config.to_dict(), parameters=model.num_parameters(),
                      history=[], trained_symbols=TRAIN, heldout_symbols=HELDOUT, task=args.task)
        report['untrained'] = evaluate(model, groups, modes=('autonomous',))
        seen = set()
        begin = time.perf_counter()
        for step in range(args.steps):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            totals = [0., 0., 0.]
            # Teacher forcing fades; its supervised labels remain available on
            # unforced hard trajectories. No soft path replaces the hard actions.
            ratio = 1.0 if step < args.steps//2 else max(0., 1-(step-args.steps//2)/(args.steps//3))
            for b in range(args.batch_size):
                example = make_example(rng, hops=1 if step < args.steps//5 else 2, task=args.task)
                seen.add(example['text'])
                ids = torch.tensor([example['input_ids']])
                labels = torch.full_like(ids, -100)
                labels[0, -1] = example['target']
                force = rng.random() < ratio
                with conditional_supervision():
                    out = model(ids, labels=labels, action_labels=guidance(config, example),
                                teacher_force_actions=force)
                trace = out.discrete_trace
                # Supervised formal action training reduces the need for RL. A
                # small optional policy term still uses actual answer NLL.
                objective = trace.task_loss + args.action_weight*trace.action_loss
                query_actions = [a.supervised_loss for a in trace.steps[0][-2].actions
                                 if a.supervised_loss is not None and a.name.startswith('b')]
                if query_actions:
                    objective = objective + args.query_action_weight*torch.stack(query_actions).mean()
                if not force and args.policy_weight:
                    objective = objective + args.policy_weight*trace.policy_loss + .01*trace.value_loss
                (objective/args.batch_size).backward()
                totals[0] += float(trace.task_loss.detach())/args.batch_size
                totals[1] += float(trace.action_loss.detach())/args.batch_size
                totals[2] += int(out.logits[0, -2].argmax()) == example['target']
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            report['history'].append(dict(step=step, loss=totals[0], action_loss=totals[1],
                train_accuracy=totals[2]/args.batch_size, force_ratio=ratio, gradient_norm=float(grad)))
            if step % 25 == 0 or step+1 == args.steps:
                print(json.dumps(dict(seed=seed, elapsed=round(time.perf_counter()-begin, 1),
                    **report['history'][-1])), flush=True)
        report['training_seconds'] = time.perf_counter()-begin
        report['unique_train_prompts'] = len(seen)
        (args.output/f'train-prompts-{seed}.json').write_text(json.dumps(sorted(seen), indent=2)+'\n', encoding='utf-8')
        for name, group in groups.items():
            if name != 'literal_examples':
                assert not any(e['text'] in seen for e in group), 'train/test overlap'
        checkpoint = args.output/f'seed-{seed}'
        model.save_pretrained(checkpoint)
        report['evaluation'] = evaluate(model, groups)
        report['train_distribution_diagnostic'] = evaluate(model, {'train_distribution': [make_example(random.Random(i))
            if args.task == 'verify' else make_example(random.Random(i), task=args.task)
            for i in range(8)]}, modes=('autonomous', 'guided'))
        reports.append(report)
        (args.output/f'report-{seed}.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
        print(json.dumps(dict(seed=seed, evaluation={m: {k: round(v['accuracy'], 3)
            for k, v in g.items()} for m, g in report['evaluation'].items()})), flush=True)
    (args.output/'summary.json').write_text(json.dumps(dict(arguments=vars(args)|{'output':str(args.output)},
        vocabulary=VOCAB, reports=reports), indent=2)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--task', choices=['verify', 'complete'], default='verify')
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--width', type=int, default=32)
    parser.add_argument('--lr', type=float, default=.002)
    parser.add_argument('--action-weight', type=float, default=.3)
    parser.add_argument('--query-action-weight', type=float, default=1.)
    parser.add_argument('--policy-weight', type=float, default=0.)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--test-examples', type=int, default=64)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.width, args.test_examples) < 1:
        parser.error('steps, batch-size, width and test-examples must be positive')
    run(args)


if __name__ == '__main__':
    main()
