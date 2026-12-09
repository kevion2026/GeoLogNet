"""A tiny Transformer chooses bounded hard branches, never dense history reads.

Formal experiment only: a relation is a four-token page ``X=Y;``. Descriptors
are fixed sums of one-hot symbol features, NOT precomputed reachability/answers.
The Transformer operates over 26 feature coordinates; no symbol-position encoding
makes the router equivariant to variable renaming. It classifies left/right/stop
or a leaf endpoint. It never supplies soft weighted contents to GLN.
"""
import argparse
import contextlib
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from geolognet.discrete_tasks import tree_path_labels
from tools.experiment_equality import (ALPHABET, SYMBOL, TRAIN, build_sets,
                                       guidance, make_example)


class RouteHelper(nn.Module):
    """1-block, width-16 Transformer; fixed 26-token feature context."""
    def __init__(self, width=16, heads=2):
        super().__init__()
        self.config = dict(width=width, heads=heads)
        self.input = nn.Linear(3, width)
        self.kind = nn.Embedding(2, width)
        layer = nn.TransformerEncoderLayer(width, heads, width*2, dropout=0.,
            activation='gelu', batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.action = nn.Linear(width, 3)

    def forward(self, features, kind):
        # features [batch, symbol-coordinates=26, (query,left,right)]
        hidden = self.input(features) + self.kind(kind)[:, None]
        return self.action(self.norm(self.transformer(hidden)).mean(1))

    def save(self, path):
        path.mkdir(parents=True, exist_ok=True)
        (path/'config.json').write_text(json.dumps(self.config)+'\n')
        torch.save(self.state_dict(), path/'model.pt')

    @classmethod
    def load(cls, path):
        path = Path(path)
        model = cls(**json.loads((path/'config.json').read_text()))
        model.load_state_dict(torch.load(path/'model.pt', map_location='cpu', weights_only=True))
        return model.eval()


def onehot(symbol):
    return F.one_hot(torch.tensor(ALPHABET.index(symbol)), 26).float()


@dataclass(frozen=True)
class RelationTree:
    descriptor: torch.Tensor
    children: tuple = ()
    record: int = -1
    active: int = 0
    first: int = 0


def build_tree(facts, start=0):
    if len(facts) == 1:
        return RelationTree(onehot(facts[0][0])+onehot(facts[0][1]), record=start, active=1, first=start)
    middle = len(facts)//2
    left, right = build_tree(facts[:middle], start), build_tree(facts[middle:], start+middle)
    return RelationTree(left.descriptor+right.descriptor, (left, right), active=left.active+right.active, first=start)


def remove_record(tree, address):
    """Path-only persistent update, no rescan of all facts."""
    if not tree.children:
        return RelationTree(torch.zeros_like(tree.descriptor), record=tree.record, active=0, first=tree.first)
    left, right = tree.children
    # Stable record ranges from time-balanced storage, not query relevance.
    if address < right.first:
        left = remove_record(left, address)
    else:
        right = remove_record(right, address)
    return RelationTree(left.descriptor+right.descriptor, (left, right), active=left.active+right.active, first=tree.first)


@dataclass
class RouteTrace:
    records: list = field(default_factory=list)
    sources: list = field(default_factory=list)
    symbols: list = field(default_factory=list)
    decisions: list = field(default_factory=list)
    descriptors_read: int = 0
    tree_updates: int = 0
    token_reads: int = 0
    stopped: bool = False
    budget_exhausted: bool = False
    index_nodes_built: int = 0
    index_token_reads: int = 0


def decide(model, query, left, right, kind):
    features = torch.stack((onehot(query), left, right), -1)[None]
    return int(model(features, torch.tensor([kind]))[0].argmax())


@torch.inference_mode()
def route(model, facts, start, *, hops=3, route_budget=32):
    """Only reads bounded child descriptors and the chosen raw four-token page.

    No targets, source labels, adjacency solver, equality comparisons or gold path
    are used. The helper predicts both branch and which endpoint to continue from.
    """
    model.eval()
    tree = build_tree(facts)
    if not facts:
        raise ValueError('formal routing requires at least one relation')
    if hops < 1 or route_budget < 1:
        raise ValueError('hops and route_budget must be positive')
    trace = RouteTrace(symbols=[start], index_nodes_built=2*len(facts)-1, index_token_reads=4*len(facts))
    current = start
    for _ in range(hops):
        node = tree
        while node.children:
            if len(trace.decisions) >= route_budget:
                trace.budget_exhausted = True
                return trace
            left, right = node.children
            action = decide(model, current, left.descriptor, right.descriptor, 0)
            trace.decisions.append(dict(kind='branch', action=action))
            trace.descriptors_read += 2
            if action == 2:
                trace.stopped = True
                return trace
            node = node.children[action]
        if not node.active:
            trace.stopped = True
            return trace
        if len(trace.decisions) >= route_budget:
            trace.budget_exhausted = True
            return trace
        left, right = facts[node.record]
        endpoint = decide(model, current, onehot(left), onehot(right), 1)
        trace.decisions.append(dict(kind='endpoint', action=endpoint))
        trace.token_reads += 4
        if endpoint == 2:
            trace.stopped = True
            return trace
        # Hard raw-address read, no probability mixture of endpoint embeddings.
        current = (left, right)[endpoint]
        trace.records.append(node.record)
        trace.sources.append(4*node.record + (0 if endpoint == 0 else 2))
        trace.symbols.append(current)
        tree = remove_record(tree, node.record)
        trace.tree_updates += 1
    trace.budget_exhausted = not trace.stopped
    return trace


def training_batch(rng, size, symbols=TRAIN):
    """Local provenance labels; no complete test query or answer in the inputs."""
    features, kinds, labels = [], [], []
    for _ in range(size):
        kind = rng.randrange(2)
        query = rng.choice(symbols)
        if kind == 0:
            # Bucket descriptors with zero/one possible containing child. Variable
            # counts and scale vary so one fixed tree shape cannot be memorised.
            left, right = torch.zeros(26), torch.zeros(26)
            label = rng.randrange(3)
            other = [s for s in symbols if s != query]
            for destination in (left, right):
                for _ in range(rng.randrange(0, 9)):
                    destination += onehot(rng.choice(other))
            if label != 2:
                (left, right)[label][ALPHABET.index(query)] += rng.randrange(1, 3)
        else:
            left_symbol, right_symbol = rng.sample(list(symbols), 2)
            if rng.random() < .15:
                query = rng.choice([s for s in symbols if s not in (left_symbol, right_symbol)])
                label = 2
            else:
                query = rng.choice([left_symbol, right_symbol])
                label = 1 if query == left_symbol else 0
            left, right = onehot(left_symbol), onehot(right_symbol)
        features.append(torch.stack((onehot(query), left, right), -1))
        kinds.append(kind)
        labels.append(label)
    return torch.stack(features), torch.tensor(kinds), torch.tensor(labels)


@torch.inference_mode()
def evaluate_routes(model, groups):
    result = {}
    for name, examples in groups.items():
        rows = []
        for example in examples:
            trace = route(model, example['facts'], example['query'][0], hops=4)
            gold = example['sources']
            rows.append(dict(text=example['text'], expected=example['query'][1],
                predicted=trace.symbols[-1], exact_endpoint=trace.symbols[-1] == example['query'][1],
                gold_sources=gold, **vars(trace)))
        result[name] = dict(n=len(rows), endpoint_accuracy=sum(r['exact_endpoint'] for r in rows)/len(rows),
            exact_path_accuracy=sum(r['sources'] == r['gold_sources'] for r in rows)/len(rows), records=rows)
    return result


@contextlib.contextmanager
def helper_actions(model, example, trace):
    """Use only helper-predicted addresses to control library hard routes.

    Pure formal keep/expert controls are the same execution convention as warmup.
    Gold provenance is explicitly erased BEFORE constructing action labels.
    """
    blank = dict(example, sources=[])
    labels = guidance(model.config, blank)
    if trace.sources:
        query_t = len(example['input_ids'])-2
        labels[(0, query_t)].update(tree_path_labels(model.config, query_t, trace.sources))
    yield labels


@torch.inference_mode()
def evaluate_hybrid(helper, gln, groups, mode='helper'):
    gln.eval()
    results = {}
    for name, examples in groups.items():
        records = []
        for e in examples:
            trace = (route(helper, e['facts'], e['query'][0], hops=gln.config.discrete_blocks)
                     if mode == 'helper' else RouteTrace(symbols=[e['query'][0]]))
            with helper_actions(gln, e, trace) as actions:
                out = gln(torch.tensor([e['input_ids'][:-1]]), hard_action_overrides=actions)
            predicted = int(out.logits[0, -1].argmax())
            records.append(dict(text=e['text'], expected=e['target'], predicted=predicted,
                correct=predicted == e['target'], helper_endpoint=trace.symbols[-1],
                gln_route_steps=sum(s.route_steps for s in out.discrete_trace.steps[0]),
                gln_descriptors_read=sum(s.descriptors_read for s in out.discrete_trace.steps[0]),
                gln_token_reads=sum(s.token_nodes_read for s in out.discrete_trace.steps[0]),
                **vars(trace)))
        results[name] = dict(n=len(records), accuracy=sum(r['correct'] for r in records)/len(records), records=records)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--test-examples', type=int, default=64)
    parser.add_argument('--gln', type=Path, nargs='*', default=[])
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    groups = build_sets(args.test_examples, 90210, task='complete')
    all_reports = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        rng = random.Random(seed)
        model = RouteHelper()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
        history, start = [], time.perf_counter()
        for step in range(args.steps):
            model.train()
            features, kind, labels = training_batch(rng, args.batch_size)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features, kind)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if step % 100 == 0 or step+1 == args.steps:
                record = dict(step=step+1, loss=float(loss.detach()),
                    accuracy=float((logits.argmax(-1) == labels).float().mean()))
                history.append(record)
                print(json.dumps(dict(seed=seed, elapsed=round(time.perf_counter()-start, 1), **record)), flush=True)
        report = dict(seed=seed, parameters=sum(p.numel() for p in model.parameters()),
            training_seconds=time.perf_counter()-start, history=history,
            examples=args.steps*args.batch_size, trained_symbols=TRAIN,
            evaluation=evaluate_routes(model, groups), hybrid={})
        model.save(args.output/f'seed-{seed}')
        if args.gln:
            from geolognet import GeoLogNetForCausalLM
            for checkpoint in args.gln:
                gln = GeoLogNetForCausalLM.from_pretrained(checkpoint, strict=True)
                report['hybrid'][str(checkpoint)] = evaluate_hybrid(model, gln, groups)
        all_reports.append(report)
        (args.output/f'report-{seed}.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(dict(seed=seed, endpoint={k: v['endpoint_accuracy']
            for k, v in report['evaluation'].items()}, hybrid={p: {k: v['accuracy'] for k, v in g.items()}
            for p, g in report['hybrid'].items()})), flush=True)
    (args.output/'summary.json').write_text(json.dumps(all_reports, indent=2)+'\n')


if __name__ == '__main__':
    main()
