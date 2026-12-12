"""Staged formal proof training. Router predicts addresses; GLN proves steps.

1. Overfit fixed local transitions/comparisons with independent loss normalisation.
2. Train GLN on varied one-step proof transitions, including invalid premises.
3. Freeze GLN; train address-only Transformer on local index provenance.
4. Evaluate FREE hard routing + FREE GLN intermediate predictions on held-out graphs.
No proof labels, symbolic closure or gold endpoints are passed into model inference.
"""
import argparse
import hashlib
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from geolognet.proof_cooperation import ProofConfig, ProofFact, SparseProofReasoner


TRAIN_SYMBOLS = tuple(range(18))
TEST_SYMBOLS = tuple(range(18, 26))


def signature_split(values):
    # ALL values here are actually visible; no unused guard variable enters this partition.
    text = ','.join(map(str, sorted(set(values))))
    return int(hashlib.sha256(text.encode()).hexdigest(), 16) % 5


def transition_batch(rng, size, symbols=TRAIN_SYMBOLS):
    x, meta, subjects, objects, valid = [], [], [], [], []
    for i in range(size):
        anchor, frontier, other, distractor = rng.sample(list(symbols), 4)
        if rng.random() < .25:
            anchor = frontier  # first read has only a goal workspace, no preceding proof
        if rng.random() < .1:
            other = anchor  # returning to the query's start is a valid cycle transition
        relation = rng.randrange(2)
        applicable = bool(i % 2)
        if not applicable and other == frontier:
            other = distractor  # keep reverse/disjoint negatives genuinely invalid
        left, right, read_relation, available = frontier, other, relation, 1
        if relation == 0 and rng.random() < .5:
            left, right = right, left
        if not applicable:
            mode = rng.randrange(4)
            if mode == 0:
                left, right = distractor, other
            elif mode == 1:
                read_relation = 1-relation
            elif mode == 2:
                available = 0
            elif relation == 1:
                left, right = other, frontier  # no reverse directed inference
            else:
                left, right = distractor, other
        features = F.one_hot(torch.tensor([anchor, frontier, left, right]), 26).float().T
        if not available:
            features[:, 2:] = 0
        x.append(features)
        meta.append([relation == 0, relation == 1, bool(available and read_relation == 0),
                     bool(available and read_relation == 1), bool(available)])
        subjects.append(anchor)
        objects.append(other)
        valid.append(int(applicable))
    return torch.stack(x), torch.tensor(meta).float(), torch.tensor(subjects), torch.tensor(objects), torch.tensor(valid)


def comparison_batch(rng, size, symbols=TRAIN_SYMBOLS):
    rows, labels = [], []
    for i in range(size):
        left, right, other, another = rng.sample(list(symbols), 4)
        if rng.random() < .15:
            right = left
        query_left, query_right = left, right
        label = i % 2
        if not label:
            choices = [(other, right), (left, other), (other, another)]
            if left != right:
                choices.append((right, left))
            query_left, query_right = rng.choice(choices)
        rows.append(F.one_hot(torch.tensor([left, right, query_left, query_right]), 26).float().T)
        labels.append(label)
    return torch.stack(rows), torch.tensor(labels)


def router_batch(rng, size, symbols=TRAIN_SYMBOLS):
    rows, legal = [], []
    for i in range(size):
        frontier = rng.choice(symbols)
        others = [x for x in symbols if x != frontier]
        left, right = torch.zeros(26), torch.zeros(26)
        for descriptor in (left, right):
            for _ in range(rng.randrange(0, 17)):
                descriptor[rng.choice(others)] += 1
        target = rng.randrange(4)
        allowed = torch.zeros(3, dtype=torch.bool)
        if target == 2:
            allowed[2] = True
        else:
            if target in (0, 3):
                left[frontier] += rng.randrange(1, 4)
                allowed[0] = True
            if target in (1, 3):
                right[frontier] += rng.randrange(1, 4)
                allowed[1] = True
        query = F.one_hot(torch.tensor(frontier), 26).float()
        rows.append(torch.stack((query, left, right), -1))
        legal.append(allowed)
    return torch.stack(rows), torch.stack(legal)


def gln_loss(model, transition, comparison):
    x, metadata, subject, obj, valid = transition
    result = model.gln(x, metadata)
    mask = valid.bool()
    applicable = F.cross_entropy(result.applicable_logits, valid)
    if mask.any():
        lhs = F.cross_entropy(result.subject_logits[mask], subject[mask])
        rhs = F.cross_entropy(result.object_logits[mask], obj[mask])
    else:
        lhs = rhs = applicable*0
    comparison_logits = model.gln.compare(comparison[0])
    judge = F.cross_entropy(comparison_logits, comparison[1])
    # Four independent tasks; easy invalid/keep events never dilute endpoint labels.
    loss = applicable+lhs+rhs+judge
    metrics = dict(loss=float(loss.detach()), applicability=float((result.applicable_logits.argmax(-1)==valid).float().mean()),
        subject=float((result.subject_logits.argmax(-1)[mask]==subject[mask]).float().mean()) if mask.any() else 0.,
        object=float((result.object_logits.argmax(-1)[mask]==obj[mask]).float().mean()) if mask.any() else 0.,
        judgment=float((comparison_logits.argmax(-1)==comparison[1]).float().mean()))
    return loss, metrics


def graph_example(rng, relation, hops=2, *, symbols=TRAIN_SYMBOLS, split='test',
                  distractors=1, reverse_query=False, incoming=False, cycle=False):
    while True:
        values = rng.sample(list(symbols), hops+3)
        partition = signature_split(values)
        if split == 'unseen' or (partition >= 2 if split == 'train' else partition == 1):
            break
    chain, unrelated = values[:hops+1], values[-2:]
    facts = [ProofFact(a, b, relation) for a,b in zip(chain[:-1], chain[1:])]
    if relation == 0:
        facts = [ProofFact(f.object, f.subject, relation) if rng.random()<.5 else f for f in facts]
    if incoming:
        facts.append(ProofFact(unrelated[0], chain[0], relation))
    else:
        facts.append(ProofFact(*unrelated, relation))
    if cycle:
        facts.append(ProofFact(chain[-1], chain[0], relation))
    for _ in range(max(0,distractors-1)):
        facts.append(ProofFact(*rng.choice([unrelated, unrelated[::-1]]), relation))
    positive = bool(rng.randrange(2))
    start, target = chain[0], chain[-1] if positive else unrelated[-1]
    if reverse_query:
        start, target = (chain[0], chain[-1]) if positive else (chain[-1], chain[0])
    if relation == 0 and rng.random()<.5 and not cycle:
        # Reverse equality queries remain valid; both endpoints of negative examples
        # remain in separate components, with a unique continuation from either end.
        start, target = target, start
    rng.shuffle(facts)
    return dict(facts=[asdict(f) for f in facts], query=asdict(ProofFact(start,target,relation)),
                positive=positive, hops=hops, variables=values)


def offline_entails(e):
    """Independent evaluation labeller ONLY. The model module never imports this."""
    query = ProofFact(**e['query'])
    seen, frontier = set(), [query.subject]
    while frontier:
        current = frontier.pop()
        if current in seen:
            continue
        seen.add(current)
        for item in e['facts']:
            fact = ProofFact(**item)
            if fact.relation != query.relation:
                continue
            if fact.subject == current:
                frontier.append(fact.object)
            if query.relation == 0 and fact.object == current:
                frontier.append(fact.subject)
    return query.object in seen


def test_sets(size=64, seed=61212):
    rng, groups = random.Random(seed), {}
    for relation, name in [(0,'equality'),(1,'directed')]:
        cases = [('new_combinations',{}),('unseen_symbols',dict(symbols=TEST_SYMBOLS,split='unseen')),
                 ('chain_4',dict(hops=4)),('chain_6',dict(hops=6)),
                 ('distractors_8',dict(distractors=8)),('cycles',dict(cycle=True))]
        if relation == 1:
            cases += [('reverse',dict(reverse_query=True)),('incoming_distractor',dict(incoming=True))]
        for case, options in cases:
            rows = []
            for wanted in [True,False]*(size//2):
                while True:
                    e = graph_example(rng, relation, **options)
                    # Check all stress cases against independent semantics, rather
                    # than assuming an inserted cycle/incoming edge preserves labels.
                    e['positive'] = offline_entails(e)
                    if e['positive'] == wanted:
                        rows.append(e)
                        break
            groups[f'{name}/{case}'] = rows
    return groups


def symbol_name(i):
    return chr(65+i)


def fact_text(f):
    return symbol_name(f['subject'])+('=' if f['relation']==0 else '>')+symbol_name(f['object'])


@torch.inference_mode()
def evaluate(model, groups, *, random_routes=False, disable_gln=False, reason_kwargs=None):
    model.eval()
    results = {}
    generator = torch.Generator().manual_seed(7)
    for name, examples in groups.items():
        records = []
        for e in examples:
            facts = [ProofFact(**f) for f in e['facts']]
            query = ProofFact(**e['query'])
            output = model.reason(facts,query, random_routes=random_routes, disable_gln=disable_gln,
                                  generator=generator, **(reason_kwargs or {}))
            records.append(dict(facts=[fact_text(f) for f in e['facts']], query=fact_text(e['query']),
                target=e['positive'], status=output.status,
                correct=(output.status=='proved') == e['positive'],
                **asdict(output.trace)))
        exhausted = sum(r['status']=='budget_exhausted' for r in records)
        results[name] = dict(n=len(records), accuracy=sum(r['correct'] for r in records)/len(records),
            positive_recall=sum(r['correct'] for r in records if r['target'])/sum(r['target'] for r in records),
            false_proof_rate=sum(r['status']=='proved' for r in records if not r['target'])/sum(not r['target'] for r in records),
            budget_exhausted=exhausted,
            control_errors=sum(r['status']=='control_error' for r in records),
            # An exhausted query must NOT be counted as a certified negative.
            strict_success=sum(r['correct'] and r['status'] not in ('budget_exhausted','control_error') for r in records)/len(records),
            mean_fact_reads=sum(r['fact_reads'] for r in records)/len(records),
            mean_route_actions=sum(r['route_actions'] for r in records)/len(records),
            mean_rounds=sum(r.get('rounds',0) for r in records)/len(records),
            mean_backtracks=sum(r.get('backtracks',0) for r in records)/len(records), records=records)
    return results


def train(args):
    torch.set_num_threads(1)
    args.output.mkdir(parents=True,exist_ok=True)
    tests = test_sets(args.test_examples)
    (args.output/'test_set.json').write_text(json.dumps(tests,indent=2)+'\n')
    for seed in args.seeds:
        torch.manual_seed(seed)
        rng = random.Random(seed)
        model = SparseProofReasoner(ProofConfig())
        gln_optimizer = torch.optim.AdamW(model.gln.parameters(),lr=.003)
        report = dict(seed=seed,config=asdict(model.config),
            parameters={name:sum(p.numel() for p in module.parameters()) for name,module in [('gln',model.gln),('router',model.router)]},
            history=[],stage_results={})
        started = time.perf_counter()
        fixed_transition = transition_batch(rng,64)
        fixed_comparison = comparison_batch(rng,64)
        # Stage 1: a genuine fixed-dataset fitting test, independent of routing.
        for step in range(args.overfit_steps):
            model.gln.train()
            gln_optimizer.zero_grad(set_to_none=True)
            loss,metrics = gln_loss(model,fixed_transition,fixed_comparison)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.gln.parameters(),1.,error_if_nonfinite=True)
            gln_optimizer.step()
            if step%100 == 0:
                print(json.dumps(dict(seed=seed,stage='fixed_gln',step=step,**metrics)),flush=True)
        with torch.no_grad():
            _,fitting = gln_loss(model,fixed_transition,fixed_comparison)
        report['stage_results']['fixed_gln'] = fitting
        if min(fitting[k] for k in ('applicability','subject','object','judgment')) < .98:
            report['failure'] = 'fixed local GLN fitting failed; autonomous evaluation is withheld'
            (args.output/f'report-{seed}.json').write_text(json.dumps(report,indent=2)+'\n')
            print(json.dumps(dict(seed=seed,**report['stage_results'],failure=report['failure'])),flush=True)
            continue
        # Stage 2: independent losses for transition validity, both endpoints and
        # query comparison; no easy keep/slot actions exist in this proof model.
        for step in range(args.gln_steps):
            batch = transition_batch(rng,args.batch_size)
            comparison = comparison_batch(rng,args.batch_size)
            gln_optimizer.zero_grad(set_to_none=True)
            loss,metrics = gln_loss(model,batch,comparison)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.gln.parameters(),1.,error_if_nonfinite=True)
            gln_optimizer.step()
            if step%100 == 0 or step+1 == args.gln_steps:
                record = dict(stage='varied_gln',step=step+1,**metrics)
                report['history'].append(record)
                print(json.dumps(dict(seed=seed,**record)),flush=True)
        with torch.no_grad():
            _,validation = gln_loss(model,transition_batch(random.Random(888),512),comparison_batch(random.Random(777),512))
        report['stage_results']['gln_validation'] = validation
        report['gln_training_seconds'] = time.perf_counter()-started
        # Freeze the reasoning engine completely during address training.
        model.gln.eval().requires_grad_(False)
        before = {name:p.detach().clone() for name,p in model.gln.named_parameters()}
        optimizer = torch.optim.AdamW(model.router.parameters(),lr=.002)
        for step in range(args.router_steps):
            model.router.train()
            features,allowed = router_batch(rng,args.batch_size)
            optimizer.zero_grad(set_to_none=True)
            logits = model.router(features)
            loss = -torch.logsumexp(F.log_softmax(logits,-1).masked_fill(~allowed,-torch.inf),-1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.router.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            if step%200 == 0 or step+1 == args.router_steps:
                accuracy = allowed.gather(1,logits.argmax(-1)[:,None]).float().mean()
                record = dict(stage='address_router',step=step+1,loss=float(loss.detach()),accuracy=float(accuracy))
                report['history'].append(record)
                print(json.dumps(dict(seed=seed,**record)),flush=True)
        assert all(torch.equal(p,before[name]) for name,p in model.gln.named_parameters()),'router training modified GLN'
        report['total_training_seconds'] = time.perf_counter()-started
        report['local_training_examples'] = dict(fixed_gln_unique=64,
            varied_transition=args.gln_steps*args.batch_size, varied_judgment=args.gln_steps*args.batch_size,
            router_actions=args.router_steps*args.batch_size)
        model.eval()
        model.save_pretrained(args.output/f'seed-{seed}')
        report['autonomous'] = evaluate(model,tests)
        diagnostic = {name:rows[:16] for name,rows in tests.items() if name.endswith('new_combinations')}
        report['random_routes'] = evaluate(model,diagnostic,random_routes=True)
        report['disabled_gln'] = evaluate(model,diagnostic,disable_gln=True)
        report['evaluation_contract'] = 'No labels, source paths or target endpoints enter the router or the GLN transition. Only GLN compare sees final query.'
        (args.output/f'report-{seed}.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(dict(seed=seed,final={k:v['strict_success'] for k,v in report['autonomous'].items()})),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    parser.add_argument('--overfit-steps',type=int,default=600)
    parser.add_argument('--gln-steps',type=int,default=800)
    parser.add_argument('--router-steps',type=int,default=800)
    parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--test-examples',type=int,default=64)
    args=parser.parse_args()
    if min(args.overfit_steps,args.gln_steps,args.router_steps,args.batch_size)<1 or args.test_examples<2 or args.test_examples%2:
        parser.error('steps/batch-size positive; test-examples positive even')
    train(args)


if __name__=='__main__':
    main()
