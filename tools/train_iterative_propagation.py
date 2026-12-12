"""Train GLN continue/finish/backtrack controls, keeping the address router fixed.

Old GLN transition/comparison and Transformer weights are frozen and verified.
Only the new GLN control head learns. Evaluation freely unfolds repeated neural
propagation; no gold proof, source path or symbolic verdict enters inference.
"""
import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from geolognet import IterativeProofReasoner, SparseProofReasoner
from geolognet.iterative_propagation import CONTINUE, PROVED, BACKTRACK, UNPROVED
from tools.audit_proof_roles import branching_tests
from tools.train_proof_cooperation import (evaluate, graph_example, offline_entails, test_sets)


def control_batch(rng, size, max_stack, max_rounds):
    coordinates, metadata, labels = [], [], []
    for i in range(size):
        action = i % 4
        left, right, other, another = rng.sample(range(18), 4)
        if rng.random() < .15:
            right = left
        ql, qr = left, right
        if action != PROVED:
            ql, qr = rng.choice([(other, right), (left, other), (other, another)])
        depth = rng.randint(1, max_stack) if action == BACKTRACK else rng.randint(0, max_stack)
        failed = action in (BACKTRACK, UNPROVED)
        if action == UNPROVED:
            depth = 0
        if action == PROVED:
            failed = bool(rng.randrange(2))
        coordinates.append(F.one_hot(torch.tensor([left, right, ql, qr]), 26).float().T)
        metadata.append([float(failed), float(depth > 0), depth/max_stack,
                         rng.randrange(max_rounds)/max_rounds])
        labels.append(action)
    return torch.stack(coordinates), torch.tensor(metadata), torch.tensor(labels)


def expanded_tests(size=64):
    groups = test_sets(size)
    groups.update(branching_tests(size))
    rng = random.Random(8712)
    for relation, name in [(0,'equality'), (1,'directed')]:
        for hops in (12,20):
            rows = []
            for positive in [True,False]*(size//2):
                while True:
                    e = graph_example(rng, relation, hops=hops,
                                      symbols=tuple(range(26)) if hops==20 else tuple(range(18)))
                    if offline_entails(e) == positive:
                        rows.append(e)
                        break
            groups[f'{name}/chain_{hops}'] = rows
    return groups


def audit_dag(examples, results):
    total, valid, complete, claims, errors = 0, 0, 0, 0, []
    for group, rows in examples.items():
        for e, record in zip(rows, results[group]['records']):
            facts = e['facts']
            initial = dict(subject=e['query']['subject'], object=e['query']['subject'], relation=e['query']['relation'])
            nodes = {}
            sound = {}
            for node in record['derived']:
                total += 1
                sources = node['sources']
                predecessor = nodes.get(sources[0]) if len(sources)==2 else initial
                parent_sound = sound.get(sources[0],False) if len(sources)==2 else True
                address = sources[-1]
                valid_address = 0 <= address < len(facts)
                expected = None
                if predecessor is not None and valid_address:
                    premise = facts[address]
                    if premise['relation']==predecessor['relation']:
                        if premise['subject']==predecessor['object']:
                            expected = premise['object']
                        elif premise['relation']==0 and premise['object']==predecessor['object']:
                            expected = premise['subject']
                correct = (expected is not None and node['subject']==predecessor['subject'] and
                           node['object']==expected and node['relation']==predecessor['relation'] and
                           (len(sources)==1 or sources[0] < node['id']))
                valid += int(correct)
                nodes[node['id']] = node
                sound[node['id']] = bool(correct and parent_sound)
                if not correct:
                    errors.append(dict(group=group,query=e['query'],node=node))
            if record['status']=='proved':
                claims += 1
                endpoint = record.get('final_node')
                conclusion = nodes.get(endpoint,initial)
                matched = all(conclusion[k]==e['query'][k] for k in ('subject','object','relation'))
                complete += int(matched and (sound.get(endpoint,False) if endpoint is not None else True))
    return dict(steps=total,locally_valid_steps=valid,claims=claims,valid_complete_proofs=complete,errors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-checkpoints', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--test-examples', type=int, default=64)
    args = parser.parse_args()
    if min(args.steps,args.batch_size)<1 or args.test_examples<2 or args.test_examples%2:
        parser.error('steps/batch-size positive; test-examples positive even')
    torch.set_num_threads(1)
    args.output.mkdir(parents=True,exist_ok=True)
    tests = expanded_tests(args.test_examples)
    (args.output/'test_set.json').write_text(json.dumps(tests,indent=2)+'\n')
    for seed, checkpoint in enumerate(args.base_checkpoints):
        torch.manual_seed(100+seed)
        rng = random.Random(100+seed)
        base = SparseProofReasoner.from_pretrained(checkpoint)
        model = IterativeProofReasoner.from_step_model(base)
        model.requires_grad_(False)
        model.gln.propagation_control.requires_grad_(True)
        frozen = {name:p.detach().clone() for name,p in model.named_parameters()
                  if not name.startswith('gln.propagation_control.')}
        optimizer = torch.optim.AdamW(model.gln.propagation_control.parameters(),lr=.003)
        history=[]
        started = time.perf_counter()
        for step in range(args.steps):
            x,metadata,labels = control_batch(rng,args.batch_size,model.config.max_stack,model.config.max_rounds)
            with torch.no_grad():
                comparison = model.gln.compare(x)
            optimizer.zero_grad(set_to_none=True)
            logits = model.gln.propagation_control(comparison,metadata)
            loss = F.cross_entropy(logits,labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.gln.propagation_control.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            if step%100==0 or step+1==args.steps:
                record = dict(step=step+1,loss=float(loss.detach()),accuracy=float((logits.argmax(-1)==labels).float().mean()))
                history.append(record)
                print(json.dumps(dict(seed=seed,**record)),flush=True)
        assert all(torch.equal(p,frozen[name]) for name,p in model.named_parameters()
                   if not name.startswith('gln.propagation_control.'))
        report = dict(seed=seed,base_checkpoint=str(checkpoint),config=asdict(model.config),
            controller_parameters=sum(p.numel() for p in model.gln.propagation_control.parameters()),
            control_examples=args.steps*args.batch_size,training_seconds=time.perf_counter()-started,
            history=history,frozen_inference_and_router_verified=True)
        model.eval()
        model.save_pretrained(args.output/f'seed-{seed}')
        report['autonomous'] = evaluate(model,tests)
        report['proof_audit'] = audit_dag(tests,report['autonomous'])
        report['step_model_baseline'] = evaluate(base,{k:v for k,v in tests.items() if k.endswith('branching_dead_end')})
        base.config.max_reads=model.config.max_reads
        base.config.max_route_actions=model.config.max_route_actions
        report['equal_budget_step_baseline']=evaluate(base,{k:v for k,v in tests.items()
            if k.endswith('branching_dead_end') or k.endswith('chain_20')})
        report['without_state_deduplication']=evaluate(model,{k:v for k,v in tests.items()
            if k=='equality/distractors_8'},reason_kwargs={'deduplicate_states':False})
        (args.output/f'report-{seed}.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(dict(seed=seed,final={k:v['strict_success'] for k,v in report['autonomous'].items()},
                             proof_audit=report['proof_audit'])),flush=True)


if __name__=='__main__':
    main()
