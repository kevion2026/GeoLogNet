"""Independent role/step audit, including adversarial branching beyond training.

No audit predicate is imported by the model or used to repair its predictions.
All randomised-GLN results retain the trained address Transformer unchanged.
"""
import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import torch

from geolognet import ProofConfig, ProofFact, SparseProofReasoner
from tools.train_proof_cooperation import evaluate, fact_text, offline_entails, test_sets


def branching_tests(size=64, seed=1213):
    rng,groups=random.Random(seed),{}
    for relation,name in [(0,'equality'),(1,'directed')]:
        rows=[]
        for positive in [True,False]*(size//2):
            a,b,c,d,e,f=rng.sample(range(18),6)
            # One valid two-hop path, an outgoing dead end, disconnected goal option.
            facts=[ProofFact(a,b,relation),ProofFact(b,c,relation),ProofFact(a,d,relation),ProofFact(e,f,relation)]
            rng.shuffle(facts)
            row=dict(facts=[asdict(x) for x in facts],query=asdict(ProofFact(a,c if positive else f,relation)),positive=positive)
            assert offline_entails(row)==positive
            rows.append(row)
        groups[name+'/branching_dead_end']=rows
    return groups


def audit_steps(examples,results):
    sound,total,invalid,proven,valid_proven=0,0,[],0,0
    for group,rows in examples.items():
        for example,record in zip(rows,results[group]['records']):
            query=ProofFact(**example['query'])
            facts=[ProofFact(**f) for f in example['facts']]
            current=ProofFact(query.subject,query.subject,query.relation)
            previous=None
            all_sound=True
            for index,node in enumerate(record['derived']):
                total+=1
                address=node['sources'][-1]
                premise=facts[address]
                other=None
                if premise.relation==query.relation:
                    if premise.subject==current.object:
                        other=premise.object
                    elif query.relation==0 and premise.object==current.object:
                        other=premise.subject
                correct=(other is not None and node['subject']==current.subject and node['object']==other
                         and node['relation']==query.relation and node['id']==len(facts)+index
                         and node['sources']==([previous] if previous is not None else [])+[address])
                sound+=int(correct)
                all_sound=all_sound and correct
                if not correct:
                    invalid.append(dict(group=group,query=asdict(query),node=node))
                current=ProofFact(node['subject'],node['object'],node['relation'])
                previous=node['id']
            if record['status']=='proved':
                proven+=1
                valid_proven+=int(all_sound and current==query)
    return dict(local_steps=total,locally_sound_steps=sound,local_soundness=sound/max(1,total),
        proved_queries=proven,valid_complete_proofs=valid_proven,
        complete_proof_soundness=valid_proven/max(1,proven),invalid_steps=invalid)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    examples=test_sets(64)
    small={k:v for k,v in examples.items() if k.endswith('new_combinations')}
    stress=branching_tests(64)
    reports=[]
    for i,checkpoint in enumerate(args.checkpoints):
        model=SparseProofReasoner.from_pretrained(checkpoint)
        autonomous=evaluate(model,examples)
        proof_audit=audit_steps(examples,autonomous)
        # Every conclusion module is freshly random; trained router untouched.
        torch.manual_seed(900+i)
        ablation=SparseProofReasoner(model.config).eval()
        ablation.router.load_state_dict(model.router.state_dict())
        random_gln=evaluate(ablation,small)
        # A purely neural-system test of directed symmetry breaking. The helper
        # sees identical symbol-incidence descriptors for both orientations.
        literals=[([ProofFact(25,4),ProofFact(4,5)],ProofFact(25,5)),
                  ([ProofFact(0,1,1),ProofFact(1,2,1)],ProofFact(0,2,1)),
                  ([ProofFact(1,0,1),ProofFact(2,1,1)],ProofFact(0,2,1)),
                  ([ProofFact(0,1,1),ProofFact(1,2,0)],ProofFact(0,2,0)),
                  ([],ProofFact(0,0,0))]
        literal_records=[]
        for facts,query in literals:
            output=model.reason(facts,query)
            literal_records.append(dict(facts=[fact_text(asdict(f)) for f in facts],query=fact_text(asdict(query)),
                status=output.status,derived=output.trace.derived,attempts=output.trace.attempts))
        report=dict(checkpoint=str(checkpoint),proof_audit=proof_audit,
            random_gln_trained_router=random_gln,branching_stress=evaluate(model,stress),literals=literal_records)
        reports.append(report)
        print(json.dumps(dict(checkpoint=str(checkpoint),proof_audit=proof_audit,
            random_gln={k:v['accuracy'] for k,v in random_gln.items()},
            branching={k:v['strict_success'] for k,v in report['branching_stress'].items()})),flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(reports,indent=2)+'\n')


if __name__=='__main__':
    main()
