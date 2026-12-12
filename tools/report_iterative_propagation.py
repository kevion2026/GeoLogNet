"""Summarise adaptive rounds, proof audits and equal-budget baselines."""
import argparse
import json
import statistics
from pathlib import Path


def aggregate(paths):
    reports=[json.loads(path.read_text()) for path in paths]
    result=dict(seeds=[r['seed'] for r in reports], config=reports[0]['config'],
        controller_parameters=reports[0]['controller_parameters'],
        frozen_inference_and_router_verified=all(r['frozen_inference_and_router_verified'] for r in reports),
        contract='All continue/proved/backtrack/unproved decisions are GLN neural outputs. Transformer returns addresses only.',
        caveat='Fixed formal equality/directed graphs, exact symbol IDs, explicit stack/cache execution. Not a general logic benchmark.',
        runs=[], groups={}, equal_budget_step_baseline={}, no_deduplication={})
    for path,report in zip(paths,reports):
        result['runs'].append(dict(seed=report['seed'],source=str(path),base_checkpoint=report['base_checkpoint'],
            control_examples=report['control_examples'],training_seconds=report['training_seconds'],
            history=report['history'],proof_audit=report['proof_audit']))
    for name in reports[0]['autonomous']:
        groups=[r['autonomous'][name] for r in reports]
        rows=[row for group in groups for row in group['records']]
        result['groups'][name]=dict(n_per_seed=groups[0]['n'],
            strict_success=statistics.mean(g['strict_success'] for g in groups),
            min=min(g['strict_success'] for g in groups),max=max(g['strict_success'] for g in groups),
            false_proof_rate=statistics.mean(g['false_proof_rate'] for g in groups),
            budget_exhausted_total=sum(g['budget_exhausted'] for g in groups),
            control_errors_total=sum(g.get('control_errors',0) for g in groups),
            mean_rounds=statistics.mean(row['rounds'] for row in rows),
            positive_mean_rounds=statistics.mean(row['rounds'] for row in rows if row['target']),
            max_rounds_observed=max(row['rounds'] for row in rows),
            mean_backtracks=statistics.mean(row['backtracks'] for row in rows),
            duplicate_states_total=sum(row.get('duplicate_states',0) for row in rows),
            mean_fact_reads=statistics.mean(row['fact_reads'] for row in rows),
            mean_route_actions=statistics.mean(row['route_actions'] for row in rows))
    for name in reports[0]['equal_budget_step_baseline']:
        result['equal_budget_step_baseline'][name]=statistics.mean(
            r['equal_budget_step_baseline'][name]['strict_success'] for r in reports)
    name='equality/distractors_8'
    if all(name in r['without_state_deduplication'] for r in reports):
        groups=[r['without_state_deduplication'][name] for r in reports]
        result['no_deduplication'][name]=dict(strict_success=statistics.mean(g['strict_success'] for g in groups),
            budget_exhausted_total=sum(g['budget_exhausted'] for g in groups))
    result['proof_audit_totals']={key:sum(r['proof_audit'][key] for r in reports)
        for key in ('steps','locally_valid_steps','claims','valid_complete_proofs')}
    # A concrete model-generated trajectory, not a teacher-selected source path.
    first=reports[0]['autonomous']['directed/branching_dead_end']['records']
    result['example_backtracking']=next((row for row in first if row['target'] and row['backtracks']>0),None)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports',type=Path,nargs='+')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=aggregate(args.reports)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    for name,group in result['groups'].items():
        print(name,group['strict_success'],group['positive_mean_rounds'],group['max_rounds_observed'])
    print('equal-budget step baseline',result['equal_budget_step_baseline'])
    print('proof audit',result['proof_audit_totals'])


if __name__=='__main__':
    main()
