"""Summarise all fixed final seeds, with separate address and GLN ablations."""
import argparse
import json
import statistics
from pathlib import Path


def aggregate(paths):
    reports=[json.loads(path.read_text()) for path in paths]
    if any('failure' in r for r in reports):
        raise ValueError('at least one seed failed the local fitting stage; report failure explicitly')
    if len({r['seed'] for r in reports})!=len(reports):
        raise ValueError('duplicate seeds')
    result=dict(seeds=[r['seed'] for r in reports],parameters=reports[0]['parameters'],
        local_training_examples=reports[0]['local_training_examples'],
        model_variant='Structured formal GLN kernel plus address-only Transformer; NOT the old token LM weights.',
        contract='Transformer receives only current lookup identity and local incidence descriptors. Only integer address crosses into GLN.',
        caveat='Fixed formal alphabet, rename-equivariant weights and complete fact parsing. not_proved is not a certified negative.',
        runs=[],groups={},diagnostics={})
    for path,report in zip(paths,reports):
        result['runs'].append(dict(seed=report['seed'],source=str(path),config=report['config'],
            stage_results=report['stage_results'],history=report['history'],
            gln_training_seconds=report['gln_training_seconds'],total_training_seconds=report['total_training_seconds']))
    for name in reports[0]['autonomous']:
        groups=[r['autonomous'][name] for r in reports]
        result['groups'][name]=dict(n_per_seed=groups[0]['n'],
            accuracy=statistics.mean(g['accuracy'] for g in groups),
            positive_recall=statistics.mean(g['positive_recall'] for g in groups),
            false_proof_rate=statistics.mean(g['false_proof_rate'] for g in groups),
            strict_success=statistics.mean(g['strict_success'] for g in groups),
            budget_exhausted_total=sum(g['budget_exhausted'] for g in groups),
            mean_fact_reads=statistics.mean(g['mean_fact_reads'] for g in groups),
            mean_route_actions=statistics.mean(g['mean_route_actions'] for g in groups))
    for mode in ('random_routes','disabled_gln'):
        result['diagnostics'][mode]={name:dict(
            accuracy=statistics.mean(r[mode][name]['accuracy'] for r in reports),
            positive_recall=statistics.mean(r[mode][name]['positive_recall'] for r in reports),
            false_proof_rate=statistics.mean(r[mode][name]['false_proof_rate'] for r in reports))
            for name in reports[0][mode]}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports',type=Path,nargs='+')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=aggregate(args.reports)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='runs'},indent=2))


if __name__=='__main__':
    main()
