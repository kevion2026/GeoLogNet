"""Aggregate every final seed, with balanced baselines and no best-seed selection."""
import argparse
import json
import statistics
from pathlib import Path


def wilson(correct, total):
    z = 1.96
    p = correct/total
    denominator = 1+z*z/total
    center = (p+z*z/(2*total))/denominator
    radius = z*((p*(1-p)/total+z*z/(4*total*total))**.5)/denominator
    return [max(0.,center-radius), min(1.,center+radius)]


def aggregate(reports):
    result = dict(seeds=[r['seed'] for r in reports],
        architecture='GLN with built-in TransformerRouter; no formal relation-tree helper',
        runs=[], by_group={}, by_family={}, diagnostics={},
        caveat='Seeds share the same fixed test problems. Do not treat them as independent new test cases.')
    for report in reports:
        training = report['history']
        result['runs'].append(dict(seed=report['seed'], parameters=report['parameters'],
            config=report['config'], examples_seen=report['examples_seen'], unique_prompts=report['unique_prompts'],
            seconds=report['training_and_validation_seconds'], history=training,
            validations=report['validations'], untrained=report['untrained']))
    for name in reports[0]['autonomous']:
        groups = [r['autonomous'][name] for r in reports]
        result['by_group'][name] = dict(examples_per_seed=groups[0]['n'],
            accuracy_mean=statistics.mean(g['accuracy'] for g in groups),
            accuracy_min=min(g['accuracy'] for g in groups), accuracy_max=max(g['accuracy'] for g in groups),
            binary_accuracy_mean=statistics.mean(g['binary_accuracy'] for g in groups),
            nll_mean=statistics.mean(g['nll'] for g in groups), majority_baseline=.5,
            individual_seed_intervals={str(r['seed']):wilson(sum(x['correct'] for x in g['records']),g['n'])
                                       for r,g in zip(reports,groups)},
            entailment_recall=statistics.mean(sum(x['correct'] for x in g['records'] if x['expected']==9)
                /sum(x['expected']==9 for x in g['records']) for g in groups),
            non_entailment_recall=statistics.mean(sum(x['correct'] for x in g['records'] if x['expected']==10)
                /sum(x['expected']==10 for x in g['records']) for g in groups),
            premise_recall_mean=statistics.mean(x['premise_recall'] for g in groups for x in g['records']),
            records_by_seed={str(r['seed']):g['records'] for r,g in zip(reports,groups)})
    for family in ('equality','directed','and','or'):
        groups = [g for name,g in result['by_group'].items() if name.startswith(family+'/')]
        result['by_family'][family] = dict(accuracy_mean=statistics.mean(g['accuracy_mean'] for g in groups),
            binary_accuracy_mean=statistics.mean(g['binary_accuracy_mean'] for g in groups),
            groups=len(groups))
    for mode in ('guided_diagnostic','no_reads_diagnostic'):
        result['diagnostics'][mode] = {name:statistics.mean(r[mode][name]['accuracy'] for r in reports)
                                      for name in reports[0][mode]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    reports = [json.loads(p.read_text()) for p in args.reports]
    result = aggregate(reports)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result['by_family'],indent=2))
    for name,g in result['by_group'].items():
        print(name,round(g['accuracy_mean'],4),round(g['binary_accuracy_mean'],4))


if __name__ == '__main__':
    main()
