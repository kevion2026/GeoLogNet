"""Aggregate router seeds x previously trained GLN seeds without picking winners."""
import argparse
import json
import statistics
from pathlib import Path


def aggregate(paths, controls=None):
    reports = [json.loads(path.read_text()) for path in paths]
    result = dict(router_parameters=reports[0]['parameters'], seeds=[r['seed'] for r in reports],
        local_training_examples_per_seed=reports[0]['examples'],
        total_helper_training_seconds=sum(r['training_seconds'] for r in reports),
        note='Formal pages, exact count descriptors and rename-equivariant features; not a natural-language benchmark.',
        route_results={}, hybrid_results={}, runs=[])
    for name in reports[0]['evaluation']:
        result['route_results'][name] = dict(
            endpoint_accuracy=statistics.mean(r['evaluation'][name]['endpoint_accuracy'] for r in reports),
            exact_path_accuracy=statistics.mean(r['evaluation'][name]['exact_path_accuracy'] for r in reports),
            examples_per_seed=reports[0]['evaluation'][name]['n'])
        values = [group[name]['accuracy'] for r in reports for group in r['hybrid'].values()]
        result['hybrid_results'][name] = dict(accuracy=statistics.mean(values),
            min=min(values), max=max(values), router_gln_pairs=len(values)) if values else None
    for report, path in zip(reports, paths):
        result['runs'].append(dict(source=str(path), seed=report['seed'], history=report['history'],
            evaluation={name: {k: v for k, v in group.items() if k != 'records'}
                        for name, group in report['evaluation'].items()},
            hybrid={checkpoint: {name: {k: v for k, v in group.items() if k != 'records'}
                for name, group in groups.items()} for checkpoint, groups in report['hybrid'].items()}))
    if controls:
        data = json.loads(controls.read_text())
        result['controls'] = dict(untrained_router={k: v['endpoint_accuracy'] for k, v in data['untrained_helper'].items()},
            fixed_controls_no_helper={name: statistics.mean(group[name]['accuracy']
                for group in data['fixed_controls'].values()) for name in reports[0]['evaluation']})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports', type=Path, nargs='+')
    parser.add_argument('--controls', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = aggregate(args.reports, args.controls)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'runs'}, indent=2))


if __name__ == '__main__':
    main()
