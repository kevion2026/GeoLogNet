"""Aggregate all final checkpoints; never select the best seed by test accuracy."""
import argparse
import json
import statistics
from pathlib import Path

from tools.experiment_equality import ALPHABET, FALSE, TRUE


def token_text(token):
    if token == TRUE:
        return '<true>'
    if token == FALSE:
        return '<false>'
    if 8 <= token < 34:
        return ALPHABET[token-8]
    return ['<pad>', '<eos>', '=', ';', '?', ':'][token] if token < 6 else str(token)


def aggregate(paths):
    reports = [json.loads(p.read_text(encoding='utf-8')) for p in paths]
    result = dict(runs=[], aggregate={})
    for report, path in zip(reports, paths):
        task = report.get('task', 'verify')
        run = dict(task=task, seed=report['seed'], source=str(path), parameters=report['parameters'],
                   training_seconds=report['training_seconds'],
                   unique_train_prompts=report['unique_train_prompts'], metrics={})
        run['history'] = report['history']
        for mode, groups in report['evaluation'].items():
            metrics = {}
            for name, group in groups.items():
                records = group['records']
                item = {k: v for k, v in group.items() if k != 'records'}
                if task == 'verify':
                    item['binary_accuracy'] = sum((r['predicted_truth_probability'] >= .5)
                        == (r['target'] == TRUE) for r in records)/len(records)
                    if name != 'literal_examples':
                        item['counterfactual_pair_accuracy'] = statistics.mean(
                            a['correct'] and b['correct'] for a, b in zip(records[::2], records[1::2]))
                if name == 'literal_examples':
                    item['examples'] = [dict(text=r['text'], expected=token_text(r['target']),
                        predicted=token_text(r['prediction']), correct=r['correct']) for r in records]
                metrics[name] = item
            run['metrics'][mode] = metrics
        run['untrained'] = {mode: {name: {k: v for k, v in group.items() if k != 'records'}
            for name, group in groups.items()} for mode, groups in report['untrained'].items()}
        result['runs'].append(run)
    for task in sorted({r['task'] for r in result['runs']}):
        selected = [r for r in result['runs'] if r['task'] == task]
        by_mode = {}
        for mode in selected[0]['metrics']:
            by_group = {}
            for name in selected[0]['metrics'][mode]:
                fields = ['accuracy', 'mean_nll', 'premise_recall']
                if task == 'verify':
                    fields.append('binary_accuracy')
                    if name != 'literal_examples':
                        fields.append('counterfactual_pair_accuracy')
                by_group[name] = {field: dict(mean=statistics.mean(r['metrics'][mode][name][field] for r in selected),
                    min=min(r['metrics'][mode][name][field] for r in selected),
                    max=max(r['metrics'][mode][name][field] for r in selected)) for field in fields}
            by_mode[mode] = by_group
        result['aggregate'][task] = dict(seeds=[r['seed'] for r in selected], results=by_mode)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = aggregate(args.reports)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    for task, data in result['aggregate'].items():
        for mode, groups in data['results'].items():
            print(task, mode, {name: round(g['accuracy']['mean'], 4) for name, g in groups.items()})


if __name__ == '__main__':
    main()
