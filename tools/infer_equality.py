"""Use a trained experimental checkpoint without a solver or routing labels.

python -m tools.infer_equality outputs/equality-completion-20261209/seed-0 'Z=E;E=F;?Z='
"""
import argparse
import json
import re
from pathlib import Path

import torch

from geolognet import GeoLogNetForCausalLM
from tools.experiment_equality import SYMBOL
from tools.report_equality import token_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('prompt')
    parser.add_argument('--route-helper', type=Path)
    args = parser.parse_args()
    vocabulary = dict(SYMBOL, **{'=': 2, ';': 3, '?': 4, ':': 5})
    try:
        ids = [vocabulary[c] for c in args.prompt if not c.isspace()]
    except KeyError as error:
        parser.error(f'unknown formal character {error.args[0]!r}')
    if not ids or ids[-1] not in (2, 5):
        parser.error('completion ends with =; verification ends with :')
    torch.set_num_threads(1)
    model = GeoLogNetForCausalLM.from_pretrained(args.checkpoint, strict=True)
    if model.config.propagation_architecture != 'discrete' or model.config.vocab_size != 34:
        parser.error('checkpoint is not the formal equality experimental model')
    helper_trace = None
    with torch.inference_mode():
        if args.route_helper:
            from tools.equality_route_helper import RouteHelper, helper_actions, route
            compact = ''.join(args.prompt.split())
            match = re.fullmatch(r'((?:[A-Z]=[A-Z];)+)\?([A-Z])=', compact)
            if not match:
                parser.error('helper currently expects formal endpoint prompt, e.g. Z=E;E=F;?Z=')
            facts = [tuple(f.split('=')) for f in match[1].split(';') if f]
            helper = RouteHelper.load(args.route_helper)
            helper_trace = route(helper, facts, match[2], hops=model.config.discrete_blocks)
            example = dict(input_ids=ids+[0], sources=[], facts=facts,
                           query=(match[2], None))
            with helper_actions(model, example, helper_trace) as actions:
                out = model(torch.tensor([ids]), hard_action_overrides=actions)
        else:
            out = model(torch.tensor([ids]))
    scores, indices = out.logits[0, -1].float().softmax(-1).topk(5)
    trace = out.discrete_trace.steps[0][-1]
    print(json.dumps(dict(prompt=args.prompt, prediction=token_text(int(indices[0])),
        top_tokens=[dict(token=token_text(int(i)), probability=float(p)) for p, i in zip(scores, indices)],
        addresses=trace.addresses, route_steps=trace.route_steps,
        edges_executed=trace.edges_executed,
        helper=vars(helper_trace) if helper_trace is not None else None), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
