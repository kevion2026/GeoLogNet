"""Autonomous GLN inference: @and;A;B;A&B>C;?C:

This parser encodes syntax only; it does not calculate entailment or routes.
"""
import argparse
import json
import re
from pathlib import Path

import torch

from geolognet import GeoLogNetForCausalLM
from tools.experiment_strong_logic import NO, YES, serialize


def parse(text):
    match = re.fullmatch(r'@(equality|directed|and|or);(.+);\?([A-Z](?:[=>][A-Z])?):',
                         ''.join(text.split()))
    if not match:
        raise ValueError('expected @family;facts;?query:, e.g. @and;A;B;A&B>C;?C:')
    family, fact_text, query = match.groups()
    facts = []
    for value in fact_text.split(';'):
        if not re.fullmatch(r'[A-Z](?:[=>][A-Z]|[&|][A-Z]>[A-Z])?', value):
            raise ValueError(f'invalid formal fact: {value}')
        if family == 'equality' and not re.fullmatch('[A-Z]=[A-Z]', value):
            raise ValueError('equality facts must be X=Y')
        if family == 'directed' and not re.fullmatch('[A-Z]>[A-Z]', value):
            raise ValueError('directed facts must be X>Y')
        facts.append(tuple(value))
    if family in ('equality','directed') and len(query) != 3:
        raise ValueError('relation query must have two endpoints')
    if family == 'equality' and query[1:2] != '=':
        raise ValueError('equality query must use =')
    if family == 'directed' and query[1:2] != '>':
        raise ValueError('directed query must use >')
    if family in ('and','or') and len(query) != 1:
        raise ValueError('rule query must be one propositional variable')
    return family, facts, tuple(query)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('prompt')
    args = parser.parse_args()
    try:
        family, facts, query = parse(args.prompt)
    except ValueError as error:
        parser.error(str(error))
    torch.set_num_threads(1)
    model = GeoLogNetForCausalLM.from_pretrained(args.checkpoint, strict=True)
    if model.config.discrete_router != 'transformer' or model.config.vocab_size != 42:
        parser.error('checkpoint must be a Transformer-routed strong-logic model')
    ids, _, text = serialize(family, facts, query)
    with torch.inference_mode():
        out = model(torch.tensor([ids]))
    logits = out.logits[0,-1].float()
    prediction = int(logits.argmax())
    trace = out.discrete_trace.steps[0][-1]
    print(json.dumps(dict(prompt=text, predicted='entailed' if prediction == YES else
        'not_entailed' if prediction == NO else f'invalid_token_{prediction}',
        binary_entailment_probability=float(logits[[NO,YES]].softmax(-1)[1]),
        addresses=trace.addresses, route_steps=trace.route_steps,
        router_calls=trace.router_calls, router_max_context=trace.router_max_context), indent=2))


if __name__ == '__main__':
    main()
