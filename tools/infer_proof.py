"""Neural GLN proof steps, using only address decisions from Transformer.

python -m tools.infer_proof outputs/proof-cooperation-main-0/seed-0 'Z=E;E=F;?Z=F'
"""
import argparse
import json
import re
from dataclasses import asdict
from pathlib import Path

import torch

from geolognet import IterativeProofReasoner, ProofFact, SparseProofReasoner


def parse(text):
    text=''.join(text.split()).rstrip(':')
    if ';?' not in text:
        raise ValueError('expected X=Y;Y=Z;?X=Z (or directed X>Y)')
    premises,query_text=text.split(';?')
    def fact(value):
        match=re.fullmatch(r'([A-Z])([=>])([A-Z])',value)
        if not match:
            raise ValueError(f'invalid formal fact: {value}')
        left,operator,right=match.groups()
        return ProofFact(ord(left)-65,ord(right)-65,0 if operator=='=' else 1)
    return [fact(value) for value in premises.split(';') if value],fact(query_text)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('problem')
    args=parser.parse_args()
    try:
        facts,query=parse(args.problem)
    except ValueError as error:
        parser.error(str(error))
    torch.set_num_threads(1)
    loader = (IterativeProofReasoner if (args.checkpoint/'iterative_proof_config.json').is_file()
              else SparseProofReasoner)
    model=loader.from_pretrained(args.checkpoint)
    result=model.reason(facts,query)
    print(json.dumps(asdict(result),indent=2))


if __name__=='__main__':
    main()
