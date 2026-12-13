"""Dump the per-round behaviour of every layer of MixedProofReasoner.

Layers, in the order the executor visits them each round:
  1. address transformer -> which premise node to consume (integer address)
  2. GLN kernel -> node kind, applicability against the knowledge set, consequent
  3. framework -> commit / reject / backtrack / dedup, budget counters
  4. control head -> continue / finish / backtrack / stop, from control_features flags
"""
import io
import json

import torch

from geolognet import MixedProofReasoner

LETTERS = lambda values: ''.join(chr(65 + int(v)) for v in sorted(values))


def node_text(node):
    consequent = chr(65 + node.consequent)
    if not node.antecedents:
        return consequent
    left, right = (chr(65 + v) for v in node.antecedents)
    return f'{left}&{right}>{consequent}' if node.kind == 1 else f'{left}|{right}>{consequent}'


def parse(text):
    from tools.infer_mixed_logic import parse as shared_parse
    return shared_parse(text)


def leaf_addresses(node):
    if node is None:
        return []
    children = getattr(node, 'children', None) or ()
    if not children:
        return [node.address] if node.address is not None else []
    return [value for child in children for value in leaf_addresses(child)]


def describe(state, session, nodes):
    index = session.workspace.remaining_index
    unread = leaf_addresses(index)
    return dict(
        known=LETTERS(state.known),
        goal=chr(65 + state.goal),
        unread=''.join(str(a) for a in unread),
        active_leaves=0 if index is None else index.active,
        stack=len(session.stack),
        lookup_failed=bool(session.lookup_failed),
        repeated_state=bool(session.repeated_state),
        rejected_streak=session.trace.rejected_streak,
        rounds=session.trace.rounds,
        reads=session.trace.reads,
        routes=session.trace.route_actions,
    )


def dump(model, text, limit=40):
    nodes, goal = parse(text)
    session = model.start_reasoning(nodes, goal)
    rows = []
    while not session.done and len(rows) < limit:
        before = describe(session.workspace.state, session, nodes)
        with torch.no_grad():
            head_input, comparison = model.control_features(session.workspace.state, session)
            control = model.gln.propagation_control(head_input)
            flags = [round(float(v), 3) for v in head_input[0, 2:]]
            comparison_probs = [round(float(v), 4) for v in head_input[0, :2]]
            control_probs = [round(float(v), 4) for v in control.softmax(-1)[0]]
        chosen = max(range(4), key=lambda i: control_probs[i])
        controls_before = len(session.trace.controls)
        model.advance_reasoning(session, rounds=1)
        executor = session.trace.controls[controls_before] if len(session.trace.controls) > controls_before else None
        attempt = session.trace.attempts[-1] if session.trace.attempts else {}
        after = describe(session.workspace.state, session, nodes)
        gained = sorted(set(session.workspace.state.known) - set(before['known']))
        rows.append(dict(round=session.trace.rounds, flags=flags, control=control_probs,
            chose=('continue', 'proved', 'backtrack', 'not_proved')[chosen],
            executor=(executor or {}).get('action'), executor_confidence=(executor or {}).get('confidence'),
            exec_depth=(executor or {}).get('depth'), exec_lookup=(executor or {}).get('lookup_failed'),
            exec_repeat=(executor or {}).get('repeated_state'),
            comparison=comparison_probs, address=attempt.get('address'),
            node=node_text(nodes[attempt['address']]) if attempt.get('address') is not None and attempt['address'] < len(nodes) else None,
            kind=attempt.get('kind'), applicable=attempt.get('applicable'),
            derived=attempt.get('derived'), gained=LETTERS(gained),
            backtracks=session.trace.backtracks, duplicates=session.trace.duplicate_states,
            before=before, after=after))
    result = model.reasoning_result(session)
    return dict(problem=text, status=result.status, knowledge=LETTERS(result.knowledge.known),
        reads=session.trace.reads, routes=session.trace.route_actions,
        descriptor_reads=session.trace.descriptor_reads, rounds=session.trace.rounds,
        backtracks=session.trace.backtracks, rejections=sum(1 for a in session.trace.attempts
            if not a['applicable']), kernel_calls=session.trace.kernel_calls,
        comparison_calls=session.trace.comparison_calls, control_calls=session.trace.control_calls,
        peak_stack=session.trace.peak_stack_depth, nodes=len(nodes), rows=rows)


MODELS = {  # python -m tools.walk_mixed_logic_trace

    'fixed-seed-0': 'outputs/mixed-logic-depth-control-20261212/seed-0',
    'legacy-seed-1': 'outputs/mixed-logic-20261212/seed-1',
}
PROBLEMS = [
    'A;B;D;A&B>C;C&D>E;?E:',
    'A;A&B>C;?C:',
    'A;B;A&B>C;C&D>E;E|F>G;?G:',
    'I;S;N;M;E;K;C;I|S>Q;Q&N>V;V&M>P;P&E>Z;Z&K>F;F|C>U;U&O>D;?D:',
]

out = {}
for tag, path in MODELS.items():
    model = MixedProofReasoner.from_pretrained(path)
    print(f'#### {tag} ({model.config.control_exhaustion})')
    for text in PROBLEMS:
        data = dump(model, text)
        out[f'{tag}::{text}'] = data
        print(f'\n== {text}')
        print(f'   status {data["status"]} known {data["knowledge"]} nodes {data["nodes"]} '
              f'reads {data["reads"]} routes {data["routes"]} descr {data["descriptor_reads"]} '
              f'rounds {data["rounds"]} bt {data["backtracks"]} rej {data["rejections"]} '
              f'kernel {data["kernel_calls"]} cmp {data["comparison_calls"]} ctrl {data["control_calls"]} '
              f'peak_stack {data["peak_stack"]}')
        print(f'   {"r":>2} {"addr":>4} {"node":<10} {"kind":<4} {"appl":<5} {"known->":<9} '
              f'{"flags lk,st,unr/n,stk,rnd,unr>0":<38} {"cmp(≠,=)":<18} {"control probs":<36} {"chose/exec":<16}')
        for row in data['rows']:
            kind = {0: 'atom', 1: 'and', 2: 'or'}.get(row['kind'], str(row['kind']))
            decision = f"d{row['exec_depth']},lk{int(bool(row['exec_lookup']))},rp{int(bool(row['exec_repeat']))}"
            print(f'{row["round"]:>2} {str(row["address"]):>4} {str(row["node"]):<10} {kind:<4} '
                  f'{str(row["applicable"]):<5} {row["before"]["known"]}->{row["gained"]:<5} '
                  f'{str(row["flags"]):<38} {str(row["comparison"]):<18} '
                  f'{str(row["control"]):<36} {row["chose"]+"/"+str(row["executor"])}[{decision}]')

io.open('.tmp/trace-dump.json', 'w', encoding='utf-8').write(json.dumps(out, indent=2, ensure_ascii=False))
print('\nwrote .tmp/trace-dump.json')
