"""Constructed tasks with causal provenance, never inferred labels for ordinary text."""
import random


def tree_path_labels(config, position, sources):
    """Known source addresses -> hard branch labels, without inspecting node contents.

    All earlier tokens must be valid (no padding). Sources are chronological token
    addresses supplied by the task generator, one per reasoning block.
    """
    labels, steps, edges = {}, 0, 0
    if not sources or position == 0:
        return labels
    levels = [level for level in range(position.bit_length()) if position & (1 << level)]
    starts, start = {}, 0
    for level in reversed(levels):
        starts[level] = start
        start += 1 << level
    for block in range(config.discrete_blocks):
        address = sources[min(block, len(sources)-1)]
        if not 0 <= address < position:
            raise ValueError('source must be in the visible prefix')
        level = next(k for k in levels if starts[k] <= address < starts[k] + (1 << k))
        for channel in range(config.discrete_channels):
            if steps >= config.discrete_route_budget or edges >= config.discrete_edge_budget:
                continue
            prefix = f'b{block}.c{channel}'
            labels[prefix+'.entry'], labels[prefix+'.root'] = 4, level
            steps += 1
            left, depth = starts[level], level
            while steps < config.discrete_route_budget:
                steps += 1
                if depth == 0:
                    edges += 1
                    break
                if config.discrete_router == 'transformer':
                    if steps+2 > config.discrete_route_budget:
                        break
                    steps += 2  # both opened child descriptions share route budget
                half = 1 << (depth-1)
                branch = int(address >= left+half)
                labels[prefix+f'.branch{steps}'] = branch
                left += branch*half
                depth -= 1
    if edges:
        labels['copy.source'] = edges-1
    return labels


def constructed_task(config, kind='lookup', seed=0, distance=12, chain_length=2, depth=2):
    """Small symbolic token curriculum: IDs 2..7 syntax, 8..23 names, 32..47 values.

    Returns input IDs, answer-only LM labels and explicit (batch, time) action labels.
    These are mechanism tasks, not a natural-language quality benchmark.
    """
    if config.vocab_size < 64:
        raise ValueError('constructed tasks require vocab_size >= 64')
    if kind not in {'lookup', 'successor', 'pointer', 'assignment', 'scope', 'sum', 'negative'}:
        raise ValueError(f'unknown task {kind}')
    rng = random.Random(seed)
    tokens, sources, controls = [], [], {}
    key, value = rng.randrange(8, 16), rng.randrange(32, 48)
    if kind in {'lookup', 'successor', 'negative'}:
        insert = rng.randrange(distance+1)
        for i in range(distance+1):
            if i == insert:
                tokens.extend([2, key, value])
                sources = [len(tokens)-1]
            else:
                tokens.extend([2, rng.randrange(16, 24), rng.randrange(32, 48)])
        tokens.extend([3 if kind != 'successor' else 4, key])
        answer = value if kind != 'negative' else 5
        if kind == 'negative':
            tokens[-1] = 24  # absent key: generate, do not copy a distractor
            sources = []
    elif kind == 'pointer':
        length = min(max(1, chain_length), 7)
        names = rng.sample(list(range(8, 24)), length+1)
        records = [(names[i], names[i+1]) for i in range(length)] + [(names[-1], value)]
        rng.shuffle(records)
        addresses = {}
        for k, v in records:
            tokens.extend([2, k, v])
            addresses[k] = len(tokens)-1
        tokens.extend([3, names[0]])
        sources = [addresses[k] for k in names]
        answer = value
    elif kind in {'assignment', 'scope'}:
        tokens.extend([2, key, value])
        controls[2] = {'binding.action': 1, 'binding.slot': 0}
        sources = [2]
        if kind == 'scope':
            if not 1 <= depth <= config.scope_depth:
                raise ValueError('depth must fit scope_depth')
            for _ in range(depth):
                controls[len(tokens)] = {'scope.action': 1}
                tokens.append(6)
        replacement = 32 + ((value-32+1) % 16)
        tokens.extend([2, key, replacement])
        controls[len(tokens)-1] = {'binding.action': 1, 'binding.slot': 0}
        if kind == 'scope':
            for _ in range(depth):
                controls[len(tokens)] = {'scope.action': 2}
                tokens.append(7)
        else:
            sources = [len(tokens)-1]
            value = replacement
        tokens.extend([3, key])
        answer = value
    else:
        # Exact modulo sum requires several raw values; sources are distinct.
        values = [rng.randrange(32, 48) for _ in range(max(2, chain_length))]
        for v in values:
            tokens.extend([2, key, v])
            sources.append(len(tokens)-1)
        tokens.append(4)
        answer = 32 + sum(v-32 for v in values) % 16
    query_position = len(tokens)-1
    tokens.append(answer)
    if len(tokens) > config.max_position_embeddings:
        raise ValueError('constructed task exceeds context limit')
    actions = {}
    for t in range(len(tokens)):
        actions[(0, t)] = {'scope.action': 0, 'binding.action': 0, 'plan.action': 0}
        actions[(0, t)].update(controls.get(t, {}))
    actions[(0, query_position)].update(tree_path_labels(config, query_position, sources))
    labels = [-100]*len(tokens)
    labels[-1] = answer
    return tokens, labels, actions, sources
