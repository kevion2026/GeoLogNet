"""Ordered neural memory with bounded parent-to-child message propagation.

Address selection is discrete; message weights, summaries and evidence encodings
are learned. The two hops share a total node-scoring budget. Parent nodes are
read only after every child has committed, so no future summary is exposed.
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

import torch
from torch import nn

from .memory import bounded_indices


def weights(scores, allowed):
    empty = ~allowed.any(-1, keepdim=True)
    safe = scores.masked_fill(~allowed, float('-inf')).masked_fill(empty, 0)
    return safe.float().softmax(-1).to(scores.dtype).masked_fill(~allowed, 0)


@dataclass
class NeuralBank:
    keys: torch.Tensor
    summaries: torch.Tensor
    evidence: torch.Tensor
    tokens: torch.Tensor
    valid: torch.Tensor
    ends: tuple
    parent_keys: torch.Tensor
    parent_summaries: torch.Tensor
    count: int


@dataclass
class MemoryRead:
    hidden: torch.Tensor
    copy_ids: torch.Tensor
    copy_weights: torch.Tensor
    copy_gate: torch.Tensor
    first_nodes: torch.Tensor
    second_leaves: torch.Tensor
    visited: torch.Tensor
    read_nodes: torch.Tensor
    token_candidates: int


class NeuralMemory(nn.Module):
    """Several ordered summaries per leaf, exact evidence behind each leaf."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        width = config.hidden_size
        self.norm = nn.LayerNorm(width)
        self.encoder = nn.GRU(width, width, batch_first=True)
        self.summary_queries = nn.Parameter(torch.randn(config.summary_slots, width) / math.sqrt(width))
        self.key_queries = nn.Parameter(torch.randn(config.node_keys, width) / math.sqrt(width))
        self.copy_gate = nn.Linear(width, 1)

    def pool(self, evidence, valid, queries):
        score = torch.einsum('sd,bntd->bnst', queries, evidence) / math.sqrt(evidence.shape[-1])
        attention = weights(score, valid[:, :, None].expand_as(score))
        return torch.einsum('bnst,bntd->bnsd', attention, evidence)

    def encode(self, source, valid):
        # source: [B,N,T,D]. Each leaf is encoded in original token order.
        batch, nodes, length, width = source.shape
        if not nodes:
            return (source.new_empty(batch, 0, self.config.node_keys, width),
                    source.new_empty(batch, 0, self.config.summary_slots, width), source)
        clean = source.masked_fill(~valid.unsqueeze(-1), 0)
        encoded, _ = self.encoder(self.norm(clean).reshape(batch * nodes, length, width))
        evidence = self.norm(encoded.reshape_as(source) + clean)
        evidence = evidence.masked_fill(~valid.unsqueeze(-1), 0)
        return self.pool(evidence, valid, self.key_queries), self.pool(
            evidence, valid, self.summary_queries), evidence

    def parents(self, summaries, valid):
        batch, count, slots, width = summaries.shape
        fan = self.config.leaf_fanout
        groups = count // fan
        children = summaries[:, :groups * fan].reshape(batch, groups, fan * slots, width)
        mask = valid[:, :groups * fan].any(-1).reshape(batch, groups, fan)
        mask = mask[..., None].expand(-1, -1, -1, slots).reshape(batch, groups, fan * slots)
        # Leaf summaries already encode order. Child order is retained as a fixed
        # positional signal, rather than being lost in a commutative parent mean.
        position = torch.arange(fan * slots, device=summaries.device, dtype=torch.float32)
        frequency = torch.arange(width, device=summaries.device, dtype=torch.float32) + 1
        signal = torch.sin(position[:, None] / frequency.sqrt()[None]).to(summaries.dtype)
        children = children + signal[None, None]
        return self.pool(children, mask, self.key_queries), self.pool(children, mask, self.summary_queries)

    def bank(self, source, tokens, valid, ends, *, capacity=None):
        keys, summaries, evidence = self.encode(source, valid)
        parent_keys, parent_summaries = self.parents(summaries, valid)
        result = NeuralBank(keys, summaries, evidence, tokens, valid, tuple(ends),
                            parent_keys, parent_summaries, len(ends))
        if capacity is not None:
            return self.reserve(result, capacity)
        return result

    def reserve(self, bank, capacity):
        """Allocate once for streaming; only completed leaves become addressable."""
        def reserve_tensor(value, size):
            target = value.new_zeros(value.shape[0], size, *value.shape[2:])
            target[:, :value.shape[1]] = value
            return target
        capacity = max(capacity, bank.count)
        return NeuralBank(*(reserve_tensor(getattr(bank, name), capacity) for name in
                            ('keys', 'summaries', 'evidence', 'tokens', 'valid')),
                          bank.ends,
                          reserve_tensor(bank.parent_keys, capacity // self.config.leaf_fanout),
                          reserve_tensor(bank.parent_summaries, capacity // self.config.leaf_fanout),
                          bank.count)

    def append(self, bank, source, tokens, valid, end):
        index = bank.count
        keys, summaries, evidence = self.encode(source[:, None], valid[:, None])
        for name, value in (('keys', keys), ('summaries', summaries), ('evidence', evidence),
                            ('tokens', tokens[:, None]), ('valid', valid[:, None])):
            getattr(bank, name)[:, index:index + 1] = value
        bank.count += 1
        bank.ends = (*bank.ends, int(end))
        fan = self.config.leaf_fanout
        if bank.count % fan == 0:
            keys, summaries = self.parents(bank.summaries[:, bank.count - fan:bank.count],
                                           bank.valid[:, bank.count - fan:bank.count])
            group = bank.count // fan - 1
            bank.parent_keys[:, group:group + 1] = keys
            bank.parent_summaries[:, group:group + 1] = summaries

    def join(self, external, local):
        if external is None:
            return local
        count = external.count
        def join_value(name):
            return torch.cat((getattr(external, name)[:, :count], getattr(local, name)), dim=1)
        values = [join_value(name) for name in ('keys', 'summaries', 'evidence', 'tokens', 'valid')]
        parent_keys, parent_summaries = self.parents(values[1], values[4])
        return NeuralBank(*values, (*external.ends, *local.ends), parent_keys, parent_summaries,
                          external.count + local.count)

    @staticmethod
    def select(scores, allowed, limit):
        limit = min(limit, scores.shape[-1])
        if limit <= 0:
            return torch.zeros_like(allowed)
        indices = scores.masked_fill(~allowed, float('-inf')).topk(limit, dim=-1).indices
        selected = torch.zeros_like(allowed).scatter(-1, indices, True)
        return allowed & selected

    def read(self, query, bank, retriever, positions):
        """Bound query-side intermediates without changing candidate selection."""
        positions = list(positions)
        if len(positions) != query.shape[1]:
            raise ValueError("memory query positions must match sequence length")
        chunk = self.config.propagation_chunk
        if chunk <= 0 or query.shape[1] <= chunk:
            return self._read_chunk(query, bank, retriever, positions)
        pieces = [self._read_chunk(query[:, start:start + chunk], bank, retriever,
                                   positions[start:start + chunk])
                  for start in range(0, query.shape[1], chunk)]
        names = ('hidden', 'copy_ids', 'copy_weights', 'copy_gate',
                 'first_nodes', 'second_leaves', 'visited', 'read_nodes')
        return MemoryRead(*(torch.cat([getattr(piece, name) for piece in pieces], 1)
                            for name in names), pieces[0].token_candidates)

    def _read_chunk(self, query, bank, retriever, positions):
        """Two neural propagation hops, at most max_spans nodes scored in total.

        Hop 1 scores complete parents plus the incomplete group's visible leaves.
        Hop 2 opens selected parents and adjacent leaf links, including leaves not
        scored in hop 1. Fine evidence is read only from selected leaves.
        """
        batch, length, width = query.shape
        cap = self.config.retrieval_max_spans
        fan = self.config.leaf_fanout
        use_second = self.config.two_hop and cap > 1 and self.config.retrieval_read_spans > 1
        first_cap = max(1, cap // 2) if use_second else cap
        second_cap = cap - first_cap if use_second else 0
        first_read = max(1, self.config.retrieval_read_spans // 2) if use_second else self.config.retrieval_read_spans
        second_read = self.config.retrieval_read_spans - first_read if use_second else 0
        parent_count = bank.count // fan
        visible = [bisect.bisect_right(bank.ends, int(p)) for p in positions]
        rows = []
        for count in visible:
            if not use_second:
                row = [parent_count + leaf for leaf in bounded_indices(count, first_cap)]
                rows.append(row + [-1] * (first_cap - len(row)))
                continue
            groups = count // fan
            descriptors = groups + count % fan
            chosen = bounded_indices(descriptors, first_cap)
            row = [i if i < groups else parent_count + groups * fan + i - groups for i in chosen]
            rows.append(row + [-1] * (first_cap - len(row)))
        first_ids = torch.tensor(rows, device=query.device, dtype=torch.long)[None].expand(batch, -1, -1)
        b = torch.arange(batch, device=query.device)[:, None, None]

        def gather_leaf(name, ids):
            value = getattr(bank, name)
            if bank.count:
                return value[b, ids.clamp(0, bank.count - 1)]
            return value.new_zeros(batch, length, ids.shape[-1], *value.shape[2:])

        def read_nodes(ids, current, limit, *, parents=False):
            leaves = ids - parent_count if parents else ids
            keys = gather_leaf('keys', leaves)
            summaries = gather_leaf('summaries', leaves)
            if parents and parent_count:
                safe = ids.clamp(0, parent_count - 1)
                is_parent = ((ids >= 0) & (ids < parent_count))[..., None, None]
                keys = torch.where(is_parent, bank.parent_keys[b, safe], keys)
                summaries = torch.where(is_parent, bank.parent_summaries[b, safe], summaries)
            allowed = ids >= 0
            # A committed all-padding leaf is not evidence.
            nonempty = keys.abs().sum((-1, -2)) > 0
            allowed = allowed & nonempty
            scores = retriever.score_nodes(current.reshape(-1, width),
                keys.reshape(batch * length, ids.shape[-1], self.config.node_keys, width))
            scores = scores.reshape_as(ids)
            selected = self.select(scores, allowed, limit)
            node_weights = weights(scores, selected)
            slot_scores = (retriever.query(current)[:, :, None, None] *
                           retriever.node_key(summaries)).sum(-1) / math.sqrt(self.config.key_width)
            slot_weights = slot_scores.float().softmax(-1).to(query.dtype)
            values = (slot_weights.unsqueeze(-1) * summaries).sum(-2)
            value = (node_weights.unsqueeze(-1) * values).sum(-2)
            return value, selected, allowed

        first, first_selected, first_allowed = read_nodes(first_ids, query, first_read, parents=True)
        first_message = retriever.summary(first)
        second_ids = torch.full((batch, length, max(1, second_cap)), -1, device=query.device, dtype=torch.long)
        if use_second:
            picked = first_ids.masked_fill(~first_selected, -1).detach().cpu().tolist()
            second_rows = []
            for sample in picked:
                sample_rows = []
                for t, descriptors in enumerate(sample):
                    candidates = []
                    for node in descriptors:
                        if node < 0:
                            continue
                        if node < parent_count:
                            candidates.extend(node * fan + child
                                              for child in bounded_indices(fan, second_cap))
                        else:
                            leaf = node - parent_count
                            candidates.extend((leaf - 1, leaf + 1, leaf))
                    candidates = list(dict.fromkeys(i for i in candidates if 0 <= i < visible[t]))
                    chosen = bounded_indices(len(candidates), second_cap)
                    row = [candidates[i] for i in chosen]
                    sample_rows.append(row + [-1] * (second_cap - len(row)))
                second_rows.append(sample_rows)
            second_ids = torch.tensor(second_rows, device=query.device, dtype=torch.long)
            updated = retriever.update_query(query, first)
            second, second_selected, second_allowed = read_nodes(second_ids, updated, second_read)
            trigger = retriever.should_trigger(query, first).unsqueeze(-1)
            trigger = trigger * second_allowed.any(-1, keepdim=True)
            span = retriever.span_score(torch.cat((second, query), -1)).sigmoid()
            joined = retriever.fuse(torch.cat((first, retriever.summary(second)), -1))
            message = first_message + trigger * (joined * span - first_message)
            exact_ids = second_ids.masked_fill(~second_selected, -1)
        else:
            second_allowed = torch.zeros_like(second_ids, dtype=torch.bool)
            second_selected = torch.zeros_like(second_ids, dtype=torch.bool)
            exact_ids = (first_ids - parent_count).masked_fill(~first_selected | (first_ids < parent_count), -1)
            message = first_message
        message = message * first_allowed.any(-1, keepdim=True)
        # Select read leaves before gathering their original token evidence.
        take = min(max(1, self.config.retrieval_read_spans), exact_ids.shape[-1])
        exact_ids = exact_ids.topk(take, dim=-1).values
        safe = exact_ids.clamp_min(0)
        evidence = gather_leaf('evidence', safe).flatten(2, 3)
        token_ids = gather_leaf('tokens', safe).flatten(2, 3)
        valid = (gather_leaf('valid', safe) & (exact_ids >= 0).unsqueeze(-1)).flatten(2, 3)
        scores = (retriever.query(query)[:, :, None] * retriever.node_key(evidence)).sum(-1) / math.sqrt(self.config.key_width)
        active = self.select(scores, valid, self.config.exact_read_tokens)
        copy_weights = weights(scores, active)
        gate = self.copy_gate(query).sigmoid() * valid.any(-1, keepdim=True)
        return MemoryRead(message, token_ids, copy_weights, gate, first_ids, second_ids,
                          (first_ids >= 0).sum(-1) + (second_ids >= 0).sum(-1),
                          first_selected.sum(-1) + second_selected.sum(-1), token_ids.shape[-1])
