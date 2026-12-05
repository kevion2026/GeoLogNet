"""Hierarchical memory and two-hop retrieval.

Long context is kept at three timescales instead of one flat cache:

``recent``
    The last ``recent_tokens`` tokens, verbatim and position-tagged. A half-written
    block is served from here, which is what lets a model keep writing mid-sentence.
``leaf``
    Every completed ``leaf_tokens`` block becomes a node carrying learned retrieval
    keys, several summaries over different parts of the block, and a pointer to the
    original tokens.
``parent``
    Every ``leaf_fanout`` adjacent leaves merge into a parent that keeps its child
    indices and several representative keys. Averaging a group of leaves into one
    vector erases whichever leaf only a single query needed, so the keys are kept.

Retrieval walks this structure coarse-to-fine in a fixed number of steps, which is
what keeps the cost linear in the number of committed nodes rather than quadratic in
the sequence length.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .configuration_geolognet import SparseGraphConfig


def bounded_indices(count: int, limit: int) -> List[int]:
    """Recent spans plus evenly spaced older anchors, constructed in O(limit).

    Integer arithmetic keeps selection independent of the number of stored nodes;
    there is no hidden full scan before the bounded learned scoring stage.
    """
    if limit < 0:
        raise ValueError("candidate limit cannot be negative")
    if limit == 0:
        return []
    if count <= limit:
        return list(range(count))
    recent = max(1, limit // 2)
    older = limit - recent
    stop = count - recent
    anchors = [i * (stop - 1) // max(1, older - 1) for i in range(older)]
    return anchors + list(range(stop, count))


class MemoryNode(NamedTuple):
    """One committed span of text.

    ``keys`` are what retrieval scores against and ``summaries`` are what the model would
    read once a node is selected. Keeping them separate means scoring never has to compress
    a span into a single vector.

    **Current limitation, stated so it is not mistaken for a working feature:**
    ``summaries`` is populated and merged but no model code reads it — retrieval reads
    ``tokens`` and recomputes embeddings from the text. The field exists for a readout that
    is not implemented yet. ``keys`` is read by :meth:`TwoHopRetriever.score_nodes` when a
    caller supplies a key bank built from them.
    """

    kind: str
    start: int
    end: int
    keys: torch.Tensor          # [node_keys, key_width]
    summaries: torch.Tensor     # [summary_slots, hidden] — written, not yet read
    child_ids: Tuple[int, ...] = ()
    tokens: Tuple[int, ...] = ()

    def covers(self, position: int) -> bool:
        return self.start <= position < self.end


@dataclass
class Relation:
    """An entity or causal edge with an explicit validity range.

    A superseded fact is closed instead of deleted, so a question about an earlier
    state can still be answered and a question about the current state does not see
    the stale version.
    """

    subject: str
    relation: str
    obj: str
    start: int
    end: int = -1
    node_id: int = -1

    def valid_at(self, position: int) -> bool:
        return self.start <= position and (self.end < 0 or position <= self.end)


@dataclass
class RetrievalOutput:
    """What a retrieval step used, for both the model and the caller's telemetry."""

    span_ids: List[int] = field(default_factory=list)
    candidate_ids: List[int] = field(default_factory=list)
    hop1_span_ids: List[int] = field(default_factory=list)
    hop2_span_ids: List[int] = field(default_factory=list)
    triggered: bool = False
    visited: int = 0
    trigger_probability: float = 0.0

    def as_dict(self) -> Dict[str, object]:
        return {"span_ids": list(self.span_ids), "candidate_ids": list(self.candidate_ids),
                "hop1_span_ids": list(self.hop1_span_ids),
                "hop2_span_ids": list(self.hop2_span_ids), "triggered": self.triggered,
                "visited": self.visited, "trigger_probability": round(self.trigger_probability, 4)}


class HierarchicalMemory:
    """Host-side store of the three timescales plus the relation graph.

    This class holds no parameters: it decides *what* is addressable, while
    :class:`TwoHopRetriever` decides *what to read*. Keeping them apart means the same
    store serves batched training and token-by-token streaming unchanged.
    """

    def __init__(self, config: SparseGraphConfig, *, capacity: int = 8192):
        if capacity < 1:
            raise ValueError("memory capacity must be positive")
        self.config = config
        self.capacity = capacity
        self.tokens: List[int] = []
        # One absolute position per entry in ``tokens``, kept parallel so eviction can
        # trim both together and ``add`` never has to infer a position from the length.
        self.positions: List[int] = []
        self.recent: List[Tuple[int, int]] = []
        self.leaves: List[MemoryNode] = []
        self._leaf_ends: List[int] = []
        self.parents: List[MemoryNode] = []
        self.relations: List[Relation] = []
        self.pending: List[int] = []
        self._decoder = None
        self._spelling: Dict[int, str] = {}
        self._surface = ""
        # Character offset of each decoded token, plus that token's absolute position.
        # Both are needed because eviction drops old leaves: an offset list indexed by
        # the surviving token's place in ``self.tokens`` would shift a hit onto the
        # wrong token after the first eviction.
        self._text_offsets: List[int] = []
        self._token_offsets: List[int] = []
        self._find_cache: Optional[Tuple[str, List[int]]] = None
        self._next_position = 0

    @property
    def next_position(self) -> int:
        """Monotonic session clock, independent of eviction and request lengths."""
        return self._next_position

    # ---- writing ---------------------------------------------------------
    def add(self, token: int, position: Optional[int] = None) -> Optional[int]:
        """Append one written token; commit a leaf when the block fills up.

        Returns the id of a newly committed leaf, or ``None``. Committing here rather
        than in the retriever keeps the invariant that a node only exists once its
        text is complete, so nothing can read a half-written block through the index.
        """
        # Default to the next position after the last recorded one, not to the list
        # length: after eviction the length no longer equals a sequence position.
        if position is None:
            position = self.next_position
        position = int(position)
        if position < self.next_position:
            raise ValueError("memory positions must increase monotonically")
        # A discontinuity must not make one leaf pretend to cover the missing span.
        if position > self.next_position and self.pending:
            self.commit()
        self._next_position = position + 1
        token = int(token)
        self.tokens.append(token)
        self.positions.append(position)
        self.recent.append((position, token))
        if len(self.recent) > self.config.recent_tokens:
            self.recent.pop(0)
        self.pending.append(token)
        text = self._decode(token)
        # Record the offset even for an empty fragment so the two offset lists stay the
        # same length as ``self.tokens``; otherwise a hit maps to the wrong token.
        self._text_offsets.append(len(self._surface))
        self._token_offsets.append(position)
        self._surface += text or ""
        self._find_cache = None
        if len(self.pending) >= self.config.leaf_tokens:
            return self.commit()
        return None

    def commit(self) -> Optional[int]:
        """Promote the pending block into a leaf node.

        The span is taken from the recorded positions, not from ``len(self.tokens)``.
        Those two agree only while nothing has been evicted; once the tail is trimmed
        the list length stops being a position and the node would collapse onto an
        earlier span.
        """
        if not self.pending:
            return None
        start = self.positions[-len(self.pending)] if self.positions else 0
        end = (self.positions[-1] + 1) if self.positions else start + len(self.pending)
        node = MemoryNode("leaf", start, end,
                          keys=torch.zeros(self.config.node_keys, self.config.key_width),
                          summaries=torch.zeros(self.config.summary_slots, self.config.hidden_size),
                          tokens=tuple(self.pending))
        self.leaves.append(node)
        self._leaf_ends.append(end)
        self.pending = []
        # Evict before merging: a parent only exists for leaves that survived, so
        # merging first would build a parent over children that are about to be dropped.
        if len(self.leaves) > self.capacity:
            self._evict()
        if (self.config.leaf_fanout and len(self.leaves) % self.config.leaf_fanout == 0
                and len(self.leaves) >= self.config.leaf_fanout):
            self._commit_parent()
        return len(self.leaves) - 1

    def _commit_parent(self) -> int:
        """Merge the last ``leaf_fanout`` leaves, keeping every child's keys and indices.

        **Current limitation:** parents are built and evicted correctly but no retrieval path
        reads them — ``candidate_leaves`` walks leaves only, so the hierarchy is effectively
        one level deep. The merged node exists so a coarse-to-fine walk can be added without
        changing the storage format; until then this is bookkeeping, not a search level.
        """
        fanout = self.config.leaf_fanout
        children = tuple(range(len(self.leaves) - fanout, len(self.leaves)))
        # Concatenate the children's keys instead of averaging them: a merged digest of four
        # different passages matches none of them well, so all child keys are kept. The count
        # is ``node_keys * fanout`` by construction; the slice states that rather than
        # pretending to truncate.
        keys = torch.cat([self.leaves[c].keys for c in children], dim=0)
        summaries = torch.stack([self.leaves[c].summaries.mean(0) for c in children])
        self.parents.append(MemoryNode(
            "parent", self.leaves[children[0]].start, self.leaves[children[-1]].end,
            keys=keys[:self.config.node_keys * fanout],
            summaries=summaries[:self.config.summary_slots], child_ids=children))
        return len(self.parents) - 1

    def attach_keys(self, node_id: int, keys: torch.Tensor, summaries: torch.Tensor):
        """Write the learned keys/summaries for a committed leaf."""
        node = self.leaves[node_id]
        self.leaves[node_id] = node._replace(keys=keys.detach(), summaries=summaries.detach())

    def add_relation(self, subject: str, relation: str, obj: str, position: int,
                     node_id: int = -1) -> Relation:
        """Record an edge, closing the previous version of the same relation."""
        for existing in self.relations:
            if (existing.subject == subject and existing.relation == relation
                    and existing.end < 0 and existing.obj != obj):
                existing.end = position - 1
        edge = Relation(subject, relation, obj, position, -1, node_id)
        self.relations.append(edge)
        return edge

    def _evict(self):
        """Drop the oldest leaves and renumber every index that referred to them.

        The decoded surface is trimmed to match. Leaving it whole would grow without
        bound over a long session, and quoting a position from an evicted span into
        ``find`` would return an index no caller can use.
        """
        drop = len(self.leaves) - self.capacity
        if drop <= 0:
            return
        self.leaves = self.leaves[drop:]
        self._leaf_ends = self._leaf_ends[drop:]
        kept = []
        for parent in self.parents:
            if not parent.child_ids or parent.child_ids[0] < drop:
                continue
            kept.append(parent._replace(child_ids=tuple(c - drop for c in parent.child_ids)))
        self.parents = kept
        for relation in self.relations:
            relation.node_id = relation.node_id - drop if relation.node_id >= drop else -1
        # Trim from the first *surviving* leaf, not from the end of the last evicted one:
        # tokens between those two boundaries belong to no leaf and would map to ``None``
        # if ``find`` reported them. The uncommitted tail is kept because it is about to
        # become a leaf and must stay locatable.
        committed_end = self.leaves[-1].end if self.leaves else len(self.tokens)
        self._trim_surface(self.leaves[0].start if self.leaves else 0, committed_end)

    def _trim_surface(self, keep_from: int, keep_to: Optional[int] = None):
        """Drop decoded text and token records outside ``[keep_from, keep_to)``.

        Everything reported by :meth:`find` must be addressable, so the trim covers the
        offsets, the token list and the recent window together. ``keep_to`` bounds the
        committed region; text after it is an uncommitted tail that stays locatable
        because it is about to become a leaf.
        """
        if not self._token_offsets:
            return
        keep_to = len(self.tokens) if keep_to is None else keep_to
        # Keep exactly the entries whose position lies in the surviving window. Doing it
        # by predicate rather than by slicing keeps ``tokens``, ``positions`` and the
        # offset tables the same length by construction.
        survivors = [index for index, position in enumerate(self._token_offsets)
                     if keep_from <= position < keep_to]
        if len(survivors) == len(self._token_offsets):
            return
        if not survivors:
            self._surface, self._find_cache = "", None
            self._text_offsets, self._token_offsets = [], []
            self.tokens, self.positions = [], []
            self.recent = []
            return
        base = self._text_offsets[survivors[0]]
        self._surface = self._surface[base:]
        self._text_offsets = [self._text_offsets[i] - base for i in survivors]
        self._token_offsets = [self._token_offsets[i] for i in survivors]
        self.tokens = [self.tokens[i] for i in survivors if i < len(self.tokens)]
        self.positions = [self.positions[i] for i in survivors if i < len(self.positions)]
        self.recent = [(pos, tok) for pos, tok in self.recent if keep_from <= pos < keep_to]
        self._find_cache = None

    # ---- reading ---------------------------------------------------------
    def visible_leaves(self, position: int) -> List[int]:
        """Leaf ids whose text was fully written before ``position``."""
        return list(range(bisect.bisect_right(self._leaf_ends, position)))

    def candidate_leaves(self, position: int, limit: int) -> List[int]:
        return bounded_indices(bisect.bisect_right(self._leaf_ends, position), limit)

    def relations_at(self, position: int) -> List[Relation]:
        return [edge for edge in self.relations if edge.valid_at(position)]

    def recent_tokens(self, count: Optional[int] = None) -> List[int]:
        count = self.config.recent_tokens if count is None else count
        if count < 0:
            raise ValueError("recent token count cannot be negative")
        if count == 0:
            return []
        return [token for _, token in self.recent[-count:]]

    def leaf_tokens(self, node_id: int) -> List[int]:
        return list(self.leaves[node_id].tokens)

    def find(self, text: str) -> List[int]:
        """Token positions where ``text`` begins.

        Keys in the alias table are single-token spellings, so a two-character name
        can never match there; this searches the decoded surface and maps each hit
        back to a token offset. The offsets are absolute token indices, so a hit stays
        correct after earlier leaves have been evicted.
        """
        if not text or not self._surface:
            return []
        if self._find_cache is None or self._find_cache[0] != text:
            hits, cursor = [], self._surface.find(text)
            while cursor >= 0:
                slot = max(0, bisect.bisect_right(self._text_offsets, cursor) - 1)
                last = bisect.bisect_right(self._text_offsets, cursor + len(text) - 1) - 1
                # The decoded surface is concatenated for storage, but a position gap
                # must not create a phrase that was never contiguous in the source.
                if self._token_offsets[last] - self._token_offsets[slot] == last - slot:
                    hits.append(self._token_offsets[slot])
                cursor = self._surface.find(text, cursor + len(text))
            self._find_cache = (text, hits)
        return list(self._find_cache[1])

    def stats(self) -> Dict[str, int]:
        return {"tokens": len(self.tokens), "leaves": len(self.leaves),
                "parents": len(self.parents), "relations": len(self.relations),
                "pending": len(self.pending), "capacity": self.capacity}

    def _decode(self, token: int) -> str:
        if token not in self._spelling:
            self._spelling[token] = f"\u2039{token}\u203a"
        return self._spelling[token]

    def set_decoder(self, decode):
        """Install the text decoder and re-decode everything already written.

        Clearing the surface instead of rebuilding it would make every phrase written
        before this call unfindable, which silently breaks retrieval for exactly the
        history that matters most: the early part of the text.
        """
        self._decoder = decode
        self._decode = decode  # type: ignore[method-assign]
        self._spelling.clear()
        self._surface, self._find_cache = "", None
        self._text_offsets, self._token_offsets = [], []
        # Rebuild from the token list and the recorded positions, so a phrase written
        # before this call is still findable and maps to the same absolute position.
        for index, token in enumerate(self.tokens):
            position = self.positions[index] if index < len(self.positions) else index
            self._text_offsets.append(len(self._surface))
            self._token_offsets.append(position)
            self._surface += decode(token) or ""


class TwoHopRetriever(nn.Module):
    """Learned scoring, the hop-2 trigger, and the readout of retrieved spans.

    Hop 1 walks the hierarchy coarse to fine with a fixed branch width. Hop 2 takes
    the hop-1 evidence, updates the query with it, and either follows an edge from the
    hit node or re-ranks siblings; a learned gate decides whether hop 2 runs at all, so
    the extra lookup is only paid when it is expected to help.
    """

    def __init__(self, config: SparseGraphConfig):
        super().__init__()
        self.config = config
        width, key_width = config.hidden_size, config.key_width
        self.query = nn.Linear(width, key_width, bias=False)
        self.node_key = nn.Linear(width, key_width, bias=False)
        self.summary = nn.Linear(width, width, bias=False)
        # Hop 2 machinery: update the query with the evidence, decide whether to fire,
        # and weight the read spans against the query.
        self.evidence_mix = nn.Linear(2 * width, width)
        self.trigger = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, 32),
                                     nn.SiLU(), nn.Linear(32, 1))
        self.span_score = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, 1))
        self.fuse = nn.Linear(2 * width, width)
        self.register_buffer("hop_threshold", torch.tensor(0.5))
        self.reset_parameters()

    def reset_parameters(self):
        with torch.no_grad():
            # The trigger starts near 0.5 so a second hop is available from the first
            # step. Initialising it far below the threshold makes hop 2 silently
            # unreachable, which is a bug that looks like "hop 2 does not help".
            self.trigger[-1].weight.mul_(0.05)
            self.trigger[-1].bias.zero_()
            # ``evidence_mix`` stays small: it is a query correction, not the readout.
            self.evidence_mix.weight.mul_(0.1)
            self.evidence_mix.bias.zero_()
            # ``fuse`` is the readout exit, so it must not be squashed. Measured with the
            # original scaling, the read residual came out at norm 2.8e-3 against hidden
            # states of norm 8.0 — 0.04% — so session history reached the graph but could
            # not change a single predicted token. Scale it to behave like a normal
            # projection of its input instead.
            self.fuse.weight.normal_(std=1.0 / max(1.0, (2 * self.config.hidden_size) ** 0.5))
            self.fuse.bias.zero_()
            # ``summary`` sits directly on the readout path too; the shared std=0.02 init
            # would shrink the evidence before it even reaches ``fuse``.
            self.summary.weight.normal_(std=1.0 / max(1.0, self.config.hidden_size ** 0.5))

    # ---- scoring ---------------------------------------------------------
    def score_nodes(self, query: torch.Tensor, keys: torch.Tensor,
                    mask: Optional[torch.Tensor] = None, *, projected: bool = False) -> torch.Tensor:
        """Score each node against one query per batch.

        ``keys`` is ``[N, node_keys, D]`` (shared across the batch) or
        ``[B, N, node_keys, D]`` (one set per sample). A 3-D tensor is shared, not
        batched: treating it as ``[B, N, D]`` would silently score the wrong axis and
        return a square matrix, which is easy to miss until the batch size changes.

        ``projected=True`` means the caller already applied ``node_key`` and the tensor is
        in the comparison subspace. This is stated explicitly rather than inferred from the
        width: when ``key_width == hidden_size`` the two are the same size, and inferring
        it made ``node_key`` skip its projection permanently and receive no gradient
        (measured as a dead parameter at that geometry).

        Taking the max over a node's keys, rather than the mean, is what stops a node
        that only one key matches well from being outvoted by the keys that do not.
        """
        if query.dim() == 1:
            query = query.unsqueeze(0)
        if keys.numel() == 0:
            return query.new_zeros(query.shape[0], 0)
        projected_query = self.query(query)                             # [B, K]
        if keys.dim() == 3:
            keys = keys.unsqueeze(0).expand(projected_query.shape[0], -1, -1, -1)
        if not projected:
            keys = self.node_key(keys)
        if keys.shape[-1] != self.config.key_width:
            raise ValueError(
                f"keys have width {keys.shape[-1]} but key_width is {self.config.key_width}; "
                "pass projected=True only for tensors already in the comparison subspace")
        product = (projected_query[:, None, None, :] * keys).sum(-1) / (
            self.config.key_width ** 0.5)
        scores = product.max(-1).values                                 # [B, N]
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        return scores

    def should_trigger(self, state: torch.Tensor, evidence: torch.Tensor) -> torch.Tensor:
        """Probability that a second hop is worth its cost."""
        return torch.sigmoid(self.trigger(torch.cat((state, evidence), dim=-1)).squeeze(-1))

    def update_query(self, state: torch.Tensor, evidence: torch.Tensor) -> torch.Tensor:
        return state + torch.tanh(self.evidence_mix(torch.cat((state, evidence), dim=-1)))

    def read(self, query: torch.Tensor, keys: torch.Tensor,
             span_ids: Sequence[int]) -> torch.Tensor:
        """Pool the selected spans into one readout vector, weighted by the query.

        A flat mean over the read spans lets the irrelevant ones drown the relevant
        one, so the weights come from the query. The spread across spans is kept as a
        second feature: it is identically zero for a single span, so relying on it
        alone would discard the evidence entirely.
        """
        if not span_ids:
            return query
        query = query.reshape(1, -1) if query.dim() == 1 else query
        index = torch.as_tensor(list(span_ids), dtype=torch.long, device=keys.device)
        selected = keys[index]
        pooled = selected.mean(dim=1) if selected.dim() == 3 else selected  # [n, W]
        if pooled.shape[0] > 1:
            pairs = torch.cat((pooled, query.expand(pooled.shape[0], -1)), dim=-1)
            weights = self.span_score(pairs).softmax(0)
            slots = (pooled * weights).sum(0, keepdim=True)
        else:
            slots = pooled
        spread = (pooled - slots).abs().mean(0, keepdim=True)
        return self.fuse(torch.cat((self.summary(slots), self.summary(spread)), dim=-1))

    # ---- retrieval -------------------------------------------------------
    def retrieve(self, memory: HierarchicalMemory, query: torch.Tensor, keys: torch.Tensor,
                 *, position: int, two_hop: Optional[bool] = None) -> RetrievalOutput:
        """Select which committed nodes to read for the query at ``position``.

        Candidates are truncated to ``retrieval_max_spans`` *before* any vector is read
        or any similarity is computed, and the truncation is arithmetic rather than a
        walk over the stored nodes. Scoring the whole visible set first would make this
        quadratic in the history length, which is the cost the hierarchy exists to avoid.
        """
        two_hop = self.config.two_hop if two_hop is None else two_hop
        output = RetrievalOutput()
        if keys.numel() == 0 or position <= 0:
            return output
        # One query vector per call; normalising the rank here keeps every downstream
        # tensor 2-D regardless of whether the caller passed [W] or [1, W].
        query = query.reshape(1, -1) if query.dim() == 1 else query
        if query.shape != (1, self.config.hidden_size):
            raise ValueError("retrieve expects one query of hidden_size elements")
        cap = self.config.retrieval_max_spans
        # Bounded candidate ids first: recent leaves plus evenly spaced older anchors.
        candidate_ids = [node for node in memory.candidate_leaves(position, cap)
                         if node < keys.shape[0]]
        output.visited = len(candidate_ids)
        if not candidate_ids:
            return output
        index = torch.as_tensor(candidate_ids, dtype=torch.long, device=keys.device)
        # Only the selected rows are read, so the gathered tensor is bounded by ``cap``.
        # ``keys`` may already carry a node-key axis ([N, K, W]) or not ([N, W]); the
        # axis is added only when absent, otherwise ``score_nodes`` would read the key
        # axis as a batch axis and return a differently sized result.
        selected = keys[index]
        node_keys = selected if selected.dim() == 3 else selected.unsqueeze(-2)
        scores = self.score_nodes(query, node_keys)[0]
        if scores.shape[0] != len(candidate_ids):
            raise RuntimeError(
                f"retrieval scored {scores.shape[0]} candidates but selected "
                f"{len(candidate_ids)}; the key bank and the leaf count disagree")
        order = scores.argsort(descending=True).tolist()
        output.candidate_ids = [candidate_ids[i] for i in order]
        read_count = min(self.config.retrieval_read_spans, len(candidate_ids))
        output.hop1_span_ids = output.candidate_ids[:read_count]
        output.span_ids = list(output.hop1_span_ids)
        if not two_hop or not output.hop1_span_ids:
            return output

        # Hop 2 stays inside the same bounded pool: following an edge can only select a
        # node that was already a candidate and is visible at the query position.
        best_local = order[0]
        best = candidate_ids[best_local]
        # One row of evidence as [1, W]: a keyed row is averaged over its keys so both
        # layouts produce the same shape that ``should_trigger`` expects.
        row = selected[best_local]
        evidence = (row.mean(0) if row.dim() == 2 else row).reshape(1, -1)
        probability = float(self.should_trigger(query, evidence).detach())
        output.trigger_probability = probability
        if probability <= float(self.hop_threshold):
            return output
        visible = set(candidate_ids)
        neighbours: List[int] = []
        for edge in memory.relations_at(position):
            if edge.node_id != best:
                continue
            for hit in memory.find(edge.obj)[:2]:
                node = self._leaf_covering(memory, hit)
                # Only a node already in the bounded pool, and visible at this position,
                # may be reached; a stale or closed relation cannot pull in new text.
                if node is not None and node != best and node in visible and node not in neighbours:
                    neighbours.append(node)
        if not neighbours:
            # Re-rank siblings from the same bounded pool with the updated query.
            fanout = self.config.leaf_fanout
            neighbours = [node for node in output.candidate_ids
                          if node != best and abs(node - best) <= fanout][:self.config.retrieval_branch]
        if not neighbours:
            return output
        updated = self.update_query(query, evidence)
        position_of = {node: slot for slot, node in enumerate(candidate_ids)}
        local_neighbours = [position_of[node] for node in neighbours]
        rescored = self.score_nodes(updated, node_keys)[0]
        order2 = sorted(local_neighbours, key=lambda i: -float(rescored[i].detach()))
        output.triggered = True
        output.hop2_span_ids = [candidate_ids[i] for i in order2][:read_count]
        # The hop-1 hit is kept alongside the new spans: dropping it loses the passage
        # that named the link, which leaves a chained question with only its tail.
        output.span_ids = list(dict.fromkeys([best, *output.hop2_span_ids]))[:read_count]
        return output

    @staticmethod
    def _leaf_covering(memory: HierarchicalMemory, position: int) -> Optional[int]:
        for node_id, node in enumerate(memory.leaves):
            if node.covers(position):
                return node_id
        return None
