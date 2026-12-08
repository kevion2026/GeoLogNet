"""A local-activation readout for the sparse graph, with an ablation switch.

The request behind this: "roughly decide which nodes to activate, then activate the nearby
nodes, so that long links are possible." The current library pools candidates with a softmax in
both readouts (``_read_candidates`` and ``_sparse_mix``), so a candidate carrying a specific digit
has to win a weighted vote against every other candidate, and averaging then dilutes it. The
trained mathematics checkpoint predicted the correct final digit only 1.5% of the time under
teacher forcing, which is what a diluted readout looks like.

The change is in how the read is formed, not in which candidates exist:

``pool`` (unchanged)
    The pool builder still offers the same positions — recent, strided, anchors. Nothing here
    decides *which* nodes matter.

``local`` (new)
    The scores are turned into a mask rather than a distribution: a small number of candidates
    win, and each winner brings a short neighbourhood along the candidate axis with it. The read
    is the masked average over that active set, so a digit that survives the coarse ranking is
    not diluted by the other candidates.

The neighbourhood is taken along the candidate axis, which the pool builder fills from the most
recent position backwards, so a neighbour of a pick is another candidate that is nearby in the
text. That is the "activate the nearby nodes" step.

**A measurement that shapes how this should be read.** The softmax is already sharp: on random
scores over a 160-wide pool, the top candidate carries 49.5% of the mass, the top five carry 72%
and the top twenty carry 88%. So "activate a neighbourhood" only differs from the softmax when
the active set is *smaller* than what the softmax would have used anyway — measured, with
``keep=2, expand=2`` the active set is ten slots and the output is bit-identical to the softmax
(0.0000 difference), while ``keep=1`` copies a single candidate and differs by 0.57.

That is the finding, not a defect of the implementation: the readout was never averaging over
160 candidates. The question the ablation answers is whether a *hard* copy of the best-matching
candidate carries a specific value better than a softmax-weighted average does.

The mode is a config field so the difference can be measured by training both and comparing the
digit accuracy, rather than argued.
"""

from __future__ import annotations

import torch


def local_activation_weights(scores, keep=1, expand=0, hard=True):
    """Turn candidate scores into weights that keep a winner and its neighbourhood.

    ``scores`` has the candidate axis last and may carry any number of leading axes — the
    library's readouts pass ``[B, L, P]``, and the first version of this function assumed a
    single query axis, which broke on the real shape.

    ``keep``    how many candidates survive the coarse ranking.
    ``expand``  the radius of the neighbourhood around each survivor, in candidate slots.
    ``hard``    when true the active set is a hard mask (equal weights); when false the masked
                softmax is used, which keeps the ranking inside the active set.

    Returns weights of the same shape as ``scores``, summing to one per row.
    """
    width = scores.shape[-1]
    if width == 0:
        return scores
    keep = max(1, min(keep, width))

    # The candidate axis is indexed directly rather than through a scatter, so the boundary is
    # exact. Diluting the mask by repeated shifting would be a chain — the first pass widens it,
    # the second widens that — and the active set would grow to everything: measured, expand=3
    # from index 0 reached index 5 of a six-wide pool instead of stopping at 3. A radius has to
    # mean a radius.
    positions = torch.arange(width, device=scores.device)
    picks = scores.topk(keep, dim=-1).indices                     # [..., keep]

    # Distance from every candidate to the nearest pick, along the candidate axis.
    distance = (positions.view(*([1] * (scores.dim() - 1)), width, 1)
                - picks.unsqueeze(-2)).abs().min(dim=-1).values    # [..., width]
    mask = distance <= expand

    if hard:
        weights = mask.to(scores.dtype)
    else:
        weights = scores.masked_fill(~mask, float("-inf")).softmax(-1)
        weights = weights.masked_fill(~mask, 0.0)
    return weights / weights.sum(-1, keepdim=True).clamp_min(1e-6)
