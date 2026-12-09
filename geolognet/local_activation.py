"""Sparse local propagation with valid, position-based neighborhoods.

Discrete top-k centers propose a bounded active set. Original token addresses
expand each center; masked or non-finite candidates never receive probability.
Weights inside that set use a differentiable softmax by default. Explicit
``hard=True`` retains an equal-weight read for ablations. Neither choice makes
the discrete center membership differentiable or guarantees evidence recall.
"""
from __future__ import annotations

import torch


def local_activation_weights(scores, keep=1, expand=0, hard=False, *, allowed=None,
                             positions=None):
    """Turn candidate scores into weights that keep a winner and its neighbourhood.

    ``scores`` has the candidate axis last and may carry any number of leading axes — the
    library's readouts pass ``[B, L, P]``, and the first version of this function assumed a
    single query axis, which broke on the real shape.

    ``keep``    how many candidates survive the coarse ranking.
    ``expand``  radius in original positions when supplied, otherwise candidate slots.
    ``hard``    when true the active set is a hard mask (equal weights); when false the masked
                softmax is used, which keeps the ranking inside the active set.

    Invalid candidates never receive mass. Nonempty rows sum to one; empty rows
    return zero with finite gradients. The default learns relative edge weights
    inside the selected set; top-k membership itself is discrete.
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
    valid = torch.isfinite(scores)
    if allowed is not None:
        valid = valid & allowed
    ranked = scores.masked_fill(~valid, float('-inf'))
    picks = ranked.topk(keep, dim=-1).indices
    picked_valid = torch.gather(valid, -1, picks)
    addresses = (torch.arange(width, device=scores.device).expand_as(scores)
                 if positions is None else positions.expand_as(scores))
    centers = torch.gather(addresses, -1, picks)

    # Expand in address space, then intersect with legal causal evidence.
    distance = (addresses.unsqueeze(-1) - centers.unsqueeze(-2)).abs()
    nearby = (distance <= expand) & picked_valid.unsqueeze(-2)
    mask = nearby.any(-1) & valid

    if hard:
        weights = mask.to(scores.dtype)
    else:
        empty = ~mask.any(-1, keepdim=True)
        safe = scores.masked_fill(~mask, float('-inf')).masked_fill(empty, 0)
        weights = safe.float().softmax(-1).to(scores.dtype)
        weights = weights.masked_fill(~mask, 0.0)
    return weights / weights.sum(-1, keepdim=True).clamp_min(1e-6)
