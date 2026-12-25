"""Feature, spatial and temporal costs used in the main experiments."""

import math

import torch
import torch.nn.functional as F


def normalize(x, eps=1e-6, valid=None):
    values = x if valid is None else x[valid]
    low, high = values.min(), values.max()
    return (x - low) / (high - low).clamp_min(eps)


def spatial_cost(distance, alpha, valid=None):
    scaled = normalize(distance, valid=valid)
    return torch.log1p(alpha * scaled) / math.log1p(alpha) if alpha else scaled


def capacity(score, bounds):
    # All three components have unit weight in Tables 1–3.
    score = score.clamp(3 * bounds[0], 3 * bounds[1])
    total = score.sum()
    if total <= 0:
        return torch.full_like(score, 1 / score.numel())
    return score / total


def transport_inputs(features, xyz, t, k, cfg):
    """Global cost, local gain neighborhoods and target capacities in units of one source."""
    n = len(t)
    unit = F.normalize(features, dim=-1, eps=1e-6)
    semantic = normalize((1 - unit @ unit.T).clamp_min(0))
    distances = torch.cdist(xyz, xyz)
    geometry = spatial_cost(distances, cfg.geo_alpha)
    duration = (t.max() - t.min()).clamp_min(1)
    temporal = normalize((t[:, None] - t[None, :]).relu() / duration)
    width = min(n, max(math.ceil(n / k), 3 * round(n / k)))
    nearby = distances.topk(width, largest=False).indices
    cost = semantic + geometry + temporal
    if not cfg.weighted:
        return cost, nearby, torch.full_like(t, k / n)

    count = cfg.capacity_neighbors(n, k)
    # GS used a separate (count+1)-NN query. VLM-3R reuses the larger gain neighborhood.
    edges = (
        nearby
        if cfg.neighbors_scale is not None and width > count
        else distances.topk(count + 1, largest=False).indices
    )
    is_self = edges == torch.arange(n, device=t.device)[:, None]
    edges = edges.gather(1, is_self.long().argsort(dim=1))[:, :count]
    # The capacity term measures later neighbors of a given target.
    time_cost = normalize((t[edges] - t[:, None]).relu() / duration)
    score = semantic.gather(1, edges) + geometry.gather(1, edges) + time_cost
    return cost, nearby, capacity(score.mean(1), cfg.clamp) * k
