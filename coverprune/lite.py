"""CoverPrune-Lite. Approximate coverage with contiguous groups in Morton order."""

import torch
import torch.nn.functional as F

from .fst import capacity, normalize, spatial_cost


def morton_order(xyz, bits=10):
    lo, hi = xyz.min(0).values, xyz.max(0).values
    unit = ((xyz - lo) / (hi - lo).clamp_min(1e-6)).clamp(0, 1)
    q = torch.floor(unit * ((1 << bits) - 1) + 1e-6).long()
    code = torch.zeros_like(q[:, 0])
    for bit in range(bits):
        for axis in range(3):
            code |= ((q[:, axis] >> bit) & 1) << (3 * bit + axis)
    return code.argsort()


def morton_capacity(feat, xyz, t, order, k, cfg):
    """Compute costs for a window of Morton neighbors, retaining the original edge clamping."""
    n = len(order)
    half = max(1, cfg.capacity_neighbors(n, k) // 2)
    offsets = torch.arange(-half, half + 1, device=t.device)
    pos = torch.arange(n, device=t.device)
    near = (pos[:, None] + offsets[offsets != 0]).clamp(0, n - 1)
    valid = near != pos[:, None]
    unit = F.normalize(feat, dim=-1, eps=1e-6)
    # Chunk high-dimensional operands, normalize scalar edge costs over the entire sample.
    semantic, distance, temporal = [], [], []
    for src, dst in zip(order.split(256), near.split(256)):
        dst = order[dst]
        sim = torch.einsum("bd,bkd->bk", unit[src], unit[dst])
        semantic.append((1 - sim).clamp_min(0))
        distance.append(torch.linalg.norm(xyz[src, None] - xyz[dst], dim=-1))
        temporal.append((t[dst] - t[src, None]).relu())
    cost = normalize(torch.cat(semantic), valid=valid)
    cost += spatial_cost(torch.cat(distance), cfg.geo_alpha, valid)
    cost += normalize(torch.cat(temporal), valid=valid)
    scores = torch.zeros_like(t)
    scores[order] = (cost * valid).sum(1) / valid.float().sum(1).clamp_min(1)
    weights = capacity(scores, cfg.clamp)[order]
    return weights / weights.sum()


def partition(weights, k):
    """Reserve at least one token per group and compensate for prior mass rounding."""
    n = len(weights)
    groups = torch.empty(n, dtype=torch.long, device=weights.device)
    start, remaining, error = 0, weights.sum().item(), 0.0
    for i in range(k - 1):
        target = remaining / (k - i)
        stop = n - (k - i - 1)
        cumulative = weights[start:stop].cumsum(0)
        hi = min(int(torch.searchsorted(cumulative, target)) + 1, len(cumulative))
        lo = max(1, hi - 1)
        a, b = cumulative[lo - 1].item(), cumulative[hi - 1].item()
        small, large = abs(a - target), abs(b - target)
        take_lower = small < large or (small == large and (error > 0 or (error == 0 and i % 2)))
        count, mass = (lo, a) if take_lower else (hi, b)
        groups[start : start + count] = i
        start += count
        error = mass - target
        remaining = max(0.0, remaining - mass)
    groups[start:] = k - 1
    return groups


def morton_select(features, xyz, frames, k, cfg):
    order = morton_order(xyz)
    if cfg.weighted:
        sorted_ids = partition(morton_capacity(features, xyz, frames, order, k, cfg), k)
    else:
        sorted_ids = torch.arange(len(order), device=order.device) * k // len(order)
    group_ids = torch.empty_like(order)
    group_ids[order] = sorted_ids
    # Keep group members in original order for consistent tie breaking.
    anchors = []
    eps = cfg.anchor_eps
    for i in range(k):
        idx = (group_ids == i).nonzero().flatten()
        m = len(idx)
        if m == 1:
            anchors.append(idx[0])
            continue
        f = F.normalize(features[idx], dim=-1, eps=eps)
        similarity = ((f @ f.T).sum(1) - 1) / (m - 1)
        distance = torch.cdist(xyz[idx], xyz[idx]).sum(1) / (m - 1)
        # Original GS/VLM group scorer normalizes the two means before ranking.
        semantic = normalize(normalize(similarity, eps), eps)
        spatial = normalize(normalize(distance, eps), eps)
        score = semantic - spatial + normalize(-frames[idx], eps)
        anchors.append(idx[score.argsort(descending=True)[0]])
    return torch.stack(anchors)
