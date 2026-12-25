"""CoverPrune. Global semi-relaxed transport with local greedy gain evaluation."""

import torch

from .fst import transport_inputs


def kernel_step(kernel, capacity, v, supply):
    u = supply / (kernel @ v + 1e-6)
    incoming = kernel.T @ u
    return (capacity / (incoming + 1e-6)).clamp_max(1), incoming


def log_step(log_kernel, log_capacity, log_v):
    log_u = -torch.logsumexp(log_kernel + log_v, dim=1)
    incoming = torch.logsumexp(log_kernel + log_u[:, None], dim=0)
    return (log_capacity - incoming).clamp_max(0), incoming


def sinkhorn(kernel, capacity, warm, cfg):
    """GS solver. Both denominators include the original additive regularizer."""
    v = torch.ones_like(capacity) if warm is None else warm.clamp_min(1e-6)
    supply = kernel.new_ones(len(kernel))
    for _ in range(cfg.sinkhorn_iters):
        previous = v
        v, incoming = kernel_step(kernel, capacity, v, supply)
        if cfg.sinkhorn_tol and (v - previous).abs().max() <= cfg.sinkhorn_tol:
            break
    return v, v * incoming


def log_sinkhorn(log_kernel, log_capacity, warm, cfg):
    """Each selected row supplies one unit. Columns can leave capacity unused."""
    log_v = (
        torch.zeros_like(log_capacity) if warm is None else warm.clamp_min(1e-6).log().clamp_max(0)
    )
    for _ in range(cfg.sinkhorn_iters):
        new_log_v, incoming = log_step(log_kernel, log_capacity, log_v)
        previous = log_v.clamp_min(-80).exp()
        log_v = new_log_v
        v = log_v.clamp_min(-80).exp()
        if cfg.sinkhorn_tol and (v - previous).abs().max() <= cfg.sinkhorn_tol:
            break
    return v, (log_v + incoming).clamp(-80, 80).exp()


def best_candidate(target, assigned, neighbors, local, max_cost, used):
    remaining = (target - assigned).clamp_min(0)[neighbors]
    remaining.masked_fill_(remaining <= 1e-8, 0)
    # Fill up to one unit, starting with the lowest-cost unsaturated targets.
    values, order = torch.where(remaining > 0, local, max_cost + 1).sort(dim=1)
    limits = remaining.gather(1, order)
    before = limits.cumsum(1) - limits
    mass = torch.minimum((1 - before).clamp_min(0), limits)
    gain = (mass * (max_cost - values)).sum(1)
    return gain.masked_fill_(used, -torch.inf).argmax()


def greedy_select(features, xyz, frames, k, cfg, *, workspace=None):
    cost, neighbors, target = transport_inputs(features, xyz, frames, k, cfg)
    max_cost = cost.max()
    selected = torch.empty(k, dtype=torch.long, device=cost.device)
    selected[0] = cost.mean(1).argmin()
    kernel = (-cost / cfg.sinkhorn_eps).clamp(-80, 0)
    local = cost.gather(1, neighbors)
    if cfg.log_domain:
        solver, capacity = log_sinkhorn, target.clamp_min(1e-6).log()
    else:
        solver, capacity = sinkhorn, target
        kernel = kernel.exp()
    if workspace is not None:
        workspace.run(selected, kernel, capacity, target, neighbors, local, max_cost)
        return selected

    used = torch.zeros(len(cost), dtype=torch.bool, device=cost.device)
    used[selected[0]] = True
    warm = None
    for step in range(1, k):
        rows = kernel.index_select(0, selected[:step])
        warm, assigned = solver(rows, capacity, warm, cfg)
        selected[step] = best_candidate(target, assigned, neighbors, local, max_cost, used)
        used[selected[step]] = True
    return selected
