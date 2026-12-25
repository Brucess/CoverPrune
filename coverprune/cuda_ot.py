"""Reusable CUDA graphs for one worker, input size and transport configuration."""

import torch

from .optimal_transport import best_candidate, kernel_step, log_step


class CudaOT:
    """Keep the original matrix shapes and select the first converged iterate."""

    def __init__(self, device, n, k, cfg):
        self.cfg = cfg
        self.block = min(8, cfg.sinkhorn_iters)
        self.stream = torch.cuda.Stream(device=device)
        self.pool = torch.cuda.graph_pool_handle()
        self.graphs = {}
        with torch.cuda.stream(self.stream):
            self.rows = torch.empty(k - 1, n, dtype=torch.float32, device=device)
            self.capacity = self.rows.new_empty(n)
            self.states = self.rows.new_empty(self.block, n)
            self.incoming = torch.empty_like(self.states)
            self.flags = torch.empty(self.block, dtype=torch.bool, device=device)
            self.assigned = self.rows.new_empty(n)
            self.used = torch.empty(n, dtype=torch.bool, device=device)
            self.pick = torch.empty(1, dtype=torch.long, device=device)

    def _capture(self, fn, *args):
        # All inputs and outputs live outside the pool. Only temporaries share it,
        # and all graphs run serially on this workspace's private stream.
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin(pool=self.pool)
        try:
            fn(*args)
        finally:
            graph.capture_end()
        return graph

    def _block(self, rows):
        # The last slot also carries the exact (possibly log-domain) state
        # between blocks. Never round-trip through exp/log within a solve.
        state = self.states[-1]
        supply = None if self.cfg.log_domain else rows.new_ones(len(rows))
        for i in range(self.block):
            if self.cfg.log_domain:
                previous = state.clamp_min(-80).exp()
                state, incoming = log_step(rows, self.capacity, state)
                current = state.clamp_min(-80).exp()
            else:
                previous = state
                state, incoming = kernel_step(rows, self.capacity, state, supply)
                current = state
            if self.cfg.sinkhorn_tol:
                self.flags[i].copy_((current - previous).abs().max() <= self.cfg.sinkhorn_tol)
            self.states[i].copy_(state)
            self.incoming[i].copy_(incoming)

    def solve(self, step, warm):
        """Return v, assigned mass and the exact stopping iteration."""
        cfg = self.cfg
        if warm is None:
            self.states[-1].fill_(0 if cfg.log_domain else 1)
        else:
            initial = warm.clamp_min(1e-6)
            self.states[-1].copy_(initial.log().clamp_max(0) if cfg.log_domain else initial)

        graph = self.graphs[step]
        for start in range(0, cfg.sinkhorn_iters, self.block):
            graph.replay()
            count = min(self.block, cfg.sinkhorn_iters - start)
            # One device-to-host transfer per block. Discard speculative steps
            # past either the first successful test or the iteration limit.
            flags = self.flags.tolist()[:count] if cfg.sinkhorn_tol else []
            if any(flags):
                index = flags.index(True)
                break
            if start + count == cfg.sinkhorn_iters:
                index = count - 1
                break

        state, incoming = self.states[index], self.incoming[index]
        if cfg.log_domain:
            v = state.clamp_min(-80).exp()
            assigned = (state + incoming).clamp(-80, 80).exp()
        else:
            v = state
            assigned = v * incoming
        return v, assigned, start + index + 1

    def _choose(self):
        index = best_candidate(
            self.target, self.assigned, self.neighbors, self.local, self.max_cost, self.used
        )
        self.pick.copy_(index)
        self.used.scatter_(0, self.pick, True)

    def _prepare(self, target, neighbors, local, max_cost):
        self.target = target.clone()
        self.neighbors = neighbors.clone()
        self.local = local.clone()
        self.max_cost = max_cost.clone()
        # Warm up lazy CUDA libraries outside capture. Capture the largest
        # prefix first so smaller reductions can reuse its scratch space.
        self.rows[:1].zero_()
        self.states[-1].fill_(0 if self.cfg.log_domain else 1)
        self._block(self.rows[:1])
        self.assigned.zero_()
        self.used.zero_()
        self._choose()
        self.gain_graph = self._capture(self._choose)
        for step in range(len(self.rows), 0, -1):
            self.graphs[step] = self._capture(self._block, self.rows[:step])

    def run(self, selected, kernel, capacity, target, neighbors, local, max_cost):
        caller = torch.cuda.current_stream(kernel.device)
        self.stream.wait_stream(caller)
        try:
            with torch.cuda.stream(self.stream):
                self.capacity.copy_(capacity)
                if not self.graphs:
                    self._prepare(target, neighbors, local, max_cost)
                else:
                    self.target.copy_(target)
                    self.neighbors.copy_(neighbors)
                    self.local.copy_(local)
                    self.max_cost.copy_(max_cost)

                self.used.zero_()
                self.used.scatter_(0, selected[:1], True)
                warm = None
                for step in range(1, len(selected)):
                    # Previous rows never change. Append just the latest pick.
                    last = slice(step - 1, step)
                    torch.index_select(kernel, 0, selected[last], out=self.rows[last])
                    warm, assigned, _ = self.solve(step, warm)
                    self.assigned.copy_(assigned)
                    self.gain_graph.replay()
                    selected[step : step + 1].copy_(self.pick)
        finally:
            caller.wait_stream(self.stream)
