"""Public interface and validation for the three inference modes."""

import math
import warnings
from dataclasses import dataclass

import torch

from .cuda_ot import CudaOT
from .lite import morton_select
from .optimal_transport import greedy_select


@dataclass(frozen=True)
class Selection:
    method: str
    keep_ratio: float
    weighted: bool = True
    geo_alpha: float = 0.0
    # None uses the original GS neighborhood size, 3 * round(N / K).
    neighbors_scale: float | None = None
    clamp: tuple[float, float] = (0.0, 1.0)
    anchor_eps: float = 1e-6
    log_domain: bool = False
    sinkhorn_eps: float = 0.05
    sinkhorn_iters: int = 300
    sinkhorn_tol: float = 1e-4

    def __post_init__(self):
        if self.method not in ("vanilla", "coverprune", "coverprune_lite"):
            raise ValueError(f"Unknown method {self.method!r}")
        if not 0 < self.keep_ratio <= 1:
            raise ValueError("keep_ratio must be in (0, 1]")
        if self.method == "vanilla" and self.keep_ratio != 1:
            raise ValueError("Vanilla retains all visual tokens, use keep_ratio=1")
        if not 0 <= self.clamp[0] <= self.clamp[1] <= 1:
            raise ValueError("Invalid normalized capacity bounds")
        if self.neighbors_scale is not None and self.neighbors_scale <= 0:
            raise ValueError("neighbors_scale must be positive")
        if (
            self.sinkhorn_eps <= 0
            or self.sinkhorn_iters < 1
            or self.sinkhorn_tol < 0
            or self.geo_alpha < 0
            or self.anchor_eps <= 0
        ):
            raise ValueError("Invalid transport or normalization parameters")

    def capacity_neighbors(self, n, k):
        width = (
            3 * round(n / k)
            if self.neighbors_scale is None
            else round(self.neighbors_scale * n / k)
        )
        return min(n - 1, max(1, width))


@torch.no_grad()
def select_indices(
    features: torch.Tensor, xyz: torch.Tensor, frame_ids: torch.Tensor, config: Selection
) -> torch.Tensor:
    """Stateless reference. Return K distinct patch indices in input order."""
    return _select(features, xyz, frame_ids, config, greedy_select)


def _select(features, xyz, frame_ids, config, transport):
    n = len(features)
    if not n or features.ndim != 2 or not features.shape[1]:
        raise ValueError("Expected nonempty features [N, D]")
    if xyz.shape != (n, 3) or frame_ids.shape != (n,):
        raise ValueError("Expected aligned xyz [N, 3] and frame_ids [N]")
    if not features.device == xyz.device == frame_ids.device:
        raise ValueError("Input devices differ")
    k = min(n, max(1, math.ceil(n * config.keep_ratio - 1e-10)))
    if k == n:
        return torch.arange(n, device=features.device)
    args = features.float(), xyz.float(), frame_ids.float()
    if not all(torch.isfinite(x).all() for x in args):
        raise ValueError("Non-finite visual features, coordinates or frame IDs")
    fn = transport if config.method == "coverprune" else morton_select
    indices = fn(*args, k, config).sort().values
    if len(indices) != k or (indices[1:] == indices[:-1]).any():
        raise RuntimeError(f"Expected {k} distinct visual tokens")
    return indices


class Selector:
    """One configuration per inference worker. Reuse only the last exact input."""

    def __init__(self, config: Selection):
        self.config = config
        self._workspace = None
        self._workspace_key = None
        self._graphs_enabled = True
        self._previous = None
        self.hits = 0
        self.calls = 0

    def _transport(self, features, xyz, frames, k, cfg):
        args = (features, xyz, frames, k, cfg)
        if self._graphs_enabled and features.is_cuda and k > 1:
            key = (
                features.device,
                len(features),
                k,
                cfg,
                torch.is_inference_mode_enabled(),
                torch.get_float32_matmul_precision(),
            )
            try:
                with torch.cuda.device(features.device):
                    if self._workspace is None or self._workspace_key != key:
                        self._workspace = None
                        self._workspace = CudaOT(features.device, len(features), k, cfg)
                        self._workspace_key = key
                    return greedy_select(*args, workspace=self._workspace)
            except RuntimeError as exc:
                if not isinstance(exc, torch.cuda.OutOfMemoryError) and not any(
                    s in str(exc).lower() for s in ("captur", "cuda graph", "cudagraph")
                ):
                    raise
                self._workspace = None
                self._graphs_enabled = False
                warnings.warn(f"CUDA graph unavailable, using reference OT for this worker: {exc}")
        return greedy_select(*args)

    @torch.no_grad()
    def __call__(self, features, xyz, frame_ids):
        self.calls += 1
        if self.config.method == "vanilla" or torch.is_autocast_enabled():
            return select_indices(features, xyz, frame_ids, self.config)

        inputs = (features, xyz, frame_ids)
        key = (
            self.config,
            torch.get_float32_matmul_precision(),
            tuple((x.device, x.shape, x.stride(), x.dtype) for x in inputs),
        )
        # Compare coordinates first. A scene name alone cannot prove that sampling,
        # projection and frame order were identical. Never cache the fused features.
        if self._previous is not None and self._previous[0] == key:
            _, saved, indices = self._previous
            if all(torch.equal(_bytes(inputs[i]), _bytes(saved[i])) for i in (1, 2, 0)):
                self.hits += 1
                return indices.clone()

        self._previous = None
        result = _select(*inputs, self.config, self._transport)
        saved = tuple(x.detach().clone(memory_format=torch.contiguous_format) for x in inputs)
        self._previous = key, saved, result.clone()
        return result


def _bytes(x):
    # Give each element a unit-stride byte dimension even on strided input.
    return x.unsqueeze(-1).view(torch.uint8)
