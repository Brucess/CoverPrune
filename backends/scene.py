"""File selection shared by RGB-D inference and offline integrity checks."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SceneFiles:
    colors: list[Path]
    depths: list[Path]
    poses: list[Path]
    intrinsics: list[Path]
    align: Path | None
    scale: Path | None

    def geometry(self):
        return (
            self.depths
            + self.poses
            + self.intrinsics
            + [p for p in (self.align, self.scale) if p is not None]
        )


def scene_files(root, video, frames):
    dataset, scene = video.split("/")
    if dataset not in ("scannet", "scannetpp", "arkitscenes") or scene in ("", ".", ".."):
        raise ValueError(f"Unknown scene {video}")
    root = Path(root) / dataset
    rgb = root / "color" / "val" / scene
    paths = sorted(
        (p for p in rgb.iterdir() if p.suffix.lower() in (".jpg", ".png")),
        key=lambda p: float(p.stem.split("_")[-1]),
    )
    if not paths:
        raise ValueError(f"No frames found in {rgb}")
    paths = [paths[i] for i in np.linspace(0, len(paths) - 1, min(frames, len(paths)), dtype=int)]
    intr = root / "intrinsic" / "val"
    name = "intrinsic_depth" if dataset == "scannet" else "intrinsics"
    shared = intr / f"{name}_{scene}.txt"
    align = root / "axis_align_matrix" / "val" / f"{scene}_further_aligned_transform.txt"
    scale = root / "global_scale" / "val" / f"{scene}.txt"
    return SceneFiles(
        colors=paths,
        depths=[root / "depth" / "val" / scene / (p.stem + ".png") for p in paths],
        poses=[root / "pose" / "val" / scene / (p.stem + ".txt") for p in paths],
        intrinsics=(
            [shared] if shared.is_file() else [intr / scene / (p.stem + ".txt") for p in paths]
        ),
        align=align if align.exists() else None,
        scale=scale if scale.exists() else None,
    )
