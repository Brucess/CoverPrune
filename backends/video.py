"""Uniform frame sampling and RGB-D alignment for the two 3D backbones."""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import SiglipImageProcessor

from .scene import scene_files


def _world(depth, intrinsics, poses):
    v, h, w = depth.shape
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    z = depth.reshape(v, -1).float() / 1000
    x = (x.flatten() - intrinsics[:, 0, 2:3]) * z / intrinsics[:, 0, 0:1]
    y = (y.flatten() - intrinsics[:, 1, 2:3]) * z / intrinsics[:, 1, 1:2]
    cam = torch.stack((x, y, z, torch.ones_like(z)), -1)
    pts = (poses @ cam.transpose(1, 2)).transpose(1, 2)
    return (pts[..., :3] / pts[..., 3:]).reshape(v, h, w, 3)


def load_video(root, video, frames, *, vlm3r=False):
    files = scene_files(root, video, frames)
    transform = torch.tensor(np.loadtxt(files.align)).float() if files.align else torch.eye(4)
    images, depths, poses = [], [], []
    for color, depth, pose in zip(files.colors, files.depths, files.poses):
        with Image.open(color) as img:
            images.append(img.convert("RGB"))
        with Image.open(depth) as d:
            depths.append(torch.from_numpy(np.array(d, dtype=np.int32)))
        poses.append(transform @ torch.from_numpy(np.loadtxt(pose)).float())
    matrices = [torch.from_numpy(np.loadtxt(p)[:3, :3]).float() for p in files.intrinsics]
    if len(matrices) == 1:
        matrices *= len(images)
    coords = _world(torch.stack(depths), torch.stack(matrices), torch.stack(poses))
    if files.scale:
        coords *= float(np.loadtxt(files.scale))
    _, h, w, _ = coords.shape
    size = 384
    new_h, new_w = (size, int(w * size / h)) if h <= w else (int(h * size / w), size)
    x, y = (new_w - size) // 2, (new_h - size) // 2
    images = [p.resize((new_w, new_h)).crop((x, y, x + size, y + size)) for p in images]
    if vlm3r:
        resized = F.interpolate(
            coords.permute(0, 3, 1, 2), size=(new_h, new_w), mode="nearest"
        ).permute(0, 2, 3, 1)
    else:
        resized = torch.from_numpy(
            np.stack(
                [
                    cv2.resize(c.numpy(), (new_w, new_h), interpolation=cv2.INTER_NEAREST)
                    for c in coords
                ]
            )
        )
    processor = SiglipImageProcessor(
        size={"height": size, "width": size}, image_mean=[0.5] * 3, image_std=[0.5] * 3
    )
    pixels = processor.preprocess(images, return_tensors="pt")["pixel_values"]
    return pixels, resized[:, y : y + size, x : x + size].contiguous()


def patch_samples(values, count=1):
    """Sample a grid inside each of the 14 by 14 pooled patches, in raster order."""
    grid = values[:, :-6, :-6].reshape(-1, 14, 27, 14, 27, 3).permute(0, 1, 3, 2, 4, 5)
    if count == 1:
        return grid[..., 13, 13, :]
    side = int(count**0.5)
    if side**2 != count:
        raise ValueError("Number of samples must be a perfect square")
    loc = torch.linspace(0, 26, steps=side).round().long().to(values.device)
    return grid[:, :, :, loc[:, None], loc[None, :], :].flatten(3, 4)
