"""GS-Reasoner inference for the released Sonata/SigLIP checkpoint."""

import numpy as np
import torch
from torch import nn
from transformers import AutoTokenizer, Qwen2Config

from ..common import VideoQwen, generate, pack_video, pool
from ..video import patch_samples
from .geometry import CrossAttnFusion, PointNet, PositionEmbeddingSine3D
from .sonata.model import PointTransformerV3


def voxelize(points, colors):
    """Sonata nonorml_transform uses positive shift and one sampled point per 2.5 cm cell."""
    coords = points.float().cpu().numpy().copy()
    coords -= coords.min(0)
    grid = np.floor(coords / np.array(0.025)).astype(np.int64)
    grid -= grid.min(0)
    keys = np.full(len(grid), 14695981039346656037, np.uint64)
    for axis in grid.T:
        keys *= np.uint64(1099511628211)
        keys ^= axis.astype(np.uint64)
    order = np.argsort(keys)
    _, inverse, counts = np.unique(keys[order], return_inverse=True, return_counts=True)
    chosen = counts.cumsum() - counts + np.random.randint(0, counts.max(), counts.size) % counts
    idx = order[chosen]
    mapping = np.empty_like(inverse)
    mapping[order] = inverse
    xyz = torch.from_numpy(coords[idx])
    rgb = colors.float().cpu()[idx] / 255
    data = dict(
        coord=xyz,
        color=rgb,
        grid_coord=torch.from_numpy(grid[idx]),
        inverse=torch.from_numpy(mapping),
        offset=torch.tensor([len(idx)]),
        feat=torch.cat((xyz, rgb), 1),
    )
    return {key: value.to(points.device) for key, value in data.items()}


class GSReasoner(VideoQwen):
    def __init__(self, config):
        super().__init__(config)
        if config.world_position_embedding_type != "sonata_sample_64":
            raise ValueError("Use the GS-Reasoner sonata_sample_64 checkpoint")
        m = self.model
        m.pointnet_pooling = PointNet(1232, 2048)
        m.ada_crossattn = CrossAttnFusion(config.mm_hidden_size, 1232)
        m.mm_spatial_projector = nn.Sequential(
            nn.Linear(3280, config.hidden_size),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.hidden_size),
        )
        m.world_position_embedding = PositionEmbeddingSine3D(config.hidden_size)
        m.spatial_encoder = PointTransformerV3()

    def encode(self, pixels, world, selection):
        m = self.model
        v = len(pixels)
        centers = patch_samples(world)
        samples = patch_samples(world, 64)
        colors = (patch_samples(pixels.permute(0, 2, 3, 1), 64) + 1) / 2 * 255
        data = voxelize(samples.reshape(-1, 3), colors.reshape(-1, 3))
        point = m.spatial_encoder(data)
        while "pooling_parent" in point:
            parent = point.pop("pooling_parent")
            parent.feat = torch.cat((parent.feat, point.feat[point.pop("pooling_inverse")]), -1)
            point = parent
        geometry = point.feat[point.inverse].view(v, 196, 64, -1).to(world.dtype)
        distances = torch.norm(samples - centers.unsqueeze(-2), dim=-1).reshape(v, 196, 64)
        weights = 1.0 / (distances + 1e-8)
        weights = weights / weights.sum(-1, keepdim=True)
        pooled = (m.pointnet_pooling(geometry, pooling_strategy=None) * weights.unsqueeze(-1)).sum(
            -2
        )
        raw = m.vision_tower(pixels.to(m.vision_tower.vision_tower.dtype))
        raw = raw.to(world.dtype)
        attended = m.ada_crossattn(pool(raw).unsqueeze(-2), geometry)
        spatial = m.mm_spatial_projector(torch.cat((pooled, attended), -1))
        position = m.world_position_embedding(centers.reshape(1, -1, 3)).reshape(v, 196, -1)
        visual = pool(m.mm_projector(raw))
        return pack_video(visual + spatial + position, visual, centers, m.image_newline, selection)


class Model:
    def __init__(self, path, device):
        self.device = device
        config = Qwen2Config.from_pretrained(path)
        config.tie_word_embeddings = False
        config.use_cache = True
        config.vocab_size = 151653
        config.rope_scaling = None
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.tokenizer.add_tokens(["<image>"], special_tokens=True)
        self.net, info = GSReasoner.from_pretrained(
            path,
            config=config,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="flash_attention_2",
            output_loading_info=True,
        )
        if info["missing_keys"] or info["unexpected_keys"]:
            raise RuntimeError(f"Incompatible GS-Reasoner checkpoint: {info}")
        self.net.eval().to(device)
        self.net.model.spatial_encoder.float()
        self.net.model.vision_tower.half()

    @torch.inference_mode()
    def predict(self, pixels, coords, prompt, selection, max_tokens):
        video, stats = self.net.encode(
            pixels.to(self.device, torch.bfloat16),
            coords.to(self.device, torch.bfloat16),
            selection,
        )
        tok = self.tokenizer
        ids = tok("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n").input_ids
        ids += tok(f"<|im_start|>user\n{prompt}<|im_end|>\n").input_ids
        ids += tok("<|im_start|>assistant\n").input_ids
        marker = ids.index(tok.convert_tokens_to_ids("<image>"))
        text = generate(self.net, tok, ids[:marker], ids[marker + 1 :], video, max_tokens)
        return text, stats
