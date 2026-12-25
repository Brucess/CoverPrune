"""Pack visual patches and text for the 7B Qwen2 checkpoints."""

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel

from coverprune import Selector, select_indices


class VisionTower(nn.Module):
    """Checkpoint keys are model.vision_tower.vision_tower.vision_model.*."""

    def __init__(self):
        super().__init__()
        # Both checkpoints retain 26 layers and use the last pre-normalization states.
        config = SiglipVisionConfig(
            hidden_size=1152,
            intermediate_size=4304,
            num_hidden_layers=26,
            num_attention_heads=16,
            image_size=384,
            patch_size=14,
            hidden_act="gelu_pytorch_tanh",
            layer_norm_eps=1e-6,
        )
        self.vision_tower = SiglipVisionModel(config)
        self.vision_tower.vision_model.head = nn.Identity()

    def forward(self, pixels):
        vision = self.vision_tower.vision_model
        return vision.encoder(inputs_embeds=vision.embeddings(pixels)).last_hidden_state


class VideoQwen(Qwen2ForCausalLM):
    config_class = Qwen2Config

    def __init__(self, config):
        super().__init__(config)
        hidden = config.hidden_size
        self.model.vision_tower = VisionTower()
        self.model.mm_projector = nn.Sequential(
            nn.Linear(config.mm_hidden_size, hidden), nn.GELU(), nn.Linear(hidden, hidden)
        )
        self.model.image_newline = nn.Parameter(torch.empty(hidden))


def pool(features):
    frames, _, dim = features.shape
    patches = features.reshape(frames, 27, 27, dim).permute(0, 3, 1, 2).contiguous()
    pooled = F.interpolate(patches, size=(14, 14), mode="bilinear")
    return pooled.permute(0, 2, 3, 1).reshape(frames, 196, dim)


def pack_video(fused, visual, xyz, newline, selection):
    """Score unfused patches, then gather fused patches, retaining every row separator."""
    v, p, d = fused.shape
    if p != 196 or xyz.shape != (v, 14, 14, 3) or visual.shape[:2] != (v, p):
        raise ValueError("Expected aligned 14x14 video features and coordinates per frame")
    ids = torch.arange(v, device=fused.device).repeat_interleave(p)
    inputs = visual.flatten(0, 1), xyz.reshape(-1, 3), ids
    idx = (
        selection(*inputs)
        if isinstance(selection, Selector)
        else select_indices(*inputs, selection)
    )
    grid = fused.reshape(v * 14, 14, d)
    grid = torch.cat((grid, newline.expand(v * 14, 1, d)), dim=1)
    mask = torch.zeros(v * p, dtype=torch.bool, device=fused.device)
    mask[idx] = True
    retained = F.pad(mask.view(-1, 14), (0, 1), value=True)
    return grid[retained], {"frames": v, "tokens": v * p, "kept": len(idx), "newlines": v * 14}


def generate(model, tokenizer, prefix_ids, suffix_ids, video, max_tokens, **kwargs):
    embed = model.get_input_embeddings()

    def encode(ids):
        return embed(torch.tensor(ids, device=video.device, dtype=torch.long))

    sequence = torch.cat((encode(prefix_ids), video, encode(suffix_ids)), dim=0)[None]
    result = model.generate(
        inputs_embeds=sequence,
        do_sample=False,
        num_beams=1,
        max_new_tokens=max_tokens,
        temperature=None,
        top_p=None,
        top_k=None,
        use_cache=True,
        **kwargs
    )
    return (
        tokenizer.batch_decode(result, skip_special_tokens=True)[0]
        .strip()
        .removesuffix("<|im_end|>")
        .strip()
    )
