"""VLM-3R inference with the Qwen2 video checkpoint, LoRA and external CUT3R."""

import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from torch.nn import functional as F
from transformers import AutoTokenizer, Qwen2Config

from ..common import VideoQwen, generate, pack_video, pool
from ..video import patch_samples
from .fusion import CrossAttentionFusion


def load_cut3r(root, device):
    src = Path(root).resolve() / "src"
    checkpoint = src / "cut3r_512_dpt_4_64.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Expected CUT3R weights at {checkpoint}. See README.md")
    sys.path.insert(0, str(src))
    from dust3r.model import ARCroco3DStereo

    return ARCroco3DStereo.from_pretrained(str(checkpoint)).eval().half().to(device)


def spatial_features(cut, pixels):
    """One sequence, batch size one. Every view updates the recurrent state."""
    resized = F.interpolate(pixels, size=(432, 432), mode="bilinear")
    dev = resized.device
    views = [
        dict(
            img=frame[None],
            idx=i,
            instance=["0"],
            ray_map=torch.full((1, 6, 432, 432), torch.nan, device=dev),
            true_shape=torch.tensor([[432, 432]], device=dev),
            camera_pose=torch.eye(4, device=dev)[None],
            img_mask=torch.tensor([True], device=dev),
            ray_mask=torch.tensor([False], device=dev),
            update=torch.tensor([True], device=dev),
            reset=torch.tensor([False], device=dev),
        )
        for i, frame in enumerate(resized)
    ]
    _, layers, pos = cut._encode_views(views)
    feat = layers[-1]
    state, state_pos = cut._init_state(feat[0], pos[0])
    initial = state.clone()
    mem = cut.pose_retriever.mem.expand(1, -1, -1)
    tokens = []
    for i, view in enumerate(views):
        fi = feat[i].to(pixels.dtype)
        img = cut._get_img_level_feat(fi)
        pose = cut.pose_token.expand(1, -1, -1) if i == 0 else cut.pose_retriever.inquire(img, mem)
        pose_pos = -torch.ones(1, 1, 2, device=dev, dtype=pos[i].dtype)
        state, dec = cut._recurrent_rollout(
            state,
            state_pos,
            fi,
            pos[i],
            pose,
            pose_pos,
            initial,
            img_mask=view["img_mask"],
            reset_mask=view["reset"],
            update=view["update"],
        )
        mem = cut.pose_retriever.update_mem(mem, img, dec[-1][:, :1])
        # The "all" setting retains the camera token and patch features.
        tokens.append(dec[-1])
    return torch.cat(tokens, 0)


class Model:
    def __init__(self, path, device, model_base, cut3r_root):
        self.device = device
        adapter = Path(path) if Path(path).is_dir() else Path(snapshot_download(path))
        self.tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
        config = Qwen2Config.from_pretrained(adapter)
        config.vocab_size = 152064
        config.tie_word_embeddings = False
        config.rope_scaling = None
        config.use_cache = True
        net, info = VideoQwen.from_pretrained(
            model_base,
            config=config,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            attn_implementation="flash_attention_2",
            output_loading_info=True,
        )
        if info["missing_keys"] or info["unexpected_keys"]:
            raise RuntimeError(f"Incompatible VLM-3R base checkpoint: {info}")
        net.model.fusion_block = CrossAttentionFusion(1152, 768, 1152, 18)
        weights = torch.load(
            adapter / "non_lora_trainables.bin", map_location="cpu", weights_only=True
        )
        weights = {k.removeprefix("base_model.model."): v for k, v in weights.items()}
        status = net.load_state_dict(weights, strict=False)
        missing = [k for k in status.missing_keys if k.startswith("model.fusion_block.")]
        if missing or status.unexpected_keys:
            raise RuntimeError(
                f"Invalid fusion checkpoint: {missing=}, unexpected={status.unexpected_keys}"
            )
        net = PeftModel.from_pretrained(net.to(device), str(adapter)).merge_and_unload()
        net.resize_token_embeddings(len(self.tokenizer))
        self.net = net.eval().half()
        self.cut = load_cut3r(cut3r_root, device)

    @torch.inference_mode()
    def predict(self, pixels, coords, prompt, selection, max_tokens):
        pixels = pixels.to(self.device, torch.float16)
        m = self.net.model
        raw = m.vision_tower(pixels)
        fused, _ = m.fusion_block(raw, spatial_features(self.cut, pixels))
        video, stats = pack_video(
            pool(m.mm_projector(fused)),
            pool(m.mm_projector(raw)),
            patch_samples(coords.to(self.device, torch.float16)),
            m.image_newline,
            selection,
        )
        chat = (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        )
        tok = self.tokenizer
        before, after = chat.split("<image>")
        text = generate(
            self.net,
            tok,
            tok(before).input_ids,
            tok(after).input_ids,
            video,
            max_tokens,
            eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"),
        )
        return text, stats
