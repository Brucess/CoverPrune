"""Check the selected backend without downloading data or loading a model."""

import argparse
import os
import sys
from pathlib import Path

import torch
from flash_attn import flash_attn_func


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("gs_reasoner", "vlm3r"))
    backend = parser.parse_args().backend

    if backend == "gs_reasoner":
        from backends.gs_reasoner.model import Model
        from .meteor import meteor_score

        # Start Java with the METEOR jar and English resources shipped by pycocoevalcap.
        meteor_score({0: ["a wooden chair"]}, {0: ["a wooden chair"]})
        print("GS-Reasoner and Java METEOR OK")
    else:
        from omegaconf import DictConfig
        from backends.vlm3r.model import Model

        src = Path(os.getenv("CUT3R_ROOT", "third_party/CUT3R")).resolve() / "src"
        sys.path.insert(0, str(src))
        from dust3r.model import ARCroco3DStereo
        from models.curope import cuRoPE2D

        print(f"VLM-3R, OmegaConf {DictConfig.__name__} and CUT3R {ARCroco3DStereo.__name__} OK")

    if not torch.cuda.is_available():
        print("No visible CUDA device. Re-run this check on a GPU node before evaluation.")
        return

    dtype = torch.bfloat16 if backend == "gs_reasoner" else torch.float16
    q = torch.ones((1, 16, 2, 64), device="cuda", dtype=dtype)
    torch.testing.assert_close(flash_attn_func(q, q, q), q)
    print(f"{Model.__module__}: {torch.cuda.get_device_name()} FlashAttention OK")
    if backend == "gs_reasoner":
        from torch_scatter import segment_csr

        offsets = torch.tensor([0, 2, 4], device="cuda")
        sums = segment_csr(torch.ones(4, device="cuda"), offsets, reduce="sum")
        torch.testing.assert_close(sums, torch.full((2,), 2.0, device="cuda"))
        print("torch-scatter CUDA OK")
    else:
        # A rotation by zero should leave the tokens unchanged.
        positions = torch.zeros((1, 16, 2), device="cuda", dtype=torch.long)
        output = cuRoPE2D()(q.clone().transpose(1, 2), positions)
        torch.testing.assert_close(output, q.transpose(1, 2))
        print("CUT3R cuRoPE CUDA OK")


if __name__ == "__main__":
    main()
