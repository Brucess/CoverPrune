"""Run a CoverPrune main-table experiment with one independent model per GPU."""

import argparse
import fcntl
import hashlib
import json
import os
import random
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .metrics import answer
from .score import evaluate, write_json
from .tasks import SPLITS, experiment, questions

MODEL_IDS = {
    "gs_reasoner": "ymccccc/GS-Reasoner",
    "vlm3r": "Journey9ni/vlm-3r-llava-qwen2-lora",
}
BASE_ID = "lmms-lab/LLaVA-NeXT-Video-7B-Qwen2"


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, choices=SPLITS)
    p.add_argument("--backend", choices=MODEL_IDS, default="gs_reasoner")
    p.add_argument(
        "--method", choices=["vanilla", "coverprune", "coverprune_lite"], default="coverprune"
    )
    p.add_argument("--keep-ratio", type=float, help="Default 0.1 for pruning or 1 for vanilla")
    p.add_argument("--frames", type=positive, help="Uniform samples per scene (default 32)")
    p.add_argument("--max-new-tokens", type=positive)
    p.add_argument("--limit", type=positive, help="Use only the first N questions")
    p.add_argument("--gpus", type=positive, default=1, help="Number of visible GPUs to use")
    p.add_argument(
        "--selector",
        choices=("optimized", "reference"),
        default="optimized",
        help="Use scene reuse and CUDA graphs, or evaluate each question independently",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", type=Path, default=Path(os.getenv("DATA_ROOT", "data")))
    p.add_argument("--model-path", help="GS-Reasoner or VLM-3R adapter directory or Hub ID")
    p.add_argument("--model-base", help="Base checkpoint for the VLM-3R LoRA")
    p.add_argument(
        "--cut3r-root", type=Path, default=Path(os.getenv("CUT3R_ROOT", "third_party/CUT3R"))
    )
    p.add_argument("--vsi-file", type=Path, help="Optional local VSI-Bench test JSON/JSONL/Parquet")
    p.add_argument("--output", type=Path, help="Unique directory for this run")
    p.add_argument(
        "--resume", action="store_true", help="Continue a matching run, skipping saved IDs"
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="Read questions and one RGB-D scene without loading the model",
    )
    args = p.parse_args()
    if args.model_base and args.backend != "vlm3r":
        p.error("--model-base requires --backend vlm3r")
    if args.vsi_file and args.task != "vsibench":
        p.error("--vsi-file requires --task vsibench")
    return args


def checkpoint(supplied, root, hub_id):
    if supplied:
        path = Path(supplied)
        return str(path.resolve()) if path.exists() else supplied
    local = root / "models" / hub_id.split("/")[-1]
    return str(local.resolve()) if local.is_dir() else hub_id


def prepare(args):
    table, defaults, selection = experiment(args.backend, args.task, args.method, args.keep_ratio)
    root = args.data_root.resolve()
    rows = questions(root, args.task, args.backend, args.vsi_file, args.limit)
    scene_dir = "vggt_slam_processed_data" if args.task == "vsibench" else "processed_data"
    cfg = dict(
        table=table,
        task=args.task,
        split=SPLITS[args.task],
        backend=args.backend,
        model=checkpoint(args.model_path, root, MODEL_IDS[args.backend]),
        video_root=str(root / scene_dir),
        selection=asdict(selection),
        limit=args.limit,
        seed=args.seed,
        sample_count=len(rows),
        frames=args.frames or defaults["frames"],
        max_new_tokens=args.max_new_tokens or defaults["max_new_tokens"],
        questions_sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
        versions={p: version(p) for p in ["torch", "transformers", "flash-attn", "numpy"]},
    )
    if args.backend == "vlm3r":
        cfg.update(
            model_base=checkpoint(args.model_base, root, BASE_ID),
            cut3r_root=str(args.cut3r_root.resolve()),
        )
    name = f"{table}/{args.task}/{args.method}-{selection.keep_ratio:g}"
    if args.limit or args.frames or args.max_new_tokens:
        name += f"-n{args.limit or 'all'}-f{cfg['frames']}-t{cfg['max_new_tokens']}"
    output = args.output or Path("outputs") / name
    # Normalize tuples as JSON lists for resume comparisons.
    return json.loads(json.dumps(cfg)), rows, selection, output


def load_scene(cfg, row):
    from backends.video import load_video

    return load_video(
        cfg["video_root"], row["video"], cfg["frames"], vlm3r=cfg["backend"] == "vlm3r"
    )


def scene_batches(pending, count):
    """Keep scenes on one worker, balancing by question count. Preserve global IDs."""
    scenes = {}
    for i, row in pending:
        scenes.setdefault(row["video"], []).append((i, row))
    batches = [[] for _ in range(min(count, len(scenes)))]
    for group in sorted(scenes.values(), key=len, reverse=True):
        min(batches, key=len).extend(group)
    return batches


def worker(rank, batches, cfg, selection, paths, optimized):
    torch.cuda.set_device(rank)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device(f"cuda:{rank}")
    if cfg["backend"] == "gs_reasoner":
        from backends.gs_reasoner.model import Model

        model = Model(cfg["model"], device)
    else:
        from backends.vlm3r.model import Model

        model = Model(cfg["model"], device, cfg["model_base"], cfg["cut3r_root"])
    if optimized:
        from coverprune import Selector

        selection = Selector(selection)
    with paths[rank].open("x", buffering=1) as out:
        for i, row in tqdm(batches[rank], desc=f"GPU {rank}", disable=rank != 0):
            # Sonata voxel sampling must be reproducible across sharding and resume.
            seed = (cfg["seed"] + i) % 2**32
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            pixels, xyz = load_scene(cfg, row)
            raw, stats = model.predict(pixels, xyz, row["prompt"], selection, cfg["max_new_tokens"])
            record = dict(row, raw=raw, prediction=answer(raw, cfg["backend"]), **stats)
            out.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    if optimized:
        print(f"GPU {rank} | reused indices for {selection.hits}/{selection.calls} questions")


def read_shards(directory, rows):
    expected = {row["id"]: row for row in rows}
    done = {}
    for path in sorted(directory.glob("part-*.jsonl")):
        with path.open("rb") as f:
            for line in f:
                # Each invocation starts new files. Ignore a torn final write after interruption.
                if not line.endswith(b"\n"):
                    continue
                rec = json.loads(line)
                key = rec["id"]
                if key in done or key not in expected:
                    raise ValueError(f"Duplicate or unexpected sample {key} in {path}")
                if any(rec[k] != v for k, v in expected[key].items()) or "prediction" not in rec:
                    raise ValueError(f"Sample {key} does not match the question set")
                done[key] = rec
    return done


def run(cfg, rows, selection, output, gpus, resume, selector="optimized"):
    manifest = output / "config.json"
    if manifest.exists():
        if not resume or json.loads(manifest.read_text()) != cfg:
            raise ValueError(
                f"{output} already exists. Use --resume with the same settings or a new --output"
            )
    else:
        if any(output.glob("*.json*")):
            raise ValueError("Output contains untracked results. Use a clean directory")
        write_json(manifest, cfg)
    done = read_shards(output, rows)
    pending = [(i, row) for i, row in enumerate(rows) if row["id"] not in done]
    print(f"{output} | {len(done)} saved, {len(pending)} pending", flush=True)
    if pending:
        count = min(gpus, len(pending))
        optimized = selector == "optimized" and selection.method != "vanilla"
        if optimized:
            batches = scene_batches(pending, count)
            count = len(batches)
        else:
            batches = [pending[r::count] for r in range(count)]
        if torch.cuda.device_count() < count:
            raise RuntimeError(f"Need {count} visible CUDA devices. Check CUDA_VISIBLE_DEVICES")
        start = 1 + max(
            (int(p.stem.split("-")[-1]) for p in output.glob("part-*.jsonl")), default=-1
        )
        paths = [output / f"part-{start+r:04d}.jsonl" for r in range(count)]
        args = (batches, cfg, selection, paths, optimized)
        if count > 1:
            torch.multiprocessing.spawn(worker, args=args, nprocs=count)
        else:
            worker(0, *args)
        done = read_shards(output, rows)
    if len(done) != len(rows):
        raise RuntimeError(
            f"Missing predictions ({len(done)}/{len(rows)}), run again with --resume"
        )
    tmp = output / "predictions.tmp"
    with tmp.open("w") as f:
        for row in rows:
            f.write(json.dumps(done[row["id"]], ensure_ascii=False) + "\n")
    tmp.replace(output / "predictions.jsonl")
    evaluate(output)


def main():
    args = arguments()
    cfg, rows, selection, output = prepare(args)
    if args.check:
        pixels, coords = load_scene(cfg, rows[0])
        if not torch.isfinite(coords).all():
            raise ValueError("Non-finite 3D coordinates")
        print(json.dumps(cfg, indent=2), rows[0]["video"], list(pixels.shape), list(coords.shape))
        return
    output.mkdir(exist_ok=True, parents=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(cfg, rows, selection, output, args.gpus, args.resume, args.selector)


if __name__ == "__main__":
    main()
