"""Question sources and prompts for the evaluation splits used in Tables 1–3."""

import json
from itertools import islice
from pathlib import Path

import numpy as np

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
PROMPTS = json.loads((CONFIGS / "prompts.json").read_text())
EXPERIMENTS = json.loads((CONFIGS / "experiments.json").read_text())
NUMERIC = {
    "object_counting",
    "object_abs_distance",
    "object_size_estimation",
    "room_size_estimation",
}
CHOICE = {
    "object_rel_distance",
    "object_rel_direction_easy",
    "object_rel_direction_medium",
    "object_rel_direction_hard",
    "route_planning",
    "obj_appearance_order",
}
SPLITS = {"scanqa": "val", "scan2cap": "val", "sqa3d": "test", "vsibench": "test"}


def experiment(backend, task, method, ratio):
    from coverprune import Selection

    for name, cfg in EXPERIMENTS.items():
        if cfg["backend"] == backend and task in cfg["tasks"]:
            break
    else:
        raise ValueError(f"No main-table experiment for {backend} / {task}")
    if ratio is None:
        ratio = 1.0 if method == "vanilla" else 0.1
    if method != "vanilla" and ratio not in cfg["ratios"]:
        raise ValueError(f"Choose one of {cfg['ratios']} for {name}")
    options = dict(cfg.get(method, {}))
    overrides = cfg.get("overrides", {}).get(method, {})
    options.update(overrides.get(str(ratio), {}))
    if "clamp" in options:
        options["clamp"] = tuple(options["clamp"])
    return name, cfg, Selection(method, ratio, **options)


def vsi_records(path):
    if path is None:
        from datasets import load_dataset

        return load_dataset("nyu-visionx/VSI-Bench", split="test")
    path = Path(path)
    if path.suffix == ".jsonl":
        with path.open() as f:
            return [json.loads(line) for line in f if line.strip()]
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    return json.loads(path.read_text())


def vsi_question(item, backend):
    kind = item["question_type"]
    if kind not in NUMERIC | CHOICE:
        raise ValueError(f"Unknown VSI question type: {kind}")
    cot = backend == "gs_reasoner"
    lines = [PROMPTS["vsibench_cot" if cot else "vsibench"], item["question"]]
    if kind in CHOICE:
        lines.extend(["Options:", *item["options"]])
    lines.append("" if cot else PROMPTS["numeric" if kind in NUMERIC else "multiple_choice"])
    return dict(
        id=item["id"],
        video=f"{item['dataset']}/{item['scene_name']}",
        prompt="<image>\n" + "\n".join(lines),
        question_type=kind,
        reference=item["ground_truth"],
    )


def general_question(item, task, labels):
    metadata = item["metadata"]
    text, answer = item["conversations"][:2]
    question = text["value"].replace("<image>", "")
    reference = answer["value"]
    if task == "scanqa":
        reference = labels[item["id"].rsplit("_", 1)[0] + "_0"]
    if task == "scan2cap":
        box = np.asarray(metadata["object"][0]["object_bbox"][0], dtype=np.float32)
        half = box[3:] / 2
        corners = np.concatenate((box[:3] - half, box[:3] + half))
        coords = ", ".join(f"{x:.4f}" for x in corners)
        question = question.replace("<ground>", f"<bbox>({coords})</bbox>")
        reference = item["annotations"]
    return dict(
        id=item["id"],
        video=item["video"],
        question_type=metadata["question_type"],
        prompt=f"<image>\n{PROMPTS['general_3d']}\n{question}",
        reference=reference,
    )


def questions(root, task, backend, vsi_file=None, limit=None):
    root = Path(root)
    if task == "vsibench":
        local = root / "vsibench.json"
        if vsi_file is None and local.exists():
            vsi_file = local
        records = vsi_records(vsi_file)
        items = (vsi_question(record, backend) for record in records)
    else:
        name = f"{task}_{SPLITS[task]}_llava_style.json"
        path = root / "GS-Reasoner-Data" / "general_3d_tasks" / name
        records = json.loads(path.read_text())
        labels = {r["id"]: r["metadata"]["answers"] for r in records} if task == "scanqa" else {}
        items = (general_question(record, task, labels) for record in records)
    rows = list(islice(items, limit))
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Question set must be nonempty with distinct sample IDs")
    return rows
