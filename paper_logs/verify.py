"""Verify archived score files against the printed tables, using only the standard library."""

import argparse
import csv
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COUNTS = {"scan2cap": 2068, "scanqa": 4675, "sqa3d": 3519}


def read_csv(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_log(entry, source_root):
    name = entry["archive"]
    data = (ROOT / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["archive_sha256"]:
        raise ValueError(f"{name} differs from its archived SHA-256")
    if source_root is not None:
        original = (source_root / entry["source"]).read_bytes()
        if hashlib.sha256(original).hexdigest() != entry["source_sha256"]:
            raise ValueError(f"Original log changed for {name}")
        if name.startswith("table3/"):
            original = re.sub(
                rb"gs_3d_data_folder=/[^,]+/vggt_slam_processed_data,",
                b"gs_3d_data_folder=<DATA_ROOT>/vggt_slam_processed_data,",
                original,
            )
        if original != data:
            raise ValueError(f"{name} differs from the source after path masking")
    return json.loads(data, parse_float=Decimal)


def general(log, task, baseline):
    if log["num_samples"] != COUNTS[task]:
        raise ValueError(f"Unexpected {task} sample count")
    m = log["metrics"]
    if task == "sqa3d":
        scores = {"EM": m["all"]["accuracy"]}
    else:
        scores = {
            "BLEU-4": m["bleu"][3],
            "ROUGE-L": m["rouge"],
            "CIDEr": m["cider"],
            "METEOR": m["meteor"],
        }
        if task == "scanqa":
            scores["EM"] = 100 * m["em"]
    # Table 1 retention is computed from the displayed, two-decimal component scores.
    values = {f"{task}.{key}": round(value, 2) for key, value in scores.items()}
    ratios = [value / Decimal(baseline[key]) for key, value in values.items()]
    values[f"{task}.Acc.%"] = 100 * sum(ratios) / len(ratios)
    return values


def vsi(log, table):
    task = "vsibench_cot" if table == "table2" else "vsibench"
    if log["n-samples"][task]["effective"] != 5130:
        raise ValueError(f"Unexpected {table} sample count")
    scores = log["results"][task]["vsibench_score,none"]
    # The tabulated_results string has already lost precision.
    return {
        key.removesuffix("_MRA:.5:.95:.05").removesuffix("_accuracy"): value
        for key, value in scores.items()
        if not key.startswith("tabulated_")
    }


def verify(source_root=None):
    entries = read_csv("sources.csv")
    sources = {entry["archive"]: entry for entry in entries}
    files = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*.json")}
    if len(sources) != len(entries) or set(sources) != files:
        raise ValueError("The archive and sources.csv do not list the same unique files")

    for table in ("table1", "table2", "table3"):
        baseline, *rows = read_csv(f"{table}/paper.csv")
        if baseline["method"] != "vanilla" or baseline["keep_ratio"] != "1":
            raise ValueError(f"Missing Vanilla reference for {table}")
        tasks = COUNTS if table == "table1" else ["vsibench"]
        checked = 0
        for row in rows:
            run = row.pop("method") + "-" + row.pop("keep_ratio")
            actual = {}
            for task in tasks:
                name = f"{table}/{task}/{run}.json"
                log = read_log(sources.pop(name), source_root)
                scores = general(log, task, baseline) if table == "table1" else vsi(log, table)
                actual.update({key: f"{value:.2f}" for key, value in scores.items()})
            if actual != row:
                for key in sorted(actual.keys() | row.keys()):
                    if actual.get(key) != row.get(key):
                        raise ValueError(
                            f"{table}/{run} {key} paper={row.get(key)} log={actual.get(key)}"
                        )
            checked += len(actual)
        print(f"{table}  {len(rows) * len(tasks)} logs  {checked} matching values")
    if sources:
        raise ValueError(f"Unverified files: {list(sources)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root", type=Path, help="Optional parent of the original worktrees"
    )
    verify(parser.parse_args().source_root)
