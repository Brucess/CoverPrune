"""Verify local evaluation annotations and optionally all sampled RGB-D inputs."""

import argparse
import csv
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from backends.scene import scene_files

from .tasks import SPLITS, vsi_records

CHECKSUMS = Path(__file__).resolve().parents[1] / "checksums"
VSI_FIELDS = ("id", "dataset", "scene_name", "question_type", "question", "ground_truth", "options")
FRAMES = 32


def canonical_vsi(records):
    """Reproduce the seven annotated fields and ID order of the reference JSON."""
    rows = [{k: row.get(k) for k in VSI_FIELDS} for row in records]
    rows.sort(key=lambda row: row["id"])
    return json.dumps(rows, ensure_ascii=False).encode("utf-8")


def annotations(root, task, vsi_file=None):
    manifest = CHECKSUMS / ("vsibench.sha256" if task == "vsibench" else "table1.sha256")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ", 1)
        if Path(name).stem.split("_")[0] == task:
            break
    else:
        raise ValueError(f"Missing reference checksum for {task}")

    path = root / name
    if task == "vsibench":
        path = vsi_file or path
        records = vsi_records(path)
        content = canonical_vsi(records)
        ids = [r["id"] for r in records]
        if ids != sorted(ids):
            print(
                f"WARNING {path}: ID order differs, which affects per-question seeds",
                file=sys.stderr,
            )
    else:
        content = path.read_bytes()
    actual = hashlib.sha256(content).hexdigest()
    if actual != expected:
        raise ValueError(f"{path} SHA-256 mismatch, expected {expected}, got {actual}")

    if task == "vsibench":
        videos = {
            ("vggt_slam_processed_data", f"{r['dataset']}/{r['scene_name']}") for r in records
        }
    else:
        records = json.loads(content)
        videos = {("processed_data", r["video"]) for r in records}
    kind = "normalized" if task == "vsibench" else "raw"
    print(
        f"OK {task} ({len(records)} questions, {len(videos)} scenes, {kind} SHA-256) {actual}",
        flush=True,
    )
    return videos


def group_sha256(root, paths):
    """Hash a sha256sum listing with logical paths relative to the scene data root."""
    digest = hashlib.sha256()
    for path in sorted(set(paths)):
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        digest.update(f"{sha}  {path.relative_to(root).as_posix()}\n".encode("utf-8"))
    return digest.hexdigest()


def check_scene(root, video, expected):
    files = scene_files(root, video, FRAMES)
    if len(files.colors) != int(expected["frames"]):
        raise ValueError(f"expected {expected['frames']} frames, found {len(files.colors)}")
    errors = []
    for group, paths in (("rgb", files.colors), ("geometry", files.geometry())):
        actual = group_sha256(root, paths)
        if actual != expected[f"{group}_sha256"]:
            errors.append(f"{group} SHA-256 mismatch, got {actual}")
    if errors:
        raise ValueError(", ".join(errors))


def check_scenes(root, videos, workers):
    with (CHECKSUMS / "scenes.csv").open(newline="") as f:
        reference = {(r["root"], r["video"]): r for r in csv.DictReader(f)}

    def verify(key):
        folder, video = key
        try:
            if key not in reference:
                raise ValueError("missing reference checksum")
            check_scene(root / folder, video, reference[key])
        except (OSError, ValueError) as e:
            print(f"FAIL {folder}/{video} {e}", file=sys.stderr)
            return False
        return True

    with ThreadPoolExecutor(max_workers=workers) as pool:
        passed = sum(pool.map(verify, sorted(videos)))
    print(f"RGB-D scenes verified ({FRAMES} frames): {passed}/{len(videos)}")
    return passed == len(videos)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path(os.getenv("DATA_ROOT", "data")))
    p.add_argument(
        "--task", nargs="+", choices=SPLITS, default=list(SPLITS), help="Default: all tasks"
    )
    p.add_argument("--vsi-file", type=Path, help="Local VSI-Bench JSON, JSONL or Parquet")
    p.add_argument("--scenes", action="store_true", help="Also verify the default 32-frame inputs")
    p.add_argument("--workers", type=int, default=4, help="Scene reader threads (default: 4)")
    args = p.parse_args(argv)
    if args.workers < 1:
        p.error("--workers must be positive")
    if args.vsi_file and "vsibench" not in args.task:
        p.error("--vsi-file requires the vsibench task")

    videos = set()
    ok = True
    for task in args.task:
        try:
            videos.update(annotations(args.data_root, task, args.vsi_file))
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as e:
            print(f"FAIL {task} {e}", file=sys.stderr)
            ok = False
    if args.scenes and videos:
        ok = check_scenes(args.data_root, videos, args.workers) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
