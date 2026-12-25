"""List or run CoverPrune and CoverPrune-Lite experiments for one paper table."""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from .tasks import EXPERIMENTS


def commands(table, gpus, output_root, extra, ratios=None):
    spec = EXPERIMENTS[table]
    # The paper cites the full-token baseline. Only run it on explicit request.
    settings = [("vanilla", 1.0)] if ratios is not None and 1.0 in ratios else []
    for ratio in spec["ratios"]:
        settings.extend((method, ratio) for method in ("coverprune", "coverprune_lite"))
    if ratios is not None:
        available = {r for _, r in settings}
        if not ratios or not set(ratios) <= available:
            raise ValueError(f"Choose ratios from {sorted(available)} for {table}")
        settings = [(method, r) for method, r in settings if r in ratios]
    for task in spec["tasks"]:
        for method, ratio in settings:
            output = output_root / table / task / f"{method}-{ratio:g}"
            yield [
                sys.executable,
                "-m",
                "evaluation.run",
                "--backend",
                spec["backend"],
                "--task",
                task,
                "--method",
                method,
                "--keep-ratio",
                str(ratio),
                "--gpus",
                str(gpus),
                "--output",
                str(output),
                "--resume",
                *extra,
            ]


EXTRAS = ("data_root", "model_path", "model_base", "vsi_file", "cut3r_root", "seed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", choices=EXPERIMENTS)
    p.add_argument(
        "--run", action="store_true", help="Execute experiments. Default only lists commands"
    )
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--output-root", type=Path, default=Path("outputs"))
    p.add_argument(
        "--ratios",
        nargs="+",
        type=float,
        help="Run only the listed keep ratios (default: all pruning ratios for the table)",
    )
    p.add_argument("--selector", choices=("optimized", "reference"), default="optimized")
    for key in EXTRAS:
        p.add_argument("--" + key.replace("_", "-"))
    args = p.parse_args()
    extra = ["--selector", args.selector]
    for key in EXTRAS:
        value = getattr(args, key)
        if value is not None:
            extra.extend(["--" + key.replace("_", "-"), value])
    try:
        plan = list(commands(args.table, args.gpus, args.output_root, extra, args.ratios))
    except ValueError as exc:
        p.error(str(exc))
    for cmd in plan:
        print(shlex.join(cmd), flush=True)
        if args.run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
