"""Validate coverage and score saved answers, without loading any model."""

import argparse
import json
from pathlib import Path

from .metrics import score


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def evaluate(directory):
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text())
    with (directory / "predictions.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    if len(rows) != config["sample_count"]:
        raise ValueError("Incomplete predictions, use --resume to finish generation")
    result = dict(
        task=config["task"],
        count=len(rows),
        limited=config["limit"] is not None,
        metrics=score(config["task"], rows),
    )
    write_json(directory / "metrics.json", result)
    print(directory, json.dumps(result, ensure_ascii=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    evaluate(parser.parse_args().directory)
