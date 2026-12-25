"""Paper metrics on a complete set of predictions, with a partial mode for testing."""

from collections import defaultdict

import numpy as np

from .sqa3d import clean_answer
from .tasks import CHOICE, NUMERIC

# Table 1 uses the reported Vanilla row as a fixed reference, including in Acc.%.
REFERENCE = {
    "scan2cap": {"BLEU-4": 47.60, "ROUGE-L": 69.20, "CIDEr": 101.00, "METEOR": 32.10},
    "scanqa": {"BLEU-4": 16.20, "ROUGE-L": 49.20, "CIDEr": 102.60, "METEOR": 19.80, "EM": 29.90},
    "sqa3d": {"EM": 59.90},
}


def answer(text, backend):
    if backend == "gs_reasoner":
        return text.split("<answer>")[-1].replace("</answer>", "")
    return text


def vsi_score(kind, prediction, target):
    pred = prediction.split(" ")[0].rstrip(".").strip()
    if kind in CHOICE:
        return float(pred.lower() == str(target).lower())
    if kind not in NUMERIC:
        raise ValueError(f"Unknown question type: {kind}")
    try:
        value = float(pred)
    except ValueError:
        return 0.0
    # Follow VSI-Bench's reference implementation, including threshold rounding.
    levels = np.linspace(0.5, 0.95, int((0.95 - 0.5) / 0.05 + 2))
    return float(np.mean(abs(value - float(target)) / float(target) <= 1 - levels))


def vsibench(rows):
    by_kind = defaultdict(list)
    for row in rows:
        kind = row["question_type"]
        by_kind[kind].append(vsi_score(kind, row["prediction"], row["reference"]))
    scores = {key: 100 * float(np.mean(v)) for key, v in by_kind.items()}
    directions = [
        scores.pop(key) for key in list(scores) if key.startswith("object_rel_direction_")
    ]
    if directions:
        scores["object_rel_direction"] = float(np.mean(directions))
    return {"overall": float(np.mean(list(scores.values()))), **scores}


def caption(task, rows):
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge

    from .meteor import meteor_score

    def normalize(text):
        return "sos " + text.replace(".", " . ").replace(",", " , ").lower() + " eos"

    gts, res = {}, {}
    for row in rows:
        idx, pred, refs = row["id"], row["prediction"], row["reference"]
        if task == "scanqa":
            gts[idx], res[idx] = refs, [pred.rstrip(".")]
        else:
            gts[idx], res[idx] = [normalize(s) for s in refs], [normalize(pred)]
    result = {
        "BLEU-4": Bleu(4).compute_score(gts, res, verbose=0)[0][-1],
        "ROUGE-L": Rouge().compute_score(gts, res)[0],
        "CIDEr": Cider().compute_score(gts, res)[0],
        "METEOR": meteor_score(gts, res),
    }
    if task == "scanqa":
        result["EM"] = sum(r["prediction"] in r["reference"] for r in rows) / len(rows)
    return {key: 100 * float(val) for key, val in result.items()}


def score(task, rows):
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected nonempty predictions with distinct IDs")
    if task == "vsibench":
        return vsibench(rows)
    if task == "sqa3d":
        matched = [clean_answer(r["prediction"]) == clean_answer(r["reference"]) for r in rows]
        metrics = {"EM": 100 * float(np.mean(matched))}
    elif task in ("scanqa", "scan2cap"):
        metrics = caption(task, rows)
    else:
        raise ValueError(task)
    ratios = [metrics[key] / baseline for key, baseline in REFERENCE[task].items()]
    metrics["Acc.%"] = 100 * float(np.mean(ratios))
    return metrics
