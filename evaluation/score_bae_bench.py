#!/usr/bin/env python3
"""Score model outputs on the BAE-Bench test set against the blind human grades."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path


def pearson(xs: list[float], ys: list[float]) -> float:
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    dx = sum((x - mx) ** 2 for x in xs)
    dy = sum((y - my) ** 2 for y in ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(dx * dy)


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    out = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + end - 1) / 2
        for pos in range(start, end):
            out[order[pos]] = rank
        start = end
    return out


def prediction(row: dict) -> float | None:
    """The parsed overall score written by unsloth_eval.py, or None if the output could not be parsed."""
    pred = row.get("prediction")
    if isinstance(pred, dict) and isinstance(pred.get("overall"), (int, float)):
        return float(pred["overall"])
    return None


def worst_score(gold: int) -> float:
    """Parse failures count as wrong: the 1-5 endpoint farthest from the human grade."""
    return 5.0 if gold <= 2 else 1.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--shuffle-map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    annotations = {
        int(row["id"]): row
        for row in json.loads(args.gold.read_text(encoding="utf-8"))["results"]
    }
    mappings = {
        int(row["id"]): row["label_to_original_score"]
        for row in json.loads(args.shuffle_map.read_text(encoding="utf-8"))
    }
    gold = {
        f"bae_{group}_{int(original_score)}": int(annotations[group][label])
        for group, mapping in mappings.items()
        if group in annotations
        for label, original_score in mapping.items()
    }
    if len(gold) != 505:
        raise RuntimeError(f"Expected 505 mapped gold rows, got {len(gold)}")

    rows = [
        json.loads(line)
        for line in args.predictions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_id = {str(row.get("id")): row for row in rows}
    missing = sorted(set(gold) - set(by_id))
    if missing:
        raise RuntimeError(f"{len(missing)} BAE-Bench items have no prediction row, e.g. {missing[:3]}")
    predictions = {
        row_id: value for row_id in gold if (value := prediction(by_id[row_id])) is not None
    }
    ids = sorted(gold)

    ys = [float(gold[row_id]) for row_id in ids]
    ps = [predictions.get(row_id, worst_score(gold[row_id])) for row_id in ids]
    payload = {
        "scope": "BAE-Bench test set (505 items)",
        "gold_alias": "bae_bench_human_gold",
        "gold_sha256": hashlib.sha256(args.gold.read_bytes()).hexdigest(),
        "shuffle_map_sha256": hashlib.sha256(args.shuffle_map.read_bytes()).hexdigest(),
        "inference_rows": len(rows),
        "n": len(ids),
        "parse_failures": sum(row_id not in predictions for row_id in gold),
        "parse_failure_protocol": "counted as wrong (farthest 1-5 endpoint from the human grade)",
        "pearson": pearson(ps, ys),
        "spearman": pearson(ranks(ps), ranks(ys)),
        "mae": statistics.fmean(abs(p - y) for p, y in zip(ps, ys)),
        "bias": statistics.fmean(p - y for p, y in zip(ps, ys)),
        "within_1": statistics.fmean(abs(p - y) <= 1 for p, y in zip(ps, ys)),
        "accuracy": statistics.fmean(p == y for p, y in zip(ps, ys)),
        "mae_protocol": "direct 1-5 score",
    }
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
