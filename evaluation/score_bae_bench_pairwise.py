#!/usr/bin/env python3
"""Score the tier-4-vs-tier-5 diagnostic: 101 BAE-Bench pairs (one per source passage) of the candidates the
human annotators graded 4 and 5, both shown in one prompt (data/bae_bench/pairwise/pairs_dual_prompt.jsonl).

The verdict is the last `better` field of the output; if it is missing, the higher of `score_a` / `score_b`.
Unparsable outputs and equal scores count as wrong; the denominator is always all 101 pairs.

usage: python evaluation/score_bae_bench_pairwise.py --meta data/bae_bench/pairwise/pairs_meta.json --results bae=results/bae_bench_pairwise.jsonl
"""
import argparse
import json
import re
from pathlib import Path

BETTER_RE = re.compile(r'"?better"?\s*[:：]\s*"?\s*([AB])', re.I)
SCORE_A_RE = re.compile(r'"?score_a"?\s*[:：]\s*(-?\d+(?:\.\d+)?)', re.I)
SCORE_B_RE = re.compile(r'"?score_b"?\s*[:：]\s*(-?\d+(?:\.\d+)?)', re.I)


def verdict(text: str) -> str | None:
    better_matches = list(BETTER_RE.finditer(text or ""))
    a_matches = list(SCORE_A_RE.finditer(text or ""))
    b_matches = list(SCORE_B_RE.finditer(text or ""))
    if better_matches:
        return better_matches[-1].group(1).upper()
    if a_matches and b_matches:
        score_a, score_b = float(a_matches[-1].group(1)), float(b_matches[-1].group(1))
        if score_a != score_b:
            return "A" if score_a > score_b else "B"
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/bae_bench/pairwise/pairs_meta.json")
    ap.add_argument("--results", nargs="+", required=True, help="name=path")
    args = ap.parse_args()

    gold = {m["id"]: m["gold_better"] for m in json.loads(Path(args.meta).read_text(encoding="utf-8"))}
    print(f'  {"run":24s} {"n":>4s} {"correct":>8s} {"acc":>7s} {"unparsed":>9s}')
    for spec in args.results:
        name, path = spec.split("=", 1)
        rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
        text = {r["id"]: r.get("generation") or r.get("completion") or "" for r in rows}
        preds = {pid: verdict(text.get(pid, "")) for pid in gold}
        correct = sum(preds[pid] == g for pid, g in gold.items())
        unparsed = sum(v is None for v in preds.values())
        print(f"  {name:24s} {len(gold):4d} {correct:8d} {100 * correct / len(gold):6.1f}% {unparsed:9d}")


if __name__ == "__main__":
    main()
