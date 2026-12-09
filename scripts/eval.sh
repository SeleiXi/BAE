#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

BASE_MODEL="${BASE_MODEL:-checkpoints/Qwen3.5-9B}"
ADAPTER="${ADAPTER:-checkpoints/BAE/BAE-9B}"
RESULTS="${RESULTS:-results}"
mkdir -p "$RESULTS"

run() {
  local name=$1 data=$2; shift 2
  python -u evaluation/unsloth_eval.py --run_name "$name" --model_name_or_path "$BASE_MODEL" \
    --adapter_name_or_path "$ADAPTER" --data_file "$data" --output "$RESULTS/$name.jsonl" "$@"
}

run bae_bench data/bae_bench/test.jsonl
python evaluation/score_bae_bench.py --predictions "$RESULTS/bae_bench.jsonl" \
  --gold data/bae_bench/human_gold.json --shuffle-map data/bae_bench/shuffle_map.json \
  --output "$RESULTS/bae_bench_summary.json"

run bae_bench_pairwise data/bae_bench/pairwise/pairs_dual_prompt.jsonl --max_new_tokens 768
python evaluation/score_bae_bench_pairwise.py --meta data/bae_bench/pairwise/pairs_meta.json \
  --results "bae=$RESULTS/bae_bench_pairwise.jsonl"
