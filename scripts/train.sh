#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

: "${SFT_DATA:?set SFT_DATA}"
: "${GRPO_DATA:?set GRPO_DATA}"
export BASE_MODEL="${BASE_MODEL:-checkpoints/Qwen3.5-9B}"
OUT_DIR="${OUT_DIR:-outputs}"
mkdir -p "$OUT_DIR/logs"

echo "[train] SFT -> $OUT_DIR/bae_sft"
SFT_DATA="$SFT_DATA" SFT_OUT="$OUT_DIR/bae_sft" SFT_LR=1e-4 \
  python -u training/unsloth_sft_train.py 2 8 > "$OUT_DIR/logs/sft.log" 2>&1
test -f "$OUT_DIR/bae_sft/adapter_model.safetensors" || { echo "[train] SFT failed, see $OUT_DIR/logs/sft.log"; exit 1; }

echo "[train] GRPO -> $OUT_DIR/bae_grpo"
GRPO_DATA="$GRPO_DATA" GRPO_OUT="$OUT_DIR/bae_grpo" \
  python -u training/grpo_unsloth_train.py 200 "$OUT_DIR/bae_sft" > "$OUT_DIR/logs/grpo.log" 2>&1
test -f "$OUT_DIR/bae_grpo/adapter_model.safetensors" || { echo "[train] GRPO failed, see $OUT_DIR/logs/grpo.log"; exit 1; }

echo "[train] done: $OUT_DIR/bae_grpo"
