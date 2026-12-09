#!/usr/bin/env python3
"""Batched greedy inference for a BAE adapter (bf16, thinking disabled).
Loads the base model with Unsloth (as in training) and the LoRA adapter with PEFT; writes one JSON line per input.
"""
import argparse
import json
import os
import sys
import torch
from pathlib import Path
from unsloth import FastLanguageModel
from peft import PeftModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate_evaluator_model as evm

ap = argparse.ArgumentParser()
ap.add_argument("--run_name", required=True)
ap.add_argument("--model_name_or_path", required=True)
ap.add_argument("--adapter_name_or_path", default=None,
                help="omit to evaluate the base model with no adapter (ablation)")
ap.add_argument("--data_file", required=True)
ap.add_argument("--output", required=True)
ap.add_argument("--batch_size", type=int, default=8)
ap.add_argument("--max_new_tokens", type=int, default=512)
ap.add_argument("--repetition_penalty", type=float, default=1.0)
ap.add_argument("--no_repeat_ngram_size", type=int, default=0)
args = ap.parse_args()

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=args.model_name_or_path,
    max_seq_length=4096,
    dtype=torch.bfloat16,
    load_in_4bit=False,
    load_in_8bit=False,
    trust_remote_code=True,
)
if args.adapter_name_or_path:
    model = PeftModel.from_pretrained(model, args.adapter_name_or_path, is_trainable=False)
else:
    print("[eval] no adapter -- evaluating the base model", flush=True)
model.eval()

rows = evm.read_jsonl(args.data_file)
done_ids = set()
if os.path.exists(args.output + ".partial.jsonl"):
    for line in open(args.output + ".partial.jsonl", encoding="utf-8"):
        if line.strip():
            done_ids.add(json.loads(line)["id"])
todo = [r for r in rows if r.get("id") not in done_ids]
print(f"total={len(rows)} done={len(done_ids)} todo={len(todo)}", flush=True)

out_path = args.output + ".partial.jsonl"
for start in range(0, len(todo), args.batch_size):
    batch = todo[start : start + args.batch_size]
    prompt_texts = []
    for row in batch:
        msgs = [m for m in row["messages"] if m.get("role") != "assistant"]
        prompt = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        prompt_texts.append(prompt)
    encoded = tokenizer(
        text=prompt_texts, return_tensors="pt", padding=True, truncation=True, max_length=4096
    ).to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **encoded,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    prompt_width = encoded["input_ids"].shape[1]
    for offset, row in enumerate(batch):
        completion_ids = output_ids[offset, prompt_width:]
        gen = evm.completion_to_text(tokenizer.decode(completion_ids, skip_special_tokens=True))
        parsed, parse_error = evm.extract_json(gen)
        prediction = evm.normalize_prediction(parsed)
        item = {
            "id": row.get("id"),
            "title": row.get("title", ""),
            "labels": row.get("quality_labels", row.get("labels")),
            "generation": gen,
            "parsed": parsed,
            "parse_error": parse_error,
            "prediction": prediction,
        }
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    if (start // args.batch_size + 1) % 5 == 0 or start + args.batch_size >= len(todo):
        print(f"processed {start + len(batch)}/{len(todo)}", flush=True)

os.replace(out_path, args.output)
print(f"ALL_DONE {args.run_name} -> {args.output}", flush=True)
