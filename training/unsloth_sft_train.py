#!/usr/bin/env python3
"""SFT of the BAE-9B LoRA (Qwen3.5-9B, bf16, Unsloth) with assistant-only, score-token-weighted loss.
Uses a manual training loop (batch collator from training/train_evaluator_sft.py) to avoid
transformers Trainer / accelerate collate / datasets Arrow pitfalls with the Qwen3VL processor.

usage: SFT_DATA=sft.jsonl [SFT_OUT=outputs/bae_sft] python training/unsloth_sft_train.py [NUM_EPOCHS] [SCORE_WEIGHT]
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import json
import re
import random
import sys
import torch
import torch.nn as nn
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
from unsloth import FastLanguageModel, is_bfloat16_supported

from torch.optim import AdamW

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_evaluator_sft import manual_data_collator

_OUTDIR = os.environ.get("OUTPUT_DIR", "outputs")
MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3.5-9B")
DATA = os.environ["SFT_DATA"]
OUT = os.environ.get("SFT_OUT", f"{_OUTDIR}/bae_sft")
NUM_EPOCHS = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
SCORE_WEIGHT = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
LABEL45_WEIGHT = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
MAX_LEN = 2048
BATCH = 1
GRAD_ACC = 8
LR = float(os.environ.get("SFT_LR", "1e-4"))

SCORE_VALUE_PATTERN = re.compile(
    r'"(?:S1|S2|S3|SA1|SA2|SA3|SA4|overall|mean|nominal_label)"\s*:\s*(-?\d+(?:\.\d+)?)'
)


def assistant_content(messages: list[dict]) -> str:
    for message in reversed(messages):
        if message.get("role") == "assistant":
            return str(message.get("content", ""))
    raise ValueError("no assistant message")


def prompt_messages(messages: list[dict]) -> list[dict]:
    return [m for m in messages if m.get("role") != "assistant"]


def _tok_ids(tokenizer, text: str, **kw):
    ids = tokenizer(text=text, **kw)["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return ids


def score_token_mask(completion: str, tokenizer):
    spans = [match.span(1) for match in SCORE_VALUE_PATTERN.finditer(completion)]
    r = tokenizer(text=completion, add_special_tokens=False, return_offsets_mapping=True)
    ids = r["input_ids"]
    offsets = r.get("offset_mapping") or []
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    mask = []
    for off in offsets:
        if isinstance(off, (tuple, list)) and len(off) >= 2 and isinstance(off[0], int):
            start, end = off[0], off[1]
        else:
            start = end = -1
        mask.append(any(start < se and end > ss for ss, se in spans))
    return ids, mask


def tokenize_row(example, tokenizer, aux_tokenizer, max_length: int, w: float, label45_w: float) -> dict:
    msgs = example["messages"]
    prompt = tokenizer.apply_chat_template(prompt_messages(msgs), tokenize=False, add_generation_prompt=True)
    completion = assistant_content(msgs)
    eos = getattr(tokenizer, "eos_token", None) or ""
    if eos and not completion.endswith(eos):
        completion += eos
    prompt_ids = _tok_ids(tokenizer, prompt, add_special_tokens=False)
    cids, cmask = score_token_mask(completion, aux_tokenizer)
    true = example.get("true_score") or example.get("score")
    lw = label45_w if true in (4, 5, 4.0, 5.0) else 1.0
    cw = [(w * lw) if x else 1.0 for x in cmask]
    if len(cids) >= max_length:
        cids = cids[:max_length]
        cw = cw[:max_length]
        prompt_ids = []
    else:
        prompt_ids = prompt_ids[-(max_length - len(cids)):]
    input_ids = prompt_ids + cids
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [-100] * len(prompt_ids) + cids[:],
        "loss_weights": [0.0] * len(prompt_ids) + cw,
    }


model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL,
    max_seq_length=MAX_LEN,
    dtype=torch.bfloat16 if is_bfloat16_supported() else torch.float16,
    load_in_4bit=False,
    load_in_8bit=False,
    trust_remote_code=True,
)
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    use_gradient_checkpointing="unsloth",
)

if tokenizer.chat_template is not None:
    old = "<|im_start|>assistant\\n' }}"
    new = "<|im_start|>assistant\\n<think>\\n' }}"
    if old in tokenizer.chat_template:
        tokenizer.chat_template = tokenizer.chat_template.replace(old, new)
        print("[sft] assistant prefix patched", flush=True)

aux_tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)

print("[sft] tokenizing rows...", flush=True)
rows = [json.loads(l) for l in open(DATA, encoding="utf-8") if l.strip()]
items = [tokenize_row(r, tokenizer, aux_tokenizer, MAX_LEN, SCORE_WEIGHT, LABEL45_WEIGHT) for r in rows]
print(f"[sft] tokenized {len(items)} rows", flush=True)
collate = manual_data_collator(tokenizer)

steps_per_epoch = max(1, len(items) // BATCH)
MAX_STEPS = max(1, round(NUM_EPOCHS * steps_per_epoch))
print(
    f"[sft] {len(items)} rows, batch={BATCH} -> {steps_per_epoch} steps/epoch; "
    f"{NUM_EPOCHS} epochs -> MAX_STEPS={MAX_STEPS}",
    flush=True,
)
trainable_params = [p for p in model.parameters() if p.requires_grad]
optimizer = AdamW(trainable_params, lr=LR, weight_decay=0.0)
print("[sft] optimizer: torch AdamW (fp32 states), weight_decay=0", flush=True)
OPT_STEPS = max(1, MAX_STEPS // GRAD_ACC)
scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(1, OPT_STEPS // 30), num_training_steps=OPT_STEPS)
loss_fct = nn.CrossEntropyLoss(ignore_index=-100, reduction="none")
model.train()
step = 0
accum_loss = 0.0
n = len(items)
epoch_order = list(range(n))
random.shuffle(epoch_order)
cursor = 0
epoch_num = 1
while step < MAX_STEPS:
    if cursor + BATCH > n:
        random.shuffle(epoch_order)
        cursor = 0
        epoch_num += 1
        print(f"[sft] epoch {epoch_num} start (dataset={n} rows)", flush=True)
    batch_idx = epoch_order[cursor:cursor + BATCH]
    cursor += BATCH
    batch = collate([items[i] for i in batch_idx])
    batch = {k: v.to(model.device) for k, v in batch.items()}
    loss_weights = batch.pop("loss_weights")

    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
    )
    logits = outputs.logits
    labels = batch["labels"]
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    per_token = loss_fct(
        shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
    ).view(shift_labels.shape)
    valid_mask = (shift_labels != -100).float()
    shift_weights = loss_weights[..., 1:].contiguous() * valid_mask
    loss = (per_token * shift_weights).sum() / shift_weights.sum().clamp_min(1.0)

    loss = loss / GRAD_ACC
    loss.backward()
    accum_loss += loss.item() * GRAD_ACC

    if (step + 1) % GRAD_ACC == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

    step += 1
    if step % 10 == 0:
        print(f"[sft] step {step}/{MAX_STEPS} loss {accum_loss / GRAD_ACC:.4f}", flush=True)
        accum_loss = 0.0

model.save_pretrained(OUT)
print("[sft] done, adapter at", OUT)
