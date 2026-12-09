#!/usr/bin/env python3
"""GRPO of the BAE-9B LoRA (Qwen3.5-9B, bf16, Unsloth), continuing from the SFT adapter.

usage: GRPO_DATA=grpo.jsonl [GRPO_OUT=outputs/bae_grpo] python training/grpo_unsloth_train.py [MAX_STEPS] SFT_ADAPTER
"""
import json
import os
import sys
import torch
from datasets import load_dataset
from unsloth import FastLanguageModel, is_bfloat16_supported
from trl import GRPOConfig, GRPOTrainer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grpo_literary_reward import evaluator_overall_reward

MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3.5-9B")
DATA = os.environ["GRPO_DATA"]
OUT = os.environ.get("GRPO_OUT", "outputs/bae_grpo")
MAX_STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
ADAPTER = sys.argv[2] if len(sys.argv) > 2 else None

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL,
    max_seq_length=2048,
    dtype=torch.bfloat16 if is_bfloat16_supported() else torch.float16,
    load_in_4bit=False,
    load_in_8bit=False,
    trust_remote_code=True,
)
if ADAPTER:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, ADAPTER, is_trainable=True)
else:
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

dataset = load_dataset("json", data_files={"train": DATA})["train"]


def make_prompt(msgs):
    return tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


train_dataset = dataset.map(
    lambda x: {"prompt": make_prompt(x["messages"]), "true_score": float(x["true_score"])},
    remove_columns=[c for c in dataset.column_names if c != "true_score"],
)

args = GRPOConfig(
    output_dir=OUT,
    max_prompt_length=2048,
    max_completion_length=512,
    num_generations=2,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=2,
    max_steps=MAX_STEPS,
    learning_rate=3e-6,
    lr_scheduler_type="linear",
    warmup_ratio=0.1,
    optim="adamw_8bit",
    weight_decay=0.0,
    beta=0.02,
    seed=3407,
    temperature=0.7,
    eval_strategy="no",
    logging_steps=2,
    save_strategy="steps",
    save_steps=25,
    save_total_limit=3,
    bf16=is_bfloat16_supported(),
    fp16=not is_bfloat16_supported(),
    report_to="none",
)

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    args=args,
    train_dataset=train_dataset,
    reward_funcs=[evaluator_overall_reward],
)
trainer.train()
trainer.save_model(OUT)
print("[grpo] done, adapter at", OUT)
