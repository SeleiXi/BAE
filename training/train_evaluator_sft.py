#!/usr/bin/env python
"""Batch collator used by unsloth_sft_train.py (right-pads ids, labels and per-token loss weights)."""

from __future__ import annotations

import torch


def manual_data_collator(tokenizer):
    pad_id = tokenizer.pad_token_id

    def collate(features):
        max_len = max(len(feature["input_ids"]) for feature in features)
        input_ids = []
        attention_mask = []
        labels = []
        loss_weights = []
        for feature in features:
            pad_len = max_len - len(feature["input_ids"])
            input_ids.append(feature["input_ids"] + [pad_id] * pad_len)
            attention_mask.append(feature["attention_mask"] + [0] * pad_len)
            labels.append(feature["labels"] + [-100] * pad_len)
            weights = feature.get("loss_weights") or [1.0] * len(feature["input_ids"])
            loss_weights.append(weights + [0.0] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "loss_weights": torch.tensor(loss_weights, dtype=torch.float),
        }

    return collate
