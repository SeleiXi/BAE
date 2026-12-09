#!/usr/bin/env python
"""Helpers used by unsloth_eval.py: read JSONL inputs and parse the evaluator's JSON output."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any


SCORE_FIELDS = ["S1", "S2", "S3", "SA1", "SA2", "SA3", "SA4"]
SCORE_ALIASES = {
    "s1": "S1",
    "semantic_accuracy_and_literal_error_control": "S1",
    "semantic_accuracy": "S1",
    "literal_error_control": "S1",
    "s2": "S2",
    "target_language_grammar_fluency_and_readability": "S2",
    "language_quality": "S2",
    "fluency": "S2",
    "s3": "S3",
    "functional_equivalence_intent_and_pragmatic_clarity": "S3",
    "functional_equivalence": "S3",
    "pragmatic_clarity": "S3",
    "sa1": "SA1",
    "native_like_expression_and_collocation": "SA1",
    "native_like_expression": "SA1",
    "sa2": "SA2",
    "stylistic_refinement_and_expressive_quality": "SA2",
    "stylistic_refinement": "SA2",
    "sa3": "SA3",
    "register_genre_and_discourse_context_fit": "SA3",
    "contextual_appropriateness": "SA3",
    "sa4": "SA4",
    "tone_formality_and_attitude_consistency": "SA4",
    "tonal_consistency": "SA4",
}


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    path = Path(path)
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def completion_to_text(text: str) -> str:
    text = re.sub(r"<\|im_end\|>.*$", "", str(text), flags=re.S)
    text = re.sub(r"<\|endoftext\|>.*$", "", text, flags=re.S)
    text = re.sub(r"</s>.*$", "", text, flags=re.S)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    return text.strip()


def extract_json(text: str) -> tuple[dict[str, Any] | None, str | None]:
    cleaned = completion_to_text(text)
    cleaned = re.sub(r"^```(?:json)?", "", cleaned.strip(), flags=re.I).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        return None, "no_json_object"
    snippet = cleaned[start : end + 1]
    try:
        parsed = json.loads(snippet)
        if isinstance(parsed, dict):
            return parsed, None
        return None, "json_not_object"
    except Exception as exc:
        relaxed = relaxed_parse(cleaned)
        if relaxed:
            return relaxed, None
        return None, f"{type(exc).__name__}: {exc}"


def canonical_score_key(key: str) -> str | None:
    normalized = re.sub(r"[^a-zA-Z0-9]+", "_", str(key)).strip("_").lower()
    if key in SCORE_FIELDS:
        return key
    return SCORE_ALIASES.get(normalized)


def relaxed_parse(text: str) -> dict[str, Any] | None:
    scores: dict[str, float] = {}
    score_region = text
    score_match = re.search(r'"scores"\s*:\s*\{(?P<body>.*?)(?:\}\s*,|\}\s*$)', text, flags=re.S)
    if score_match:
        score_region = score_match.group("body")
    for key, value in re.findall(r'"([^"]+)"\s*:\s*(-?\d+(?:\.\d+)?)', score_region):
        canonical = canonical_score_key(key)
        if canonical:
            scores[canonical] = float(value)
    overall_match = re.search(r'"overall"\s*:\s*(-?\d+(?:\.\d+)?)', text)
    mean_match = re.search(r'"mean"\s*:\s*(-?\d+(?:\.\d+)?)', text)
    rationale_match = re.search(r'"rationale"\s*:\s*"(?P<rationale>[^"]*)', text, flags=re.S)
    if not scores and not overall_match and not mean_match:
        return None
    return {
        "scores": scores,
        "overall": float(overall_match.group(1)) if overall_match else None,
        "mean": float(mean_match.group(1)) if mean_match else None,
        "rationale": rationale_match.group("rationale").strip() if rationale_match else "",
        "_parse_mode": "relaxed_partial_json",
    }


def to_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if math.isnan(float(value)) or math.isinf(float(value)):
            return None
        return float(value)
    match = re.search(r"-?\d+(?:\.\d+)?", str(value))
    if not match:
        return None
    value = float(match.group(0))
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def normalize_prediction(parsed: dict[str, Any] | None) -> dict[str, Any]:
    if not parsed:
        return {"scores": {}, "overall": None, "mean": None, "rationale": ""}
    raw_scores = parsed.get("scores", parsed)
    scores = {}
    if isinstance(raw_scores, dict):
        for raw_key, raw_value in raw_scores.items():
            field = canonical_score_key(str(raw_key))
            if not field:
                continue
            value = to_float(raw_value)
            if value is not None:
                scores[field] = max(1.0, min(5.0, value))
    overall = to_float(parsed.get("overall", parsed.get("final_accuracy")))
    if overall is None and scores:
        overall = sum(scores.values()) / len(scores)
    mean = to_float(parsed.get("mean"))
    if mean is None and scores:
        mean = sum(scores.values()) / len(scores)
    rationale = parsed.get("rationale", parsed.get("notes", ""))
    return {
        "scores": scores,
        "overall": None if overall is None else max(1.0, min(5.0, overall)),
        "mean": mean,
        "rationale": str(rationale),
    }
