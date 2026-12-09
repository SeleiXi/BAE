"""GRPO reward for the BAE evaluator: ordinal distance between the predicted and target quality tier."""

from __future__ import annotations

import json
import re
from typing import Any


SPECIAL_PATTERNS = [
    re.compile(r"<\|im_end\|>.*$", re.S),
    re.compile(r"<\|endoftext\|>.*$", re.S),
    re.compile(r"</s>.*$", re.S),
    re.compile(r"<think>.*?</think>", re.S),
]


def completion_to_text(completion: Any) -> str:
    if isinstance(completion, str):
        text = completion
    elif isinstance(completion, dict):
        text = str(completion.get("content", ""))
    elif isinstance(completion, list):
        parts = []
        for entry in completion:
            if isinstance(entry, dict):
                parts.append(str(entry.get("content", "")))
            else:
                parts.append(str(entry))
        text = "\n".join(parts)
    else:
        text = str(completion)
    for pattern in SPECIAL_PATTERNS:
        text = pattern.sub("", text)
    return normalize_text(text)


def normalize_text(text: str) -> str:
    text = str(text).replace("\u3000", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def parse_overall_from_completion(completion: Any) -> float | None:
    """Extract the evaluator JSON 'overall' score from a generated completion.

    Handles two layouts:
      - self-contained: <think>reasoning</think>{"scores":...,"overall":...}
      - prompt-prefixed: completion is "reasoning...\n</think>\n\n{json}" because the
        prompt already carried "<think>\n" (assistant think prefill).
    Locates the JSON object and reads scores.overall (or mean when absent).
    """
    text = completion_to_text(completion)
    if not text:
        return None
    marker = text.rfind("</think>")
    if marker >= 0:
        text = text[marker + len("</think>") :]
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    snippet = text[start : end + 1]
    try:
        parsed = json.loads(snippet)
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None
    for key in ("overall", "mean"):
        value = parsed.get(key)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
    scores = parsed.get("scores")
    if isinstance(scores, dict):
        values = [float(v) for v in scores.values() if isinstance(v, (int, float))]
        if values:
            return sum(values) / len(values)
    return None


def evaluator_overall_reward(
    prompts: list[Any],
    completions: list[Any],
    true_score: list[Any],
    **_: Any,
) -> list[float]:
    """Reward the evaluator by how close its predicted overall is to the true score.

    The reward is *band-aware*: it does not reward absolute closeness with a
    linear penalty, because on an integer 1-5 scale a model that always emits 5
    gets a spuriously good average score. Instead:

      - exact band match (predicted integer == true integer):  +1.0
      - off by 1 band:                                        +0.4
      - off by 2 bands:                                        -0.2
      - off by >=3 bands:                                      -0.6
      - unparseable / no JSON overall:                         -2.0
        (paper Eq. 2)

    This keeps the gradient informative for the 3 vs 4 boundary (which a plain
    |pred - true| reward collapses) and strongly penalizes the "predict 5 for
    everything" shortcut. Rollouts are generated with thinking disabled and
    answer in JSON directly, so a generated <think> block is neither required nor rewarded.

    Deliberately ignores sub-metrics and reasoning quality: only the overall
    integer band matters, so the policy is driven by total-score alignment only.
    """
    rewards = []
    for completion, target in zip(completions, true_score):
        try:
            target_score = round(float(target))
        except (TypeError, ValueError):
            rewards.append(-2.0)
            continue
        predicted = parse_overall_from_completion(completion)
        if predicted is None:
            rewards.append(-2.0)
            continue
        pred_band = round(predicted)
        diff = abs(pred_band - target_score)
        if diff == 0:
            reward = 1.0
        elif diff == 1:
            reward = 0.4
        elif diff == 2:
            reward = -0.2
        else:
            reward = -0.6
        rewards.append(reward)
    return rewards
