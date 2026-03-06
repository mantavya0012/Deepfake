from __future__ import annotations

from typing import Iterable, List


def clamp(v: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(v)))


def soft_vote(scores: Iterable[float]) -> float:
    scores_list: List[float] = [clamp(s) for s in scores]
    if not scores_list:
        return 0.5
    return sum(scores_list) / len(scores_list)


def normalize_probs(ai_score: float, real_score: float) -> dict:
    ai = clamp(ai_score)
    real = clamp(real_score)
    mix = clamp(1.0 - abs(ai - real))
    total = ai + real + mix
    if total == 0:
        return {
            "AI Generated": 0.33,
            "Real / Human Created": 0.33,
            "Mixed / Partially AI": 0.34,
        }
    return {
        "AI Generated": ai / total,
        "Real / Human Created": real / total,
        "Mixed / Partially AI": mix / total,
    }
