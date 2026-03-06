from __future__ import annotations

from statistics import mean, pstdev
from typing import List

from ..schemas import SignalFinding
from ..utils import clamp


class TextAnalyzer:
    """Text AI authorship detector using stylometric heuristics."""

    def analyze(self, text: str) -> List[SignalFinding]:
        tokens = text.split()
        if not tokens:
            return [
                SignalFinding(
                    signal="Text Authenticity",
                    label="Unknown",
                    confidence=0.0,
                    reason="No text content provided.",
                )
            ]

        sentence_lengths = [len(s.split()) for s in text.replace("?", ".").replace("!", ".").split(".") if s.strip()]
        avg_len = float(mean(sentence_lengths)) if sentence_lengths else 0.0
        burstiness = float(pstdev(sentence_lengths)) if len(sentence_lengths) > 1 else 0.0
        repetition_ratio = 1 - (len(set(t.lower() for t in tokens)) / max(1, len(tokens)))

        ai_score = clamp(0.25 + (0.25 if avg_len > 18 else 0) + (0.25 if burstiness < 4.5 else 0) + (0.25 if repetition_ratio < 0.35 else 0))

        return [
            SignalFinding(
                signal="AI Authorship Probability",
                label="AI Generated" if ai_score > 0.58 else "Likely Human",
                confidence=ai_score if ai_score > 0.58 else 1 - ai_score,
                reason="Low burstiness and overly regular sentence structure align with LLM-style output."
                if ai_score > 0.58
                else "Sentence variance and lexical patterns are closer to human writing.",
            ),
            SignalFinding(
                signal="Perplexity/Burstiness",
                label="Low Burstiness" if burstiness < 4.5 else "Natural Burstiness",
                confidence=clamp(0.5 + abs(4.5 - burstiness) / 10),
                reason=f"Computed burstiness={burstiness:.2f}, avg sentence length={avg_len:.2f}.",
            ),
        ]
