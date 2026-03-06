from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from .config import DetectorConfig
from .schemas import DetectionResult, SignalFinding
from .utils import normalize_probs, soft_vote


class DeepfakeDetectionPipeline:
    def __init__(self, config: Optional[DetectorConfig] = None) -> None:
        self.config = config or DetectorConfig()

    def detect_image(self, image_path: Path) -> DetectionResult:
        from .analyzers.image_analyzer import ImageAnalyzer

        findings = ImageAnalyzer().analyze(image_path)
        return self._finalize("Image", findings)

    def detect_audio(self, audio_path: Path) -> DetectionResult:
        from .analyzers.audio_analyzer import AudioAnalyzer

        findings = AudioAnalyzer().analyze(audio_path)
        return self._finalize("Audio", findings)

    def detect_video(self, video_path: Path) -> DetectionResult:
        from .analyzers.video_analyzer import VideoAnalyzer

        findings = VideoAnalyzer().analyze(video_path, self.config.sample_video_frames)
        return self._finalize("Video", findings)

    def detect_text(self, text: str) -> DetectionResult:
        from .analyzers.text_analyzer import TextAnalyzer

        findings = TextAnalyzer().analyze(text)
        return self._finalize("Text", findings)

    def _finalize(self, content_type: str, findings: List[SignalFinding]) -> DetectionResult:
        ai_votes = [f.confidence for f in findings if "AI" in f.label or "Deepfake" in f.label or "Manipulated" in f.label or "Detected" in f.label]
        real_votes = [f.confidence for f in findings if "Real" in f.label or "Human" in f.label or "Consistent" in f.label or "Not Detected" in f.label]

        ai_score = soft_vote(ai_votes) if ai_votes else 0.2
        real_score = soft_vote(real_votes) if real_votes else 0.2
        probs = normalize_probs(ai_score, real_score)

        overall = max(probs, key=probs.get)
        confidence = probs[overall]

        timeline = []
        for finding in findings:
            for segment in finding.suspicious_segments:
                timeline.append({"segment": segment, "finding": finding.signal, "label": finding.label})

        explainability = [f"{f.signal}: {f.reason}" for f in findings]
        model_guesses = []
        if probs["AI Generated"] > 0.7:
            model_guesses = ["Diffusion-based generator", "Neural voice cloning", "LLM-assisted composition"]

        return DetectionResult(
            content_type=content_type,
            overall_classification=overall,  # type: ignore[arg-type]
            confidence_score=round(confidence * 100, 2),
            probability_scores={k: round(v * 100, 2) for k, v in probs.items()},
            detailed_analysis=findings,
            explainability_summary=explainability,
            suspected_generation_models=model_guesses,
            timeline_markers=timeline,
        )
