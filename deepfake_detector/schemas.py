from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional

ClassificationLabel = Literal["AI Generated", "Real / Human Created", "Mixed / Partially AI"]


@dataclass
class SignalFinding:
    signal: str
    label: str
    confidence: float
    reason: str
    suspicious_segments: List[str] = field(default_factory=list)


@dataclass
class DetectionResult:
    content_type: str
    overall_classification: ClassificationLabel
    confidence_score: float
    probability_scores: Dict[str, float]
    detailed_analysis: List[SignalFinding]
    explainability_summary: List[str]
    suspected_generation_models: List[str] = field(default_factory=list)
    timeline_markers: List[Dict[str, str]] = field(default_factory=list)
    heatmap_path: Optional[str] = None
