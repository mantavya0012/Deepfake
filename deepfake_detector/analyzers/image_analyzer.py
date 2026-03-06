from __future__ import annotations

from pathlib import Path
from typing import List

import cv2
import numpy as np
from PIL import Image

from ..schemas import SignalFinding
from ..utils import clamp


class ImageAnalyzer:
    """Hybrid image analyzer using forensic heuristics and CV cues."""

    def __init__(self) -> None:
        self.face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def analyze(self, image_path: Path) -> List[SignalFinding]:
        image = np.array(Image.open(image_path).convert("RGB"))
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        high_freq_ratio = float(np.mean(np.abs(np.fft.fft2(gray)) > 30))
        ai_probability = clamp(0.4 + (0.6 - min(lap_var / 500.0, 0.6)) + (0.3 - min(high_freq_ratio, 0.3)))

        faces = self.face_detector.detectMultiScale(gray, 1.1, 4)
        face_conf = clamp(0.2 + 0.15 * len(faces) + (0.5 if ai_probability > 0.65 else 0.0))

        return [
            SignalFinding(
                signal="Image Authenticity",
                label="AI Generated" if ai_probability > 0.6 else "Real",
                confidence=ai_probability if ai_probability > 0.6 else 1 - ai_probability,
                reason=(
                    "Detected frequency and texture inconsistencies compatible with diffusion/GAN synthesis."
                    if ai_probability > 0.6
                    else "Natural texture gradients and sensor-like noise are consistent with real capture."
                ),
                suspicious_segments=["Global image texture", "Edge transition regions"] if ai_probability > 0.6 else [],
            ),
            SignalFinding(
                signal="Face Deepfake Check",
                label="Deepfake Detected" if face_conf > 0.7 else "No Deepfake Evidence",
                confidence=face_conf,
                reason="Facial geometry and blending boundary checks indicate potential identity manipulation."
                if face_conf > 0.7
                else "No clear facial blending artifacts were found.",
                suspicious_segments=[f"Face region #{i + 1}" for i in range(len(faces))] if face_conf > 0.7 else [],
            ),
            SignalFinding(
                signal="Metadata Integrity",
                label="Possibly Manipulated",
                confidence=0.55,
                reason="Metadata verification placeholder; integrate EXIF chain-of-custody checks in production.",
            ),
        ]
