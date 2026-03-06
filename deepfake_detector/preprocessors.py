from __future__ import annotations

import tempfile
from pathlib import Path
from typing import List, Tuple

import cv2
import librosa
import numpy as np


def persist_upload(uploaded_file) -> Path:
    suffix = Path(uploaded_file.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        return Path(tmp.name)


def sample_video_frames(video_path: Path, max_frames: int = 24) -> List[np.ndarray]:
    capture = cv2.VideoCapture(str(video_path))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        capture.release()
        return []

    indices = np.linspace(0, max(0, total_frames - 1), num=min(max_frames, total_frames), dtype=int)
    frames = []
    idx_set = set(indices.tolist())
    frame_idx = 0
    while capture.isOpened() and len(frames) < len(indices):
        ok, frame = capture.read()
        if not ok:
            break
        if frame_idx in idx_set:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frame_idx += 1
    capture.release()
    return frames


def load_audio(audio_path: Path, sr: int = 16000) -> Tuple[np.ndarray, int]:
    audio, sample_rate = librosa.load(str(audio_path), sr=sr, mono=True)
    return audio, sample_rate


def audio_features(audio: np.ndarray, sr: int) -> dict:
    if audio.size == 0:
        return {"pitch_std": 0.0, "zcr": 0.0, "spectral_centroid": 0.0}
    pitch = librosa.yin(audio, fmin=65, fmax=400, sr=sr)
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(audio)))
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr)))
    return {
        "pitch_std": float(np.nan_to_num(np.std(pitch))),
        "zcr": zcr,
        "spectral_centroid": centroid,
    }
