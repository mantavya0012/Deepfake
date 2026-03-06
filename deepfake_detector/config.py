from dataclasses import dataclass


@dataclass
class DetectorConfig:
    image_ai_threshold: float = 0.62
    audio_ai_threshold: float = 0.60
    text_ai_threshold: float = 0.58
    face_deepfake_threshold: float = 0.55
    mixed_margin: float = 0.12
    sample_video_frames: int = 24
    sample_audio_rate: int = 16000
