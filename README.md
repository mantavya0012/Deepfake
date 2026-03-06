# Multimodal AI-Generated Content & Deepfake Detection System

This project implements a complete two-stage detection system for:
- Images
- Videos
- Audio
- Text

## Stage 1 — Overall Detection
For each input, the system produces:
- **Overall classification**: `AI Generated`, `Real / Human Created`, or `Mixed / Partially AI`
- **Confidence score** (0–100)
- **Class probability distribution**

## Stage 2 — Detailed Breakdown
### Video checks
- Frame authenticity (AI/Real)
- Face deepfake evidence
- Lip-sync manipulation cues
- Background generation clues
- Editing artifact checks
- Segment-level suspicious timeline

### Audio checks
- AI cloned voice vs human voice
- Synthetic speech signatures
- Voice cloning artifacts
- Pitch and waveform irregularities

### Image checks
- AI-generated image detection (GAN/diffusion clues)
- Deepfake face signals
- GAN/diffusion artifact indicators
- Metadata integrity placeholder

### Text checks
- AI authorship probability
- Perplexity/burstiness proxy
- Writing pattern regularity

## System Architecture

```text
Upload UI (Streamlit)
   ├── Preprocessing Layer
   │    ├── Video frame sampling (OpenCV)
   │    ├── Audio loading & features (librosa)
   │    └── Text normalization
   ├── Modal Analyzers
   │    ├── Image Analyzer
   │    ├── Video Analyzer
   │    ├── Audio Analyzer
   │    └── Text Analyzer
   ├── Fusion & Confidence Engine
   │    ├── Signal voting
   │    ├── Mixed-content scoring
   │    └── Probability calibration
   └── Explainable Report Generator
        ├── Segment markers
        ├── Human-readable rationale
        └── JSON export
```

## Code Structure

```text
app.py
requirements.txt
deepfake_detector/
  ├── analyzers/
  │   ├── image_analyzer.py
  │   ├── video_analyzer.py
  │   ├── audio_analyzer.py
  │   └── text_analyzer.py
  ├── config.py
  ├── preprocessors.py
  ├── schemas.py
  ├── utils.py
  └── pipeline.py
tests/
  └── test_pipeline.py
```

## Model Pipeline (Production-Ready Extension Plan)
Current implementation uses forensic heuristics + scoring logic for fast prototyping. To harden in production:

1. **Image model stack**
   - CLIP-backed real-vs-synthetic classifier
   - Diffusion artifact detector (FFT + CNN)
   - Face swap detector using Xception/ViT
2. **Video stack**
   - Temporal deepfake detector (TimeSformer / 3D CNN)
   - Lip-sync detector (SyncNet / AV-HuBERT)
   - Landmark consistency model
3. **Audio stack**
   - RawNet2/WavLM classifier for spoof detection
   - ASVspoof anti-spoof head
   - Prosody anomaly model
4. **Text stack**
   - Perplexity with open LMs
   - Stylometric classifier
   - Watermark/entropy-based detector
5. **Fusion stack**
   - Calibrated late-fusion meta-classifier
   - Reliability-aware confidence estimator

## Suggested Training Datasets

### Image/Face Deepfake
- FaceForensics++
- Celeb-DF
- DFDC Preview / Full
- DeeperForensics-1.0

### Video & Multimodal
- ForgeryNet
- KoDF
- DFDCP

### Audio/Speech Synthesis
- ASVspoof 2019/2021
- Fake-or-Real (FoR)
- WaveFake
- LibriSeVoc

### Text AI Authorship
- HC3
- GPT-WikiIntro
- M4 / TuringBench-style corpora

## Run Locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Example Output Format

```text
FINAL RESULT:
Content Type: Video
Overall Classification: Mixed / Partially AI
Confidence Score: 92%

Detailed Analysis:
Video Frames: Real (85%)
Voice Audio: AI Generated (97%)
Face: Deepfake Detected
Background: Real
Text in Video: AI Generated
```

## Notes
- This repository is designed as an extensible blueprint for enterprise-grade deepfake/AI-content detection.
- Confidence values are decision-support indicators, not legal certainty guarantees.
