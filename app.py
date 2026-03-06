from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from deepfake_detector.pipeline import DeepfakeDetectionPipeline
from deepfake_detector.preprocessors import persist_upload

st.set_page_config(page_title="Multimodal Deepfake Detector", layout="wide")
st.title("🛡️ Multimodal AI-Generated Content Detector")
st.caption("Stage 1: Overall Detection · Stage 2: Detailed Breakdown for Image, Video, Audio, and Text")

pipeline = DeepfakeDetectionPipeline()

mode = st.selectbox("Select content type", ["Image", "Video", "Audio", "Text"])

result = None
if mode == "Text":
    text = st.text_area("Paste text content", height=220)
    if st.button("Analyze Text"):
        result = pipeline.detect_text(text)
else:
    uploaded = st.file_uploader("Upload file", type=["png", "jpg", "jpeg", "mp4", "mov", "wav", "mp3", "m4a"])
    if uploaded and st.button("Analyze File"):
        temp_path = persist_upload(uploaded)
        if mode == "Image":
            result = pipeline.detect_image(temp_path)
        elif mode == "Video":
            result = pipeline.detect_video(temp_path)
        else:
            result = pipeline.detect_audio(temp_path)

if result:
    st.subheader("FINAL RESULT")
    c1, c2, c3 = st.columns(3)
    c1.metric("Content Type", result.content_type)
    c2.metric("Overall Classification", result.overall_classification)
    c3.metric("Confidence Score", f"{result.confidence_score:.2f}%")

    st.write("### Probability Scores")
    st.json(result.probability_scores)

    st.write("### Detailed Analysis")
    for finding in result.detailed_analysis:
        with st.expander(f"{finding.signal} · {finding.label} ({finding.confidence * 100:.1f}%)", expanded=True):
            st.write(finding.reason)
            if finding.suspicious_segments:
                st.write("Suspicious segments:", ", ".join(finding.suspicious_segments))

    st.write("### Explainable AI Summary")
    for summary in result.explainability_summary:
        st.markdown(f"- {summary}")

    if result.timeline_markers:
        st.write("### Timeline Markers")
        st.dataframe(result.timeline_markers, use_container_width=True)

    if result.suspected_generation_models:
        st.write("### Likely Generation Models")
        st.write(", ".join(result.suspected_generation_models))

    st.download_button(
        label="Download JSON Report",
        data=json.dumps(result.__dict__, default=lambda o: o.__dict__, indent=2),
        file_name="detection_report.json",
        mime="application/json",
    )

st.markdown("---")
st.markdown("Built with Python, PyTorch/TensorFlow-compatible architecture, OpenCV, audio spectral analysis, and NLP stylometry.")
