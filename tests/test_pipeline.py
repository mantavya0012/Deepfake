from deepfake_detector.pipeline import DeepfakeDetectionPipeline


def test_text_detection_runs_and_returns_scores():
    pipeline = DeepfakeDetectionPipeline()
    result = pipeline.detect_text(
        "This is a short paragraph. It has consistent tone. It may look machine generated."
    )

    assert result.content_type == "Text"
    assert result.overall_classification in {
        "AI Generated",
        "Real / Human Created",
        "Mixed / Partially AI",
    }
    assert set(result.probability_scores.keys()) == {
        "AI Generated",
        "Real / Human Created",
        "Mixed / Partially AI",
    }
