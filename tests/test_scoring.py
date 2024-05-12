from vlm_dataflywheel.scoring import SampleSignals, score_sample


def test_score_sample_range() -> None:
    s = SampleSignals(
        text="Explain the chart and identify anomalies.",
        caption="A dashboard with two trend lines.",
        ocr_density=0.5,
        vision_confidence=0.8,
        instruction_depth=0.7,
        image_entropy=0.6,
    )
    score = score_sample(s)
    assert 0.0 <= score <= 1.0


def test_caption_penalty_effect() -> None:
    rich = SampleSignals("Q", "A detailed caption with many useful tokens", 0.5, 0.7, 0.7, 0.7)
    poor = SampleSignals("Q", "short", 0.5, 0.7, 0.7, 0.7)
    assert score_sample(rich) > score_sample(poor)
