from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class SampleSignals:
    text: str
    caption: str
    ocr_density: float
    vision_confidence: float
    instruction_depth: float
    image_entropy: float
    cross_modal_consistency: float = 0.5


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def _caption_penalty(caption: str) -> float:
    token_count = len([t for t in caption.split(" ") if t.strip()])
    if token_count >= 8:
        return 0.0
    return (8 - token_count) * 0.03


def _ocr_balance_score(ocr_density: float) -> float:
    # peak around mid-density; very sparse/dense OCR often correlates with noise
    distance = abs(_clamp(ocr_density) - 0.5)
    return _clamp(1.0 - 1.6 * distance)


def score_sample(signals: SampleSignals) -> float:
    vision = _clamp(signals.vision_confidence)
    depth = _clamp(signals.instruction_depth)
    entropy = _clamp(signals.image_entropy)
    ocr_balance = _ocr_balance_score(signals.ocr_density)
    consistency = _clamp(signals.cross_modal_consistency)

    length_boost = min(math.log1p(len(signals.text)) / 5.0, 0.2)
    penalty = _caption_penalty(signals.caption)

    score = (
        0.35 * depth
        + 0.30 * vision
        + 0.20 * ocr_balance
        + 0.10 * entropy
        + 0.05 * consistency
        + length_boost
        - penalty
    )
    return round(_clamp(score), 6)
