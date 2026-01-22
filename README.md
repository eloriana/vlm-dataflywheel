# vlm-dataflywheel

A small, practical toolkit for **multimodal data quality triage**.

It focuses on three repetitive tasks in VLM/MLLM projects:
- score instruction-style image-text samples with interpretable heuristics
- remove near-duplicate text pairs before expensive training
- select top-quality subsets for faster LoRA/SFT experiments

## Why this exists

During 2024-2026, multimodal teams shifted from "collect more data" to "curate better data":
- more synthetic instruction data
- stronger but costlier VLM training runs
- higher sensitivity to noisy OCR/caption pairs

`vlm-dataflywheel` keeps this stage simple and reproducible.

## Install

```bash
pip install -e .
```

## Quickstart

```bash
# 1) score samples
vlm-dataflywheel score \
  --input examples/sample_pairs.jsonl \
  --output /tmp/scored.jsonl

# 2) remove near-duplicates
vlm-dataflywheel dedup \
  --input /tmp/scored.jsonl \
  --output /tmp/deduped.jsonl \
  --threshold 0.92

# 3) keep top samples
vlm-dataflywheel select \
  --input /tmp/deduped.jsonl \
  --output /tmp/top.jsonl \
  --top-k 2

# 4) report score distribution
vlm-dataflywheel report --input /tmp/deduped.jsonl
```

## Data format

Each line is a JSON object:

```json
{
  "id": "ex-001",
  "text": "Describe the chart trend.",
  "caption": "A line chart where revenue grows from Q1 to Q4.",
  "ocr_density": 0.34,
  "vision_confidence": 0.83,
  "instruction_depth": 0.71,
  "image_entropy": 0.58,
  "cross_modal_consistency": 0.77
}
```

## Scoring intuition

Final score is a weighted blend:
- instruction depth and vision confidence increase usefulness
- low/high OCR density can hurt quality (middle range is usually better)
- near-empty captions are penalized
- optional cross-modal consistency boosts aligned image-text pairs

The exact formula is in `src/vlm_dataflywheel/scoring.py`.

## Roadmap

- [x] Heuristic quality scoring
- [x] Near-duplicate filtering
- [x] Top-k selection for quick LoRA runs
- [ ] Plug-in model-based scorer hooks (CLIP/VLM logits)

## Inspiration

This project is inspired by lightweight finetuning/data filtering workflows in open-source multimodal repos, while keeping implementation fully standalone.

## License

MIT

## Notes for Production

- Keep this heuristic stage before expensive VLM scoring to reduce cost.
- Pair this with a model-based classifier for higher precision.
