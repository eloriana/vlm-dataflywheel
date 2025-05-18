from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from .dedup import deduplicate
from .scoring import SampleSignals, score_sample


def _read_jsonl(path: Path) -> list[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def cmd_score(args: argparse.Namespace) -> None:
    rows = _read_jsonl(Path(args.input))
    scored = []
    for row in rows:
        signals = SampleSignals(
            text=row.get("text", ""),
            caption=row.get("caption", ""),
            ocr_density=float(row.get("ocr_density", 0.0)),
            vision_confidence=float(row.get("vision_confidence", 0.0)),
            instruction_depth=float(row.get("instruction_depth", 0.0)),
            image_entropy=float(row.get("image_entropy", 0.0)),
            cross_modal_consistency=float(row.get("cross_modal_consistency", 0.5)),
        )
        row["quality_score"] = score_sample(signals)
        scored.append(row)
    _write_jsonl(Path(args.output), scored)


def cmd_dedup(args: argparse.Namespace) -> None:
    rows = _read_jsonl(Path(args.input))
    kept = deduplicate(rows, threshold=float(args.threshold))
    _write_jsonl(Path(args.output), kept)


def cmd_select(args: argparse.Namespace) -> None:
    rows = _read_jsonl(Path(args.input))
    rows.sort(key=lambda x: x.get("quality_score", 0.0), reverse=True)
    _write_jsonl(Path(args.output), rows[: int(args.top_k)])


def cmd_report(args: argparse.Namespace) -> None:
    rows = _read_jsonl(Path(args.input))
    scores = [float(r.get("quality_score", 0.0)) for r in rows]
    if not scores:
        print(json.dumps({"count": 0, "mean": 0.0, "min": 0.0, "max": 0.0}, ensure_ascii=False))
        return

    mean = sum(scores) / len(scores)
    report = {
        "count": len(scores),
        "mean": round(mean, 6),
        "min": round(min(scores), 6),
        "max": round(max(scores), 6),
    }
    print(json.dumps(report, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multimodal dataset triage toolkit")
    sub = parser.add_subparsers(required=True)

    p_score = sub.add_parser("score")
    p_score.add_argument("--input", required=True)
    p_score.add_argument("--output", required=True)
    p_score.set_defaults(func=cmd_score)

    p_dedup = sub.add_parser("dedup")
    p_dedup.add_argument("--input", required=True)
    p_dedup.add_argument("--output", required=True)
    p_dedup.add_argument("--threshold", type=float, default=0.9)
    p_dedup.set_defaults(func=cmd_dedup)

    p_select = sub.add_parser("select")
    p_select.add_argument("--input", required=True)
    p_select.add_argument("--output", required=True)
    p_select.add_argument("--top-k", type=int, default=100)
    p_select.set_defaults(func=cmd_select)

    p_report = sub.add_parser("report")
    p_report.add_argument("--input", required=True)
    p_report.set_defaults(func=cmd_report)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
