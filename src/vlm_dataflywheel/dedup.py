from __future__ import annotations

import hashlib
from typing import Iterable, Dict, Any


def _normalize(text: str) -> str:
    return " ".join(text.lower().strip().split())


def _token_set(text: str) -> set[str]:
    return set(_normalize(text).split(" "))


def jaccard(a: str, b: str) -> float:
    ta = _token_set(a)
    tb = _token_set(b)
    if not ta and not tb:
        return 1.0
    return len(ta & tb) / max(len(ta | tb), 1)


def stable_id(text: str) -> str:
    return hashlib.sha1(_normalize(text).encode("utf-8")).hexdigest()[:12]


def deduplicate(samples: Iterable[Dict[str, Any]], threshold: float) -> list[Dict[str, Any]]:
    kept: list[Dict[str, Any]] = []
    seen: list[str] = []

    for sample in samples:
        text = sample.get("text", "")
        if not text:
            continue

        is_dup = False
        for prev in seen:
            if jaccard(text, prev) >= threshold:
                is_dup = True
                break

        if not is_dup:
            sample.setdefault("fingerprint", stable_id(text))
            kept.append(sample)
            seen.append(text)

    return kept
