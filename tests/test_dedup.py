from vlm_dataflywheel.dedup import deduplicate


def test_deduplicate_removes_near_duplicates() -> None:
    rows = [
        {"text": "What is revenue in Q4?"},
        {"text": "What is revenue in Q4 ?"},
        {"text": "Summarize the cashflow table."},
    ]
    kept = deduplicate(rows, threshold=0.9)
    assert len(kept) == 2
