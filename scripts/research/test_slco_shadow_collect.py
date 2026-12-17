from __future__ import annotations

from scripts.research import slco_cpu_preflight as slco
from scripts.research import slco_shadow_collect as collector


def test_collection_cohort_is_unique_and_disjoint_by_fingerprint():
    assert len(collector.COLLECTION_SEEDS) == 160
    assert len(set(collector.COLLECTION_SEEDS)) == 160
    assert not set(collector.COLLECTION_SEEDS) & set(collector.RESERVED_SEEDS)


def test_shadow_predicate_matches_frozen_calculate_repetition_rule():
    history = tuple(
        slco.PublicEvidence(
            {"tool": "calculate", "arguments": {"operation": "sum", "column": "units"}},
            "Calculation unavailable.", None, False, 10,
        )
        for _ in range(4)
    )
    assert slco.informational_redundancy_stop(history, turn_count=4)
    assert not slco.informational_redundancy_stop(history, turn_count=3)


def test_shadow_collection_does_not_modify_or_truncate_completed_rollout():
    turns = [
        {"text": '{"tool":"calculate","arguments":{"operation":"mean","column":"units"}}',
         "observation": "Calculation unavailable.", "sample": list(range(7)), "prefix": list(range(13))}
        for _ in range(4)
    ]
    frozen = repr(turns)
    evidence = tuple(slco.archived_transition(turn) for turn in turns)
    stop = next((n for n in range(1, 7)
                 if slco.informational_redundancy_stop(evidence[:n], n)), None)
    generated = sum(len(turn["sample"]) for turn in turns)
    processed = sum(len(turn["prefix"]) + len(turn["sample"]) for turn in turns)
    suffix = sum(len(turn["sample"]) for turn in turns[stop:]) if stop is not None else 0
    assert stop == 4
    assert generated == 28 and processed == 80 and suffix == 0
    assert repr(turns) == frozen


def test_suffix_accounting_uses_first_stop_and_excludes_stop_turn():
    turns = [{"sample": [0] * n} for n in (3, 4, 5, 6, 7, 8)]
    first_stop = 4
    assert sum(len(turn["sample"]) for turn in turns[first_stop:]) == 15
