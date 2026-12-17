"""Isolated CPU preflight for public-evidence SLCO termination rules.

The driver is a deterministic fixture study, not an LLM training benchmark. Stop
decisions consume only the observed prefix. Fixture outcomes are consulted only
after a decision has been made, for scoring precision and productive work saved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_HARD_BUDGET = 40.0
DEFAULT_SOFT_BUDGET = 16.0
DEFAULT_WINDOW = 4
KWA_HARD_TURNS = 6
KWA_SOFT_TURNS = 3
DEFAULT_NOVELTY_THRESHOLD = 0.25
DEFAULT_RECOVERY_GRACE = 4
DEFAULT_TRACE = Path("cdpo-progress/small-feasibility-cdpo-seed0-trajectories.jsonl")
KWA_PUBLIC_CONTRACT = {
    "retrieve": "observed rows and required-row coverage can support positive acquisition evidence",
    "calculate": "receipt-linked calculations can verify calculation outcomes under contract conditions",
    "submit": "binary terminal correctness is available at task completion",
    "generic_per_transition_negative_progress": False,
}
_VOLATILE_KEYS = {"episode_id", "request_id", "receipt_id", "trace_id", "timestamp", "created_at"}
_RECEIPT_TEXT = re.compile(r"\b(?:receipt|request)[-_ ]?id\s*[:=#]\s*[A-Za-z0-9_-]+", re.IGNORECASE)
_ISSUED_RECEIPT = re.compile(r" \[receipt:(?:[0-9a-f]{64}|[0-9]+)\]$")


@dataclass(frozen=True)
class PublicEvidence:
    """One observed transition; no future or fixture-outcome fields are accepted."""

    action: Any
    observation: Any
    progress: float | None
    progress_verified: bool
    cost: float = 1.0


@dataclass(frozen=True)
class Fixture:
    name: str
    evidence: tuple[PublicEvidence, ...]
    # Evaluation-only labels. Never passed to termination_decision.
    productive_after: int | None
    regression_is_recoverable: bool | None = None


def _canonical(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _canonical(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            if str(key).lower() not in _VOLATILE_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, str):
        return _RECEIPT_TEXT.sub("<receipt-id>", " ".join(value.split()))
    if isinstance(value, float):
        return round(value, 10)
    return value


def transition_signature(evidence: PublicEvidence) -> str:
    """Stable hash of public action/result semantics, excluding ephemeral IDs."""
    payload = json.dumps(
        {"action": _canonical(evidence.action), "observation": _canonical(evidence.observation)},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def transition_novelty(window: Iterable[PublicEvidence]) -> float:
    items = tuple(window)
    if not items:
        return 1.0
    return len({transition_signature(item) for item in items}) / len(items)


def trajectory_sum_policy_loss(log_probs: Any, reward_to_go: Any, sampled_token_mask: Any) -> Any:
    """G=1 REINFORCE loss used for learner-parity checks; no SLCO shaping."""
    return -((log_probs * reward_to_go * sampled_token_mask).sum())


def verify_public_evidence(item: PublicEvidence) -> PublicEvidence:
    """Minimal deterministic verification of observable fixture progress."""
    valid = (
        item.progress_verified
        and item.progress is not None
        and isinstance(item.progress, (int, float))
        and math.isfinite(float(item.progress))
        and math.isfinite(float(item.cost))
        and item.cost >= 0
    )
    return PublicEvidence(
        action=item.action,
        observation=item.observation,
        progress=float(item.progress) if valid else None,
        progress_verified=bool(valid),
        cost=float(item.cost),
    )


def termination_decision(
    history: tuple[PublicEvidence, ...],
    spent: float,
    *,
    hard_budget: float = DEFAULT_HARD_BUDGET,
    soft_budget: float = DEFAULT_SOFT_BUDGET,
    window: int = DEFAULT_WINDOW,
    novelty_threshold: float = DEFAULT_NOVELTY_THRESHOLD,
    regression_mode: str = "disabled",
    recovery_grace: int = DEFAULT_RECOVERY_GRACE,
) -> str | None:
    """Return stop reason based only on currently observed public evidence.

    Regression is detectable only from verified scalar progress observations.
    "immediate" stops on any negative verified delta; "grace" stops after the
    configured number of consecutive negative verified deltas. Unknown evidence
    resets the regression streak and cannot trigger either rule.
    """
    if hard_budget <= 0 or soft_budget < 0 or window <= 0 or recovery_grace <= 0:
        raise ValueError("budgets and windows must be positive (soft budget may be zero)")
    if regression_mode not in {"disabled", "immediate", "grace"}:
        raise ValueError(f"unsupported regression mode: {regression_mode}")
    if spent >= hard_budget:
        return "hard_cap"

    deltas: list[float] = []
    previous: float | None = None
    for item in history:
        if not item.progress_verified or item.progress is None:
            previous = None
            continue
        if previous is not None:
            deltas.append(item.progress - previous)
        previous = item.progress
    negative_streak = 0
    for delta in reversed(deltas):
        if delta < 0:
            negative_streak += 1
        else:
            break
    if regression_mode == "immediate" and negative_streak:
        return "regression_immediate"
    if regression_mode == "grace" and negative_streak >= recovery_grace:
        return "regression_grace"

    if spent > soft_budget and len(history) >= window:
        recent = history[-window:]
        if all(item.progress_verified and item.progress is not None for item in recent):
            values = [item.progress for item in recent]
            unchanged = all(value == values[0] for value in values[1:])
            if unchanged and transition_novelty(recent) <= novelty_threshold:
                return "stall"
    return None


def _ev(action: Any, observation: Any, progress: float | None, cost: float = 1.0) -> PublicEvidence:
    return PublicEvidence(action, observation, progress, progress is not None, cost)


def frozen_fixtures() -> tuple[Fixture, ...]:
    """Prespecified fixture cases. Outcomes are evaluation-only annotations."""
    stall_prefix = tuple(
        _ev({"tool": "retrieve", "query": "same"}, {"rows": []}, 0.0, cost=3.0) for _ in range(8)
    )
    fixtures = (
        Fixture(
            "productive_repetition",
            tuple(
                _ev({"tool": "retrieve", "query": "q", "page": i % 2}, {"new_row": f"row-{i}"}, i // 2, cost=3.0)
                for i in range(10)
            ),
            productive_after=6,
        ),
        Fixture(
            "productive_latency",
            tuple(
                _ev({"tool": "calculate", "expression": "x+y", "attempt": i}, {"status": f"pending-{i}"}, 0.0, cost=3.0)
                for i in range(5)
            )
            + (_ev({"tool": "calculate", "expression": "x+y", "attempt": 5}, {"status": "verified"}, 1.0, cost=3.0),),
            productive_after=6,
        ),
        Fixture(
            "unproductive_novelty",
            tuple(
                _ev({"tool": "retrieve", "query": f"q-{i}"}, {"new_row": f"row-{i}"}, 0.0, cost=3.0)
                for i in range(10)
            ),
            productive_after=None,
        ),
        Fixture("unproductive_repetition", stall_prefix, productive_after=None),
        # Identical observed prefix to the unproductive case; later progress is
        # intentionally unknowable when the early decision is made.
        Fixture(
            "observationally_indistinguishable_productive",
            stall_prefix[:6] + (_ev({"tool": "calculate", "expression": "x"}, {"status": "done"}, 1.0),),
            productive_after=7,
        ),
        Fixture(
            "recoverable_regression",
            (_ev("step", "start", 0), _ev("step", "dip", -1), _ev("step", "recover", 0), _ev("step", "gain", 1)),
            productive_after=4,
            regression_is_recoverable=True,
        ),
        Fixture(
            "destructive_regression",
            tuple(_ev("step", f"worse-{i}", -i) for i in range(8)),
            productive_after=None,
            regression_is_recoverable=False,
        ),
        Fixture(
            "unknown_evidence",
            tuple(PublicEvidence("tool", {"status": "opaque"}, None, False) for _ in range(8)),
            productive_after=None,
        ),
        Fixture(
            "variable_action_cost",
            (_ev("short", "ok", 0, 0.5), _ev("long", "ok", 0, 7.0)) * 4,
            productive_after=None,
        ),
    )
    return fixtures


def _posthoc_productive(fixture: Fixture, consumed: int) -> bool:
    return fixture.productive_after is not None and fixture.productive_after > consumed


def run_fixture(fixture: Fixture, mode: str, *, hard_budget: float, soft_budget: float) -> dict[str, Any]:
    history: list[PublicEvidence] = []
    spent = 0.0
    verifier_seconds = 0.0
    controller_seconds = 0.0
    stop_reason = "trajectory_end"
    for item in fixture.evidence:
        # Verifier work is charged/measured as controller-side CPU overhead;
        # only its observable verified result enters the decision function.
        start = time.perf_counter()
        visible = verify_public_evidence(item)
        verifier_seconds += time.perf_counter() - start
        history.append(visible)
        spent += item.cost
        start = time.perf_counter()
        reason = termination_decision(tuple(history), spent, regression_mode=mode)
        controller_seconds += time.perf_counter() - start
        if reason is not None:
            stop_reason = reason
            break
    consumed = len(history)
    productive_stop = stop_reason != "trajectory_end" and _posthoc_productive(fixture, consumed)
    unproductive_stop = stop_reason != "trajectory_end" and not productive_stop
    return {
        "fixture": fixture.name,
        "regression_mode": mode,
        "stop_reason": stop_reason,
        "consumed_transitions": consumed,
        "charged_action_cost": spent,
        "productive_stop": productive_stop,
        "unproductive_stop": unproductive_stop,
        "verifier_seconds": verifier_seconds,
        "controller_seconds": controller_seconds,
        "overhead_seconds": verifier_seconds + controller_seconds,
        "total_end_to_end_seconds": verifier_seconds + controller_seconds,
    }


def _precision(records: list[dict[str, Any]], reason_prefix: str, positive_key: str) -> dict[str, Any]:
    stopped = [r for r in records if r["stop_reason"].startswith(reason_prefix)]
    true_positive = sum(bool(r[positive_key]) for r in stopped)
    return {
        "stops": len(stopped),
        "correct_stops": true_positive,
        "precision": true_positive / len(stopped) if stopped else None,
    }


def run_preflight() -> dict[str, Any]:
    driver_start = time.perf_counter()
    fixtures = frozen_fixtures()
    records = [
        run_fixture(fixture, mode, hard_budget=DEFAULT_HARD_BUDGET, soft_budget=DEFAULT_SOFT_BUDGET)
        for fixture in fixtures
        for mode in ("disabled", "immediate", "grace")
    ]
    # Evaluation-only labels are joined after all online decisions.
    by_key = {(f.name, mode): f for f in fixtures for mode in ("disabled", "immediate", "grace")}
    for record in records:
        fixture = by_key[(record["fixture"], record["regression_mode"])]
        record["posthoc_productive_trajectory"] = fixture.productive_after is not None
        record["posthoc_recoverable_regression"] = fixture.regression_is_recoverable
        record["posthoc_destructive_regression"] = fixture.regression_is_recoverable is False
    stall_records = [r for r in records if r["regression_mode"] == "disabled"]
    immediate_records = [r for r in records if r["regression_mode"] == "immediate"]
    grace_records = [r for r in records if r["regression_mode"] == "grace"]
    report = {
        "protocol": {
            "hard_budget": DEFAULT_HARD_BUDGET,
            "soft_budget": DEFAULT_SOFT_BUDGET,
            "window": DEFAULT_WINDOW,
            "novelty_threshold": DEFAULT_NOVELTY_THRESHOLD,
            "recovery_grace": DEFAULT_RECOVERY_GRACE,
            "decisions_use_fixture_outcome": False,
            "decisions_use_future_observations": False,
        },
        "acceptance_gates": {
            "stall_precision_minimum": 0.90,
            "premature_stop_rate_on_productive_repetition_and_latency_maximum": 0.0,
            "unknown_evidence_must_continue_until_progress_or_hard_cap": True,
            "regression_rule_deployable_only_if_recorded_public_signal_supported": True,
            "overhead_reported_separately_from_declared_action_cost_units": True,
        },
        "stall_precision": _precision(stall_records, "stall", "unproductive_stop"),
        "regression_precision": {
            "immediate": _precision(immediate_records, "regression_immediate", "posthoc_destructive_regression"),
            "grace": _precision(grace_records, "regression_grace", "posthoc_destructive_regression"),
        },
        "records": records,
        "total_measured_overhead_seconds": sum(r["overhead_seconds"] for r in records),
        "avoided_declared_action_cost_units_vs_no_termination": {
            mode: sum(
                sum(
                    item.cost
                    for item in f.evidence[
                        next(r["consumed_transitions"] for r in records if r["fixture"] == f.name and r["regression_mode"] == mode):
                    ]
                )
                for f in fixtures
            )
            for mode in ("disabled", "immediate", "grace")
        },
        "cost_units_and_seconds_reported_separately": True,
    }
    report["fixture_driver_wall_seconds"] = time.perf_counter() - driver_start
    return report


def audit_recorded_trajectories(path: Path = DEFAULT_TRACE) -> dict[str, Any]:
    """Inspect available rollout records for public progress/regression evidence.

    This is schema/evidence availability analysis only; it never changes rollout
    decisions or treats terminal labels as action-level progress.
    """
    if not path.is_file():
        return {"path": str(path), "available": False, "episodes": 0, "reason": "trajectory archive not found"}
    episodes = 0
    record_count = 0
    explicit_progress = 0
    verified_progress = 0
    negative_progress = 0
    positive_progress = 0
    episodes_with_verified_progress: set[int] = set()
    transition_pairs = 0
    unknown_records = 0
    field_counts: dict[str, int] = {}

    def walk_dicts(value: Any):
        if isinstance(value, dict):
            yield value
            for child in value.values():
                yield from walk_dicts(child)
        elif isinstance(value, list):
            for child in value:
                yield from walk_dicts(child)

    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        episode = json.loads(line)
        episodes += 1
        for turn in walk_dicts(episode):
            record_count += 1
            for key in turn:
                field_counts[key] = field_counts.get(key, 0) + 1
            has_progress = any(key in turn for key in ("verified_progress", "progress_delta", "progress_value"))
            explicit_progress += int(has_progress)
            is_verified = (
                turn.get("progress_delta_verified") is True
                or turn.get("progress_value_verified") is True
                or isinstance(turn.get("verified_progress"), (int, float))
            )
            if is_verified:
                verified_progress += 1
                episodes_with_verified_progress.add(episodes)
                value = turn.get("progress_delta", turn.get("verified_progress", turn.get("progress_value")))
                if isinstance(value, (int, float)):
                    negative_progress += int(value < 0)
                    positive_progress += int(value > 0)
            action_present = any(k in turn for k in ("action", "tool_call", "tool_name", "tool", "assistant_action"))
            observation_present = any(k in turn for k in ("observation", "tool_result", "result", "tool_observation", "environment_observation"))
            transition_pairs += int(action_present and observation_present)
            unknown_records += int(not is_verified)
    return {
        "path": str(path),
        "available": True,
        "episodes": episodes,
        "nested_records_inspected": record_count,
        "records_with_explicit_progress_field": explicit_progress,
        "records_with_verified_progress": verified_progress,
        "episodes_with_verified_progress": len(episodes_with_verified_progress),
        "verified_negative_progress_records": negative_progress,
        "verified_positive_progress_records": positive_progress,
        "public_action_observation_pairs": transition_pairs,
        "records_without_verified_progress": unknown_records,
        "observed_turn_fields": dict(sorted(field_counts.items())),
        "regression_signal_supported": (
            len(episodes_with_verified_progress) >= 8 and negative_progress >= 8 and positive_progress >= 8
        ),
        "knowledge_work_contract": KWA_PUBLIC_CONTRACT,
        "deployable_regression_rule": "disabled unless records contain independently verified per-transition progress",
    }


def archived_transition(turn: dict[str, Any]) -> PublicEvidence:
    """Extract the actor's emitted action and the subsequent public tool response."""
    raw = turn.get("text")
    observation = turn.get("observation")
    action = None
    if isinstance(raw, str) and isinstance(observation, str) and observation.strip():
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = None
        if (isinstance(parsed, dict) and isinstance(parsed.get("arguments"), dict)
                and parsed.get("tool") in ("retrieve", "calculate", "submit")):
            action = parsed
            if parsed["tool"] == "calculate" and observation.startswith("Calculation result:"):
                observation = _ISSUED_RECEIPT.sub("", observation)
    # Repetition establishes no new visible output, not unchanged task progress.
    # No task-progress verifier is available in this public archive schema.
    sample = turn["sample"]
    if not isinstance(sample, list):
        raise ValueError("Expected sampled token IDs in archived turn")
    return PublicEvidence(action, observation, None, False, float(len(sample)))


def informational_redundancy_stop(history: tuple[PublicEvidence, ...], turn_count: int) -> bool:
    """Frozen shadow predicate: four identical unavailable calculations.

    It establishes repeated information, not absence of task progress. Since
    calculate is read-only over the retrieved rows, no retrieval may occur in
    the window. The public response must match the exact contract string.
    """
    if turn_count < KWA_SOFT_TURNS + 1 or turn_count >= KWA_HARD_TURNS or len(history) < DEFAULT_WINDOW:
        return False
    window = history[-DEFAULT_WINDOW:]
    first = window[0]
    if not all(
        isinstance(item.action, dict)
        and item.action.get("tool") == "calculate"
        and item.action.get("arguments") == first.action.get("arguments")
        and item.observation == "Calculation unavailable."
        for item in window
    ):
        return False
    return len({transition_signature(item) for item in window}) == 1


def replay_archive(path: Path) -> dict[str, Any]:
    """Replay candidate stops and score them against the recorded continuation."""
    totals = dict(episodes=0, transitions=0, public_pairs=0, full_public_windows=0,
                  repeated_public_windows=0, budget_eligible_public_windows=0,
                  budget_eligible_repeated_windows=0, eligible_windows=0,
                  proposed_stops=0, subsequent_recorded_successes=0,
                  false_terminations=0, unknown_stop_outcomes=0,
                  avoidable_generated_tokens=0, generated_tokens_after_proposed_stops=0,
                  recorded_generated_tokens=0, episodes_with_eligible_windows=0,
                  episodes_with_public_pairs=0)
    episodes = []
    with path.open() as archive:
        for index, line in enumerate(archive, 1):
            if not line.strip():
                continue
            episode = json.loads(line)["episode"]
            history = tuple(archived_transition(turn) for turn in episode["turns"])
            totals["episodes"] += 1
            totals["transitions"] += len(history)
            pairs = sum(item.action is not None for item in history)
            totals["public_pairs"] += pairs
            totals["episodes_with_public_pairs"] += bool(pairs)
            totals["recorded_generated_tokens"] += int(sum(item.cost for item in history))
            spent = 0
            proposed = None
            eligible = False
            for count, item in enumerate(history, 1):
                spent += int(item.cost)
                # The last recorded transition has no continuation to save.
                if count < DEFAULT_WINDOW or count == len(history):
                    continue
                window = history[count - DEFAULT_WINDOW:count]
                public = all(transition.action is not None for transition in window)
                repeated = public and transition_novelty(window) <= DEFAULT_NOVELTY_THRESHOLD
                totals["full_public_windows"] += public
                totals["repeated_public_windows"] += repeated
                turn_count = count
                totals["budget_eligible_public_windows"] += public
                totals["budget_eligible_repeated_windows"] += repeated
                if informational_redundancy_stop(history[:count], turn_count):
                    proposed = count
                    eligible = True
            totals["episodes_with_eligible_windows"] += eligible
            row = dict(archive_line=index, public_pairs=pairs, proposed_stop_after_turn=proposed)
            if proposed is not None:
                reward = episode.get("reward")
                suffix_tokens = int(sum(item.cost for item in history[proposed:]))
                totals["proposed_stops"] += 1
                success = reward == 10
                totals["subsequent_recorded_successes"] += success
                totals["false_terminations"] += success
                totals["unknown_stop_outcomes"] += reward not in (0, 10)
                totals["avoidable_generated_tokens"] += suffix_tokens if not success else 0
                totals["generated_tokens_after_proposed_stops"] += suffix_tokens
                row.update(recorded_reward=reward, suffix_generated_tokens=suffix_tokens)
            episodes.append(row)
    scored = totals["proposed_stops"] - totals["unknown_stop_outcomes"]
    return {
        **totals,
        "precision": (scored - totals["false_terminations"]) / scored if scored else None,
        "coverage": totals["episodes_with_eligible_windows"] / totals["episodes"] if totals["episodes"] else None,
        "public_pair_episode_coverage": totals["episodes_with_public_pairs"] / totals["episodes"] if totals["episodes"] else None,
        "budget_unit": "one recorded generated token per fixture cost unit for this replay only",
        "regression_mode": "disabled",
        "episode_records": episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("/tmp/slco-cpu-preflight.json"))
    parser.add_argument("--trajectories", type=Path, default=DEFAULT_TRACE)
    parser.add_argument("--archive-replay-only", action="store_true")
    args = parser.parse_args()
    if args.archive_replay_only:
        report = replay_archive(args.trajectories)
    else:
        report = run_preflight()
        report["recorded_trajectory_evidence"] = audit_recorded_trajectories(args.trajectories)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "records"}, indent=2, sort_keys=True))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
