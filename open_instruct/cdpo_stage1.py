"""Isolated one-rollout CDPO Stage 1 utilities with fail-closed validation gates.

Training requires deterministic CPU fixtures and a separately persisted shared
initialization evaluation that passes the receipt-attribution feasibility screen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import torch

REWARD_SEMANTICS = "independent-acquisition-v2-int-receipt"
MIN_INITIAL_FULL_ATTRIBUTION = 12
REPAIRED_SMALL_INITIAL_SOURCE_SHA256 = (
    "695ff96a3b3d55d807d9015ee858156f54c1bea8ec92f6a8b3bf3d5155122126"
)
PROCESS_WEIGHTS = {"acquisition": 0.05, "selection": 0.05, "execution": 0.05}
TRAINING_SEEDS = tuple(range(44_000, 44_064))
HELDOUT_SEEDS = tuple(range(52_000, 52_032))
STAGE1_PASSES = 4
STAGE1_EXPOSURES = len(TRAINING_SEEDS) * STAGE1_PASSES
ADVANCEMENT = {"minimum_accuracy_gain": 2 / 32, "interval": 0.90,
               "required_positive_seed_differences": 2, "gain_per_token_must_improve": True}


@dataclass(frozen=True)
class Stage1Config:
    name: str
    train_seeds: tuple[int, ...]
    heldout_seeds: tuple[int, ...]
    passes: int
    paired_seeds: tuple[int, ...]
    feasibility_gate: dict[str, Any]

    @property
    def exposures_per_arm(self) -> int:
        return len(self.train_seeds) * self.passes

    @property
    def training_rollouts_total(self) -> int:
        return self.exposures_per_arm * 2 * len(self.paired_seeds)

    @property
    def evaluation_rollouts_total(self) -> int:
        return len(self.heldout_seeds) * len(self.paired_seeds) * (1 + 2 * self.passes)

    @property
    def total_rollouts(self) -> int:
        return self.training_rollouts_total + self.evaluation_rollouts_total


# Kept separate from the originally frozen two-seed, four-pass experiment.
SMALL_STAGE1 = Stage1Config(
    "small-feasibility", tuple(range(44_000, 44_016)), tuple(range(52_000, 52_016)), 2, (0,),
    {"minimum_absolute_accuracy_gain": 1 / 16,
     "minimum_attribution_coverage": 0.75,
     "require_nonnegative_gain_per_token": True,
     "interpretation": "exploratory feasibility only; not statistical superiority"},
)
FULL_STAGE1 = Stage1Config(
    "original-full", TRAINING_SEEDS, HELDOUT_SEEDS, STAGE1_PASSES, (0, 1),
    {**ADVANCEMENT, "interpretation": "original larger Stage 1 protocol"},
)


def modal_compute_rate(kw) -> float:
    return (kw.MODAL_L4_USD_PER_SECOND + kw.MODAL_CPU_CORES * kw.MODAL_CPU_USD_PER_CORE_SECOND
            + kw.MODAL_MEMORY_GIB * kw.MODAL_MEMORY_USD_PER_GIB_SECOND)


def decompose(y_star: Decimal, y_collected: Decimal, y_consumed: Decimal,
              y_submit: Decimal) -> dict[str, Decimal]:
    acquisition = y_star - y_collected
    selection = y_collected - y_consumed
    execution = y_consumed - y_submit
    assert acquisition + selection + execution == y_star - y_submit
    return {"acquisition": acquisition, "selection": selection,
            "execution": execution, "total": y_star - y_submit}


def bounded_ledgers(*, acquisition: bool, selection: bool, execution: bool,
                    receipt_valid: bool, submission_matches_receipt: bool,
                    correct: bool) -> dict[str, float]:
    """One-time evidence ledgers. Unsupported evidence receives no credit."""
    return {"acquisition": float(acquisition),
            "selection": float(selection and receipt_valid),
            "execution": float(execution and receipt_valid and submission_matches_receipt),
            "outcome": float(correct)}


def revoke(ledger: dict[str, float], component: str) -> None:
    ledger[component] = 0.0


def trajectory_rewards(ledger: dict[str, float], final_correct: bool) -> list[float]:
    """Emit bounded ledger increments and preserve terminal outcome priority."""
    increments = [PROCESS_WEIGHTS[k] * ledger[k]
                  for k in ("acquisition", "selection", "execution")]
    terminal = float(final_correct)
    if terminal == 0 and sum(increments) >= 1:
        raise AssertionError("Process reward must remain below the outcome reward")
    return increments + [terminal]


def returns(rewards: list[float]) -> list[float]:
    result = [0.0] * len(rewards)
    running = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        running += rewards[i]
        result[i] = running
    return result


def reinforce_loss(logprobs: torch.Tensor, rewards: torch.Tensor,
                   baseline: torch.Tensor) -> torch.Tensor:
    if logprobs.ndim != 1 or rewards.shape != logprobs.shape:
        raise ValueError("One scalar return is required per sampled action token")
    return -(logprobs * (rewards - baseline).detach()).sum()


def _teacher_forced_logprobs(model, prefix, sample, temperature):
    """Score the sampled suffix with one causally masked, uncached forward."""
    device = next(model.parameters()).device
    ids = torch.tensor([prefix + sample[:-1]], dtype=torch.long, device=device)
    positions = torch.arange(ids.shape[1], device=device).unsqueeze(0)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                   position_ids=positions, use_cache=False).logits
    targets = torch.tensor(sample, dtype=torch.long, device=device)
    suffix = logits[0, len(prefix) - 1:]
    return (suffix.float() / temperature).log_softmax(-1).gather(1, targets[:, None]).squeeze(1)


def _backward_trajectory(model, turns, turn_returns, baseline, temperature):
    loss_total = torch.zeros((), device=next(model.parameters()).device)
    forward_seconds = backward_seconds = 0.0
    forward_calls = processed_tokens = 0
    for turn, ret in zip(turns, turn_returns, strict=True):
        prefix, sample, mask = turn["prefix"], turn["sample"], turn["action_mask"]
        if len(sample) != len(mask):
            raise ValueError("Action mask does not align with sampled actor tokens")
        if not any(mask):
            continue
        started = time.monotonic()
        scores = _teacher_forced_logprobs(model, prefix, sample, temperature)
        scores = scores[torch.tensor(mask, dtype=torch.bool, device=scores.device)]
        loss = reinforce_loss(scores, torch.full_like(scores, ret), torch.full_like(scores, baseline))
        _cuda_synchronize()
        forward_seconds += time.monotonic() - started
        started = time.monotonic()
        loss.backward()
        loss_total += loss.detach()
        del loss, scores
        _cuda_synchronize()
        backward_seconds += time.monotonic() - started
        forward_calls += 1
        processed_tokens += len(prefix) + len(sample) - 1
    if not forward_calls:
        raise RuntimeError("Rollout has no sampled actor-token policy terms")
    return loss_total, forward_seconds, backward_seconds, forward_calls, processed_tokens


def prompt_batch_loss(trajectory_terms: list[torch.Tensor]) -> torch.Tensor:
    """Average trajectory-sum policy losses over prompt exposures only."""
    if not trajectory_terms:
        raise ValueError("Optimizer batch must contain at least one prompt exposure")
    return torch.stack(trajectory_terms).mean()


def validate_fixtures() -> dict[str, Any]:
    checks = {}
    parts = decompose(Decimal(500_000), Decimal(400_000), Decimal(400_000), Decimal(400_000))
    checks["400k_example"] = parts == {"acquisition": Decimal(100_000), "selection": Decimal(0),
                                      "execution": Decimal(0), "total": Decimal(100_000)}
    cases = {
        "incomplete_acquisition": (100, 0, 0, 100),
        "incorrect_selection": (0, 100, 0, 100),
        "execution_error": (0, 0, 25, 25),
        "accidental_correctness": (100, -100, 0, 0),
        "cancellation": (100, -100, 0, 0),
    }
    for name, (a, s, e, total) in cases.items():
        ystar, yc, ys, yhat = Decimal(total), Decimal(total-a), Decimal(total-a-s), Decimal(0)
        # Fixtures use a direct equality check of signed components.
        got = decompose(ystar, yc, ys, yhat)
        checks[name] = (got["acquisition"] == Decimal(a) and got["selection"] == Decimal(s)
                        and got["execution"] == Decimal(e))
    unsupported = bounded_ledgers(acquisition=True, selection=True, execution=True,
                                  receipt_valid=False, submission_matches_receipt=False,
                                  correct=True)
    checks["unverifiable_abstains"] = unsupported == {
        "acquisition": 1.0, "selection": 0.0, "execution": 0.0, "outcome": 1.0}
    ledger = bounded_ledgers(acquisition=True, selection=True, execution=True,
                             receipt_valid=True, submission_matches_receipt=True, correct=False)
    revoke(ledger, "selection")
    checks["credit_revocation"] = ledger["selection"] == 0 and sum(trajectory_rewards(ledger, False)) <= .15
    logp = torch.tensor([-0.2, -0.4], requires_grad=True)
    loss = reinforce_loss(logp, torch.tensor([0.2, 0.2]), torch.tensor([0., 0.]))
    loss.backward()
    checks["score_gradient"] = torch.allclose(logp.grad, torch.tensor([-0.2, -0.2]))
    weight = torch.tensor(0.0, requires_grad=True)
    short = reinforce_loss(weight.expand(1), torch.ones(1), torch.zeros(1))
    long = reinforce_loss(weight.expand(3), torch.ones(3), torch.zeros(3))
    unequal_batch = prompt_batch_loss([short, long])
    unequal_batch.backward()
    checks["unequal_length_trajectory_sum"] = torch.allclose(weight.grad, torch.tensor(-2.0))
    checks["token_normalization_distinguished"] = not torch.allclose(weight.grad, torch.tensor(-1.0))
    checks["full_protocol_preserved"] = (FULL_STAGE1.exposures_per_arm == 256
                                          and len(FULL_STAGE1.heldout_seeds) == 32)
    checks["small_protocol_counts"] = (
        SMALL_STAGE1.training_rollouts_total == 64
        and len(SMALL_STAGE1.heldout_seeds) == 16
        and SMALL_STAGE1.evaluation_rollouts_total == 80
        and len(set(SMALL_STAGE1.train_seeds).intersection(SMALL_STAGE1.heldout_seeds)) == 0
    )
    checks["small_total_rollouts"] = SMALL_STAGE1.total_rollouts == 144
    synthetic_episode = {"turns": [
        {"prefix": [11, 12], "sample": [21, 22]},
        {"prefix": [31, 32, 33], "sample": [41]},
    ]}
    work_counts = _episode_compute_counts(synthetic_episode)
    checks["model_work_token_accounting"] = work_counts == {
        "sampled_actor_tokens": 3,
        "forward_calls_per_scoring_sweep": 3,
        "model_processed_tokens_per_scoring_sweep": 8,
    }
    if not all(checks.values()):
        raise RuntimeError(f"CDPO validation failed closed: {checks}")
    return {"passed": True, "checks": checks,
            "frozen_weights": PROCESS_WEIGHTS, "train_seeds": TRAINING_SEEDS,
            "heldout_seeds": HELDOUT_SEEDS, "passes": STAGE1_PASSES,
            "original_full_advancement": ADVANCEMENT,
            "small_feasibility_gate": SMALL_STAGE1.feasibility_gate}


def _snapshot_answer(task, row_ids):
    rows = [row for row in task.rows if row["row_id"] in set(row_ids)]
    args = task.calculation
    op = args["operation"]
    if op == "sum":
        return Decimal(sum(r[args["column"]] for r in rows))
    if op == "mean":
        return (Decimal(sum(r[args["column"]] for r in rows)) / len(rows)).quantize(Decimal("0.01")) if rows else None
    if op == "revenue_per_unit":
        denominator = sum(r[args["columns"][1]] for r in rows)
        return (Decimal(sum(r[args["columns"][0]] for r in rows)) / Decimal(denominator)).quantize(Decimal("0.01")) if denominator else None
    if op == "percent_change":
        grouped = {key: sum(r[args["column"]] for r in rows if r[args["group_column"]] == key)
                   for key in (args["from"], args["to"])}
        if not grouped[args["from"]]:
            return None
        return (Decimal(grouped[args["to"]] - grouped[args["from"]]) /
                Decimal(grouped[args["from"]]) * 100).quantize(Decimal("0.01"))
    return None


def attribute_episode(task, episode):
    """Verify each credit component from its own evidence requirements."""
    from open_instruct.knowledge_work_v3 import _decimal

    correct = episode.get("reward") == 10
    collected_ids = set(episode.get("collected_row_ids", []))
    relevant = set(task.relevant_ids)
    required_coverage = len(relevant & collected_ids) / len(relevant) if relevant else 1.0
    acquisition = {
        "coverage": required_coverage,
        "credited_turns": [],
        "verifiable": bool(episode.get("retrieval_history") or episode.get("turns")),
    }
    seen = set()
    for index, turn in enumerate(episode.get("turns", [])):
        before = len(relevant & seen)
        seen.update(set(turn.get("retrieved_required_row_ids", [])) & relevant)
        after = len(relevant & seen)
        acquisition["credited_turns"].append({
            "turn_index": index,
            "coverage_increment": (after - before) / len(relevant) if relevant else 0.0,
        })
    receipt_records = episode.get("calculation_receipts", [])
    submission = episode.get("submission_attribution") or {}
    receipt_status = submission.get("status", "unavailable")
    requested_receipt = submission.get("receipt")
    matching_receipts = ([r for r in receipt_records
                          if type(r.get("receipt")) is int and r.get("receipt") == requested_receipt]
                         if type(requested_receipt) is int else [])
    receipt = None
    if submission.get("receipt_valid"):
        if type(requested_receipt) is not int:
            receipt_status = "invalid_receipt_id_type"
        elif len(matching_receipts) > 1:
            receipt_status = "ambiguous_receipt_id"
        elif len(matching_receipts) == 1:
            candidate = matching_receipts[0]
            from open_instruct.knowledge_work_v3 import dataset_fingerprint

            expected_digest = hashlib.sha256(json.dumps({
                "task_seed": task.seed,
                "dataset_sha256": dataset_fingerprint(task),
                "sequence": candidate["receipt"] - 1,
                "row_ids": sorted(candidate["row_ids"]),
                "operation": candidate["operation"],
                "result": candidate["result"],
            }, sort_keys=True).encode()).hexdigest()
            valid_record = (
                candidate["receipt"] == receipt_records.index(candidate) + 1
                and candidate.get("row_ids") == sorted(set(candidate.get("row_ids", [])))
                and candidate.get("row_multiplicity") == len(candidate.get("row_ids", []))
                and candidate.get("receipt_digest") == expected_digest
                and submission.get("receipt_digest") == expected_digest
            )
            if valid_record:
                receipt = candidate
            else:
                receipt_status = "invalid_receipt_record"
        else:
            receipt_status = "unknown_receipt_id"
    yhat = _decimal(episode.get("prediction"))
    timings = {"receipt_verification": 0.0, "residual_decomposition": 0.0}
    verification_started = time.perf_counter()
    receipt_valid = bool(receipt)
    timings["receipt_verification"] = time.perf_counter() - verification_started
    components = None
    selected = executed = False
    if receipt is not None and yhat is not None:
        decomposition_started = time.perf_counter()
        yc = _snapshot_answer(task, episode.get("collected_row_ids", []))
        consumed_ids = receipt["row_ids"]
        ys = _snapshot_answer(task, consumed_ids)
        if yc is not None and ys is not None:
            components = decompose(task.answer, yc, ys, yhat)
            selected = (relevant <= set(consumed_ids)
                        and len(consumed_ids) == len(set(consumed_ids)))
            executed = (receipt["operation"] == task.calculation
                        and Decimal(receipt["result"]) == yhat)
        timings["residual_decomposition"] = time.perf_counter() - decomposition_started
    ledgers = {
        "acquisition": required_coverage,
        "selection": float(selected and receipt_valid),
        "execution": float(executed and receipt_valid),
        "outcome": float(correct),
    }
    return {
        "verifiable": bool(receipt_valid and components is not None),
        "full_attribution_verifiable": bool(receipt_valid and components is not None),
        "correct": correct,
        "component_coverage": {
            "acquisition": required_coverage,
            "selection": float(selected and receipt_valid),
            "execution": float(executed and receipt_valid),
            "full_linkage": float(receipt_valid and components is not None),
        },
        "acquisition": acquisition,
        "timings_seconds": timings,
        "collected_row_ids": sorted(collected_ids),
        "consumed_row_ids": receipt["row_ids"] if receipt else [],
        "consumed_multiplicity": receipt["row_multiplicity"] if receipt else [],
        "receipt": receipt["receipt"] if receipt else None,
        "receipt_status": receipt_status,
        "components": {k: str(v) for k, v in components.items()} if components else None,
        "ledgers": ledgers,
    }


def action_returns(episode, attribution, arm):
    rewards = [0.0] * len(episode["turns"])
    ledgers = attribution["ledgers"]
    if arm == "cdpo":
        if ledgers["acquisition"]:
            for item in attribution.get("acquisition", {}).get("credited_turns", []):
                index = item["turn_index"]
                if index < len(rewards):
                    rewards[index] += PROCESS_WEIGHTS["acquisition"] * item["coverage_increment"]
        if attribution.get("verifiable"):
            receipt_id = attribution.get("receipt")
            for component in ("selection", "execution"):
                if ledgers[component]:
                    turn_index = len(rewards) - 1
                    if component == "selection":
                        turn_index = next((i for i, turn in enumerate(episode["turns"])
                                           if receipt_id and f"receipt:{receipt_id}" in turn["observation"]),
                                          turn_index)
                    rewards[turn_index] += PROCESS_WEIGHTS[component] * ledgers[component]
    if rewards:
        rewards[-1] += float(attribution["correct"])
    return returns(rewards)

def validate_episode_fixtures():
    from open_instruct.knowledge_work_v3 import make_task
    base = validate_fixtures()
    from open_instruct import knowledge_work_v3 as kw
    train_fingerprints = {kw.dataset_fingerprint(make_task(seed)) for seed in SMALL_STAGE1.train_seeds}
    heldout_fingerprints = {kw.dataset_fingerprint(make_task(seed)) for seed in SMALL_STAGE1.heldout_seeds}
    base["checks"]["small_prompt_cohorts_disjoint"] = (
        len(train_fingerprints) == len(SMALL_STAGE1.train_seeds)
        and len(heldout_fingerprints) == len(SMALL_STAGE1.heldout_seeds)
        and train_fingerprints.isdisjoint(heldout_fingerprints)
    )
    task = make_task(TRAINING_SEEDS[0])
    env = kw.make_cdpo_env(task)
    _, _, _, info = env.step(json.dumps({"tool": "retrieve", "arguments": {"filters": []}}))
    calculation_observation, _, _, _ = env.step(json.dumps({"tool": "calculate", "arguments": task.calculation}))
    receipt = env.last_calculation_receipt
    _, reward, done, _ = env.step(json.dumps({"tool": "submit", "arguments": {
        "answer": str(env.calculation_receipts[receipt]["result_value"]), "receipt": receipt}}))
    base["checks"]["receipt_linkage"] = bool(
        receipt and env.submission_attribution and env.submission_attribution.get("status") == "linked" and done
    )
    bare = kw.make_cdpo_env(task)
    _, _, _, _ = bare.step(json.dumps({"tool": "submit", "arguments": {"answer": str(task.answer)}}))
    base["checks"]["bare_binary_correctness"] = (
        bare.reward == 10 and bare.submission_attribution == {
            "status": "missing_receipt", "receipt_valid": False
        }
    )
    invalid = kw.make_cdpo_env(task)
    _, _, _, _ = invalid.step(json.dumps({"tool": "submit", "arguments": {
        "answer": str(task.answer), "receipt": "invalid"}}))
    unsupported = attribute_episode(task, {
        "calculation_receipts": [], "submission_attribution": invalid.submission_attribution,
        "reward": invalid.reward, "prediction": str(task.answer),
    })
    base["checks"]["invalid_receipt_binary_correctness"] = (
        invalid.done and invalid.reward == 10
        and invalid.submission_attribution == {
            "status": "invalid_receipt_id_type", "receipt_valid": False
        }
        and not unsupported["verifiable"]
        and unsupported["ledgers"]["selection"] == unsupported["ledgers"]["execution"] == 0
    )
    base["checks"]["row_multiplicity"] = env.calculation_receipts[receipt]["row_multiplicity"] == len(task.rows)
    base["checks"]["operation_semantics"] = env.calculation_receipts[receipt]["operation"] == task.calculation
    base["checks"]["compact_integer_receipt"] = (
        type(receipt) is int and receipt == 1
        and f"[receipt:{receipt}]" in calculation_observation
        and len(str(receipt)) <= 3
    )
    ambiguous = kw.make_cdpo_env(task)
    ambiguous.step(json.dumps({"tool": "calculate", "arguments": task.calculation}))
    first_id = ambiguous.last_calculation_receipt
    ambiguous.step(json.dumps({"tool": "calculate", "arguments": task.calculation}))
    second_id = ambiguous.last_calculation_receipt
    same_result = (ambiguous.calculation_receipts[first_id]["result_value"]
                   == ambiguous.calculation_receipts[second_id]["result_value"])
    ambiguous.step(json.dumps({"tool": "submit", "arguments": {
        "answer": str(ambiguous.calculation_receipts[second_id]["result_value"]), "receipt": second_id
    }}))
    base["checks"]["ambiguous_equal_results_use_explicit_id"] = (
        first_id != second_id and same_result
        and ambiguous.submission_attribution.get("receipt") == second_id
    )
    isolated = kw.make_cdpo_env(task)
    isolated.step(json.dumps({"tool": "submit", "arguments": {"answer": str(task.answer), "receipt": 1}}))
    base["checks"]["receipt_ids_are_episode_local"] = (
        isolated.submission_attribution == {"status": "unknown_receipt_id", "receipt_valid": False}
        and isolated.reward == 10
    )
    components = decompose(Decimal(0), Decimal(100), Decimal(0), Decimal(0))
    base["checks"]["cancellation_keeps_signed_components"] = (
        components["acquisition"] == Decimal(-100) and components["selection"] == Decimal(100)
        and components["total"] == Decimal(0))
    redundant = kw.make_cdpo_env(task)
    redundant.step(json.dumps({"tool": "retrieve", "arguments": {"filters": []}}))
    redundant.step(json.dumps({"tool": "retrieve", "arguments": {"filters": []}}))
    base["checks"]["redundant_retrieval_is_idempotent"] = (
        len(redundant.seen_required_row_ids) == len(task.relevant_ids))
    if not all(base["checks"].values()):
        raise RuntimeError(f"CDPO end-to-end fixtures failed closed: {base['checks']}")
    return base


def _load_history(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _episode_compute_counts(episode: dict[str, Any]) -> dict[str, int]:
    """Count token-level forwards and input-token positions from saved IDs."""
    sampled = 0
    forward_input_tokens = 0
    for turn in episode["turns"]:
        prefix_length = len(turn["prefix"])
        response_length = len(turn["sample"])
        sampled += response_length
        forward_input_tokens += sum(prefix_length + index for index in range(response_length))
    return {"sampled_actor_tokens": sampled, "forward_calls_per_scoring_sweep": sampled,
            "model_processed_tokens_per_scoring_sweep": forward_input_tokens}


def _evaluation_compute_counts(evaluation: dict[str, Any]) -> dict[str, int]:
    episodes = evaluation.get("episodes", [])
    counts = [_episode_compute_counts(episode) for episode in episodes]
    sampled = sum(row["sampled_actor_tokens"] for row in counts)
    per_sweep = sum(row["model_processed_tokens_per_scoring_sweep"] for row in counts)
    # Evaluation performs the actor-generation sweep and rollout parity scoring.
    return {"rollouts": len(episodes), "sampled_actor_tokens": sampled,
            "forward_calls": 2 * sampled, "model_processed_tokens": 2 * per_sweep}


def _normalize_evaluation_record(record: dict[str, Any]) -> dict[str, Any]:
    """Derive countable work from stored episodes; leave absent timings unknown."""
    record.setdefault("evaluation_compute", _evaluation_compute_counts(record.get("heldout") or {}))
    record.setdefault("model_initialization_seconds", None)
    record.setdefault("evaluation_seconds", None)
    record.setdefault("peak_gpu_memory_bytes", {"allocated": None, "reserved": None})
    if "telemetry_status" not in record:
        record["telemetry_status"] = "complete" if record["evaluation_seconds"] is not None else "legacy_partial"
    return record


def _aggregate_training_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    timing_names = sorted({name for record in records for name in record.get("timings_seconds", {})})
    work_names = sorted({name for record in records for name in record.get("model_work", {})})
    expected_phases = ("rollout_generation", "learner_forward", "backward",
                       "optimizer_including_gradient_clip", "receipt_verification",
                       "residual_decomposition", "credit_assignment")
    return {
        "rollouts": len(records),
        "sampled_actor_tokens": sum(int(record.get("sampled_actor_tokens", 0)) for record in records),
        "timings_seconds": {
            name: sum(float(record.get("timings_seconds", {}).get(name, 0.0)) for record in records)
            for name in timing_names
        },
        "model_work": {
            name: sum(int(record.get("model_work", {}).get(name, 0)) for record in records)
            for name in work_names
        },
        "peak_gpu_memory_bytes": {
            "allocated": max((int(record.get("peak_gpu_memory_bytes", {}).get("allocated", 0))
                              for record in records if record.get("peak_gpu_memory_bytes")), default=None),
            "reserved": max((int(record.get("peak_gpu_memory_bytes", {}).get("reserved", 0))
                             for record in records if record.get("peak_gpu_memory_bytes")), default=None),
        },
        "telemetry_coverage": {
            phase: sum(phase in record.get("timings_seconds", {}) for record in records)
            for phase in expected_phases
        },
        "memory_telemetry_exposures": sum("peak_gpu_memory_bytes" in record for record in records),
    }


def _cuda_synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _peak_memory_bytes() -> dict[str, int]:
    return {"allocated": int(torch.cuda.max_memory_allocated()),
            "reserved": int(torch.cuda.max_memory_reserved())}


def run_shared_initial_evaluation(output: Path, config: Stage1Config, seed: int = 0,
                                 *, keep_model: bool = False):
    """Evaluate the common SFT initialization once, before either arm updates."""
    from open_instruct import knowledge_work_v3 as kw
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / f"{config.name}-shared-initial-eval-seed{seed}.json"
    if result_path.exists():
        result = _normalize_evaluation_record(json.loads(result_path.read_text()))
        errors = initial_evaluation_errors(result, config, seed)
        if errors:
            raise RuntimeError("; ".join(errors))
        if not keep_model:
            return result
        load_started = time.monotonic()
        model, tokenizer = kw._load_policy(torch.device("cuda"), lora_seed=kw.LORA_INITIALIZATION_SEED)
        _cuda_synchronize()
        return result, model, tokenizer, time.monotonic() - load_started
    torch.cuda.reset_peak_memory_stats()
    initialization_started = time.monotonic()
    model, tokenizer = kw._load_policy(torch.device("cuda"), lora_seed=kw.LORA_INITIALIZATION_SEED)
    _cuda_synchronize()
    initialization_seconds = time.monotonic() - initialization_started
    evaluation_started = time.monotonic()
    evaluation = kw.evaluate_policy(
        model, tokenizer, config.heldout_seeds, seed_offset=20_261_208 + seed * 100_000,
        env_factory=kw.make_cdpo_env, prompt=kw.CDPO_PROMPT,
    )
    _cuda_synchronize()
    evaluation_seconds = time.monotonic() - evaluation_started
    initial_memory = _peak_memory_bytes()
    elapsed = initialization_seconds + evaluation_seconds
    evaluation_counts = _evaluation_compute_counts(evaluation)
    result = {"pass": 0, "heldout_accuracy": evaluation["accuracy"], "heldout": evaluation,
              "model_initialization_seconds": initialization_seconds,
              "evaluation_seconds": evaluation_seconds,
              "evaluation_compute": evaluation_counts,
              "actor_interface_sha256": _actor_interface_sha256(kw),
              "peak_gpu_memory_bytes": initial_memory,
              "elapsed_seconds": elapsed, "compute_cost_usd": elapsed * modal_compute_rate(kw),
              "telemetry_status": "complete",
              "shared_by_arms": True}
    _annotate_evaluation_attribution(result, config)
    kw.atomic_write_json(result_path, result)
    errors = initial_evaluation_errors(result, config, seed)
    if errors:
        raise RuntimeError("Shared initialization feasibility screen failed: " + "; ".join(errors))
    if keep_model:
        return result, model, tokenizer, 0.0
    del model
    torch.cuda.empty_cache()
    return result


def _actor_interface_sha256(kw) -> str:
    interface = f"{kw.RECEIPT_INTERFACE_VERSION}\n{kw.CDPO_PROMPT}"
    return hashlib.sha256(interface.encode()).hexdigest()


def _annotate_evaluation_attribution(result: dict[str, Any], config: Stage1Config) -> None:
    from open_instruct.knowledge_work_v3 import make_task

    episodes = result.get("heldout", {}).get("episodes", [])
    for episode in episodes:
        episode["cdpo_attribution"] = attribute_episode(make_task(episode["task_seed"]), episode)
    count = sum(bool(ep["cdpo_attribution"].get("full_attribution_verifiable")) for ep in episodes)
    result["full_attribution_screen"] = {
        "eligible": len(episodes) == len(config.heldout_seeds)
                    and count >= MIN_INITIAL_FULL_ATTRIBUTION,
        "fully_attributable_episodes": count,
        "required_episodes": MIN_INITIAL_FULL_ATTRIBUTION,
        "episodes": len(episodes),
    }


def _verified_full_attribution_count(episodes: list[dict[str, Any]]) -> int:
    from open_instruct.knowledge_work_v3 import make_task

    return sum(
        bool(attribute_episode(make_task(episode["task_seed"]), episode)["full_attribution_verifiable"])
        for episode in episodes
    )


def run_arm(output: Path, arm: str, seed: int, config: Stage1Config = FULL_STAGE1,
            *, stop_after_exposures: int | None = None, initial_eval: dict[str, Any] | None = None,
            model_bundle=None, preload_seconds: float = 0.0):
    from open_instruct import knowledge_work_v3 as kw
    if arm not in {"cdpo", "reinforce"}:
        raise ValueError(arm)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    model_initialization_seconds = preload_seconds
    if model_bundle is None:
        model_load_started = time.monotonic()
        model, tokenizer = kw._load_policy(torch.device("cuda"), lora_seed=kw.LORA_INITIALIZATION_SEED)
        _cuda_synchronize()
        model_initialization_seconds += time.monotonic() - model_load_started
    else:
        model, tokenizer = model_bundle
    arm_initialization_peak = _peak_memory_bytes()
    adapter_hash = kw._adapter_fingerprint(kw._adapter_state(model))
    initialization_manifest = output / f"{config.name}-paired-initialization-seed{seed}.json"
    expected_initialization = {
        "config": config.name,
        "seed": seed,
        "model_revision": kw.MODEL_REVISION,
        "adapter_hash_initial": adapter_hash,
        "reward_semantics": REWARD_SEMANTICS,
    }
    if initialization_manifest.exists():
        if json.loads(initialization_manifest.read_text()) != expected_initialization:
            raise RuntimeError("CDPO and REINFORCE must use the same fresh pinned initialization")
    else:
        kw.atomic_write_json(initialization_manifest, expected_initialization)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], **kw.ADAMW_CONFIG)
    history_path = output / f"{config.name}-{arm}-seed{seed}.jsonl"
    trajectory_path = output / f"{config.name}-{arm}-seed{seed}-trajectories.jsonl"
    checkpoint = output / f"{config.name}-{arm}-seed{seed}.pt"
    history = _load_history(history_path)
    trajectory_records = _load_history(trajectory_path)
    for index, record in enumerate(history):
        if "model_work" in record or index >= len(trajectory_records):
            continue
        episode = trajectory_records[index].get("episode")
        if episode is None:
            continue
        counts = _episode_compute_counts(episode)
        calls = counts["forward_calls_per_scoring_sweep"]
        processed = counts["model_processed_tokens_per_scoring_sweep"]
        record["sampled_actor_tokens"] = counts["sampled_actor_tokens"]
        record["model_work"] = {
            "generation_forward_calls": calls,
            "rollout_parity_forward_calls": calls,
            "learner_forward_calls": calls,
            "backward_passes": 1,
            "optimizer_steps": 1,
            "total_forward_calls": 3 * calls,
            "generation_model_processed_tokens": processed,
            "rollout_parity_model_processed_tokens": processed,
            "learner_model_processed_tokens": processed,
            "total_model_processed_tokens": 3 * processed,
        }
        record["timings_seconds"] = {}
        record["telemetry_status"] = "counts_reconstructed_from_trajectory; phase_timings_unavailable"
    if (history or trajectory_records) and not checkpoint.exists():
        raise RuntimeError("Persisted exposures have no matching checkpoint")
    prior_correct = sum(int(row["correct"]) for row in history)
    prior_elapsed = preload_seconds
    curves = []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state.get("reward_semantics") != REWARD_SEMANTICS:
            raise RuntimeError("Checkpoint uses incompatible reward semantics")
        if state["arm"] != arm or state["seed"] != seed or state["config"] != config.name:
            raise RuntimeError("Refusing to resume a checkpoint from another CDPO protocol")
        if state["adapter_hash_initial"] != adapter_hash:
            raise RuntimeError("Checkpoint initialization differs from the pinned adapter")
        kw._load_adapter_state(model, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        if (state["exposure"] != len(history) or len(trajectory_records) != len(history)
                or state["baseline_count"] != len(history)
                or state["baseline_prior_correct"] != prior_correct):
            raise RuntimeError("Checkpoint and persisted rollout history disagree")
        prior_correct = int(state["baseline_prior_correct"])
        adapter_hash = state["adapter_hash_initial"]
        prior_elapsed += float(state.get("cumulative_seconds", 0.0))
        model_initialization_seconds += float(state.get("model_initialization_seconds", 0.0))
        previous_peak = state.get("model_initialization_peak_memory_bytes", {})
        arm_initialization_peak = {
            key: max(arm_initialization_peak[key], int(previous_peak.get(key, 0)))
            for key in ("allocated", "reserved")
        }

    if initial_eval is None:
        raise RuntimeError("A separately authorized shared initialization evaluation is required")
    errors = initial_evaluation_errors(initial_eval, config, seed)
    if errors:
        raise RuntimeError("; ".join(errors))
    curves.append({"pass": 0, "heldout_accuracy": initial_eval["heldout_accuracy"],
                   "heldout_gain": 0.0, "training_tokens": 0, "training_rollouts": 0,
                   "heldout_gain_per_training_token": None, "heldout_gain_per_rollout": None,
                   "shared_initial_evaluation": True})
    for completed_pass in range(1, config.passes + 1):
        existing_eval_path = output / f"{config.name}-{arm}-seed{seed}-eval-pass{completed_pass}.json"
        if existing_eval_path.exists():
            saved = json.loads(existing_eval_path.read_text())
            curves.append({k: saved[k] for k in ("pass", "heldout_accuracy", "heldout_gain", "training_tokens",
                                                  "training_rollouts", "heldout_gain_per_training_token",
                                                  "heldout_gain_per_rollout")})

    def evaluate_pass(completed_passes):
        torch.cuda.reset_peak_memory_stats()
        eval_started = time.monotonic()
        pass_eval_path = output / f"{config.name}-{arm}-seed{seed}-eval-pass{completed_passes}.json"
        evaluation = kw.evaluate_policy(
            model, tokenizer, config.heldout_seeds, seed_offset=20_261_208 + seed * 100_000,
            env_factory=kw.make_cdpo_env, prompt=kw.CDPO_PROMPT,
        )
        _cuda_synchronize()
        accuracy = evaluation["accuracy"]
        gain = accuracy - initial_eval["heldout_accuracy"]
        tokens = sum(row["tokens"] for row in history)
        elapsed_eval = time.monotonic() - eval_started
        current_eval_compute = _evaluation_compute_counts(evaluation)
        current_eval_memory = _peak_memory_bytes()
        cumulative_eval_compute = dict(initial_eval["evaluation_compute"])
        evaluation_timing_complete = initial_eval["evaluation_seconds"] is not None
        cumulative_eval_seconds = (float(initial_eval["evaluation_seconds"])
                                   if evaluation_timing_complete else 0.0)
        prior_eval_memory = [initial_eval["peak_gpu_memory_bytes"]]
        for previous_pass in range(1, completed_passes):
            prior_path = output / f"{config.name}-{arm}-seed{seed}-eval-pass{previous_pass}.json"
            previous = _normalize_evaluation_record(json.loads(prior_path.read_text()))
            kw.atomic_write_json(prior_path, previous)
            previous_compute = previous["evaluation_compute"]
            for key in ("rollouts", "sampled_actor_tokens", "forward_calls", "model_processed_tokens"):
                cumulative_eval_compute[key] += previous_compute[key]
            if previous["evaluation_seconds"] is None:
                evaluation_timing_complete = False
            else:
                cumulative_eval_seconds += previous["evaluation_seconds"]
            prior_eval_memory.append(previous["peak_gpu_memory_bytes"])
        for key in ("rollouts", "sampled_actor_tokens", "forward_calls", "model_processed_tokens"):
            cumulative_eval_compute[key] += current_eval_compute[key]
        cumulative_eval_seconds += elapsed_eval
        common_initial_seconds = float(initial_eval.get("elapsed_seconds") or 0.0)
        training_metrics = _aggregate_training_metrics(history)
        model_work = training_metrics["model_work"]
        training_processed_tokens = sum(model_work.get(key, 0) for key in (
            "generation_model_processed_tokens", "rollout_parity_model_processed_tokens",
            "learner_model_processed_tokens"))
        training_forward_calls = sum(model_work.get(key, 0) for key in (
            "generation_forward_calls", "rollout_parity_forward_calls", "learner_forward_calls"))
        arm_runtime_seconds = prior_elapsed + time.monotonic() - started
        memory_rows = prior_eval_memory + [current_eval_memory, training_metrics["peak_gpu_memory_bytes"],
                                           arm_initialization_peak]
        cumulative_memory = {
            key: max((int(row[key]) for row in memory_rows if row.get(key) is not None), default=None)
            for key in ("allocated", "reserved")
        }
        resource_metrics = {
            "model_initialization_seconds_shared": initial_eval["model_initialization_seconds"],
            "model_initialization_seconds_arm": model_initialization_seconds,
            "evaluation_seconds_shared_initial": initial_eval["evaluation_seconds"],
            "evaluation_seconds_arm_cumulative": cumulative_eval_seconds
                if evaluation_timing_complete else None,
            "evaluation_timing_coverage": "complete" if evaluation_timing_complete else "partial_legacy_artifacts",
            "training_phase_timings_seconds": training_metrics["timings_seconds"],
            "training_model_work": model_work,
            "training_sampled_actor_tokens": training_metrics["sampled_actor_tokens"],
            "evaluation_sampled_actor_tokens_cumulative": cumulative_eval_compute["sampled_actor_tokens"],
            "total_sampled_actor_tokens_cumulative": training_metrics["sampled_actor_tokens"]
                + cumulative_eval_compute["sampled_actor_tokens"],
            "training_model_processed_tokens": training_processed_tokens,
            "evaluation_model_processed_tokens_cumulative": cumulative_eval_compute["model_processed_tokens"],
            "total_model_processed_tokens_cumulative": training_processed_tokens
                + cumulative_eval_compute["model_processed_tokens"],
            "forward_pass_counts": {
                "training_generation": model_work.get("generation_forward_calls", 0),
                "training_rollout_parity": model_work.get("rollout_parity_forward_calls", 0),
                "training_learner": model_work.get("learner_forward_calls", 0),
                "evaluation_generation_and_parity": cumulative_eval_compute["forward_calls"],
                "total": training_forward_calls + cumulative_eval_compute["forward_calls"],
            },
            "forward_count_definition":
                "Generation and parity use one call per token. The learner uses one call per scored turn.",
            "model_processed_token_definition":
                "Sum of input sequence positions across uncached calls, including repeated prefix positions.",
            "backward_pass_count": model_work.get("backward_passes", 0),
            "optimizer_step_count": model_work.get("optimizer_steps", 0),
            "peak_gpu_memory_bytes": cumulative_memory,
            "cumulative_runtime_seconds_including_shared_initialization":
                common_initial_seconds + arm_runtime_seconds,
            "cumulative_compute_cost_usd_including_shared_initialization":
                (common_initial_seconds + arm_runtime_seconds) * modal_compute_rate(kw),
            "infrastructure_overhead": "recorded separately in modal-runtime-ledger.jsonl",
        }
        point = {
            "pass": completed_passes, "heldout_accuracy": accuracy, "heldout_gain": gain,
            "training_tokens": tokens, "training_rollouts": len(history),
            "heldout_gain_per_training_token": gain / tokens if tokens else None,
            "heldout_gain_per_rollout": gain / len(history) if history else None,
            "heldout": evaluation, "elapsed_seconds": elapsed_eval,
            "evaluation_compute": current_eval_compute,
            "telemetry_status": "complete",
            "peak_gpu_memory_bytes": current_eval_memory,
            "cumulative_metrics": resource_metrics,
        }
        kw.atomic_write_json(pass_eval_path, {**point, "compute_cost_usd": elapsed_eval * modal_compute_rate(kw)})
        return evaluation, point

    target_exposures = config.exposures_per_arm
    if stop_after_exposures is not None:
        target_exposures = min(target_exposures, max(len(history), stop_after_exposures))
    if len(history) > target_exposures:
        raise RuntimeError("Persisted exposures exceed requested protocol target")
    if history and len(history) % len(config.train_seeds) == 0:
        completed_pass = len(history) // len(config.train_seeds)
        path = output / f"{config.name}-{arm}-seed{seed}-eval-pass{completed_pass}.json"
        if not path.exists():
            _, point = evaluate_pass(completed_pass)
            curves.append({key: value for key, value in point.items() if key != "heldout"})
    for exposure in range(len(history), target_exposures):
        prompt_seed = config.train_seeds[exposure % len(config.train_seeds)]
        task_seed = prompt_seed + seed * 1_000_000
        task = kw.make_task(task_seed)
        torch.cuda.reset_peak_memory_stats()
        rollout_started = time.monotonic()
        # The attempt index is local to this task, including after checkpoint resume.
        pass_index = exposure // len(config.train_seeds)
        episode = kw.rollout(model, tokenizer, task, seed=kw.attempt_seed(task_seed, pass_index),
                             env_factory=kw.make_cdpo_env, prompt=kw.CDPO_PROMPT, profile_timing=True)
        _cuda_synchronize()
        rollout_seconds = time.monotonic() - rollout_started
        attribution = attribute_episode(task, episode)
        credit_started = time.perf_counter()
        turn_returns = action_returns(episode, attribution, arm)
        credit_assignment_seconds = time.perf_counter() - credit_started
        episode["cdpo_attribution"] = attribution
        episode["training_arm"] = arm
        episode["training_seed"] = seed
        episode["exposure"] = exposure
        episode["actor_interface_sha256"] = _actor_interface_sha256(kw)
        integrity_started = time.perf_counter()
        kw._require_episode_parity(episode)
        episode_integrity_seconds = time.perf_counter() - integrity_started
        token_count = sum(len(turn["sample"]) for turn in episode["turns"])
        if token_count <= 0:
            raise RuntimeError("Empty actor response")
        # One trajectory per update. Use only terminal outcomes of completed
        # batches, with zero initialization and an undiscounted running mean.
        baseline_value = prior_correct / exposure if exposure else 0.0
        # Rebuild terms with the prior-batch baseline, never using this rollout's
        # reward to baseline its own gradient.
        zero_grad_started = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        zero_grad_seconds = time.monotonic() - zero_grad_started
        # One prompt exposure per optimizer batch, so no additional averaging applies.
        loss, learner_forward_seconds, backward_seconds, learner_calls, learner_tokens = (
            _backward_trajectory(model, episode["turns"], turn_returns, baseline_value, kw.TEMPERATURE)
        )
        optimizer_started = time.monotonic()
        grad_norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        if not torch.isfinite(grad_norm):
            raise RuntimeError("Nonfinite CDPO Stage 1 gradient")
        optimizer.step()
        _cuda_synchronize()
        optimizer_seconds = time.monotonic() - optimizer_started
        peak_memory = _peak_memory_bytes()
        prior_correct += int(attribution["correct"])
        compute_counts = _episode_compute_counts(episode)
        timing_record = {
            "rollout_generation": episode.get("profiling", {}).get("generation_seconds", 0.0),
            "rollout_parity_scoring": episode.get("profiling", {}).get("parity_scoring_seconds", 0.0),
            "environment_step": episode.get("profiling", {}).get("environment_step_seconds", 0.0),
            "rollout_total": rollout_seconds,
            "receipt_verification": attribution.get("timings_seconds", {}).get("receipt_verification", 0.0),
            "residual_decomposition": attribution.get("timings_seconds", {}).get("residual_decomposition", 0.0),
            "credit_assignment": credit_assignment_seconds,
            "episode_integrity_verification": episode_integrity_seconds,
            "learner_forward": learner_forward_seconds,
            "backward": backward_seconds,
            "gradient_zeroing": zero_grad_seconds,
            "optimizer_including_gradient_clip": optimizer_seconds,
        }
        model_work = {
            "generation_forward_calls": compute_counts["forward_calls_per_scoring_sweep"],
            "rollout_parity_forward_calls": compute_counts["forward_calls_per_scoring_sweep"],
            "learner_forward_calls": learner_calls,
            "backward_passes": learner_calls,
            "optimizer_steps": 1,
            "generation_model_processed_tokens": compute_counts["model_processed_tokens_per_scoring_sweep"],
            "rollout_parity_model_processed_tokens": compute_counts["model_processed_tokens_per_scoring_sweep"],
            "learner_model_processed_tokens": learner_tokens,
            "total_forward_calls": 2 * compute_counts["forward_calls_per_scoring_sweep"] + learner_calls,
            "total_model_processed_tokens": 2 * compute_counts["model_processed_tokens_per_scoring_sweep"] + learner_tokens,
        }
        record = {"arm": arm, "seed": seed, "exposure": exposure,
                  "prompt_seed": prompt_seed, "task_seed": task_seed,
                  "correct": attribution["correct"], "verifiable": attribution["verifiable"],
                  "tokens": token_count, "loss": float(loss.detach()), "baseline": baseline_value,
                  "gradient_norm": float(grad_norm), "wall_seconds": time.monotonic()-started,
                  "sampled_actor_tokens": compute_counts["sampled_actor_tokens"],
                  "timings_seconds": timing_record, "model_work": model_work,
                  "peak_gpu_memory_bytes": peak_memory,
                  "telemetry_status": "complete",
                  "attribution": attribution}
        history.append(record)
        checkpoint_tmp = checkpoint.with_name(checkpoint.name + ".tmp")
        torch.save({"arm": arm, "seed": seed, "exposure": exposure + 1,
                    "reward_semantics": REWARD_SEMANTICS,
                    "config": config.name,
                    "adapter_hash_initial": adapter_hash,
                    "adapter": kw._adapter_state(model), "optimizer": optimizer.state_dict(),
                    "baseline_prior_correct": prior_correct, "baseline_count": exposure + 1,
                    "model_initialization_seconds": model_initialization_seconds,
                    "model_initialization_peak_memory_bytes": arm_initialization_peak,
                    "cumulative_seconds": prior_elapsed + time.monotonic() - started}, checkpoint_tmp)
        checkpoint_tmp.replace(checkpoint)
        with history_path.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        with (output / f"{config.name}-{arm}-seed{seed}-trajectories.jsonl").open("a") as stream:
            stream.write(json.dumps({"episode": episode, "returns": turn_returns}) + "\n")
        completed_pass = (exposure + 1) // len(config.train_seeds)
        if (exposure + 1) % len(config.train_seeds) == 0:
            evaluation, point = evaluate_pass(completed_pass)
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            state["cumulative_seconds"] = prior_elapsed + time.monotonic() - started
            checkpoint_tmp = checkpoint.with_name(checkpoint.name + ".tmp")
            torch.save(state, checkpoint_tmp)
            checkpoint_tmp.replace(checkpoint)
            curves.append({k: point[k] for k in ("pass", "heldout_accuracy", "heldout_gain", "training_tokens",
                                                   "training_rollouts", "heldout_gain_per_training_token",
                                                   "heldout_gain_per_rollout")})
        # The GPU preflight stops only at an exposure boundary; its real update
        # and saved state are resumed by the full run and count toward 64.
    if target_exposures % len(config.train_seeds) != 0:
        last_eval = initial_eval
    elif target_exposures == 0:
        last_eval = initial_eval
    else:
        last_eval = json.loads((output / f"{config.name}-{arm}-seed{seed}-eval-pass{target_exposures // len(config.train_seeds)}.json").read_text())
    training_metrics = _aggregate_training_metrics(history)
    result = {"arm": arm, "seed": seed, "config": config.name,
              "heldout_accuracy": last_eval["heldout_accuracy"],
              "heldout": last_eval.get("heldout"), "training_tokens": sum(r["tokens"] for r in history),
              "training_rollouts": len(history), "elapsed_seconds": prior_elapsed + time.monotonic()-started,
              "mean_accuracy_per_rollout": sum(r["correct"] for r in history)/len(history),
              "learning_curve": curves,
              "attribution_coverage": sum(bool(r["verifiable"]) for r in history) / len(history) if history else 0.0,
              "training_metrics": training_metrics,
              "model_initialization_seconds_arm": model_initialization_seconds,
              "model_initialization_peak_gpu_memory_bytes": arm_initialization_peak,
              "shared_initialization_seconds": initial_eval.get("model_initialization_seconds"),
              "shared_initial_evaluation_seconds": initial_eval.get("evaluation_seconds"),
              "accuracy_checkpoint_metrics": last_eval.get("cumulative_metrics"),
              "heldout_gain_per_training_token": last_eval.get("heldout_gain_per_training_token"),
              "heldout_gain_per_rollout": last_eval.get("heldout_gain_per_rollout"),
              "compute_cost_usd": (prior_elapsed + time.monotonic()-started) * modal_compute_rate(kw)}
    kw.atomic_write_json(output / f"{config.name}-{arm}-seed{seed}-final.json", result)
    del model
    torch.cuda.empty_cache()
    return result


def paired_analysis(results):
    pairs = []
    task_differences = {task: [] for task in HELDOUT_SEEDS}
    for seed in (0, 1):
        d = next(r for r in results if r["arm"] == "cdpo" and r["seed"] == seed)
        b = next(r for r in results if r["arm"] == "reinforce" and r["seed"] == seed)
        pairs.append(d["heldout_accuracy"] - b["heldout_accuracy"])
        d_eps = d["heldout"].get("episodes", [])
        b_eps = b["heldout"].get("episodes", [])
        b_by_seed = {e["task_seed"]: e["reward"] == 10 for e in b_eps}
        d_by_seed = {e["task_seed"]: e["reward"] == 10 for e in d_eps}
        if set(d_by_seed) != set(task_differences) or set(b_by_seed) != set(task_differences):
            raise RuntimeError("Held-out task outcomes must match the frozen cohort")
        for task in task_differences:
            task_differences[task].append(d_by_seed[task] - b_by_seed[task])
    mean_gain = sum(pairs) / len(pairs)
    paired_tasks = [sum(values) / len(values) for values in task_differences.values()]
    rng = random.Random(20_261_209)
    bootstrap = sorted(sum(rng.choice(paired_tasks) for _ in paired_tasks) / len(paired_tasks)
                       for _ in range(10_000))
    lower = bootstrap[499]
    upper = bootstrap[9499]
    passed = (mean_gain >= ADVANCEMENT["minimum_accuracy_gain"] and all(x > 0 for x in pairs) and
              lower > 0 and
              all(next(r for r in results if r["arm"] == "cdpo" and r["seed"] == s)["heldout_gain_per_training_token"] >
                  next(r for r in results if r["arm"] == "reinforce" and r["seed"] == s)["heldout_gain_per_training_token"]
                  for s in (0, 1)))
    return {"paired_accuracy_gains": pairs, "mean_gain": mean_gain,
            "task_paired_bootstrap_90_interval": [lower, upper],
            "advancement_pass": passed, "frozen_gates": ADVANCEMENT}


def small_feasibility_analysis(results, initial_eval, output: Path):
    cdpo = next(r for r in results if r["arm"] == "cdpo")
    reinforce = next(r for r in results if r["arm"] == "reinforce")
    difference = cdpo["heldout_accuracy"] - reinforce["heldout_accuracy"]
    cdpo_gain_per_token = cdpo["heldout_gain_per_training_token"]
    reinforce_gain_per_token = reinforce["heldout_gain_per_training_token"]
    criteria = {
        "cdpo_accuracy_at_least_one_task_above_reinforce":
            difference >= SMALL_STAGE1.feasibility_gate["minimum_absolute_accuracy_gain"],
        "cdpo_gain_per_token_exceeds_reinforce":
            cdpo_gain_per_token is not None and reinforce_gain_per_token is not None
            and cdpo_gain_per_token > reinforce_gain_per_token,
        "cdpo_gain_per_token_is_nonnegative":
            cdpo_gain_per_token is not None and cdpo_gain_per_token >= 0.0,
        "cdpo_attribution_coverage_at_least_75_percent":
            cdpo["attribution_coverage"] >= SMALL_STAGE1.feasibility_gate["minimum_attribution_coverage"],
        "all_expected_rollouts_present":
            cdpo["training_rollouts"] == reinforce["training_rollouts"] == SMALL_STAGE1.exposures_per_arm,
    }
    from open_instruct import knowledge_work_v3 as kw
    actual_eval_rollouts = len(initial_eval["heldout"].get("episodes", []))
    for result_row in results:
        for completed_pass in range(1, SMALL_STAGE1.passes + 1):
            eval_path = output / (f"{SMALL_STAGE1.name}-{result_row['arm']}-seed{result_row['seed']}"
                                  f"-eval-pass{completed_pass}.json")
            if eval_path.exists():
                eval_payload = json.loads(eval_path.read_text())
                actual_eval_rollouts += len(eval_payload["heldout"].get("episodes", []))
    initial_eval_rollouts = len(initial_eval["heldout"].get("episodes", []))
    post_pass_eval_rollouts = actual_eval_rollouts - initial_eval_rollouts
    expected_eval_rollouts = SMALL_STAGE1.evaluation_rollouts_total
    expected_post_pass_rollouts = (
        len(SMALL_STAGE1.heldout_seeds) * 2 * SMALL_STAGE1.passes * len(SMALL_STAGE1.paired_seeds)
    )
    criteria["shared_initial_evaluation_present_once"] = (
        initial_eval_rollouts == len(SMALL_STAGE1.heldout_seeds)
    )
    criteria["all_post_pass_evaluations_present"] = post_pass_eval_rollouts == expected_post_pass_rollouts
    criteria["all_expected_evaluations_present"] = actual_eval_rollouts == expected_eval_rollouts
    initial_seconds = float(initial_eval["elapsed_seconds"])
    total_seconds = initial_seconds + cdpo["elapsed_seconds"] + reinforce["elapsed_seconds"]
    total_compute_cost = initial_eval["compute_cost_usd"] + cdpo["compute_cost_usd"] + reinforce["compute_cost_usd"]
    result = {
        "protocol": SMALL_STAGE1.name,
        "interpretation": "exploratory feasibility only; one paired seed and 16 held-out tasks do not support statistical superiority",
        "initial_accuracy": initial_eval["heldout_accuracy"],
        "shared_initial_evaluation_metrics": {
            "rollouts": initial_eval.get("evaluation_compute", {}).get("rollouts"),
            "accuracy": initial_eval["heldout_accuracy"],
            "model_initialization_seconds": initial_eval.get("model_initialization_seconds"),
            "evaluation_seconds": initial_eval.get("evaluation_seconds"),
            "evaluation_compute": initial_eval.get("evaluation_compute"),
            "peak_gpu_memory_bytes": initial_eval.get("peak_gpu_memory_bytes"),
        },
        "cdpo": cdpo,
        "reinforce": reinforce,
        "component_coverage": {
            arm: {name: sum(row.get("attribution", {}).get("component_coverage", {}).get(name, 0.0)
                            for row in _load_history(output / f"{SMALL_STAGE1.name}-{arm}-seed0.jsonl"))
                        / max(1, SMALL_STAGE1.exposures_per_arm)
                  for name in ("acquisition", "selection", "execution", "full_linkage")}
            for arm in ("cdpo", "reinforce")
        },
        "paired_final_accuracy_difference": difference,
        "training_rollouts_total": cdpo["training_rollouts"] + reinforce["training_rollouts"],
        "evaluation_rollouts_total": actual_eval_rollouts,
        "shared_initial_evaluation_rollouts": initial_eval_rollouts,
        "post_pass_evaluation_rollouts": post_pass_eval_rollouts,
        "expected_post_pass_evaluation_rollouts": expected_post_pass_rollouts,
        "expected_rollouts_total": SMALL_STAGE1.total_rollouts,
        "total_measured_modal_compute_seconds": total_seconds,
        "total_measured_compute_cost_usd": total_compute_cost,
        "compute_cost_breakdown_usd": {
            "L4": total_seconds * kw.MODAL_L4_USD_PER_SECOND,
            "CPU": total_seconds * kw.MODAL_CPU_CORES * kw.MODAL_CPU_USD_PER_CORE_SECOND,
            "memory": total_seconds * kw.MODAL_MEMORY_GIB * kw.MODAL_MEMORY_USD_PER_GIB_SECOND,
        },
        "criteria": criteria,
        "feasibility_pass": all(criteria.values()),
        "gate": SMALL_STAGE1.feasibility_gate,
        "resource_cost_rate_usd_per_second": modal_compute_rate(kw),
        "initial_evaluation_seconds": initial_seconds,
    }
    kw.atomic_write_json(output / "small-feasibility-analysis.json", result)
    return result


def initial_evaluation_errors(result, config, seed):
    errors = initial_evaluation_compatibility_errors(result, config, seed)
    episodes = result.get("heldout", {}).get("episodes", [])
    if (result.get("pass") != 0 or result.get("shared_by_arms") is not True
            or not episodes or result.get("heldout_accuracy") !=
            sum(e.get("reward") == 10 for e in episodes) / len(episodes)):
        errors.append("Invalid shared initialization summary")
    full_attribution = _verified_full_attribution_count(episodes)
    if len(episodes) != len(config.heldout_seeds) or full_attribution < MIN_INITIAL_FULL_ATTRIBUTION:
        errors.append(
            f"Initial attribution screen requires {MIN_INITIAL_FULL_ATTRIBUTION}/{len(config.heldout_seeds)} "
            f"fully attributable episodes; got {full_attribution}/{len(episodes)}"
        )
    return errors


def initial_evaluation_compatibility_errors(result, config, seed):
    from open_instruct import knowledge_work_v3 as kw

    episodes = result.get("heldout", {}).get("episodes", [])
    expected = _actor_interface_sha256(kw)
    errors = []
    if result.get("actor_interface_sha256") != expected:
        errors.append(f"actor_interface_sha256 expected {expected}, got {result.get('actor_interface_sha256')!r}")
    if tuple(e.get("task_seed") for e in episodes) != config.heldout_seeds:
        errors.append("Held-out cohort differs")
    for e in episodes:
        task_seed = e.get("task_seed")
        if (task_seed not in config.heldout_seeds
                or e.get("model_revision") != kw.MODEL_REVISION
                or e.get("protocol_sha256") != kw.PROTOCOL_SHA256
                or e.get("sampling_seed") != 20_261_208 + seed * 100_000 + task_seed
                or not e.get("parity", {}).get("passed")):
            errors.append(f"Incompatible evaluation episode for task {task_seed}")
    if result.get("pass") != 0 or result.get("shared_by_arms") is not True:
        errors.append("Invalid shared initialization summary")
    return errors


def prepare_initial_evaluation_output(output: Path, config: Stage1Config) -> None:
    """Preserve and archive only incompatible prior initialization evaluations."""
    for seed in config.paired_seeds:
        active = output / f"{config.name}-shared-initial-eval-seed{seed}.json"
        if not active.exists():
            continue
        raw = active.read_bytes()
        result = json.loads(raw)
        compatibility_errors = initial_evaluation_compatibility_errors(result, config, seed)
        if not compatibility_errors:
            errors = initial_evaluation_errors(result, config, seed)
            if errors:
                raise RuntimeError("Existing initialization evaluation failed its screen: "
                                   + "; ".join(errors))
            return
        for arm in ("cdpo", "reinforce"):
            checkpoint = output / f"{config.name}-{arm}-seed{seed}.pt"
            if checkpoint.exists():
                state = torch.load(checkpoint, map_location="cpu", weights_only=False)
                if state.get("reward_semantics") == REWARD_SEMANTICS:
                    raise RuntimeError("Cannot replace an initialization evaluation used by corrected checkpoints")
        archive = output / "preflight-only"
        archive.mkdir(exist_ok=True)
        digest = hashlib.sha256(raw).hexdigest()
        saved = archive / f"{active.stem}-{digest}.json"
        if saved.exists():
            if saved.read_bytes() != raw:
                raise RuntimeError(f"Evaluation archive digest collision at {saved}")
            active.unlink()
        else:
            active.replace(saved)


def archive_preflight_updates(output: Path) -> None:
    from open_instruct import knowledge_work_v3 as kw

    archive = output / "preflight-only"
    marker = archive / "restart-complete.json"
    if marker.exists():
        return
    pending = []
    archived_exposures = {}
    for arm in ("cdpo", "reinforce"):
        prefix = f"{SMALL_STAGE1.name}-{arm}-seed0"
        exposure = None
        arm_has_artifacts = False
        found = set()
        for suffix in (".pt", ".jsonl", "-trajectories.jsonl", "-final.json"):
            active = output / (prefix + suffix)
            saved = archive / active.name
            if active.exists() and saved.exists():
                raise RuntimeError(f"Two copies of {active.name}; resolve before restart")
            source = saved if saved.exists() else active
            if not source.exists():
                if suffix not in {"-final.json"} and (active.exists() or saved.exists()):
                    raise RuntimeError(f"Missing preflight artifact {active.name}")
                continue
            arm_has_artifacts = True
            found.add(suffix)
            if suffix == ".pt":
                state = torch.load(source, map_location="cpu", weights_only=False)
                exposure = state.get("exposure")
                semantics = state.get("reward_semantics")
                if (type(exposure) is not int or not 0 < exposure <= SMALL_STAGE1.exposures_per_arm
                        or state.get("arm") != arm or state.get("seed") != 0
                        or state.get("config") != SMALL_STAGE1.name
                        or semantics not in {None, "independent-acquisition-v1", REWARD_SEMANTICS}
                        or (semantics == REWARD_SEMANTICS and exposure != 1)):
                    raise RuntimeError(f"Refusing to archive incompatible prior checkpoint {source.name}")
            elif suffix.endswith(".jsonl"):
                count = len(_load_history(source))
                if exposure is None or count != exposure:
                    raise RuntimeError(f"Expected {exposure} prior exposures in {source.name}; found {count}")
            if active.exists():
                pending.append((active, saved))
        if arm_has_artifacts:
            if exposure is None or not {".pt", ".jsonl", "-trajectories.jsonl"}.issubset(found):
                raise RuntimeError(f"Prior {arm} artifacts have no checkpoint")
            archived_exposures[arm] = exposure
    archive.mkdir(exist_ok=True)
    for active, saved in pending:
        active.rename(saved)
    kw.atomic_write_json(marker, {"reward_semantics": REWARD_SEMANTICS,
                                  "archived_exposures": archived_exposures})


def install_repaired_initial_evaluation(output: Path, source: Path,
                                        config: Stage1Config = SMALL_STAGE1) -> Path:
    """Install the replay-verified shared evaluation without running actor inference."""
    if config is not SMALL_STAGE1:
        raise RuntimeError("The repaired evaluation is valid only for the frozen small profile")
    if config.paired_seeds != (0,):
        raise RuntimeError("The repaired evaluation covers only paired seed 0")
    source = Path(source)
    if not source.is_file():
        raise RuntimeError(f"Repaired shared initialization evaluation is missing: {source}")
    raw = source.read_bytes()
    try:
        result = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Repaired initialization evaluation is not valid JSON: {source}") from error
    source_digest = result.get("reattribution_source_sha256")
    if source_digest != REPAIRED_SMALL_INITIAL_SOURCE_SHA256:
        raise RuntimeError("Repaired evaluation does not identify the CPU-replayed source artifact")
    errors = initial_evaluation_errors(result, config, 0)
    if errors:
        raise RuntimeError("Repaired initialization evaluation failed compatibility: " + "; ".join(errors))

    active = output / f"{config.name}-shared-initial-eval-seed0.json"
    if active.exists():
        current = active.read_bytes()
        if current == raw:
            return active
        current_result = json.loads(current)
        current_errors = initial_evaluation_errors(current_result, config, 0)
        if not current_errors:
            raise RuntimeError("A different compatible initialization evaluation is already active")
        for arm in ("cdpo", "reinforce"):
            checkpoint = output / f"{config.name}-{arm}-seed0.pt"
            if checkpoint.exists():
                state = torch.load(checkpoint, map_location="cpu", weights_only=False)
                if state.get("reward_semantics") == REWARD_SEMANTICS:
                    raise RuntimeError("Cannot replace an evaluation used by a compatible checkpoint")
        _archive_initial_evaluation(active, current, output)

    output.mkdir(parents=True, exist_ok=True)
    temporary = active.with_name(active.name + ".installing")
    if temporary.exists():
        if temporary.read_bytes() != raw:
            raise RuntimeError(f"Interrupted evaluation install has different bytes: {temporary}")
    else:
        temporary.write_bytes(raw)
    os.replace(temporary, active)
    installed = json.loads(active.read_bytes())
    installed_errors = initial_evaluation_errors(installed, config, 0)
    if installed_errors:
        raise RuntimeError("Installed initialization evaluation failed revalidation: "
                           + "; ".join(installed_errors))
    return active


def _archive_initial_evaluation(active: Path, raw: bytes, output: Path) -> Path:
    archive = output / "preflight-only"
    archive.mkdir(exist_ok=True)
    digest = hashlib.sha256(raw).hexdigest()
    saved = archive / f"{active.stem}-{digest}.json"
    if saved.exists():
        if saved.read_bytes() != raw:
            raise RuntimeError(f"Evaluation archive digest collision at {saved}")
        active.unlink()
    else:
        active.replace(saved)
    return saved


def prepare_training_output(output, config, initial_evaluation_source: Path | None = None):
    if initial_evaluation_source is not None:
        install_repaired_initial_evaluation(output, initial_evaluation_source, config)
    for seed in config.paired_seeds:
        active = output / f"{config.name}-shared-initial-eval-seed{seed}.json"
        if active.exists():
            raw = active.read_bytes()
            result = json.loads(raw)
            compatibility_errors = initial_evaluation_compatibility_errors(result, config, seed)
            errors = initial_evaluation_errors(result, config, seed)
            if not compatibility_errors and errors:
                raise RuntimeError("Existing shared initialization evaluation failed feasibility screen: "
                                   + "; ".join(errors))
            if errors:
                for arm in ("cdpo", "reinforce"):
                    checkpoint = output / f"{config.name}-{arm}-seed{seed}.pt"
                    if checkpoint.exists():
                        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
                        if state.get("reward_semantics") == REWARD_SEMANTICS:
                            raise RuntimeError("Corrected checkpoint requires its original compatible evaluation")
                archive = output / "preflight-only"
                archive.mkdir(exist_ok=True)
                digest = hashlib.sha256(raw).hexdigest()
                saved = archive / f"{active.stem}-{digest}.json"
                if saved.exists():
                    if saved.read_bytes() != raw:
                        raise RuntimeError(f"Evaluation archive digest collision at {saved}")
                    active.unlink()
                else:
                    active.replace(saved)
                print(f"Archived {saved.name}: {'; '.join(errors)}", flush=True)
    for seed in config.paired_seeds:
        active = output / f"{config.name}-shared-initial-eval-seed{seed}.json"
        if not active.exists():
            raise RuntimeError(
                "Missing standalone shared initialization evaluation; run operation initial-eval first"
            )
        eval_errors = initial_evaluation_errors(json.loads(active.read_text()), config, seed)
        if eval_errors:
            raise RuntimeError("Shared initialization evaluation is incompatible: " + "; ".join(eval_errors))
    if config is SMALL_STAGE1:
        archive_preflight_updates(output)
    for seed in config.paired_seeds:
        for arm in ("cdpo", "reinforce"):
            prefix = f"{config.name}-{arm}-seed{seed}"
            checkpoint = output / f"{prefix}.pt"
            history = _load_history(output / f"{prefix}.jsonl")
            trajectories = _load_history(output / f"{prefix}-trajectories.jsonl")
            if not checkpoint.exists():
                if history or trajectories:
                    raise RuntimeError(f"Missing checkpoint for {prefix}")
                continue
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if (state.get("reward_semantics") != REWARD_SEMANTICS
                    or state.get("arm") != arm or state.get("seed") != seed or state.get("config") != config.name
                    or state.get("exposure") != len(history) or len(trajectories) != len(history)
                    or state.get("baseline_count") != len(history)
                    or state.get("baseline_prior_correct") != sum(int(row["correct"]) for row in history)
                    or not (output / f"{config.name}-shared-initial-eval-seed{seed}.json").exists()):
                raise RuntimeError(f"Incompatible checkpoint or rollout records for {prefix}")
    completed_training_rollouts = sum(
        len(_load_history(output / f"{config.name}-{arm}-seed{seed}.jsonl"))
        for seed in config.paired_seeds for arm in ("cdpo", "reinforce")
    )
    completed_post_pass_evaluations = 0
    for seed in config.paired_seeds:
        for arm in ("cdpo", "reinforce"):
            for completed_pass in range(1, config.passes + 1):
                eval_path = output / f"{config.name}-{arm}-seed{seed}-eval-pass{completed_pass}.json"
                if eval_path.exists():
                    saved_eval = json.loads(eval_path.read_text())
                    episodes = saved_eval.get("heldout", {}).get("episodes", [])
                    if len(episodes) != len(config.heldout_seeds):
                        raise RuntimeError(f"Incomplete persisted evaluation: {eval_path.name}")
                    completed_post_pass_evaluations += len(episodes)
    completed_rollouts = (len(config.heldout_seeds) * len(config.paired_seeds)
                          + completed_training_rollouts + completed_post_pass_evaluations)
    if completed_rollouts > config.total_rollouts:
        raise RuntimeError("Persisted run artifacts exceed the frozen rollout schedule")
    return {
        "shared_initial_evaluation_reused": True,
        "shared_initial_evaluation_inference_rollouts": 0,
        "completed_rollouts_before_train": completed_rollouts,
        "remaining_rollouts": config.total_rollouts - completed_rollouts,
        "expected_total_rollouts": config.total_rollouts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("validate", "prepare-initial-eval", "initial-eval",
                                                "prepare-train", "preflight", "train"))
    parser.add_argument("--profile", choices=("small", "full"), default="small")
    parser.add_argument("--output", default="runs/cdpo-stage1-small")
    parser.add_argument("--initial-evaluation-source", type=Path)
    args = parser.parse_args()
    report = validate_episode_fixtures()
    print(json.dumps(report, indent=2))
    if args.operation == "validate":
        return
    config = SMALL_STAGE1 if args.profile == "small" else FULL_STAGE1
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.operation == "prepare-initial-eval":
        prepare_initial_evaluation_output(output, config)
        return
    if args.operation in {"prepare-train", "preflight", "train"}:
        preparation = prepare_training_output(output, config, args.initial_evaluation_source)
    if args.operation == "prepare-train":
        print(json.dumps({"preparation": "passed", "profile": config.name, **preparation}, indent=2))
        return
    all_results = []
    for seed in config.paired_seeds:
        if args.operation == "initial-eval":
            result = run_shared_initial_evaluation(output, config, seed)
            print(json.dumps({"initial_evaluation": "passed",
                              "profile": config.name,
                              "fully_attributable_episodes": result["full_attribution_screen"][
                                  "fully_attributable_episodes"],
                              "required_episodes": MIN_INITIAL_FULL_ATTRIBUTION,
                              "evaluation_rollouts": len(result["heldout"].get("episodes", [])),
                              "checkpoint": str(output / f"{config.name}-shared-initial-eval-seed{seed}.json")},
                             indent=2))
            continue
        initial_eval, shared_model, shared_tokenizer, preload_seconds = run_shared_initial_evaluation(
            output, config, seed, keep_model=True)
        arm_results = []
        for arm_index, arm in enumerate(("cdpo", "reinforce")):
            result = run_arm(output, arm, seed, config,
                             stop_after_exposures=1 if args.operation == "preflight" else None,
                             initial_eval=initial_eval,
                             model_bundle=(shared_model, shared_tokenizer) if arm_index == 0 else None,
                             preload_seconds=preload_seconds if arm_index == 0 else 0.0)
            arm_results.append(result)
            if arm_index == 0:
                shared_model = None
                shared_tokenizer = None
                torch.cuda.empty_cache()
        all_results.extend(arm_results)
        if args.operation == "preflight":
            print(json.dumps({"preflight": "passed", "profile": config.name,
                              "counted_training_rollouts": sum(r["training_rollouts"] for r in arm_results),
                              "shared_initial_evaluation_rollouts": len(
                                  initial_eval["heldout"].get("episodes", [])),
                              "total_preflight_rollouts": sum(r["training_rollouts"] for r in arm_results)
                                  + len(initial_eval["heldout"].get("episodes", [])),
                              "resume_command_required": True}, indent=2))
            return
    if args.operation == "initial-eval":
        return
    if args.profile == "small":
        analysis = small_feasibility_analysis(all_results, initial_eval, output)
    else:
        analysis = paired_analysis(all_results)
        from open_instruct import knowledge_work_v3 as kw
        kw.atomic_write_json(output / "advancement.json", analysis)
    print(json.dumps(analysis, indent=2))


if __name__ == "__main__":
    main()
