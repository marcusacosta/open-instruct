"""Minimal single-engine GRPO/Safety Net V3 proof of concept for data analysis."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import random
import signal
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from numbers import Integral
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import setuptools  # noqa: F401 - activates Python 3.12's distutils compatibility shim before DeepSpeed imports
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from open_instruct.incorrect_signal_recovery import RecoveryConfig, apply_incorrect_signal_recovery

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "docs/research/knowledge_work_v3_research_scale_protocol_v3.json"
PROTOCOL_SHA256 = "f28ee6d2f5b8deb22875ec4bb7ad9d4a6cde457c2b1de96971959ec3b92d16cb"
V4_PROTOCOL_PATH = PROTOCOL_PATH.with_name("knowledge_work_v4_protocol.json")
V4_ENABLED = False
LCE_PROTOCOL_PATH = PROTOCOL_PATH.with_name("knowledge_work_lce_protocol.json")
LCE_PROTOCOL_SHA256 = "c8a9acf90d601a956ef34ac847318628c6a25220a8f1e0ab4507f02adcffa5c3"
LCE_REDESIGN_PROTOCOL_PATH = PROTOCOL_PATH.with_name("knowledge_work_lce_projection_protocol_v1.json")
LCE_REDESIGN_PROTOCOL_SHA256 = "611df04138ba479dce9768a51e98e36d363649f1c839db7000c7d0109a82f088"
LCE_REGIONAL_PATH = PROTOCOL_PATH.with_name("knowledge_work_lce_regional_protocol_v1.json")
LCE_REGIONAL_SHA256 = "16ffbe64f3a42417a26d192c791f508530bc6b01f4ed58273fff8fdc935a3ea7"
QUALIFICATION_PROTOCOL_SHA256 = "444bc6493d2b4384859302b83e7ff6c6190c318c5553b6d0abdc5e62b172382a"
QUALIFICATION_ARTIFACT_SHA256 = "a8e2d3590173ef2ba664f72d24b3b36b09487a81460a970e08971b9a923e0e25"
GROUP_SIZE = 4
TEMPERATURE = 0.7
MAX_ACTION_TOKENS = 48
MAX_TURNS = 6
MAX_CONTEXT_TOKENS = 2048
LORA_CONFIG = {"rank": 8, "alpha": 16, "dropout": 0.0}
LORA_INITIALIZATION_SEED = 20261208
ADAMW_CONFIG = {"lr": 1e-5, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.0}
FEASIBILITY_TASK_SEEDS = tuple(range(42_000, 42_008))
TRAIN_TASK_SEEDS = tuple(range(44_000, 44_040))
DEVELOPMENT_TASK_SEEDS = tuple(range(53_000, 53_016))
EVAL_TASK_SEEDS = tuple(range(52_000, 52_064))
ARCHIVED_TASK_SEED_COHORTS = {
    "protocol_v1_train": tuple(range(0, 8)),
    "protocol_v1_evaluation": tuple(range(10_000, 10_016)),
    "protocol_v2_feasibility": tuple(range(20_000, 20_008)),
    "protocol_v2_train": tuple(range(21_000, 21_008)),
    "protocol_v2_evaluation": tuple(range(30_000, 30_016)),
    "followup_v1_feasibility": tuple(range(40_000, 40_008)),
    "followup_v1_train": tuple(range(41_000, 41_008)),
    "followup_v1_evaluation": tuple(range(50_000, 50_016)),
    "followup_v2_train": tuple(range(43_000, 43_008)),
    "followup_v2_evaluation": tuple(range(51_000, 51_016)),
}
UPDATES_PER_ARM = 40
STAGE_UPDATES = {"G1": 8, "G2": 20, "G3": 40}
MAX_EXPERIMENT_WALL_SECONDS = 13 * 60 * 60
MAX_STAGE_COMPUTE_USD = 15.0
PROJECTED_COST_MULTIPLIER = 1.15
FIXED_COST_RESERVE_USD = 0.50
MODAL_L4_USD_PER_SECOND = 0.000206
MODAL_CPU_USD_PER_CORE_SECOND = 0.0000131
MODAL_MEMORY_USD_PER_GIB_SECOND = 0.00000222
MODAL_CPU_CORES = 4
MODAL_MEMORY_GIB = 8
EVALUATION_BOOTSTRAP_SAMPLES = 10_000
EVALUATION_BOOTSTRAP_SEED = 20_261_209
MAX_EPISODE_SAMPLED_TOKENS = MAX_TURNS * MAX_ACTION_TOKENS
TRAINING_EPISODES_TOTAL = 2 * UPDATES_PER_ARM * GROUP_SIZE
EVALUATION_EPISODES_TOTAL = 3 * len(EVAL_TASK_SEEDS)
MAX_EXPERIMENT_SAMPLED_TOKENS = 170_496
REGIONAL_G1_START_RUNTIME_SECONDS = 2191.744
REGIONAL_G1_START_SAMPLED_TOKENS = 8920
REGIONAL_G1_SEGMENT_TARGETS = (2, 4, 6, 8)
SCALAR_SUBMISSION_INSTRUCTION = (
    "The answer field must contain only a single scalar number or numeric string. "
    "Do not place objects, arrays, calculation arguments, tool-output JSON, labels, "
    "or explanations inside the answer field."
)
RECEIPT_INTERFACE_VERSION = "episode-local-int-v1"
PROMPT = """You analyze small business tables using tools. Use one tool per response, then read its observation.
You have exactly six response turns. Use turns 1-5 for retrieval and calculation. Turn 6 is reserved for an explicit numeric submission using the submit tool. Do not submit before turn 6.
Tools:
1. retrieve: arguments are {\"filters\":[{\"column\":\"region\",\"value\":\"North\"}]}; an empty filters list retrieves every row.
2. calculate: sum/mean use {\"operation\":\"sum\",\"column\":\"revenue_cents\"}; revenue_per_unit uses {\"operation\":\"revenue_per_unit\",\"columns\":[\"revenue_cents\",\"units\"]}; percent_change uses {\"operation\":\"percent_change\",\"column\":\"revenue_cents\",\"group_column\":\"region\",\"from\":\"North\",\"to\":\"South\"}.
3. submit: arguments contain an answer field with one JSON number or numeric string. You may cite a calculator receipt exactly as shown in its observation using a receipt field. Example: {\"tool\":\"submit\",\"arguments\":{\"answer\":<number>,\"receipt\":\"<receipt>\"}}. Replace placeholders with the submitted number and receipt.
Respond with exactly one JSON object, for example: {\"tool\":\"retrieve\",\"arguments\":{\"filters\":[{\"column\":\"region\",\"value\":\"North\"}]}}.
Do not invent tool results. The next observation reports what actually happened."""
CDPO_PROMPT = PROMPT.replace(
    "You may cite a calculator receipt exactly as shown in its observation using a receipt field. "
    "Example: {\"tool\":\"submit\",\"arguments\":{\"answer\":<number>,\"receipt\":\"<receipt>\"}}. "
    "Replace placeholders with the submitted number and receipt.",
    "To cite a calculation, copy its small integer receipt ID from the observation into the receipt field. "
    "Example: {\"tool\":\"submit\",\"arguments\":{\"answer\":<number>,\"receipt\":1}}. "
    "Receipt IDs belong to this task episode; never invent one. Omitting the receipt preserves ordinary "
    "correctness scoring but earns no calculation-linked credit.",
)


def _decimal(value: Any) -> Decimal | None:
    try:
        result = Decimal(str(value).replace(",", "").strip())
    except (InvalidOperation, ValueError, TypeError):
        return None
    return result if result.is_finite() else None


def verify_protocol() -> str:
    if PROTOCOL_SHA256 == LCE_REGIONAL_SHA256:
        if hashlib.sha256(LCE_REGIONAL_PATH.read_bytes()).hexdigest() != PROTOCOL_SHA256:
            raise ValueError("Frozen regional protocol hash mismatch")
        return PROTOCOL_SHA256
    if LCE_REDESIGN_PROTOCOL_SHA256 and PROTOCOL_SHA256 == LCE_REDESIGN_PROTOCOL_SHA256:
        if hashlib.sha256(LCE_REDESIGN_PROTOCOL_PATH.read_bytes()).hexdigest() != LCE_REDESIGN_PROTOCOL_SHA256:
            raise ValueError("Frozen projected-retrieval LCE protocol hash mismatch")
        return LCE_REDESIGN_PROTOCOL_SHA256
    if PROTOCOL_SHA256 == LCE_PROTOCOL_SHA256:
        if hashlib.sha256(LCE_PROTOCOL_PATH.read_bytes()).hexdigest() != LCE_PROTOCOL_SHA256:
            raise ValueError("Frozen SOL/LCE protocol hash mismatch")
        return LCE_PROTOCOL_SHA256
    if V4_ENABLED:
        digest = hashlib.sha256(V4_PROTOCOL_PATH.read_bytes()).hexdigest()
        if digest != PROTOCOL_SHA256:
            raise ValueError("Frozen V4 protocol hash mismatch")
        split_task_seeds()
        return digest
    digest = hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest()
    if digest != PROTOCOL_SHA256:
        raise ValueError("Knowledge-work V3 preregistered protocol hash mismatch")
    record = json.loads(PROTOCOL_PATH.read_text())
    expected = record.get("cohort_dataset_sha256", {})
    actual = {
        "feasibility": [dataset_fingerprint(make_task(seed)) for seed in FEASIBILITY_TASK_SEEDS],
        "training": [dataset_fingerprint(make_task(seed)) for seed in TRAIN_TASK_SEEDS],
        "development": [dataset_fingerprint(make_task(seed)) for seed in DEVELOPMENT_TASK_SEEDS],
        "evaluation": [dataset_fingerprint(make_task(seed)) for seed in EVAL_TASK_SEEDS],
    }
    if expected != actual:
        raise ValueError("Knowledge-work V3 cohort content does not match the frozen protocol")
    if record.get("paired_accuracy_uncertainty") != paired_accuracy_uncertainty_spec():
        raise ValueError("Paired evaluation uncertainty method differs from the frozen protocol")
    if record.get("max_experiment_sampled_tokens") != MAX_EXPERIMENT_SAMPLED_TOKENS:
        raise ValueError("Aggregate sampled-token cap differs from the frozen generation limits")
    _validate_cohort_balance()
    return digest


def run_v4_experiment(stage: str, output_dir: Path, *, qualification_evidence_path: Path) -> dict[str, Any]:
    global V4_ENABLED, PROTOCOL_SHA256, TRAIN_TASK_SEEDS, DEVELOPMENT_TASK_SEEDS, EVAL_TASK_SEEDS
    previous = V4_ENABLED, PROTOCOL_SHA256, TRAIN_TASK_SEEDS, DEVELOPMENT_TASK_SEEDS, EVAL_TASK_SEEDS
    protocol_bytes = V4_PROTOCOL_PATH.read_bytes()
    protocol = json.loads(protocol_bytes)
    if (protocol["calculation_weight"], protocol["recovery_strength"]) != (0.5, 0.25):
        raise ValueError("V4 protocol disagrees with the fixed advantage mechanism")
    try:
        V4_ENABLED = True
        PROTOCOL_SHA256 = hashlib.sha256(protocol_bytes).hexdigest()
        TRAIN_TASK_SEEDS = tuple(range(*protocol["training_seeds"]))
        DEVELOPMENT_TASK_SEEDS = tuple(range(*protocol["development_seeds"]))
        EVAL_TASK_SEEDS = tuple(range(*protocol["evaluation_seeds"]))
        historical = set(range(44000, 44040)) | set(range(53000, 53016)) | set(range(52000, 52064))
        old_content = {dataset_fingerprint(make_task(seed)) for seed in historical}
        for seeds in (TRAIN_TASK_SEEDS, DEVELOPMENT_TASK_SEEDS, EVAL_TASK_SEEDS):
            if any(dataset_fingerprint(make_task(seed)) in old_content for seed in seeds):
                raise ValueError("V4 cohort overlaps historical staged data")
        return run_staged_experiment(stage, output_dir, qualification_evidence_path=qualification_evidence_path)
    finally:
        V4_ENABLED, PROTOCOL_SHA256, TRAIN_TASK_SEEDS, DEVELOPMENT_TASK_SEEDS, EVAL_TASK_SEEDS = previous


def _round2(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class AnalysisTask:
    seed: int
    family: str
    question: str
    rows: tuple[dict[str, Any], ...]
    relevant_ids: tuple[int, ...]
    calculation: dict[str, Any]
    answer: Decimal

    def public_question(self) -> str:
        return f"Question: {self.question}\nTable: sales. Retrieve the relevant rows, calculate, then submit."


def make_task(seed: int) -> AnalysisTask:
    """Generate a deterministic four-row sales table and one numeric question."""
    rng = random.Random(seed)
    rows = []
    row_id = 0
    for region in ("North", "South"):
        for period in ("Q1", "Q2"):
            units = rng.randint(3, 17)
            unit_price_cents = rng.randint(125, 2400)
            rows.append({"row_id": row_id, "region": region, "period": period, "units": units,
                         "unit_price_cents": unit_price_cents, "revenue_cents": units * unit_price_cents})
            row_id += 1
    family = ("regional_total", "regional_mean", "unit_rate", "period_change")[seed % 4]
    if family == "regional_total":
        region = "North" if seed % 2 == 0 else "South"
        selected = [row for row in rows if row["region"] == region]
        question = f"What was total revenue in cents for {region}?"
        calc = {"operation": "sum", "column": "revenue_cents"}
        answer = Decimal(sum(row["revenue_cents"] for row in selected))
    elif family == "regional_mean":
        region = "North" if seed % 2 == 0 else "South"
        selected = [row for row in rows if row["region"] == region]
        question = f"What was the mean number of units per quarter in {region}? Round to two decimals."
        calc = {"operation": "mean", "column": "units"}
        answer = _round2(Decimal(sum(row["units"] for row in selected)) / len(selected))
    elif family == "unit_rate":
        region = "North" if seed % 2 == 0 else "South"
        selected = [row for row in rows if row["region"] == region]
        question = f"What was revenue per unit in {region}, in cents? Round to two decimals."
        calc = {"operation": "revenue_per_unit", "columns": ["revenue_cents", "units"]}
        answer = _round2(Decimal(sum(row["revenue_cents"] for row in selected)) /
                         Decimal(sum(row["units"] for row in selected)))
    else:
        selected = rows
        question = "What was the percentage change in total revenue from North to South? Round to two decimals."
        calc = {"operation": "percent_change", "column": "revenue_cents", "group_column": "region",
                "from": "North", "to": "South"}
        north = Decimal(sum(row["revenue_cents"] for row in rows if row["region"] == "North"))
        south = Decimal(sum(row["revenue_cents"] for row in rows if row["region"] == "South"))
        answer = _round2((south - north) / north * 100)
    return AnalysisTask(seed, family, question, tuple(rows), tuple(row["row_id"] for row in selected), calc, answer)


def split_task_seeds() -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Validate all fixed cohorts and return the training/evaluation IDs."""
    cohorts = {
        "feasibility": {dataset_fingerprint(make_task(seed)) for seed in FEASIBILITY_TASK_SEEDS},
        "training": {dataset_fingerprint(make_task(seed)) for seed in TRAIN_TASK_SEEDS},
        "development": {dataset_fingerprint(make_task(seed)) for seed in DEVELOPMENT_TASK_SEEDS},
        "evaluation": {dataset_fingerprint(make_task(seed)) for seed in EVAL_TASK_SEEDS},
    }
    for name, seeds in ARCHIVED_TASK_SEED_COHORTS.items():
        cohorts[name] = {dataset_fingerprint(make_task(seed)) for seed in seeds}
    names = list(cohorts)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            if cohorts[left] & cohorts[right]:
                raise ValueError(f"Generated {left} and {right} datasets overlap")
    _validate_cohort_balance()
    return TRAIN_TASK_SEEDS, EVAL_TASK_SEEDS


def _validate_cohort_balance() -> dict[str, dict[str, int]]:
    expected = {"regional_total": 16, "regional_mean": 16, "unit_rate": 16, "period_change": 16}
    summaries = {}
    for name, seeds in (("training", TRAIN_TASK_SEEDS), ("development", DEVELOPMENT_TASK_SEEDS),
                        ("evaluation", EVAL_TASK_SEEDS)):
        counts = {family: sum(make_task(seed).family == family for seed in seeds) for family in expected}
        per_family = {"training": 10, "development": 4, "evaluation": 16}[name]
        expected_counts = {family: per_family for family in expected}
        if counts != expected_counts:
            raise ValueError(f"{name} cohort is not balanced across task families: {counts}")
        summaries[name] = counts
    cohorts = {
        "feasibility": {dataset_fingerprint(make_task(seed)) for seed in FEASIBILITY_TASK_SEEDS},
        "training": {dataset_fingerprint(make_task(seed)) for seed in TRAIN_TASK_SEEDS},
        "development": {dataset_fingerprint(make_task(seed)) for seed in DEVELOPMENT_TASK_SEEDS},
        "evaluation": {dataset_fingerprint(make_task(seed)) for seed in EVAL_TASK_SEEDS},
        **{name: {dataset_fingerprint(make_task(seed)) for seed in seeds}
           for name, seeds in ARCHIVED_TASK_SEED_COHORTS.items()},
    }
    names = list(cohorts)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            if cohorts[left] & cohorts[right]:
                raise ValueError(f"Generated {left} and {right} datasets overlap")
    return summaries


def paired_accuracy_uncertainty_spec() -> dict[str, Any]:
    return {
        "method": "family-stratified paired percentile bootstrap",
        "resamples": EVALUATION_BOOTSTRAP_SAMPLES,
        "confidence_level": 0.95,
        "resampling_unit": "evaluation task, paired across checkpoints; 16 tasks sampled with replacement within each family",
        "seed": EVALUATION_BOOTSTRAP_SEED,
        "quantiles": "linear interpolation at 2.5th and 97.5th percentiles of sorted bootstrap differences",
        "decision_rule": "Report the 95% interval regardless of outcome. Directional improvement is supported only if its lower bound is above zero; otherwise report no statistically resolved improvement.",
        "interpretation": "Final evaluation-task uncertainty conditional on the frozen training runs; development screening is not a final efficacy test; one training seed per arm cannot estimate training-seed variability.",
    }


def dataset_fingerprint(task: AnalysisTask) -> str:
    payload = json.dumps(task.rows, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


class DataAnalysisEnv:
    """Strict three-tool environment with trusted, monotonic progress evidence."""

    require_verified_calculation_before_submit = False
    schema_specific_calculation_feedback = False
    actionable_prerequisite_feedback = False

    def __init__(self, task: AnalysisTask, *, compact_receipts: bool = False):
        self.task = task
        self.compact_receipts = compact_receipts
        self.retrieved: tuple[dict[str, Any], ...] = ()
        self.seen_required_row_ids: set[int] = set()
        self.retrieval_history: list[dict[str, Any]] = []
        self.calculated: Decimal | None = None
        self.calculation_receipts: dict[int | str, dict[str, Any]] = {}
        self.last_calculation_receipt: int | str | None = None
        self.submission_attribution: dict[str, Any] | None = None
        self.milestones: list[float | bool] = [0.0, False]
        self.done = False
        self.reward = 0
        self.last_observation = (
            f"{task.public_question()}\nAvailable table columns: region, period, units, unit_price_cents, revenue_cents."
        )

    def _calculate(self, args: dict[str, Any]) -> Decimal | None:
        if (not self.retrieved and self.require_verified_calculation_before_submit) or (
                not self.retrieved and args.get("operation") != "sum"):
            return None
        operation = args.get("operation")
        if args == self.task.calculation:
            rows = self.retrieved
            if operation == "sum":
                return Decimal(sum(row[args["column"]] for row in rows))
            if operation == "mean":
                return _round2(Decimal(sum(row[args["column"]] for row in rows)) / len(rows))
            if operation == "revenue_per_unit":
                return _round2(Decimal(sum(row[args["columns"][0]] for row in rows)) /
                               Decimal(sum(row[args["columns"][1]] for row in rows)))
            if operation == "percent_change":
                grouped = {name: Decimal(sum(row[args["column"]] for row in rows
                                             if row[args["group_column"]] == name))
                           for name in (args["from"], args["to"])}
                if grouped[args["from"]] == 0:
                    return None
                return _round2((grouped[args["to"]] - grouped[args["from"]]) /
                               grouped[args["from"]] * 100)
        # Permit deterministic arithmetic tools to work on retrieved rows, but only the
        # task's exact operation and operands can establish the verified milestone.
        column = args.get("column")
        if column not in {"units", "unit_price_cents", "revenue_cents"}:
            return None
        if operation == "sum":
            return Decimal(sum(row[column] for row in self.retrieved))
        if operation == "mean":
            return _round2(Decimal(sum(row[column] for row in self.retrieved)) / len(self.retrieved))
        return None

    def step(self, action: Any, *, submission_turn: bool | None = None) -> tuple[str, int, bool, dict[str, Any]]:
        if self.done:
            raise RuntimeError("Task already submitted")
        parsed = None
        try:
            parsed = json.loads(action) if isinstance(action, str) else action
            if (not isinstance(parsed, dict) or set(parsed) != {"tool", "arguments"} or
                    not isinstance(parsed["tool"], str) or not isinstance(parsed["arguments"], dict)):
                raise ValueError("expected exactly tool and arguments")
            tool, args = parsed["tool"], parsed["arguments"]
            if submission_turn is False and tool == "submit":
                raise ValueError("numeric submission is reserved for the final response turn")
            if submission_turn is True and tool != "submit":
                raise ValueError("final response turn is reserved for numeric submission")
            if tool == "retrieve" and set(args) == {"filters"} and isinstance(args["filters"], list):
                filters = args["filters"]
                if any(not isinstance(item, dict) or set(item) != {"column", "value"} for item in filters):
                    raise ValueError("filters must contain column/value pairs")
                if any(item["column"] not in {"region", "period", "units", "unit_price_cents", "revenue_cents"}
                       for item in filters):
                    raise ValueError("unknown filter column")
                if any(type(item["value"]) is not type(self.task.rows[0][item["column"]]) for item in filters):
                    raise ValueError("filter value has the wrong type")
                rows = tuple(row for row in self.task.rows
                             if all(row[item["column"]] == item["value"] for item in filters))
                self.retrieved = rows
                self.retrieval_history.append({"filters": filters,
                                               "row_ids": [row["row_id"] for row in rows]})
                required_ids = set(self.task.relevant_ids)
                self.seen_required_row_ids.update(
                    row["row_id"] for row in rows if row["row_id"] in required_ids
                )
                self.milestones[0] = len(self.seen_required_row_ids) / len(required_ids)
                self.calculated = None
                result = f"Retrieved {len(rows)} rows: {json.dumps(rows, sort_keys=True)}"
            elif tool == "calculate":
                operation = args.get("operation")
                columns = {"units", "unit_price_cents", "revenue_cents"}
                if isinstance(operation, str) and operation in {"sum", "mean"}:
                    valid_calculation = (set(args) == {"operation", "column"} and
                                         isinstance(args["column"], str) and args["column"] in columns)
                elif operation == "revenue_per_unit":
                    valid_calculation = (set(args) == {"operation", "columns"} and
                                         isinstance(args["columns"], list) and len(args["columns"]) == 2 and
                                         all(isinstance(column, str) and column in columns
                                             for column in args["columns"]))
                elif operation == "percent_change":
                    valid_calculation = (set(args) == {"operation", "column", "group_column", "from", "to"} and
                                         isinstance(args["column"], str) and args["column"] in columns and
                                         args["group_column"] in {"region", "period"} and
                                         isinstance(args["from"], str) and isinstance(args["to"], str))
                else:
                    valid_calculation = False
                if not valid_calculation:
                    raise ValueError("invalid calculation arguments")
                result_value = self._calculate(args)
                self.calculated = result_value
                current_row_ids = {row["row_id"] for row in self.retrieved}
                receipt_digest = hashlib.sha256(json.dumps({
                    "task_seed": self.task.seed,
                    "dataset_sha256": dataset_fingerprint(self.task),
                    "sequence": len(self.calculation_receipts),
                    "row_ids": sorted(current_row_ids),
                    "operation": args,
                    "result": None if result_value is None else str(result_value),
                }, sort_keys=True).encode()).hexdigest()
                receipt = len(self.calculation_receipts) + 1 if self.compact_receipts else receipt_digest
                self.calculation_receipts[receipt] = {
                    "receipt": receipt, "receipt_digest": receipt_digest,
                    "row_ids": sorted(current_row_ids),
                    "row_multiplicity": len(self.retrieved), "operation": args,
                    "result": None if result_value is None else str(result_value),
                    "result_value": result_value,
                }
                self.last_calculation_receipt = receipt
                if (self.milestones[0] == 1.0 and current_row_ids == set(self.task.relevant_ids) and
                        args == self.task.calculation and
                        result_value == self.task.answer):
                    self.milestones[1] = True
                result = ("Retrieve the relevant rows before calculating."
                          if not self.retrieved and self.actionable_prerequisite_feedback else
                          "Calculation unavailable."
                          if result_value is None and not self.actionable_prerequisite_feedback else
                          f"Retrieved rows are incomplete; retrieve the remaining relevant rows before relying on this "
                          f"calculation (current result: {result_value})."
                          if self.actionable_prerequisite_feedback and self.milestones[0] < 1.0 else
                          "Calculation unavailable for the retrieved data." if result_value is None else
                          f"Calculation result: {result_value} [receipt:{receipt}]")
            elif (tool == "submit" and set(args) == {"answer"} and submission_turn is None and
                  self.require_verified_calculation_before_submit and
                  not self.milestones[1]):
                result = ("Retrieve the relevant rows and complete a verified calculation before submitting."
                          if self.milestones[0] < 1.0 else
                          "Complete a verified calculation before submitting.")
            elif tool == "submit" and set(args) in ({"answer"}, {"answer", "receipt"}):
                submitted = _decimal(args["answer"])
                self.done = True
                self.reward = int(submitted == self.task.answer) * 10
                receipt_id = args.get("receipt")
                legacy_digest_reference = False
                if type(receipt_id) is int:
                    cited = self.calculation_receipts.get(receipt_id)
                elif isinstance(receipt_id, str):
                    cited = self.calculation_receipts.get(receipt_id) if not self.compact_receipts else None
                    legacy_digest_reference = cited is not None
                else:
                    cited = None
                if "receipt" not in args:
                    status = "missing_receipt"
                elif type(receipt_id) is not int and not legacy_digest_reference:
                    status = "invalid_receipt_id_type"
                elif cited is None:
                    status = "unknown_receipt_id"
                elif submitted is None or cited["result_value"] != submitted:
                    status = "receipt_result_mismatch"
                else:
                    status = "linked_legacy_digest" if legacy_digest_reference else "linked"
                is_linked = status in {"linked", "linked_legacy_digest"}
                self.submission_attribution = {"status": status, "receipt_valid": is_linked}
                if is_linked:
                    self.submission_attribution = {
                        "status": status, "receipt": cited["receipt"],
                        "receipt_reference_type": "digest" if legacy_digest_reference else "integer_id",
                        "receipt_digest": cited["receipt_digest"], "row_ids": cited["row_ids"],
                        "row_multiplicity": cited["row_multiplicity"],
                        "operation": cited["operation"], "result": cited["result"],
                        "receipt_valid": True,
                    }
                result = f"Submitted. Terminal correctness: {self.reward == 10}."
            else:
                raise ValueError("unknown tool or invalid arguments")
        except (ValueError, TypeError, ArithmeticError, json.JSONDecodeError) as error:
            message = str(error)
            if "reserved for the final response turn" in message:
                result = "Submission is reserved for the final response turn. Continue retrieval or calculation."
            elif "reserved for numeric submission" in message:
                result = "Final response turn is reserved for numeric submission. Use the submit tool."
            elif message == "invalid calculation arguments" and self.schema_specific_calculation_feedback:
                operation = parsed.get("arguments", {}).get("operation") if isinstance(parsed, dict) else None
                schemas = {
                    "sum": '{"operation":"sum","column":"units|unit_price_cents|revenue_cents"}',
                    "mean": '{"operation":"mean","column":"units|unit_price_cents|revenue_cents"}',
                    "revenue_per_unit": '{"operation":"revenue_per_unit","columns":["revenue_cents","units"]}',
                    "percent_change": ('{"operation":"percent_change","column":"...",'
                                        '"group_column":"region|period","from":"...","to":"..."}'),
                }
                result = (f"Invalid arguments for calculate {operation!r}. Expected {schemas[operation]}."
                          if isinstance(operation, str) and operation in schemas else
                          "Invalid calculate arguments. Use a documented operation and its required fields.")
            else:
                result = "Action rejected. Use one documented tool with valid JSON arguments."
        reported_tool = parsed.get("tool") if isinstance(parsed, dict) else None
        if not isinstance(reported_tool, str):
            reported_tool = None
        info = {"milestones": list(self.milestones), "terminal_correct": self.reward == 10,
                "retrieved_required_row_ids": sorted(self.seen_required_row_ids),
                "retrieved_fraction": float(self.milestones[0]),
                "task_seed": self.task.seed, "tool": reported_tool}
        self.last_observation = result
        return result, self.reward, self.done, info


def make_cdpo_env(task: AnalysisTask) -> DataAnalysisEnv:
    """Build the episode-local compact receipt variant used by both CDPO arms."""
    return DataAnalysisEnv(task, compact_receipts=True)


def parse_numeric_answer(text: str, *, allow_receipt: bool = False) -> Decimal | None:
    """Parse only a strict submitted numeric answer; no extraction or repair."""
    if not isinstance(text, str):
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict) or parsed.get("tool") != "submit" or set(parsed) != {"tool", "arguments"}:
        return None
    arguments = parsed["arguments"]
    if not isinstance(arguments, dict) or (
        set(arguments) != {"answer"} and not (allow_receipt and set(arguments) == {"answer", "receipt"})
    ):
        return None
    return _decimal(arguments["answer"])


def group_advantages(episodes: list[dict[str, Any]], *, v3: bool) -> torch.Tensor:
    """Use Open Instruct's binary GRPO baseline and unchanged V3 recovery transform."""
    return _group_advantages_with_info(episodes, v3=v3)[0]


def _group_advantages_with_info(
    episodes: list[dict[str, Any]], *, v3: bool, cost_mode: str | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if len(episodes) != GROUP_SIZE:
        raise ValueError("GRPO group must contain exactly four responses")
    if cost_mode is not None:
        if cost_mode not in {"sol", "lce"} or v3:
            raise ValueError("Invalid efficiency reward mode")
        correct = [episode["reward"] == 10 for episode in episodes]
        costs = [sum(len(t["sample"]) + (len(t["prefix"]) if cost_mode == "lce" else 0)
                     for t in episode["turns"]) for episode in episodes]
        if min(costs) <= 0:
            raise ValueError("Efficiency reward requires nonempty trajectories")
        best = min((cost for cost, ok in zip(costs, correct, strict=True) if ok), default=0)
        rewards = [10 * (1 - 0.1 * (1 - best / cost)) if ok else 0.0
                   for cost, ok in zip(costs, correct, strict=True)]
        values = torch.tensor(rewards, dtype=torch.float64)
        std = float(values.std(unbiased=False))
        advantages = ((values - values.mean()) / (std or 1)).float()
        return advantages, {"applied": False, "excluded_invalid": False, "branch": cost_mode,
                            "efficiency": {"costs": costs, "shaped_rewards": rewards,
                                           "advantages": advantages.tolist(), "successes": sum(correct)}}
    correct = [episode["reward"] == 10 for episode in episodes]
    predictions = [episode.get("prediction") for episode in episodes]
    truth = episodes[0]["ground_truth"]
    if any(episode["ground_truth"] != truth for episode in episodes):
        raise ValueError("All responses in a group must share ground truth")
    values = torch.tensor(correct, dtype=torch.float32)
    std = float(values.std(unbiased=False))
    baseline_scale = 1.0 / std if std else 1.0
    if V4_ENABLED and v3:
        return _v4_advantages(values, baseline_scale, episodes)
    recovery = RecoveryConfig(recover_all_incorrect=v3, refine_mixed=False)
    advantages, info = apply_incorrect_signal_recovery(correct, predictions, truth, config=recovery,
                                                       baseline_scale=baseline_scale)
    return torch.tensor(advantages, dtype=torch.float32), info


def _v4_advantages(values: torch.Tensor, baseline_scale: float, episodes: list[dict[str, Any]]):
    baseline = (values - values.mean()) * baseline_scale
    failed = values == 0
    delta = torch.zeros_like(baseline)
    if int(failed.sum()) >= 2:
        progress = torch.tensor([0.5 * sum(row["milestones"]) for row in episodes], dtype=torch.float64)
        if not bool(torch.isfinite(progress).all()) or bool(((progress < 0) | (progress > 1)).any()):
            raise ValueError("Invalid verified progress")
        centered = progress[failed] - progress[failed].mean()
        if bool((centered != 0).any()):
            alpha = 0.25
            if bool((~failed).any()):
                positive = centered > 0
                alpha = min(alpha, float((-0.5 * baseline[failed][positive] / centered[positive]).min()))
            delta[failed] = (alpha * centered).to(delta)
    return baseline + delta, {"applied": bool(delta.any()), "excluded_invalid": False,
                              "branch": "verified_progress", "delta": delta.tolist()}


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))
    temporary.replace(path)


@contextlib.contextmanager
def regional_training_writer_lock(output_dir: Path):
    """Serialize legacy and segmented regional writers; the Modal entrypoint also has limit=1."""
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = output_dir / ".regional-training.lock"
    with lock_path.open("a") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _json_upsert_update(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    rows = [row for row in rows if row.get("update") != record["update"]]
    rows.append(record)
    rows.sort(key=lambda row: row["update"])
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    temporary.replace(path)


class LoRALinear(nn.Module):
    """Minimal FP32 trainable LoRA adapter around a frozen linear projection."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base_output = self.base(inputs)
        adapter_input = self.dropout(inputs).float()
        update = F.linear(F.linear(adapter_input, self.lora_A), self.lora_B) * self.scale
        return base_output + update.to(base_output.dtype)


def inject_lora(model: nn.Module, *, rank: int = 8, alpha: float = 16, dropout: float = 0.0,
                targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")) -> int:
    """Freeze base weights and replace supported target linear layers in place."""
    model.requires_grad_(False)

    def visit(parent: nn.Module) -> int:
        replaced = 0
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and name in targets:
                setattr(parent, name, LoRALinear(child, rank, alpha, dropout))
                replaced += 1
            else:
                replaced += visit(child)
        return replaced

    count = visit(model)
    if count == 0:
        raise ValueError("No LoRA target modules found in model")
    if any(parameter.requires_grad for name, parameter in model.named_parameters() if "lora_" not in name):
        raise ValueError("Base model parameter unexpectedly trainable")
    return count


@torch.no_grad()
def sample_response(model: nn.Module, tokenizer: Any, prefix: list[int], *, generator: torch.Generator,
                    temperature: float = TEMPERATURE, max_new_tokens: int = MAX_ACTION_TOKENS,
                    greedy: bool = False) -> dict[str, Any]:
    """Sample using uncached full-prefix forwards; the learner reuses this exact scoring path."""
    device = next(model.parameters()).device
    sample: list[int] = []
    behavior: list[float] = []
    for _ in range(max_new_tokens):
        ids = torch.tensor([prefix + sample], dtype=torch.long, device=device)
        mask = torch.ones_like(ids)
        positions = torch.arange(ids.shape[1], device=device).unsqueeze(0)
        logits = model(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False).logits[0, -1]
        distribution = (logits.float() / temperature).log_softmax(-1)
        token = logits.argmax().item() if greedy else torch.multinomial(distribution.exp(), 1, generator=generator).item()
        sample.append(token)
        behavior.append(float(distribution[token].detach()))
        text = tokenizer.decode(sample, skip_special_tokens=True)
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and parsed.get("tool") in {"retrieve", "calculate", "submit"}:
                break
        except json.JSONDecodeError:
            pass
        if tokenizer.eos_token_id is not None and token == tokenizer.eos_token_id:
            break
    return {"prefix": prefix, "sample": sample, "sample_mask": [1] * len(sample),
            "behavior_logprobs": behavior, "text": tokenizer.decode(sample, skip_special_tokens=True)}


def score_response(model: nn.Module, turn: dict[str, Any], *, temperature: float = TEMPERATURE) -> torch.Tensor:
    """Score sampled tokens with the same full-prefix FP32 normalization used at generation."""
    prefix, sample = turn["prefix"], turn["sample"]
    sample_mask = turn.get("sample_mask", turn.get("action_mask"))
    if not sample or len(sample) != len(turn["behavior_logprobs"]) or sample_mask != [1] * len(sample):
        raise ValueError("Sampled tokens, masks, and behavior logprobs must align")
    return torch.stack(list(_score_tokens(model, prefix, sample, temperature)))


def _score_tokens(model, prefix, sample, temperature):
    device = next(model.parameters()).device
    for index, token in enumerate(sample):
        ids = torch.tensor([prefix + sample[:index]], dtype=torch.long, device=device)
        positions = torch.arange(ids.shape[1], device=device).unsqueeze(0)
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                       position_ids=positions, use_cache=False).logits[0, -1]
        yield (logits.float() / temperature).log_softmax(-1)[token]


def response_parity(model: nn.Module, turns: list[dict[str, Any]], *, mean_limit: float = 0.05,
                    max_limit: float = 0.25) -> dict[str, Any]:
    errors = []
    for turn in turns:
        actual = score_response(model, turn)
        expected = torch.tensor(turn["behavior_logprobs"], dtype=actual.dtype, device=actual.device)
        errors.append((actual.detach() - expected).abs())
    flat = torch.cat(errors)
    result = {"mean_abs_error": float(flat.mean()), "max_abs_error": float(flat.max()),
              "tokens": flat.numel()}
    result["passed"] = bool(torch.isfinite(flat).all() and result["mean_abs_error"] <= mean_limit and
                            result["max_abs_error"] <= max_limit)
    return result


def _render_prefix(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    # Transformers returns a BatchEncoding by default; list(BatchEncoding) yields
    # field names, not token IDs. Request the native list form explicitly.
    result = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=False
    )
    if isinstance(result, torch.Tensor):
        result = result.tolist()
    if not isinstance(result, (list, tuple)):
        raise TypeError(f"Chat template returned {type(result).__name__}, expected token IDs")
    if result and isinstance(result[0], (list, tuple)):
        if len(result) != 1:
            raise ValueError("Expected one unbatched conversation from the chat template")
        result = result[0]
    if any(not isinstance(token, Integral) or isinstance(token, bool) for token in result):
        sample = list(result[:4])
        raise TypeError(
            f"Chat template returned non-integer token IDs: type={type(result[0]).__name__}, "
            f"values={sample!r}"
        )
    return [int(token) for token in result]


def _final_turn_instruction(turn_index: int, max_turns: int) -> str:
    return f"FINAL TURN {turn_index + 1} OF {max_turns}: {SCALAR_SUBMISSION_INSTRUCTION}"


def rollout(model: nn.Module, tokenizer: Any, task: AnalysisTask, *, seed: int,
            max_turns: int = MAX_TURNS, context_limit: int = MAX_CONTEXT_TOKENS,
            greedy: bool = False, env_factory: Callable[[AnalysisTask], Any] = DataAnalysisEnv,
            prompt: str = PROMPT, allow_early_submit: bool = False,
            profile_timing: bool = False,
            after_turn: Callable[..., bool] | None = None) -> dict[str, Any]:
    prior_mode = model.training
    model.eval()
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    env = env_factory(task)
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": env.last_observation}]
    turns = []
    timing = {"generation_seconds": 0.0, "parity_scoring_seconds": 0.0,
              "environment_step_seconds": 0.0} if profile_timing else None
    for turn_index in range(max_turns):
        if turn_index == max_turns - 1:
            messages[-1]["content"] += "\n" + _final_turn_instruction(turn_index, max_turns)
        prefix = _render_prefix(tokenizer, messages)
        if len(prefix) + MAX_ACTION_TOKENS > context_limit:
            raise ValueError("Knowledge-work context limit exceeded")
        phase_started = time.perf_counter() if profile_timing else 0.0
        turn = sample_response(model, tokenizer, prefix, generator=generator, greedy=greedy)
        if timing is not None:
            timing["generation_seconds"] += time.perf_counter() - phase_started
            phase_started = time.perf_counter()
        observation, reward, done, info = env.step(
            turn["text"], submission_turn=None if allow_early_submit else (turn_index == max_turns - 1)
        )
        if timing is not None:
            timing["environment_step_seconds"] += time.perf_counter() - phase_started
        turn.update({"observation": observation, "action_mask": turn.pop("sample_mask"),
                     "policy_seed": seed, "milestones": info["milestones"],
                     "retrieved_required_row_ids": info["retrieved_required_row_ids"],
                     "retrieved_fraction": info["retrieved_fraction"]})
        phase_started = time.perf_counter() if profile_timing else 0.0
        with torch.no_grad():
            turn["parity_logprobs"] = score_response(model, turn).cpu().tolist()
        if timing is not None:
            timing["parity_scoring_seconds"] += time.perf_counter() - phase_started
        turns.append(turn)
        messages.extend([{"role": "assistant", "content": turn["text"]}, {"role": "user", "content": observation}])
        if after_turn is not None and after_turn(turn, done=done):
            break
        if done:
            break
    prediction = parse_numeric_answer(
        turns[-1]["text"], allow_receipt=getattr(env, "compact_receipts", False)
    ) if turns else None
    truncated = not env.done
    if truncated:
        env.done = True
        env.reward = 0
    errors = [abs(actual - expected) for turn in turns
              for actual, expected in zip(turn["parity_logprobs"], turn["behavior_logprobs"], strict=True)]
    parity = {"mean_abs_error": sum(errors) / len(errors) if errors else math.inf,
              "max_abs_error": max(errors, default=math.inf), "tokens": len(errors)}
    parity["passed"] = parity["mean_abs_error"] <= 0.05 and parity["max_abs_error"] <= 0.25
    model.train(prior_mode)
    result = {"task_seed": task.seed, "dataset_sha256": dataset_fingerprint(task), "turns": turns,
            "milestones": list(env.milestones), "retrieved_required_row_ids": sorted(env.seen_required_row_ids),
            "calculation_receipts": [{k: v for k, v in receipt.items() if k != "result_value"}
                                      for receipt in env.calculation_receipts.values()],
            "retrieval_history": env.retrieval_history,
            "collected_row_ids": sorted({rid for record in env.retrieval_history for rid in record["row_ids"]}),
            "data_snapshots": {
                "collected_rows": [row for row in task.rows if row["row_id"] in
                                    {rid for record in env.retrieval_history for rid in record["row_ids"]}],
                "consumed_rows_by_receipt": {receipt: [row for row in task.rows if row["row_id"] in record["row_ids"]]
                                              for receipt, record in env.calculation_receipts.items()},
            },
            "submission_attribution": env.submission_attribution,
            "retrieved_fraction": float(env.milestones[0]), "reward": env.reward,
            "prediction": None if prediction is None else str(prediction), "ground_truth": str(task.answer),
            "finished": env.done, "truncated": truncated, "turn_count": len(turns), "parity": parity,
            "protocol_sha256": PROTOCOL_SHA256, "model_revision": MODEL_REVISION, "sampling_seed": seed}
    if timing is not None:
        result["profiling"] = timing
    return result


def _optimizer_advantages(episodes: list[dict[str, Any]], *, v3: bool) -> torch.Tensor:
    return group_advantages(episodes, v3=v3)


def _loss_denominator(group_tokens: int, response_tokens: int, *, cost_mode: str | None) -> int:
    return GROUP_SIZE * response_tokens if cost_mode is not None else group_tokens


def update_group(model: nn.Module, optimizer: torch.optim.Optimizer, episodes: list[dict[str, Any]], *,
                 v3: bool, max_grad_norm: float = 1.0, cost_mode: str | None = None) -> dict[str, Any]:
    """Perform one AdamW group update with the arm's clipped loss reduction."""
    from open_instruct import grpo_utils  # noqa: PLC0415 - keep environment-only CPU imports lightweight

    if len(episodes) != GROUP_SIZE:
        raise ValueError("Optimizer update requires one complete four-response group")
    advantages, recovery_info = _group_advantages_with_info(episodes, v3=v3, cost_mode=cost_mode)
    advantages = advantages.to(next(model.parameters()).device)
    token_count = sum(len(turn["sample"]) for episode in episodes for turn in episode["turns"])
    if token_count == 0:
        raise ValueError("Cannot optimize an empty response group")
    config = grpo_utils.GRPOLossType.dapo
    optimizer.zero_grad(set_to_none=True)
    model.train()
    losses = []
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    recovery_gradients = {}
    for index, (episode, advantage) in enumerate(zip(episodes, advantages, strict=True)):
        response_tokens = sum(len(turn["sample"]) for turn in episode["turns"])
        denominator = _loss_denominator(token_count, response_tokens, cost_mode=cost_mode)
        adjustment = recovery_info.get("delta", [0.0] * GROUP_SIZE)[index]
        for turn in episode["turns"]:
            sample = turn["sample"]
            if not sample or turn["action_mask"] != [1] * len(sample):
                raise ValueError("Action mask does not align with scored response tokens")
            scores = _score_tokens(model, turn["prefix"], sample, TEMPERATURE)
            for current, old in zip(scores, turn["behavior_logprobs"], strict=True):
                ratio = (current - old).exp()
                pg_loss, _, _ = grpo_utils.compute_grpo_loss(
                    current, ratio, advantage, None,
                    SimpleNamespace(loss_fn=config, clip_lower=0.2, clip_higher=0.2), torch.ones_like(current),
                )
                loss = pg_loss / denominator
                if adjustment:
                    baseline_loss, _, _ = grpo_utils.compute_grpo_loss(
                        current, ratio, advantage - adjustment, None,
                        SimpleNamespace(loss_fn=config, clip_lower=0.2, clip_higher=0.2), torch.ones_like(current),
                    )
                    gradients = torch.autograd.grad(
                        loss - baseline_loss / token_count, trainable, retain_graph=True, allow_unused=True,
                    )
                    for parameter_index, gradient in enumerate(gradients):
                        if gradient is not None:
                            if parameter_index not in recovery_gradients:
                                recovery_gradients[parameter_index] = gradient.detach()
                            else:
                                recovery_gradients[parameter_index].add_(gradient.detach())
                loss.backward()
                losses.append(float(loss.detach()))
    recovery_grad_norm = math.sqrt(sum(
        float(gradient.float().square().sum()) for gradient in recovery_gradients.values()
    ))
    if not math.isfinite(recovery_grad_norm):
        raise FloatingPointError("Nonfinite V4 recovery gradient")
    recovery_gradients.clear()
    norm = torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
    optimizer.step()
    if not torch.isfinite(norm) or any(not torch.isfinite(parameter).all() for parameter in trainable):
        raise FloatingPointError("Nonfinite LoRA optimizer update")
    recovered_episode_mask = (advantages.detach().cpu() != 0) if v3 and recovery_info["applied"] else torch.zeros(
        GROUP_SIZE, dtype=torch.bool
    )
    recovered_response_count = int(recovered_episode_mask.sum())
    recovered_token_count = sum(
        len(episode["turns"][turn_index]["sample"])
        for episode_index, episode in enumerate(episodes) if recovered_episode_mask[episode_index]
        for turn_index in range(len(episode["turns"]))
    )
    v4_metrics = {}
    if V4_ENABLED:
        delta = recovery_info.get("delta", [0.0] * GROUP_SIZE)
        changed_tokens = [
            sum(len(turn["sample"]) for turn in episode["turns"]) if adjustment else 0
            for episode, adjustment in zip(episodes, delta, strict=True)
        ]
        mixed = any(episode["reward"] == 10 for episode in episodes)
        v4_metrics = {
            "newly_recovered_tokens": 0 if mixed else sum(changed_tokens),
            "refined_tokens": sum(changed_tokens) if mixed else 0,
            "recovery_adjustment_abs_mass": sum(map(abs, delta)),
            "recovery_grad_norm": recovery_grad_norm,
            "positive_credit": [
                {"task_family": make_task(episode["task_seed"]).family, "prediction": episode["prediction"],
                 "ground_truth": episode["ground_truth"], "milestones": episode["milestones"],
                 "whole_trajectory_tokens": tokens, "adjustment": adjustment}
                for episode, tokens, adjustment in zip(episodes, changed_tokens, delta, strict=True)
                if adjustment > 0
            ],
        }
        recovered_response_count = sum(value != 0 for value in delta)
        recovered_token_count = sum(changed_tokens)
    efficiency = {"efficiency": recovery_info["efficiency"]} if cost_mode else {}
    return {**v4_metrics, **efficiency, "loss": sum(losses), "grad_norm": float(norm), "optimizer_steps": 1,
            "scored_tokens": token_count, "nonzero_gradient_step": bool(float(norm) > 0),
            "v3_activated": bool(v3 and recovery_info["applied"]),
            "recovered_advantage_abs_sum": v4_metrics["recovery_adjustment_abs_mass"] if V4_ENABLED else
            (float(advantages.abs().sum().detach().cpu()) if v3 and recovery_info["applied"] else 0.0),
            "recovered_response_count": recovered_response_count,
            "recovered_token_count": recovered_token_count,
            "v3_excluded_invalid": bool(v3 and recovery_info["excluded_invalid"]),
            "v3_exclusion_reason": recovery_info.get("branch") if v3 and not recovery_info["applied"] else None}


def _validate_retrieval_evidence(episode: dict[str, Any]) -> None:
    task = make_task(episode["task_seed"])
    required = set(task.relevant_ids)
    seen: set[int] = set()
    for turn in episode.get("turns", []):
        row_ids = turn.get("retrieved_required_row_ids")
        if not isinstance(row_ids, list) or any(type(row_id) is not int for row_id in row_ids):
            raise ValueError("Trajectory is missing trusted per-turn row evidence")
        current = set(row_ids)
        if current != set(row_ids) or not current <= required or not seen <= current:
            raise ValueError("Trajectory row evidence is duplicated, irrelevant, or nonmonotonic")
        fraction = len(current) / len(required)
        milestones = turn.get("milestones")
        if (turn.get("retrieved_fraction") != fraction or not isinstance(milestones, list) or
                len(milestones) != 2 or milestones[0] != fraction or type(milestones[1]) is not bool):
            raise ValueError("Trajectory per-turn milestone evidence is inconsistent")
        seen = current
    if (episode.get("retrieved_required_row_ids") != sorted(seen) or
            episode.get("retrieved_fraction") != len(seen) / len(required) or
            episode.get("milestones", [None])[0] != len(seen) / len(required)):
        raise ValueError("Trajectory final row evidence does not match its per-turn history")


def save_complete_group(path: Path, episodes: list[dict[str, Any]]) -> None:
    if len(episodes) != GROUP_SIZE or any(not episode.get("finished") for episode in episodes):
        raise ValueError("Only four finished or explicitly turn-capped episodes can be checkpointed")
    task_seed = episodes[0]["task_seed"]
    if any(episode["task_seed"] != task_seed or
           episode["dataset_sha256"] != dataset_fingerprint(make_task(task_seed)) or
           episode["protocol_sha256"] != PROTOCOL_SHA256 or episode["model_revision"] != MODEL_REVISION
           for episode in episodes):
        raise ValueError("Group checkpoint mixes task, dataset, protocol, or model provenance")
    for episode in episodes:
        _validate_retrieval_evidence(episode)
    if {episode["sampling_seed"] for episode in episodes} != {
        attempt_seed(task_seed, attempt) for attempt in range(GROUP_SIZE)
    }:
        raise ValueError("Group checkpoint is missing deterministic per-attempt seeds")
    atomic_write_json(path, {"complete": True, "task_seed": task_seed, "episodes": episodes})


def load_complete_group(path: Path) -> list[dict[str, Any]]:
    record = json.loads(path.read_text())
    episodes = record.get("episodes")
    if record.get("complete") is not True or not isinstance(episodes, list) or len(episodes) != GROUP_SIZE:
        raise ValueError("Incomplete group checkpoint")
    if len({episode["task_seed"] for episode in episodes}) != 1:
        raise ValueError("Checkpoint group contains different tasks")
    task_seed = episodes[0]["task_seed"]
    if any(episode.get("protocol_sha256") != PROTOCOL_SHA256 or
           episode.get("model_revision") != MODEL_REVISION or
           episode.get("dataset_sha256") != dataset_fingerprint(make_task(task_seed))
           for episode in episodes):
        raise ValueError("Checkpoint provenance does not match the frozen protocol")
    for episode in episodes:
        _validate_retrieval_evidence(episode)
    if {episode.get("sampling_seed") for episode in episodes} != {
        attempt_seed(task_seed, attempt) for attempt in range(GROUP_SIZE)
    }:
        raise ValueError("Checkpoint attempts do not match deterministic sampling seeds")
    return episodes


def attempt_seed(task_seed: int, attempt: int) -> int:
    if not 0 <= attempt < GROUP_SIZE:
        raise ValueError("Attempt index is outside the four-response group")
    return 42 + task_seed * 4096 + attempt * 256


def collect_group(model: nn.Module, tokenizer: Any, task_seed: int, *,
                  env_factory: Callable[[AnalysisTask], Any] = DataAnalysisEnv,
                  prompt: str = PROMPT, allow_early_submit: bool = False) -> list[dict[str, Any]]:
    task = make_task(task_seed)
    episodes = [rollout(model, tokenizer, task, seed=attempt_seed(task_seed, attempt),
                        env_factory=env_factory, prompt=prompt, allow_early_submit=allow_early_submit)
                for attempt in range(GROUP_SIZE)]
    if len(episodes) != GROUP_SIZE or any(not episode["finished"] for episode in episodes):
        raise ValueError("Failed to collect a complete response group")
    return episodes


def _group_evidence(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    correctness = [episode["reward"] == 10 for episode in episodes]
    advantages, info = apply_incorrect_signal_recovery(
        correctness, [episode["prediction"] for episode in episodes], episodes[0]["ground_truth"],
        config=RecoveryConfig(recover_all_incorrect=True, refine_mixed=False),
        baseline_scale=1.0 / (torch.tensor(correctness, dtype=torch.float32).std(unbiased=False).item()
                             or 1.0),
    )
    return {"mixed": any(correctness) and not all(correctness), "successes": sum(correctness),
            "all_failed": not any(correctness), "milestone_contrast": len(
                {tuple(episode["milestones"]) for episode in episodes}) > 1,
            "v3_applied": bool(info["applied"]), "v3_excluded_invalid": bool(info["excluded_invalid"]),
            "advantages": advantages.tolist(), "recovery": info}


def _load_policy(device: torch.device, *, lora_seed: int = LORA_INITIALIZATION_SEED) -> tuple[nn.Module, Any]:
    verify_protocol()
    if device.type != "cuda" or torch.cuda.device_count() != 1:
        raise ValueError("This GPU path requires exactly one visible CUDA device")
    snapshot = snapshot_download(
        MODEL_NAME, revision=MODEL_REVISION, cache_dir=os.environ.get("KNOWLEDGE_WORK_MODEL_CACHE"),
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to(device)
    torch.manual_seed(lora_seed)
    inject_lora(model, rank=LORA_CONFIG["rank"], alpha=LORA_CONFIG["alpha"],
                dropout=LORA_CONFIG["dropout"])
    model.config.use_cache = False
    model.eval()
    return model, tokenizer


def _adapter_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: parameter.detach().cpu().clone() for name, parameter in model.named_parameters()
            if "lora_" in name}


def _adapter_fingerprint(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(json.dumps(list(value.shape)).encode())
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _require_adapter_match(state: dict[str, torch.Tensor], expected_sha256: str) -> str:
    actual = _adapter_fingerprint(state)
    if actual != expected_sha256:
        raise ValueError("Training arm initial adapter differs from the pretraining checkpoint")
    return actual


def _load_adapter_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    parameters = dict(model.named_parameters())
    expected = {name for name in parameters if "lora_" in name}
    if set(state) != expected:
        raise ValueError("Adapter checkpoint does not match the model's LoRA layout")
    with torch.no_grad():
        for name, value in state.items():
            parameters[name].copy_(value.to(parameters[name]))


def _adapter_max_change(model: nn.Module, baseline: dict[str, torch.Tensor]) -> float:
    parameters = dict(model.named_parameters())
    return max(float((parameters[name].detach().cpu() - value).abs().max()) for name, value in baseline.items())


def _save_training_state(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer,
                         arm: str, completed_updates: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({"arm": arm, "completed_updates": completed_updates, "protocol_sha256": PROTOCOL_SHA256,
                "training_seeds": list(TRAIN_TASK_SEEDS),
                "adapter": _adapter_state(model),
                "optimizer": optimizer.state_dict(), "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}, temporary)
    temporary.replace(path)


def _restore_training_state(state: dict[str, Any], model: nn.Module, optimizer: torch.optim.Optimizer,
                            *, arm: str, target_updates: int) -> int:
    if (state.get("arm") != arm or state.get("protocol_sha256") != PROTOCOL_SHA256 or
            state.get("training_seeds") != list(TRAIN_TASK_SEEDS)):
        raise ValueError("Checkpoint arm or frozen protocol/cohort provenance does not match")
    completed = state.get("completed_updates")
    if not isinstance(completed, int) or not 0 <= completed <= target_updates:
        raise ValueError("Checkpoint update boundary is incompatible with the requested stage")
    _load_adapter_state(model, state["adapter"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"].to(device="cpu", dtype=torch.uint8))
    if torch.cuda.is_available() and state.get("cuda_rng"):
        torch.cuda.set_rng_state_all([rng.to(device="cpu", dtype=torch.uint8) for rng in state["cuda_rng"]])
    return completed


def run_feasibility(output_dir: Path, *, task_seeds: tuple[int, ...] = FEASIBILITY_TASK_SEEDS) -> dict[str, Any]:
    """Run a preregistered 8-group/32-rollout initial-policy feasibility gate."""
    started = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)
    if len(set(task_seeds)) != len(task_seeds) or not task_seeds:
        raise ValueError("Feasibility task seeds must be unique and nonempty")
    if task_seeds != FEASIBILITY_TASK_SEEDS:
        raise ValueError("Qualification seeds must match the preregistered fresh feasibility cohort")
    split_task_seeds()
    model, tokenizer = _load_policy(torch.device("cuda"))
    groups = []
    for task_seed in task_seeds:
        group_path = output_dir / "groups" / f"task-{task_seed:05d}.json"
        episodes = load_complete_group(group_path) if group_path.exists() else collect_group(model, tokenizer, task_seed)
        if not group_path.exists():
            save_complete_group(group_path, episodes)
        groups.append((task_seed, episodes, _group_evidence(episodes)))

    all_episodes = [episode for _, group, _ in groups for episode in group]
    if any((episode["reward"] == 10) !=
           (_decimal(episode["prediction"]) == _decimal(episode["ground_truth"])) for episode in all_episodes):
        raise ValueError("Stored rewards fail independent numeric verification")
    mixed = [(seed, group) for seed, group, evidence in groups if evidence["mixed"]]
    recovery = [(seed, group) for seed, group, evidence in groups
                if evidence["all_failed"] and evidence["milestone_contrast"] and evidence["v3_applied"]]
    successes = sum(episode["reward"] == 10 for episode in all_episodes)
    parity_passed = all(episode["parity"]["passed"] for episode in all_episodes)

    baseline_update = None
    v3_update = None
    initial_adapter = _adapter_state(model)
    if parity_passed and mixed and recovery:
        baseline_optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], **ADAMW_CONFIG)
        before = _adapter_state(model)
        baseline_update = update_group(model, baseline_optimizer, mixed[0][1], v3=False)
        baseline_update["max_adapter_change"] = _adapter_max_change(model, before)
        baseline_update["passed"] = baseline_update["grad_norm"] > 0 and baseline_update["max_adapter_change"] > 0
        baseline_update["updates_discarded"] = True
        del baseline_optimizer
    if parity_passed and mixed and recovery:
        _load_adapter_state(model, initial_adapter)
        v3_optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], **ADAMW_CONFIG)
        before = _adapter_state(model)
        v3_update = update_group(model, v3_optimizer, recovery[0][1], v3=True)
        v3_update["max_adapter_change"] = _adapter_max_change(model, before)
        v3_update["passed"] = v3_update["grad_norm"] > 0 and v3_update["max_adapter_change"] > 0
        v3_update["updates_discarded"] = True
        del v3_optimizer
        _load_adapter_state(model, initial_adapter)

    result = {"model": MODEL_NAME, "revision": MODEL_REVISION, "protocol_sha256": PROTOCOL_SHA256,
              "cohort": "feasibility-v2",
              "groups": len(groups),
              "attempts": len(all_episodes), "terminal_successes": successes,
              "mixed_groups": len(mixed), "eligible_all_failed_milestone_contrast_groups": len(recovery),
              "baseline_optimizer_update": baseline_update, "v3_optimizer_update": v3_update,
              "parity_passed": parity_passed,
              "sampled_tokens": sum(len(turn["sample"]) for episode in all_episodes for turn in episode["turns"]),
              "runtime_seconds": time.monotonic() - started,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
              "passed": bool(parity_passed and successes and mixed and recovery and baseline_update and v3_update and
                              baseline_update.get("passed") and v3_update.get("passed")),
              "group_evidence": [{"seed": seed, **evidence} for seed, _, evidence in groups]}
    atomic_write_json(output_dir / "feasibility-result.json", result)
    del model
    torch.cuda.empty_cache()
    return result


def train_arm(arm: str, output_dir: Path, *, updates: int = UPDATES_PER_ARM,
              expected_initial_adapter_sha256: str | None = None,
              deadline_monotonic: float | None = None,
              persist: Callable[[], None] | None = None,
              before_group: Callable[[int, Path], None] | None = None,
              rollout_env_factory: Callable[[AnalysisTask], Any] = DataAnalysisEnv,
              rollout_prompt: str = PROMPT, allow_early_submit: bool = False) -> dict[str, Any]:
    regional_lce_segment = (PROTOCOL_SHA256 == LCE_REGIONAL_SHA256 and arm in {"sol", "lce"} and
                            updates in range(2, 25, 2))
    if arm not in {"baseline", "v3", "sol", "lce"} or (updates not in (4, 8, 16, 20, 40) and not (
        updates == 24 and PROTOCOL_SHA256 == LCE_REGIONAL_SHA256 and arm in {"sol", "lce"}
    ) and not regional_lce_segment):
        raise ValueError("Training target must be a preregistered cumulative stage boundary")
    model, tokenizer = _load_policy(torch.device("cuda"))
    if persist:
        persist()
    initial_adapter_sha256 = _adapter_fingerprint(_adapter_state(model))
    if expected_initial_adapter_sha256 is not None:
        initial_adapter_sha256 = _require_adapter_match(_adapter_state(model), expected_initial_adapter_sha256)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], **ADAMW_CONFIG)
    state_path = output_dir / "checkpoints" / arm / "latest.pt"
    start = 0
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        start = _restore_training_state(state, model, optimizer, arm=arm, target_updates=updates)
        if start > updates:
            raise ValueError("Checkpoint is already beyond the requested cumulative stage boundary")
    metrics_path = output_dir / f"{arm}-training.jsonl"
    for update in range(start, updates):
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            raise TimeoutError("Cumulative staged experiment deadline reached before optimizer update")
        task_seed = TRAIN_TASK_SEEDS[update]
        group_path = output_dir / "groups" / arm / f"update-{update:03d}.json"
        if not group_path.exists() and before_group:
            before_group(update, group_path)
        episodes = (load_complete_group(group_path) if group_path.exists() else
                    collect_group(model, tokenizer, task_seed, env_factory=rollout_env_factory,
                                  prompt=rollout_prompt, allow_early_submit=allow_early_submit))
        if not group_path.exists():
            save_complete_group(group_path, episodes)
            if persist:
                persist()
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            raise TimeoutError("Cumulative staged experiment deadline reached after complete-group persistence")
        for episode in episodes:
            _require_episode_parity(episode)
        result = update_group(model, optimizer, episodes, v3=arm == "v3",
                              cost_mode=arm if arm in {"sol", "lce"} else None)
        _json_upsert_update(metrics_path, {"arm": arm, "update": update + 1, "task_seed": task_seed, **result})
        _save_training_state(state_path, model, optimizer, arm, update + 1)
        if persist:
            persist()
    metrics = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
    if len(metrics) != updates or [row["update"] for row in metrics] != list(range(1, updates + 1)):
        raise ValueError(f"{arm} training is incomplete; refusing to report a comparable final result")
    del optimizer, model
    torch.cuda.empty_cache()
    return {"arm": arm, "completed_updates": updates,
            "training_rollouts": updates * GROUP_SIZE,
            "initial_adapter_sha256": initial_adapter_sha256,
            "v3_activations": sum(row["v3_activated"] for row in metrics),
            "v3_invalid_exclusions": sum(row["v3_excluded_invalid"] for row in metrics),
            "cumulative_recovered_advantage_abs_sum": sum(row["recovered_advantage_abs_sum"] for row in metrics),
            "cumulative_recovered_responses": sum(row["recovered_response_count"] for row in metrics),
            "cumulative_recovered_tokens": sum(row["recovered_token_count"] for row in metrics),
            "nonzero_gradient_steps": sum(row["nonzero_gradient_step"] for row in metrics),
            "training_metrics": metrics}


def evaluate_arm(arm: str, output_dir: Path) -> dict[str, Any]:
    return evaluate_checkpoint(arm, output_dir, updates=UPDATES_PER_ARM, task_seeds=EVAL_TASK_SEEDS,
                              artifact_name=f"{arm}-evaluation.json", seed_offset=20_261_208)


def evaluate_checkpoint(arm: str, output_dir: Path, *, updates: int, task_seeds: tuple[int, ...],
                        artifact_name: str, seed_offset: int,
                        deadline_monotonic: float | None = None,
                        rollout_env_factory: Callable[[AnalysisTask], Any] = DataAnalysisEnv,
                        rollout_prompt: str = PROMPT, allow_early_submit: bool = False) -> dict[str, Any]:
    state = torch.load(output_dir / "checkpoints" / arm / "latest.pt", map_location="cpu", weights_only=False)
    if (state.get("arm") != arm or state.get("protocol_sha256") != PROTOCOL_SHA256 or
            state.get("training_seeds") != list(TRAIN_TASK_SEEDS) or
            state.get("completed_updates") != updates):
        raise ValueError("Refusing to evaluate an incomplete or mismatched training checkpoint")
    model, tokenizer = _load_policy(torch.device("cuda"))
    _load_adapter_state(model, state["adapter"])
    model.eval()
    checkpoint_adapter_sha256 = _adapter_fingerprint(state["adapter"])
    result = evaluate_policy(model, tokenizer, task_seeds, seed_offset=seed_offset,
                             deadline_monotonic=deadline_monotonic, env_factory=rollout_env_factory,
                             prompt=rollout_prompt, allow_early_submit=allow_early_submit)
    result.update({"arm": arm, "completed_updates": updates, "protocol_sha256": PROTOCOL_SHA256,
                   "checkpoint_adapter_sha256": checkpoint_adapter_sha256})
    atomic_write_json(output_dir / artifact_name, result)
    del model
    torch.cuda.empty_cache()
    return result


def _require_episode_parity(episode: dict[str, Any]) -> None:
    parity = episode["parity"]
    if parity["passed"] is not True or not (
        0 <= parity["mean_abs_error"] <= 0.05 and 0 <= parity["max_abs_error"] <= 0.25
    ):
        raise ValueError(f"Behavior logprob parity failed for task {episode['task_seed']}: {parity}")


def evaluate_policy(model: nn.Module, tokenizer: Any, task_seeds: tuple[int, ...], *, seed_offset: int,
                    max_turns: int = MAX_TURNS,
                    deadline_monotonic: float | None = None,
                    env_factory: Callable[[AnalysisTask], Any] = DataAnalysisEnv,
                    prompt: str = PROMPT, allow_early_submit: bool = False) -> dict[str, Any]:
    model.eval()
    episodes = []
    for seed in task_seeds:
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            raise TimeoutError("Cumulative staged experiment deadline reached during evaluation")
        started = time.monotonic()
        episode = rollout(model, tokenizer, make_task(seed), seed=seed_offset + seed, greedy=True,
                          max_turns=max_turns, env_factory=env_factory, prompt=prompt,
                          allow_early_submit=allow_early_submit)
        if PROTOCOL_SHA256 in {LCE_PROTOCOL_SHA256, LCE_REDESIGN_PROTOCOL_SHA256}:
            episode["evaluation_wall_seconds"] = time.monotonic() - started
        episodes.append(episode)
    for episode in episodes:
        _require_episode_parity(episode)
        task = make_task(episode["task_seed"])
        predicted = _decimal(episode["prediction"])
        truth = _decimal(episode["ground_truth"])
        episode["task_family"] = task.family
        episode["numeric_error"] = None if predicted is None or truth is None else str(abs(predicted - truth))
        episode["calculation_completed"] = bool(episode["milestones"][1])
    by_family = {}
    for family in sorted({episode["task_family"] for episode in episodes}):
        family_episodes = [episode for episode in episodes if episode["task_family"] == family]
        by_family[family] = {
            "tasks": len(family_episodes),
            "accuracy": sum(episode["reward"] == 10 for episode in family_episodes) / len(family_episodes),
            "mean_numeric_error": _mean_numeric_error(family_episodes),
            "mean_retrieval_coverage": sum(episode["retrieved_fraction"] for episode in family_episodes) /
            len(family_episodes),
            "calculation_completion_rate": sum(episode["calculation_completed"] for episode in family_episodes) /
            len(family_episodes),
        }
    return {"seeds": list(task_seeds), "accuracy": sum(e["reward"] == 10 for e in episodes) / len(episodes),
            "task_family_accuracy": by_family, "mean_numeric_error": _mean_numeric_error(episodes),
            "mean_retrieval_coverage": sum(episode["retrieved_fraction"] for episode in episodes) / len(episodes),
            "calculation_completion_rate": sum(episode["calculation_completed"] for episode in episodes) /
            len(episodes), "episodes": episodes}


def _exact_mcnemar_v3_harm(baseline: dict[str, Any], v3: dict[str, Any]) -> dict[str, Any]:
    """One-sided exact paired test for baseline wins exceeding V3 wins."""
    base = {row["task_seed"]: row for row in baseline["episodes"]}
    candidate = {row["task_seed"]: row for row in v3["episodes"]}
    if not base or set(base) != set(candidate):
        raise ValueError("Development harm check requires identical nonempty paired task cohorts")
    if any(base[seed]["dataset_sha256"] != candidate[seed]["dataset_sha256"] for seed in base):
        raise ValueError("Development harm check found mismatched task content")
    baseline_only = sum(base[seed]["reward"] == 10 and candidate[seed]["reward"] != 10 for seed in base)
    v3_only = sum(candidate[seed]["reward"] == 10 and base[seed]["reward"] != 10 for seed in base)
    discordant = baseline_only + v3_only
    p_value = (sum(math.comb(discordant, successes) for successes in range(baseline_only, discordant + 1)) /
               (2 ** discordant)) if discordant else 1.0
    return {"baseline_only_successes": baseline_only, "v3_only_successes": v3_only,
            "discordant_pairs": discordant, "one_sided_exact_p_value": p_value,
            "baseline_accuracy": sum(row["reward"] == 10 for row in base.values()) / len(base),
            "v3_accuracy": sum(row["reward"] == 10 for row in candidate.values()) / len(candidate),
            "difference_v3_minus_baseline": (
                sum(row["reward"] == 10 for row in candidate.values()) -
                sum(row["reward"] == 10 for row in base.values())
            ) / len(base),
            "harm_detected": p_value <= 0.025,
            "interpretation": "development-set stopping screen; not a final efficacy test"}


def staged_budget_decision(*, elapsed_seconds: float, work_completed: int,
                           projected_total_seconds: float | None = None,
                           sampled_tokens: int = 0) -> dict[str, Any]:
    """Apply the frozen runtime, token, and conservative cost projections."""
    if elapsed_seconds < 0 or work_completed < 0 or sampled_tokens < 0:
        raise ValueError("Resource accounting values must be nonnegative")
    total_work = 2 * UPDATES_PER_ARM * GROUP_SIZE + 272  # training episodes plus all staged evaluation episodes
    if projected_total_seconds is None:
        projected_total_seconds = (elapsed_seconds * total_work / work_completed if work_completed else
                                   12.6 * 60 * 60)
    if projected_total_seconds < elapsed_seconds:
        projected_total_seconds = elapsed_seconds
    rate = MODAL_L4_USD_PER_SECOND + MODAL_CPU_CORES * MODAL_CPU_USD_PER_CORE_SECOND + \
        MODAL_MEMORY_GIB * MODAL_MEMORY_USD_PER_GIB_SECOND
    remaining_projection = max(0.0, projected_total_seconds - elapsed_seconds)
    projected_total_cost = elapsed_seconds * rate + PROJECTED_COST_MULTIPLIER * remaining_projection * rate + \
        FIXED_COST_RESERVE_USD
    return {"elapsed_seconds": elapsed_seconds, "projected_total_seconds": projected_total_seconds,
            "actual_compute_cost_usd": elapsed_seconds * rate,
            "projected_total_cost_usd": projected_total_cost,
            "projected_remaining_compute_cost_usd": remaining_projection * rate,
            "sampled_tokens": sampled_tokens,
            "token_cap": MAX_EXPERIMENT_SAMPLED_TOKENS,
            "runtime_cap_seconds": MAX_EXPERIMENT_WALL_SECONDS,
            "cost_cap_usd": MAX_STAGE_COMPUTE_USD,
            "eligible": bool(sampled_tokens <= MAX_EXPERIMENT_SAMPLED_TOKENS and
                              projected_total_seconds <= MAX_EXPERIMENT_WALL_SECONDS and
                              projected_total_cost <= MAX_STAGE_COMPUTE_USD)}


def _cumulative_resource_totals(output_dir: Path) -> dict[str, int]:
    training_tokens = 0
    training_rollouts = 0
    for arm in ("baseline", "v3"):
        metrics_path = output_dir / f"{arm}-training.jsonl"
        if metrics_path.exists():
            metrics = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
            if [row["update"] for row in metrics] != list(range(1, len(metrics) + 1)):
                raise ValueError(f"{arm} update metrics are not a complete prefix")
            training_tokens += sum(int(row["scored_tokens"]) for row in metrics)
            training_rollouts += len(metrics) * GROUP_SIZE
    evaluation_tokens = evaluation_episodes = 0
    for path in output_dir.glob("*-evaluation-*.json"):
        record = json.loads(path.read_text())
        if record.get("protocol_sha256") != PROTOCOL_SHA256:
            raise ValueError(f"Evaluation artifact has mismatched protocol provenance: {path.name}")
        evaluation_tokens += _sampled_token_count(record["episodes"])
        evaluation_episodes += len(record["episodes"])
    tokens = training_tokens + evaluation_tokens
    if tokens > MAX_EXPERIMENT_SAMPLED_TOKENS:
        raise ValueError("Cumulative sampled-token cap exceeded")
    return {"training_rollouts": training_rollouts, "evaluation_episodes": evaluation_episodes,
            "sampled_tokens": tokens}


def run_g2_resume_preflight(
    output_dir: Path, *, ledger_path: Path | None = None,
    prepare_snapshot: Callable[[], str] | None = None, billed_compute_usd: float | None = None,
    report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """CPU-only verification of persisted G2 checkpoints, assets, evaluations, and spend."""
    verify_protocol()
    counts, checkpoint_errors = {}, []
    for arm in ("baseline", "v3"):
        path = output_dir / "checkpoints" / arm / "latest.pt"
        if not path.is_file():
            counts[arm] = None
            checkpoint_errors.append(f"Missing persisted {arm} checkpoint")
            continue
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as error:
            counts[arm] = None
            checkpoint_errors.append(f"Cannot read {arm} checkpoint: {error}")
            continue
        counts[arm] = state.get("completed_updates")
        if (state.get("arm") != arm or state.get("completed_updates") != STAGE_UPDATES["G2"] or
                state.get("protocol_sha256") != PROTOCOL_SHA256 or
                state.get("training_seeds") != list(TRAIN_TASK_SEEDS)):
            checkpoint_errors.append(f"Persisted {arm} checkpoint does not match G2 protocol and cohort")
    print(json.dumps({"completed_updates": counts}), flush=True)
    if report is not None:
        report["completed_updates"] = counts
    if checkpoint_errors:
        return {"status": "BLOCKED", "completed_updates": counts, "errors": checkpoint_errors}

    snapshot = (prepare_snapshot() if prepare_snapshot else
                snapshot_download(
                    MODEL_NAME, revision=MODEL_REVISION, cache_dir=os.environ.get("KNOWLEDGE_WORK_MODEL_CACHE"),
                    local_files_only=True,
                ))
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    if not tokenizer.encode("offline tokenizer preflight", add_special_tokens=False):
        raise ValueError("Pinned tokenizer returned no tokens")
    index_files = list(Path(snapshot).glob("*.safetensors.index.json"))
    required_weights = (
        set(json.loads(index_files[0].read_text())["weight_map"].values())
        if index_files else {"model.safetensors"}
    )
    if (not required_weights or not (Path(snapshot) / "config.json").is_file() or
            any(not (path := Path(snapshot) / shard).is_file() or path.stat().st_size == 0
                for shard in required_weights)):
        raise ValueError("Pinned model weight shards are incomplete in the local snapshot")
    if report is not None:
        report["model_snapshot_verified"] = True

    reusable = {}
    pending = []
    for arm in ("baseline", "v3"):
        path = output_dir / f"{arm}-evaluation-g2.json"
        if not path.exists():
            pending.append(arm)
            continue
        artifact = _cached_evaluation(path, task_seeds=DEVELOPMENT_TASK_SEEDS, updates=20,
                                      protocol_sha256=PROTOCOL_SHA256)
        state = torch.load(output_dir / "checkpoints" / arm / "latest.pt", map_location="cpu",
                           weights_only=False)
        if artifact.get("checkpoint_adapter_sha256") != _adapter_fingerprint(state["adapter"]):
            raise ValueError(f"Completed {arm} G2 evaluation does not match its checkpoint")
        reusable[arm] = str(path)
    if not (output_dir / "initial-evaluation-development.json").is_file():
        raise ValueError("Initial development evaluation is missing")

    ledger_file = ledger_path or output_dir / "stage-ledger.json"
    ledger = json.loads(ledger_file.read_text()) if ledger_file.is_file() else None
    if ledger is None or ledger.get("protocol_sha256") != PROTOCOL_SHA256:
        raise ValueError("Cost ledger is missing or has mismatched protocol provenance")
    entries = ledger.get("stages", [])
    if any(entry.get("interrupted") and "compute_cost_usd" not in entry for entry in entries):
        raise ValueError("An interrupted invocation is missing from cumulative cost accounting")
    actual_spend = sum(float(entry["compute_cost_usd"]) for entry in entries)
    persisted_spend = actual_spend
    if billed_compute_usd is not None:
        if not math.isfinite(billed_compute_usd) or billed_compute_usd < 0:
            raise ValueError("Cumulative billed compute must be finite and nonnegative")
        actual_spend = max(actual_spend, billed_compute_usd)
    elapsed = sum(float(entry["runtime_seconds"]) for entry in entries)
    totals = _cumulative_resource_totals(output_dir)
    remaining_eval_episodes = len(pending) * len(DEVELOPMENT_TASK_SEEDS) + 3 * len(EVAL_TASK_SEEDS)
    remaining_updates = sum(max(0, 40 - counts[arm]) for arm in ("baseline", "v3"))
    remaining_episodes = remaining_eval_episodes + remaining_updates * GROUP_SIZE
    remaining_seconds = max(0.0, remaining_episodes * elapsed / max(
        1, totals["training_rollouts"] + totals["evaluation_episodes"]))
    rate = MODAL_L4_USD_PER_SECOND + MODAL_CPU_CORES * MODAL_CPU_USD_PER_CORE_SECOND + \
        MODAL_MEMORY_GIB * MODAL_MEMORY_USD_PER_GIB_SECOND
    projected_remaining_cost = remaining_seconds * rate
    budget_projection = actual_spend + PROJECTED_COST_MULTIPLIER * projected_remaining_cost + FIXED_COST_RESERVE_USD
    if report is not None:
        report.update(remaining_g2_evaluations=pending, reusable_evaluations=reusable,
                      billing_reconciled=billed_compute_usd is not None,
                      persisted_compute_cost_usd=persisted_spend,
                      cumulative_compute_cost_usd=actual_spend,
                      projected_remaining_compute_cost_usd=projected_remaining_cost)
    if totals["sampled_tokens"] + remaining_episodes * MAX_EPISODE_SAMPLED_TOKENS > \
            MAX_EXPERIMENT_SAMPLED_TOKENS:
        raise ValueError("Projected G2/G3 work exceeds the frozen sampled-token cap")
    if elapsed + remaining_seconds > MAX_EXPERIMENT_WALL_SECONDS or budget_projection > MAX_STAGE_COMPUTE_USD:
        raise ValueError("Projected remaining staged work exceeds the frozen runtime or $15 budget")
    return {"status": "PASS", "completed_updates": counts, "reusable_evaluations": reusable,
            "billing_reconciled": billed_compute_usd is not None,
            "gpu_resume_eligible": True,
            "persisted_compute_cost_usd": persisted_spend,
            "remaining_g2_evaluations": pending, "remaining_final_evaluation_episodes": 3 * len(EVAL_TASK_SEEDS),
            "cumulative_compute_cost_usd": actual_spend,
            "projected_remaining_compute_cost_usd": projected_remaining_cost,
            "projected_total_with_margin_and_reserve_usd": budget_projection,
            "sampled_tokens_so_far": totals["sampled_tokens"],
            "remaining_episode_budget": remaining_episodes,
            "model_snapshot": snapshot, "tokenizer_offline_load": "passed",
            "verified_weight_shards": len(required_weights)}


def _cached_evaluation(path: Path, *, task_seeds: tuple[int, ...], updates: int | None,
                       protocol_sha256: str) -> dict[str, Any] | None:
    if not path.exists():
        return None
    result = json.loads(path.read_text())
    if (result.get("protocol_sha256") != protocol_sha256 or result.get("seeds") != list(task_seeds) or
            result.get("completed_updates") != updates):
        raise ValueError(f"Existing evaluation artifact does not match requested stage: {path.name}")
    return result


def _evaluate_initial_cached(output_dir: Path, *, task_seeds: tuple[int, ...], artifact_name: str,
                             seed_offset: int, deadline_monotonic: float | None = None,
                             rollout_env_factory: Callable[[AnalysisTask], Any] = DataAnalysisEnv,
                             rollout_prompt: str = PROMPT, allow_early_submit: bool = False) -> dict[str, Any]:
    path = output_dir / artifact_name
    cached = _cached_evaluation(path, task_seeds=task_seeds, updates=None, protocol_sha256=PROTOCOL_SHA256)
    if cached is not None:
        return cached
    model, tokenizer = _load_policy(torch.device("cuda"))
    result = evaluate_policy(model, tokenizer, task_seeds, seed_offset=seed_offset,
                             deadline_monotonic=deadline_monotonic, env_factory=rollout_env_factory,
                             prompt=rollout_prompt, allow_early_submit=allow_early_submit)
    result.update({"arm": "initial", "completed_updates": None, "protocol_sha256": PROTOCOL_SHA256,
                   "model_revision": MODEL_REVISION})
    atomic_write_json(path, result)
    del model
    torch.cuda.empty_cache()
    return result


def _evaluate_stage_arm(output_dir: Path, arm: str, *, stage: str, updates: int,
                        task_seeds: tuple[int, ...], seed_offset: int,
                        deadline_monotonic: float | None = None,
                        rollout_env_factory: Callable[[AnalysisTask], Any] = DataAnalysisEnv,
                        rollout_prompt: str = PROMPT, allow_early_submit: bool = False) -> dict[str, Any]:
    path = output_dir / f"{arm}-evaluation-{stage.lower()}.json"
    cached = _cached_evaluation(path, task_seeds=task_seeds, updates=updates,
                                protocol_sha256=PROTOCOL_SHA256)
    if cached is not None:
        checkpoint = torch.load(output_dir / "checkpoints" / arm / "latest.pt", map_location="cpu",
                                weights_only=False)
        if (checkpoint.get("completed_updates") != updates or
                cached.get("checkpoint_adapter_sha256") != _adapter_fingerprint(checkpoint["adapter"])):
            raise ValueError("Cached evaluation does not match the exact stage checkpoint")
        return cached
    return evaluate_checkpoint(arm, output_dir, updates=updates, task_seeds=task_seeds,
                               artifact_name=path.name, seed_offset=seed_offset,
                               deadline_monotonic=deadline_monotonic,
                               rollout_env_factory=rollout_env_factory, rollout_prompt=rollout_prompt,
                               allow_early_submit=allow_early_submit)


def _stage_harm_check(output_dir: Path, stage: str, baseline: dict[str, Any],
                      v3: dict[str, Any]) -> dict[str, Any]:
    decision = _exact_mcnemar_v3_harm(baseline, v3)
    atomic_write_json(output_dir / f"development-decision-{stage.lower()}.json", decision)
    return decision


def staged_continuation_decision(stage: str, *, harm_detected: bool, active_recovery_groups: int,
                                budget_eligible: bool) -> dict[str, Any]:
    if stage not in STAGE_UPDATES or active_recovery_groups < 0:
        raise ValueError("Invalid stage or recovery exposure count")
    recovery_eligible = stage != "G2" or active_recovery_groups >= 2
    eligible = bool(stage != "G3" and not harm_detected and recovery_eligible and budget_eligible)
    if stage == "G3":
        status = "complete" if budget_eligible else "over_budget"
    elif harm_detected:
        status = "stop_harm"
    elif not budget_eligible:
        status = "over_budget"
    elif not recovery_eligible:
        status = "inconclusive_recovery_exposure"
    else:
        status = "eligible_to_continue"
    return {"eligible_to_continue": eligible, "status": status,
            "recovery_exposure_eligible": recovery_eligible}


def run_staged_experiment(stage: str, output_dir: Path, *, qualification_evidence_path: Path) -> dict[str, Any]:
    """Run exactly one owner-selected cumulative gate; later gates never run automatically."""
    verify_protocol()
    if stage not in STAGE_UPDATES:
        raise ValueError(f"stage must be one of {tuple(STAGE_UPDATES)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    stage_path = output_dir / f"stage-{stage.lower()}-result.json"
    if stage_path.exists():
        raise ValueError(f"{stage} is already complete; refusing to repeat a stage")
    previous = {"G2": "G1", "G3": "G2"}.get(stage)
    if previous:
        prior_path = output_dir / f"stage-{previous.lower()}-result.json"
        if not prior_path.exists() or json.loads(prior_path.read_text()).get("eligible_to_continue") is not True:
            raise ValueError(f"{stage} requires an eligible completed {previous} and a new owner invocation")
    qualification = verify_qualification_evidence(qualification_evidence_path)
    target_updates = STAGE_UPDATES[stage]
    ledger_path = output_dir / "stage-ledger.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {"protocol_sha256": PROTOCOL_SHA256,
                                                                              "stages": []}
    if ledger.get("protocol_sha256") != PROTOCOL_SHA256:
        raise ValueError("Stage ledger protocol provenance mismatch")
    elapsed_before = sum(float(item["runtime_seconds"]) for item in ledger["stages"])
    if elapsed_before >= MAX_EXPERIMENT_WALL_SECONDS:
        raise ValueError("Cumulative experiment runtime cap is exhausted")
    totals_before = _cumulative_resource_totals(output_dir)
    stage_training_updates = target_updates - (STAGE_UPDATES[previous] if previous else 0)
    stage_evaluation_episodes = {"G1": 48, "G2": 32, "G3": 192}[stage]
    reserved_stage_tokens = (2 * stage_training_updates * GROUP_SIZE + stage_evaluation_episodes) * \
        MAX_EPISODE_SAMPLED_TOKENS
    if totals_before["sampled_tokens"] + reserved_stage_tokens > MAX_EXPERIMENT_SAMPLED_TOKENS:
        raise ValueError("This stage cannot reserve its worst-case sampled tokens within the frozen cap")
    work_completed = totals_before["training_rollouts"] + totals_before["evaluation_episodes"]
    budget_before = staged_budget_decision(elapsed_seconds=elapsed_before, work_completed=work_completed,
                                           sampled_tokens=totals_before["sampled_tokens"])
    if not budget_before["eligible"]:
        raise ValueError("Preregistered cost/runtime projection is over budget before stage start")
    deadline = time.monotonic() + min(MAX_EXPERIMENT_WALL_SECONDS - elapsed_before,
                                      (MAX_STAGE_COMPUTE_USD - FIXED_COST_RESERVE_USD) /
                                      (MODAL_L4_USD_PER_SECOND + MODAL_CPU_CORES * MODAL_CPU_USD_PER_CORE_SECOND +
                                       MODAL_MEMORY_GIB * MODAL_MEMORY_USD_PER_GIB_SECOND) - elapsed_before)
    started = time.monotonic()
    atomic_write_json(output_dir / "experiment-status.json", {
        "status": "in_progress", "active_stage": stage, "protocol_sha256": PROTOCOL_SHA256,
        "qualification_evidence_sha256": qualification["sha256"], "cumulative_target_updates": target_updates,
        "prior_runtime_seconds": elapsed_before, "sampled_tokens_before": totals_before["sampled_tokens"],
    })
    try:
        adapter_path = output_dir / "initial-adapter.json"
        if adapter_path.exists():
            adapter_provenance = json.loads(adapter_path.read_text())
            if adapter_provenance.get("protocol_sha256") != PROTOCOL_SHA256:
                raise ValueError("Initial adapter provenance does not match frozen protocol")
            initial_adapter_sha256 = adapter_provenance["sha256"]
        else:
            model, _ = _load_policy(torch.device("cuda"))
            initial_adapter_sha256 = _adapter_fingerprint(_adapter_state(model))
            atomic_write_json(adapter_path, {"protocol_sha256": PROTOCOL_SHA256,
                                             "model_revision": MODEL_REVISION,
                                             "sha256": initial_adapter_sha256})
            del model
            torch.cuda.empty_cache()

        if stage == "G1":
            _evaluate_initial_cached(output_dir, task_seeds=DEVELOPMENT_TASK_SEEDS,
                                     artifact_name="initial-evaluation-development.json",
                                     seed_offset=20_261_300, deadline_monotonic=deadline)
        arm_results = {}
        for arm in ("baseline", "v3"):
            if time.monotonic() >= deadline:
                raise TimeoutError("Cumulative staged experiment resource deadline reached")
            arm_results[arm] = train_arm(arm, output_dir, updates=target_updates,
                                         expected_initial_adapter_sha256=initial_adapter_sha256,
                                         deadline_monotonic=deadline)
        if arm_results["baseline"]["initial_adapter_sha256"] != arm_results["v3"]["initial_adapter_sha256"]:
            raise ValueError("Matched arms did not retain identical initial adapter tensors")

        if stage in {"G1", "G2"}:
            baseline_eval = _evaluate_stage_arm(output_dir, "baseline", stage=stage, updates=target_updates,
                                               task_seeds=DEVELOPMENT_TASK_SEEDS,
                                               seed_offset=20_261_310 + target_updates,
                                               deadline_monotonic=deadline)
            v3_eval = _evaluate_stage_arm(output_dir, "v3", stage=stage, updates=target_updates,
                                          task_seeds=DEVELOPMENT_TASK_SEEDS,
                                          seed_offset=20_261_310 + target_updates,
                                          deadline_monotonic=deadline)
            harm = _stage_harm_check(output_dir, stage, baseline_eval, v3_eval)
            initial_dev = json.loads((output_dir / "initial-evaluation-development.json").read_text())
            exposure_rows = [json.loads(line) for line in
                             (output_dir / "v3-training.jsonl").read_text().splitlines() if line.strip()]
            active_recovery_groups = [row for row in exposure_rows[:target_updates]
                                      if row["v3_activated"] and row["recovered_response_count"] > 0 and
                                      row["nonzero_gradient_step"] and
                                      (not V4_ENABLED or row["recovery_grad_norm"] > 0) and
                                      math.isfinite(float(row["recovered_advantage_abs_sum"])) and
                                      row["recovered_advantage_abs_sum"] > 0]
            final_evaluation = None
        else:
            baseline_eval = _evaluate_stage_arm(output_dir, "baseline", stage=stage, updates=target_updates,
                                                task_seeds=EVAL_TASK_SEEDS, seed_offset=20_261_208,
                                                deadline_monotonic=deadline)
            v3_eval = _evaluate_stage_arm(output_dir, "v3", stage=stage, updates=target_updates,
                                          task_seeds=EVAL_TASK_SEEDS, seed_offset=20_261_208,
                                          deadline_monotonic=deadline)
            initial_eval = _evaluate_initial_cached(output_dir, task_seeds=EVAL_TASK_SEEDS,
                                                    artifact_name="initial-evaluation-final.json",
                                                    seed_offset=20_261_210, deadline_monotonic=deadline)
            final_evaluation = {"initial": initial_eval, "baseline": baseline_eval, "v3": v3_eval,
                                "paired_accuracy": {
                                    "v3_minus_baseline": paired_accuracy_interval(baseline_eval, v3_eval),
                                    "baseline_minus_initial": paired_accuracy_interval(initial_eval, baseline_eval),
                                    "v3_minus_initial": paired_accuracy_interval(initial_eval, v3_eval),
                                }}
            atomic_write_json(output_dir / "final-evaluation-summary.json", final_evaluation)
            harm = None
            active_recovery_groups = [row for row in arm_results["v3"]["training_metrics"]
                                      if row["v3_activated"] and row["recovered_response_count"] > 0 and
                                      row["nonzero_gradient_step"]]

        totals = _cumulative_resource_totals(output_dir)
        stage_work = totals["training_rollouts"] + totals["evaluation_episodes"]
        elapsed_stage = time.monotonic() - started
        elapsed_total = elapsed_before + elapsed_stage
        budget = staged_budget_decision(elapsed_seconds=elapsed_total, work_completed=stage_work,
                                        sampled_tokens=totals["sampled_tokens"])
        if time.monotonic() >= deadline or not budget["eligible"]:
            raise ValueError("Stage exceeded the frozen cumulative runtime, token, or projected-cost budget")
        gate_decision = staged_continuation_decision(
            stage, harm_detected=bool(harm and harm["harm_detected"]),
            active_recovery_groups=len(active_recovery_groups), budget_eligible=budget["eligible"],
        )
        eligible, status = gate_decision["eligible_to_continue"], gate_decision["status"]
        stage_result = {"stage": stage, "status": status, "eligible_to_continue": eligible,
                        "protocol_sha256": PROTOCOL_SHA256, "qualification_evidence": qualification,
                        "cumulative_target_updates_per_arm": target_updates,
                        "training": arm_results, "development": None if stage == "G3" else
                        {"initial": initial_dev, "baseline": baseline_eval, "v3": v3_eval,
                         "harm_check": harm},
                        "parity_checks_passed": True,
                        "active_v3_recovery_groups": len(active_recovery_groups),
                        "gate_decision": gate_decision,
                        "resource_accounting": {**totals, **budget,
                            "cumulative_rollouts_per_second": stage_work / elapsed_total if elapsed_total else 0.0,
                            "total_experiment_episodes": 592},
                        "stage_runtime_seconds": elapsed_stage, "cumulative_runtime_seconds": elapsed_total,
                        "final_evaluation": final_evaluation}
        atomic_write_json(stage_path, stage_result)
        ledger["stages"].append({"stage": stage, "runtime_seconds": elapsed_stage,
                                 "cumulative_runtime_seconds": elapsed_total,
                                 "sampled_tokens": totals["sampled_tokens"],
                                 "compute_cost_usd": elapsed_stage * (MODAL_L4_USD_PER_SECOND +
                                     MODAL_CPU_CORES * MODAL_CPU_USD_PER_CORE_SECOND +
                                     MODAL_MEMORY_GIB * MODAL_MEMORY_USD_PER_GIB_SECOND),
                                 "eligible_to_continue": eligible})
        atomic_write_json(ledger_path, ledger)
        atomic_write_json(output_dir / "experiment-status.json", {
            "status": status, "last_completed_stage": stage, "protocol_sha256": PROTOCOL_SHA256,
            "stage_result_sha256": hashlib.sha256(stage_path.read_bytes()).hexdigest(),
        })
        return stage_result
    except Exception as error:
        elapsed_stage = time.monotonic() - started
        # An interrupted gate is resumable from the last atomic optimizer checkpoint.
        if not any(item.get("stage") == stage and not item.get("interrupted") for item in ledger["stages"]):
            ledger["stages"].append({"stage": stage, "runtime_seconds": elapsed_stage,
                                     "cumulative_runtime_seconds": elapsed_before + elapsed_stage,
                                     "sampled_tokens_before": totals_before["sampled_tokens"],
                                     "compute_cost_usd": elapsed_stage * (MODAL_L4_USD_PER_SECOND +
                                         MODAL_CPU_CORES * MODAL_CPU_USD_PER_CORE_SECOND +
                                         MODAL_MEMORY_GIB * MODAL_MEMORY_USD_PER_GIB_SECOND),
                                     "interrupted": True})
            atomic_write_json(ledger_path, ledger)
        atomic_write_json(output_dir / "experiment-status.json", {
            "status": "incomplete", "active_stage": stage, "protocol_sha256": PROTOCOL_SHA256,
            "error_type": type(error).__name__, "error": str(error),
            "cumulative_runtime_seconds": elapsed_before + elapsed_stage,
        })
        raise


def _mean_numeric_error(episodes: list[dict[str, Any]]) -> float | None:
    errors = [_decimal(episode.get("numeric_error")) for episode in episodes]
    finite_errors = [error for error in errors if error is not None]
    return None if not finite_errors else float(sum(finite_errors) / len(finite_errors))


def paired_accuracy_interval(left: dict[str, Any], right: dict[str, Any], *,
                             samples: int = EVALUATION_BOOTSTRAP_SAMPLES,
                             seed: int = EVALUATION_BOOTSTRAP_SEED) -> dict[str, Any]:
    """Family-stratified paired bootstrap CI for right-minus-left evaluation accuracy."""
    if samples <= 0:
        raise ValueError("Bootstrap sample count must be positive")
    left_by_seed = {episode["task_seed"]: episode for episode in left["episodes"]}
    right_by_seed = {episode["task_seed"]: episode for episode in right["episodes"]}
    if set(left_by_seed) != set(right_by_seed) or len(left_by_seed) != len(EVAL_TASK_SEEDS):
        raise ValueError("Paired accuracy interval requires identical complete frozen evaluation cohorts")
    families = {}
    for task_seed, left_episode in left_by_seed.items():
        right_episode = right_by_seed[task_seed]
        if left_episode["dataset_sha256"] != right_episode["dataset_sha256"]:
            raise ValueError("Paired evaluation records refer to different task content")
        family = left_episode["task_family"]
        families.setdefault(family, []).append(
            int(right_episode["reward"] == 10) - int(left_episode["reward"] == 10)
        )
    if set(families) != {"regional_total", "regional_mean", "unit_rate", "period_change"} or any(
        len(values) != len(EVAL_TASK_SEEDS) // 4 for values in families.values()
    ):
        raise ValueError("Paired accuracy interval requires 16 paired tasks per frozen family")
    observed = sum(sum(values) for values in families.values()) / len(left_by_seed)
    rng = random.Random(seed)
    bootstrapped = []
    for _ in range(samples):
        total = sum(sum(rng.choice(values) for _ in values) for values in families.values())
        bootstrapped.append(total / len(left_by_seed))
    bootstrapped.sort()

    def percentile(probability: float) -> float:
        position = (len(bootstrapped) - 1) * probability
        lower = math.floor(position)
        upper = math.ceil(position)
        return bootstrapped[lower] + (bootstrapped[upper] - bootstrapped[lower]) * (position - lower)

    method = paired_accuracy_uncertainty_spec()
    method["resamples"] = samples
    if len(EVAL_TASK_SEEDS) == 32:
        method["resampling_unit"] = "paired evaluation task; eight tasks resampled within each family"
    return {"difference_right_minus_left": observed,
            "ci_95": [percentile(0.025), percentile(0.975)],
            "method": method,
            "training_seed_variability": "not estimable: one training seed per arm"}


def _sampled_token_count(episodes: list[dict[str, Any]]) -> int:
    return sum(len(turn["sample"]) for episode in episodes for turn in episode["turns"])


def verify_qualification_evidence(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError("The archived V2 GPU feasibility evidence is missing")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != QUALIFICATION_ARTIFACT_SHA256:
        raise ValueError("Archived GPU feasibility evidence checksum differs from the preregistered artifact")
    gate = json.loads(path.read_text())
    if (gate.get("passed") is not True or gate.get("protocol_sha256") != QUALIFICATION_PROTOCOL_SHA256 or
            gate.get("model") != MODEL_NAME or gate.get("revision") != MODEL_REVISION):
        raise ValueError("Archived feasibility evidence does not match the frozen model/protocol")
    return {"sha256": digest, "protocol_sha256": gate["protocol_sha256"],
            "model": gate["model"], "revision": gate["revision"],
            "passed": gate["passed"], "groups": gate.get("groups"),
            "attempts": gate.get("attempts"), "terminal_successes": gate.get("terminal_successes"),
            "mixed_groups": gate.get("mixed_groups"),
            "eligible_all_failed_milestone_contrast_groups":
                gate.get("eligible_all_failed_milestone_contrast_groups"),
            "parity_passed": gate.get("parity_passed")}


def _lce_eval_metrics(evaluation):
    episodes = evaluation["episodes"]
    inputs = sum(len(t["prefix"]) for e in episodes for t in e["turns"])
    outputs = _sampled_token_count(episodes)
    correct = sum(e["reward"] == 10 for e in episodes)
    tools = repeated = 0
    for episode in episodes:
        seen = set()
        for turn in episode["turns"]:
            try:
                action = json.loads(turn["text"])
            except ValueError:
                continue
            if not isinstance(action, dict):
                continue
            if action.get("tool") in ("retrieve", "calculate", "submit"):
                tools += 1
            if action.get("tool") == "retrieve" and turn["observation"].startswith("Retrieved "):
                key = turn["observation"]
                repeated += key in seen
                seen.add(key)
    return {"input_tokens": inputs, "output_tokens": outputs, "correct": correct,
            "tokens_per_correct": (inputs + outputs) / correct if correct else None,
            "evaluation_wall_seconds": sum(e.get("evaluation_wall_seconds", 0.0) for e in episodes),
            "decoded_tool_calls": tools, "repeated_retrieval_results": repeated,
            "percentage_change_failures": [
                {"task_seed": e["task_seed"], "prediction": e["prediction"], "milestones": e["milestones"]}
                for e in episodes if e["task_family"] == "period_change" and e["reward"] != 10
            ]}


def _lce_token_interval(sol, lce):
    def rows(evaluation):
        return [(sum(len(t["prefix"]) + len(t["sample"]) for t in e["turns"]), e["reward"] == 10)
                for e in evaluation["episodes"]]

    left, right = rows(sol), rows(lce)
    strata = [[i for i, e in enumerate(sol["episodes"]) if e["task_seed"] % 4 == family]
              for family in range(4)]
    rng = random.Random(EVALUATION_BOOTSTRAP_SEED)
    differences = []
    for _ in range(EVALUATION_BOOTSTRAP_SAMPLES):
        indices = [rng.choice(stratum) for stratum in strata for _ in stratum]
        left_correct = sum(left[i][1] for i in indices)
        right_correct = sum(right[i][1] for i in indices)
        if left_correct and right_correct:
            differences.append(sum(right[i][0] for i in indices) / right_correct -
                               sum(left[i][0] for i in indices) / left_correct)
    differences.sort()
    return {"defined_resamples": len(differences), "ci_95": [
        differences[int(q * (len(differences) - 1))] for q in (0.025, 0.975)
    ] if differences else None}


def run_lce_experiment(output_dir: Path, *, stage: str, persist: Callable[[], None]) -> dict[str, Any]:
    global PROTOCOL_SHA256, TRAIN_TASK_SEEDS, EVAL_TASK_SEEDS
    previous = PROTOCOL_SHA256, TRAIN_TASK_SEEDS, EVAL_TASK_SEEDS
    protocol = json.loads(LCE_PROTOCOL_PATH.read_text())
    try:
        PROTOCOL_SHA256 = LCE_PROTOCOL_SHA256
        verify_protocol()
        TRAIN_TASK_SEEDS = tuple(range(*protocol["training_seeds"]))
        EVAL_TASK_SEEDS = tuple(range(*protocol["evaluation_seeds"]))
        historical = set(FEASIBILITY_TASK_SEEDS) | set(DEVELOPMENT_TASK_SEEDS)
        for seeds in ARCHIVED_TASK_SEED_COHORTS.values():
            historical.update(seeds)
        for start, stop in ((44000, 44064), (52000, 52064), (54000, 54040), (55000, 55016), (56000, 56064)):
            historical.update(range(start, stop))
        development = tuple(range(*protocol["development_seeds"]))
        new = [dataset_fingerprint(make_task(s)) for s in TRAIN_TASK_SEEDS + development + EVAL_TASK_SEEDS]
        if len(set(new)) != 56 or set(new) & {dataset_fingerprint(make_task(s)) for s in historical}:
            raise ValueError("SOL/LCE cohorts are not content disjoint")
        output_dir.mkdir(parents=True, exist_ok=True)
        target = protocol["gates"][stage]
        previous_stage = {"G2": "G1", "G3": "G2"}.get(stage)
        if previous_stage:
            previous_result = json.loads((output_dir / f"{previous_stage}-result.json").read_text())
            if previous_result["protocol_sha256"] != PROTOCOL_SHA256:
                raise ValueError("Previous gate protocol mismatch")
        result_path = output_dir / f"{stage}-result.json"
        if result_path.exists():
            return json.loads(result_path.read_text())
        started = time.monotonic()
        runtime_path = output_dir / "runtime.json"
        prior = json.loads(runtime_path.read_text())["elapsed_seconds"] if runtime_path.exists() else 0
        deadline = started + protocol["limits"]["timeout_seconds"] - prior

        def save_progress():
            atomic_write_json(runtime_path, {"elapsed_seconds": prior + time.monotonic() - started})
            persist()

        if time.monotonic() >= deadline:
            raise TimeoutError("SOL/LCE cumulative runtime exhausted")
        if stage == "G1":
            _evaluate_initial_cached(
                output_dir, task_seeds=EVAL_TASK_SEEDS, artifact_name="sealed/initial-holdout.json",
                seed_offset=20_261_208, deadline_monotonic=deadline,
            )
            save_progress()
        cohort = EVAL_TASK_SEEDS if stage == "G3" else development
        initial_path = "sealed/initial-holdout.json" if stage == "G3" else "initial-development.json"
        initial = _evaluate_initial_cached(
            output_dir, task_seeds=cohort, artifact_name=initial_path,
            seed_offset=20_261_208, deadline_monotonic=deadline,
        )
        save_progress()
        training, evaluations = {}, {"initial": initial}
        fingerprint = None
        for arm in ("sol", "lce"):
            training[arm] = train_arm(arm, output_dir, updates=target, expected_initial_adapter_sha256=fingerprint,
                                      deadline_monotonic=deadline, persist=save_progress)
            fingerprint = training[arm]["initial_adapter_sha256"]
            evaluations[arm] = _evaluate_stage_arm(
                output_dir, arm, stage=stage, updates=target, task_seeds=cohort,
                seed_offset=20_261_208, deadline_monotonic=deadline,
            )
            save_progress()

        def count_tokens(episodes):
            return sum(len(t["prefix"]) for e in episodes for t in e["turns"]), _sampled_token_count(episodes)

        training_counts = {}
        for arm in training:
            episodes = [episode for i in range(target) for episode in
                        load_complete_group(output_dir / "groups" / arm / f"update-{i:03d}.json")]
            inputs, outputs = count_tokens(episodes)
            training_counts[arm] = {"input_tokens": inputs, "output_tokens": outputs,
                                    "reward_active_groups": sum(len(set(row["efficiency"]["shaped_rewards"])) > 1
                                                                for row in training[arm]["training_metrics"]),
                                    "cost_shaping_groups": sum(
                                        any(0 < reward < 10 for reward in row["efficiency"]["shaped_rewards"])
                                        for row in training[arm]["training_metrics"]
                                    ),
                                    "nonzero_gradient_steps": training[arm]["nonzero_gradient_steps"]}
        eval_paths = [output_dir / "initial-development.json", output_dir / "sealed/initial-holdout.json"]
        eval_paths.extend(output_dir.glob("*-evaluation-g*.json"))
        eval_counts = [count_tokens(json.loads(path.read_text())["episodes"]) for path in eval_paths]
        cumulative_inputs = sum(x["input_tokens"] for x in training_counts.values()) + sum(x[0] for x in eval_counts)
        cumulative_outputs = sum(x["output_tokens"] for x in training_counts.values()) + sum(x[1] for x in eval_counts)
        if cumulative_outputs > protocol["limits"]["sampled_output_tokens"]:
            raise ValueError("Frozen sampled output token cap exceeded")
        elapsed = prior + time.monotonic() - started
        rate = (MODAL_L4_USD_PER_SECOND + MODAL_CPU_CORES * MODAL_CPU_USD_PER_CORE_SECOND +
                MODAL_MEMORY_GIB * MODAL_MEMORY_USD_PER_GIB_SECOND)
        # V4 measured 5,012 seconds for 240 episodes including evaluation and startup.
        remaining_episodes = {"G1": 176, "G2": 128, "G3": 0}[stage]
        remaining_cost = (remaining_episodes * 5012 / 240 * 1.5 +
                          {"G1": 1800, "G2": 900, "G3": 0}[stage]) * rate
        result = {"stage": stage, "protocol_sha256": PROTOCOL_SHA256, "training": training,
                  "training_counts": training_counts, "evaluations": evaluations,
                  "efficiency": {arm: {**_lce_eval_metrics(ev),
                                       "accuracy": ev["accuracy"], "per_family": ev["task_family_accuracy"],
                                       "retrieval": ev["mean_retrieval_coverage"],
                                       "calculation": ev["calculation_completion_rate"]}
                                 for arm, ev in evaluations.items()},
                  "cumulative_input_tokens": cumulative_inputs, "cumulative_output_tokens": cumulative_outputs,
                  "recorded_runtime_seconds": elapsed, "estimated_compute_usd": elapsed * rate,
                  "projected_remaining_compute_usd": remaining_cost}
        if stage == "G3":
            result["paired_accuracy"] = paired_accuracy_interval(evaluations["sol"], evaluations["lce"])
            result["paired_tokens_per_correct"] = _lce_token_interval(evaluations["sol"], evaluations["lce"])
        atomic_write_json(result_path, result)
        save_progress()
        return result
    finally:
        PROTOCOL_SHA256, TRAIN_TASK_SEEDS, EVAL_TASK_SEEDS = previous


def lce_continuation_decision(stage: str, *, objective_signal_groups: int, ranking_reversals: int,
                              sol_correct: int, lce_correct: int, sol_only: int, lce_only: int,
                              sol_nonzero_gradient_updates: int, lce_nonzero_gradient_updates: int,
                              parity_passed: bool, checkpoint_integrity: bool,
                              projected_runtime_seconds: float, runtime_cap_seconds: int) -> dict[str, Any]:
    """Pre-registered G1/G2 feasibility gate; accuracy improvement is not required."""
    required_signal_groups, required_reversals = {"G1": (2, 1), "G2": (4, 2), "G3": (0, 0)}[stage]
    required_nonzero_updates = {"G1": 1, "G2": 2, "G3": 0}[stage]
    signal_passed = (objective_signal_groups >= required_signal_groups and
                     ranking_reversals >= required_reversals)
    # The eight-task development cohort is a coarse harm screen, not an efficacy test.
    development_harm = sol_only >= 3 and lce_only == 0
    resources_passed = projected_runtime_seconds <= runtime_cap_seconds
    gradient_signal_passed = (sol_nonzero_gradient_updates >= required_nonzero_updates and
                               lce_nonzero_gradient_updates >= required_nonzero_updates)
    eligible = bool(stage != "G3" and signal_passed and not development_harm and parity_passed and
                    checkpoint_integrity and resources_passed and gradient_signal_passed)
    if stage == "G3":
        status = "complete" if parity_passed and checkpoint_integrity and resources_passed else "incomplete"
    elif not parity_passed:
        status = "stop_parity_failure"
    elif not checkpoint_integrity:
        status = "stop_checkpoint_integrity"
    elif not gradient_signal_passed:
        status = "inconclusive_zero_learning_signal"
    elif not resources_passed:
        status = "stop_runtime_projection"
    elif development_harm:
        status = "stop_development_harm_screen"
    elif not signal_passed:
        status = "inconclusive_objective_exposure"
    else:
        status = "eligible_for_owner_approval"
    return {"eligible_for_owner_approval": eligible, "status": status,
            "objective_signal_groups": objective_signal_groups,
            "required_objective_signal_groups": required_signal_groups,
            "successful_sibling_ranking_reversals": ranking_reversals,
            "required_ranking_reversals": required_reversals,
            "sol_nonzero_gradient_updates": sol_nonzero_gradient_updates,
            "lce_nonzero_gradient_updates": lce_nonzero_gradient_updates,
            "required_nonzero_gradient_updates_per_arm": required_nonzero_updates,
            "development_accuracy_delta_tasks": lce_correct - sol_correct,
            "sol_only_successes": sol_only, "lce_only_successes": lce_only,
            "development_harm_screen": development_harm,
            "accuracy_outperformance_required": False, "parity_passed": parity_passed,
            "checkpoint_integrity": checkpoint_integrity,
            "projected_runtime_seconds": projected_runtime_seconds,
            "runtime_cap_seconds": runtime_cap_seconds,
            "resources_passed": resources_passed}


def _lce_redesign_group_diagnostics(output_dir: Path, target_updates: int) -> dict[str, Any]:
    per_arm: dict[str, Any] = {}
    all_groups: dict[str, list[list[dict[str, Any]]]] = {}
    for arm in ("sol", "lce"):
        arm_groups = []
        broad = targeted = early_successes = 0
        early_lengths: list[int] = []
        episode_lengths: list[int] = []
        successful_cost_ranges = []
        for update in range(target_updates):
            episodes = load_complete_group(output_dir / "groups" / arm / f"update-{update:03d}.json")
            arm_groups.append(episodes)
            costs = []
            successes = []
            for episode in episodes:
                episode_lengths.append(int(episode["turn_count"]))
                cost = 0
                for turn in episode["turns"]:
                    cost += len(turn["prefix"]) + len(turn["sample"])
                    try:
                        action = json.loads(turn["text"])
                    except (TypeError, json.JSONDecodeError):
                        continue
                    if isinstance(action, dict) and action.get("tool") == "retrieve":
                        args = action.get("arguments", {})
                        if "columns" in args:
                            targeted += 1
                        else:
                            broad += 1
                costs.append(cost)
                if episode["reward"] == 10:
                    successes.append(cost)
                    final_action = json.loads(episode["turns"][-1]["text"])
                    if final_action.get("tool") == "submit" and episode["turn_count"] < MAX_TURNS:
                        early_successes += 1
                        early_lengths.append(episode["turn_count"])
            if len(successes) >= 2:
                successful_cost_ranges.append({"task_seed": episodes[0]["task_seed"],
                                               "successes": len(successes),
                                               "minimum_cost": min(successes),
                                               "maximum_cost": max(successes),
                                               "range": max(successes) - min(successes)})
        all_groups[arm] = arm_groups
        metrics_path = output_dir / f"{arm}-training.jsonl"
        metrics = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
        per_arm[arm] = {"broad_retrieval_actions": broad, "targeted_retrieval_actions": targeted,
                        "successful_early_submissions": early_successes,
                        "successful_early_submission_turns": early_lengths,
                        "episode_turn_count_min": min(episode_lengths),
                        "episode_turn_count_mean": statistics.mean(episode_lengths),
                        "episode_turn_count_max": max(episode_lengths),
                        "successful_sibling_cost_variation": successful_cost_ranges,
                        "optimizer_updates": len(metrics),
                        "nonzero_gradient_updates": sum(bool(row["nonzero_gradient_step"]) for row in metrics),
                        "finite_gradient_norms": all(math.isfinite(float(row["grad_norm"])) for row in metrics),
                        "training_metrics": metrics}
    signal_task_seeds: set[int] = set()
    ranking_reversals = 0
    max_deltas = []
    per_group_comparison = []
    for index in range(target_updates):
        sol_group, lce_group = all_groups["sol"][index], all_groups["lce"][index]
        if [row["sampling_seed"] for row in sol_group] != [row["sampling_seed"] for row in lce_group]:
            raise ValueError("SOL and LCE trajectories do not use matched sampling seeds")
        task_signal = False
        for source_arm, episodes in (("sol", sol_group), ("lce", lce_group)):
            sol_adv, _ = _group_advantages_with_info(episodes, v3=False, cost_mode="sol")
            lce_adv, _ = _group_advantages_with_info(episodes, v3=False, cost_mode="lce")
            delta = (sol_adv - lce_adv).abs()
            max_delta = float(delta.max())
            max_deltas.append(max_delta)
            if max_delta >= 0.01:
                task_signal = True
            correct = [episode["reward"] == 10 for episode in episodes]
            reversals = 0
            for left in range(GROUP_SIZE):
                for right in range(left + 1, GROUP_SIZE):
                    if correct[left] and correct[right] and (sol_adv[left] - sol_adv[right]) * \
                            (lce_adv[left] - lce_adv[right]) < 0:
                        reversals += 1
            ranking_reversals += reversals
            costs = [sum(len(turn["sample"]) for turn in episode["turns"]) for episode in episodes]
            input_tokens = [sum(len(turn["prefix"]) for turn in episode["turns"]) for episode in episodes]
            per_group_comparison.append({"source_arm": source_arm, "task_seed": episodes[0]["task_seed"],
                "correctness": correct, "sampled_output_costs": costs, "rendered_input_costs": input_tokens,
                "cumulative_costs": [left + right for left, right in zip(costs, input_tokens, strict=True)],
                "sol_normalized_advantages": sol_adv.tolist(), "lce_normalized_advantages": lce_adv.tolist(),
                "absolute_advantage_differences": delta.tolist(), "max_absolute_advantage_difference": max_delta,
                "successful_sibling_ranking_reversals": reversals})
        if task_signal:
            signal_task_seeds.add(sol_group[0]["task_seed"])
    return {"arms": per_arm, "objective_comparison": {
        "group_arm_observations": len(max_deltas),
        "distinct_task_groups_with_max_advantage_difference_at_least_0_01": len(signal_task_seeds),
        "objective_signal_task_seeds": sorted(signal_task_seeds),
        "maximum_absolute_normalized_advantage_difference": max(max_deltas, default=0.0),
        "mean_maximum_absolute_normalized_advantage_difference": statistics.mean(max_deltas) if max_deltas else 0.0,
        "successful_sibling_ranking_reversals": ranking_reversals,
        "per_group": per_group_comparison,
        "unit_of_comparison": "same four archived trajectories within each training group; each source arm reported"}}


def _lce_redesign_resource_totals(output_dir: Path, target_updates: int, *,
                                 reveal_holdout: bool = False) -> dict[str, int]:
    training_input = training_output = training_rollouts = 0
    for arm in ("sol", "lce"):
        for update in range(target_updates):
            episodes = load_complete_group(output_dir / "groups" / arm / f"update-{update:03d}.json")
            training_rollouts += len(episodes)
            training_input += sum(len(turn["prefix"]) for episode in episodes for turn in episode["turns"])
            training_output += _sampled_token_count(episodes)
    evaluation_input = evaluation_output = evaluation_episodes = 0
    paths = [output_dir / "initial-development.json"]
    paths.extend(output_dir.glob("*-evaluation-g*.json"))
    if reveal_holdout:
        paths.append(output_dir / "sealed" / "initial-holdout.json")
    for path in paths:
        if not path.is_file():
            continue
        record = json.loads(path.read_text())
        if record.get("protocol_sha256") != PROTOCOL_SHA256:
            raise ValueError(f"Evaluation artifact protocol mismatch: {path.name}")
        episodes = record["episodes"]
        evaluation_episodes += len(episodes)
        evaluation_input += sum(len(turn["prefix"]) for episode in episodes for turn in episode["turns"])
        evaluation_output += _sampled_token_count(episodes)
    sealed_cost_path = output_dir / "sealed" / "initial-holdout-cost.json"
    if not reveal_holdout and sealed_cost_path.is_file():
        sealed_cost = json.loads(sealed_cost_path.read_text())
        if sealed_cost.get("protocol_sha256") != PROTOCOL_SHA256:
            raise ValueError("Sealed initial holdout token-accounting sidecar has a protocol mismatch")
        evaluation_episodes += sealed_cost["episodes"]
        evaluation_input += sealed_cost["input_tokens"]
        evaluation_output += sealed_cost["output_tokens"]
    elif not reveal_holdout and (output_dir / "sealed" / "initial-holdout.json").exists():
        raise ValueError("Sealed initial holdout token-accounting sidecar is missing")
    return {"training_rollouts": training_rollouts, "evaluation_episodes": evaluation_episodes,
            "training_input_tokens": training_input, "training_output_tokens": training_output,
            "evaluation_input_tokens": evaluation_input, "evaluation_output_tokens": evaluation_output,
            "cumulative_input_tokens": training_input + evaluation_input,
            "cumulative_output_tokens": training_output + evaluation_output,
            "cumulative_inference_tokens": training_input + training_output + evaluation_input + evaluation_output}


def _lce_redesign_episode_budget(protocol: dict[str, Any]) -> int:
    """Worst-case episode count across training and every unique scheduled evaluation."""
    cohorts = protocol["cohorts"]
    qualification_episodes = len(cohorts.get("qualification", {}).get("seeds", ())) * GROUP_SIZE
    intermediate_gates = len(protocol["training"]["gates_cumulative_groups_per_arm"]) - 1
    return (qualification_episodes + 2 * protocol["training"]["groups_per_arm"] * GROUP_SIZE +
            len(cohorts["development"]["seeds"]) + len(cohorts["holdout"]["seeds"]) +
            2 * intermediate_gates * len(cohorts["development"]["seeds"]) +
            2 * len(cohorts["holdout"]["seeds"]))


def _run_lce_redesigned_experiment_unlocked(output_dir: Path, *, stage: str,
                                            persist: Callable[[], None], regional: bool = False) -> dict[str, Any]:
    """Run exactly one owner-selected gate of the frozen projection LCE comparison."""
    global PROTOCOL_SHA256, TRAIN_TASK_SEEDS, DEVELOPMENT_TASK_SEEDS, EVAL_TASK_SEEDS
    from open_instruct import knowledge_work_lce_redesign  # noqa: PLC0415 - isolated opt-in environment

    if stage not in {"G1", "G2", "G3"}:
        raise ValueError("stage must be G1, G2, or G3")
    if regional:
        from open_instruct import knowledge_work_lce_qualification as qualification  # noqa: PLC0415

        protocol = qualification.verify_regional_protocol()
        evidence = json.loads((output_dir / "stage-a/result.json").read_text())
        if (evidence.get("protocol_sha256") != LCE_REGIONAL_SHA256 or
                evidence.get("environment_fingerprint_sha256") != protocol["environment"]["fingerprint_sha256"] or
                evidence.get("model_revision") != MODEL_REVISION or
                evidence.get("seeds") != protocol["cohorts"]["qualification"]["seeds"] or
                not qualification._full_qualification_decision(evidence["metrics"], protocol)["passed"]):
            raise ValueError("Fresh regional qualification must pass before training")
        if stage not in {"G1", "G2"}:
            raise ValueError("Regional training stage must be G1 or G2")
        stage = "G3" if stage == "G2" else stage
    else:
        protocol = json.loads(LCE_REDESIGN_PROTOCOL_PATH.read_text())
    original = PROTOCOL_SHA256, TRAIN_TASK_SEEDS, DEVELOPMENT_TASK_SEEDS, EVAL_TASK_SEEDS
    persistence_ready = False
    alarm_handler = None
    try:
        PROTOCOL_SHA256 = LCE_REGIONAL_SHA256 if regional else LCE_REDESIGN_PROTOCOL_SHA256
        verify_protocol()
        if not regional and knowledge_work_lce_redesign.cohort_fingerprints() != {
            name: protocol["cohorts"][name]["ordered_dataset_fingerprints_sha256"]
            for name in knowledge_work_lce_redesign.COHORTS
        }:
            raise ValueError("Frozen redesigned LCE cohort fingerprints changed")
        active_cohorts = {name: tuple(protocol["cohorts"][name]["seeds"])
                          for name in knowledge_work_lce_redesign.COHORTS}
        if not regional and any(seeds != tuple(knowledge_work_lce_redesign.COHORTS[name])
                                for name, seeds in active_cohorts.items()):
            raise ValueError("Frozen redesigned LCE cohort seeds changed")
        TRAIN_TASK_SEEDS = active_cohorts["training"]
        DEVELOPMENT_TASK_SEEDS = active_cohorts["development"]
        EVAL_TASK_SEEDS = active_cohorts["holdout"]
        if output_dir.resolve() == Path("/results/knowledge-work-lce-v2").resolve():
            raise ValueError("Refusing to write redesigned experiment into the historical LCE namespace")
        output_dir.mkdir(parents=True, exist_ok=True)
        target_updates = protocol["training"]["gates_cumulative_groups_per_arm"][stage]
        stage_path = output_dir / ("G2-result.json" if regional and stage == "G3" else f"{stage}-result.json")
        if stage_path.exists():
            raise ValueError(f"{stage} is already complete; refusing to repeat its evaluations")
        previous_stage = {"G2": "G1", "G3": "G2"}.get(stage)
        if regional and stage == "G3":
            previous_stage = "G1"
        if regional and previous_stage:
            prior_path = output_dir / f"{previous_stage}-result.json"
            if prior_path.is_file() and json.loads(prior_path.read_text()).get("protocol_sha256") != PROTOCOL_SHA256:
                raise ValueError("Previous regional stage protocol mismatch")
        if previous_stage:
            previous_path = output_dir / f"{previous_stage}-result.json"
            if not previous_path.is_file() or json.loads(previous_path.read_text()).get(
                    "continuation", {}).get("eligible_for_owner_approval") is not True:
                raise ValueError(f"{stage} requires an eligible completed {previous_stage} and a new owner invocation")
        runtime_path = output_dir / "runtime.json"
        prior_runtime = json.loads(runtime_path.read_text()).get("elapsed_seconds", 0) if runtime_path.exists() else 0
        if regional and not runtime_path.exists():
            prior_runtime = evidence["runtime_seconds"]
        if prior_runtime >= protocol["limits"]["cumulative_runtime_seconds"]:
            raise TimeoutError("Cumulative LCE runtime cap is exhausted")
        started = time.monotonic()
        deadline = started + protocol["limits"]["cumulative_runtime_seconds"] - prior_runtime

        def save_progress():
            atomic_write_json(runtime_path, {"protocol_sha256": PROTOCOL_SHA256,
                                             "elapsed_seconds": prior_runtime + time.monotonic() - started})
            persist()

        # Reserve the complete experiment's worst-case generation before any GPU model load.
        all_episodes = _lce_redesign_episode_budget(protocol)
        output_cap = all_episodes * MAX_EPISODE_SAMPLED_TOKENS
        if output_cap != protocol["limits"]["max_sampled_output_tokens"]:
            raise ValueError("Frozen LCE aggregate sampled-output cap is inconsistent with episode limits")
        persistence_ready = True
        if regional:
            def expire_runtime(_signum, _frame):
                raise TimeoutError("Cumulative regional LCE runtime exhausted")

            alarm_handler = signal.signal(signal.SIGALRM, expire_runtime)
            signal.setitimer(signal.ITIMER_REAL, deadline - time.monotonic())
            save_progress()
        env_factory, prompt = knowledge_work_lce_redesign.ProjectedAnalysisEnv, knowledge_work_lce_redesign.PROMPT
        if stage == "G1":
            initial_dev = _evaluate_initial_cached(output_dir, task_seeds=DEVELOPMENT_TASK_SEEDS,
                artifact_name="initial-development.json", seed_offset=20_261_408,
                deadline_monotonic=deadline, rollout_env_factory=env_factory, rollout_prompt=prompt,
                allow_early_submit=True)
            if not regional:
                # Store but never return or inspect held-out metrics before G3.
                initial_holdout = _evaluate_initial_cached(output_dir, task_seeds=EVAL_TASK_SEEDS,
                    artifact_name="sealed/initial-holdout.json", seed_offset=20_261_432,
                    deadline_monotonic=deadline, rollout_env_factory=env_factory, rollout_prompt=prompt,
                    allow_early_submit=True)
                sealed_cost = {"protocol_sha256": PROTOCOL_SHA256, "episodes": len(initial_holdout["episodes"]),
                    "input_tokens": sum(len(turn["prefix"]) for episode in initial_holdout["episodes"]
                                         for turn in episode["turns"]),
                    "output_tokens": _sampled_token_count(initial_holdout["episodes"])}
                atomic_write_json(output_dir / "sealed" / "initial-holdout-cost.json", sealed_cost)
                save_progress()
        else:
            initial_dev = json.loads((output_dir / "initial-development.json").read_text())
        training = {}
        initial_adapter_sha = None
        for arm in ("sol", "lce"):
            if time.monotonic() >= deadline:
                raise TimeoutError("LCE stage runtime exhausted before training")
            training[arm] = train_arm(arm, output_dir, updates=target_updates,
                expected_initial_adapter_sha256=initial_adapter_sha, deadline_monotonic=deadline,
                persist=save_progress, rollout_env_factory=env_factory, rollout_prompt=prompt,
                allow_early_submit=True)
            initial_adapter_sha = training[arm]["initial_adapter_sha256"]
        if training["sol"]["initial_adapter_sha256"] != training["lce"]["initial_adapter_sha256"]:
            raise ValueError("Matched LCE arms did not share identical initial adapter state")
        eval_seeds = EVAL_TASK_SEEDS if stage == "G3" else DEVELOPMENT_TASK_SEEDS
        if stage == "G3":
            # G3 is the first point at which any initial-policy held-out metrics may be revealed.
            initial_holdout = (_evaluate_initial_cached(
                output_dir, task_seeds=EVAL_TASK_SEEDS, artifact_name="sealed/initial-holdout.json",
                seed_offset=20_261_432, deadline_monotonic=deadline, rollout_env_factory=env_factory,
                rollout_prompt=prompt, allow_early_submit=True,
            ) if regional else json.loads((output_dir / "sealed" / "initial-holdout.json").read_text()))
            evaluations = {"initial": initial_holdout}
        else:
            evaluations = {"initial": initial_dev}
        for arm in ("sol", "lce"):
            evaluations[arm] = _evaluate_stage_arm(output_dir, arm, stage=stage, updates=target_updates,
                task_seeds=eval_seeds, seed_offset=20_261_440 + target_updates,
                deadline_monotonic=deadline, rollout_env_factory=env_factory, rollout_prompt=prompt,
                allow_early_submit=True)
            save_progress()
        groups = _lce_redesign_group_diagnostics(output_dir, target_updates)
        metrics = {}
        for arm, evaluation in evaluations.items():
            metrics[arm] = {**_lce_eval_metrics(evaluation), "accuracy": evaluation["accuracy"],
                            "per_family": evaluation["task_family_accuracy"],
                            "retrieval_completion": evaluation["mean_retrieval_coverage"],
                            "calculation_completion": evaluation["calculation_completion_rate"]}
        counts = _lce_redesign_resource_totals(output_dir, target_updates, reveal_holdout=stage == "G3")
        if regional:
            counts["qualification_input_tokens"] = evidence["metrics"]["input_tokens"]
            counts["cumulative_input_tokens"] += counts["qualification_input_tokens"]
            counts["qualification_sampled_output_tokens"] = evidence["metrics"]["sampled_output_tokens"]
            counts["cumulative_output_tokens"] += counts["qualification_sampled_output_tokens"]
            counts["qualification_episodes"] = evidence["metrics"]["trajectory_count"]
            counts["cumulative_inference_tokens"] = counts["cumulative_input_tokens"] + counts["cumulative_output_tokens"]
        if counts["cumulative_output_tokens"] > output_cap:
            raise ValueError("LCE aggregate sampled-output token cap exceeded")
        checkpoint_checks = {}
        for arm in ("sol", "lce"):
            checkpoint_path = output_dir / "checkpoints" / arm / "latest.pt"
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            checkpoint_checks[arm] = {"exists": True, "sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                "completed_updates": state["completed_updates"],
                "protocol_sha256": state["protocol_sha256"],
                "adapter_sha256": _adapter_fingerprint(state["adapter"]),
                "optimizer_state_present": bool(state.get("optimizer")),
                "matched_initial_adapter": state["initial_adapter_sha256"] if "initial_adapter_sha256" in state else
                    training[arm]["initial_adapter_sha256"]}
            if state["completed_updates"] != target_updates or state["protocol_sha256"] != PROTOCOL_SHA256 or not state.get("optimizer"):
                raise ValueError(f"{arm} checkpoint integrity verification failed")
        elapsed_stage = time.monotonic() - started
        elapsed_total = prior_runtime + elapsed_stage
        remaining_episodes = max(0, all_episodes - counts["training_rollouts"] - counts["evaluation_episodes"] -
                                 counts.get("qualification_episodes", 0))
        estimate = protocol["runtime_estimate"]
        projected_remaining = (remaining_episodes * estimate["historical_seconds_per_episode"] *
                               estimate["projection_multiplier"] +
                               (int(stage == "G1") if regional else {"G1": 2, "G2": 1, "G3": 0}[stage]) *
                               estimate["future_stage_startup_reserve_seconds"])
        projected_total = elapsed_total + projected_remaining
        rate = MODAL_L4_USD_PER_SECOND + MODAL_CPU_CORES * MODAL_CPU_USD_PER_CORE_SECOND + \
            MODAL_MEMORY_GIB * MODAL_MEMORY_USD_PER_GIB_SECOND
        dev_sol = sum(row["reward"] == 10 for row in evaluations["sol"]["episodes"]) if stage != "G3" else 0
        dev_lce = sum(row["reward"] == 10 for row in evaluations["lce"]["episodes"]) if stage != "G3" else 0
        sol_only = lce_only = 0
        if stage != "G3":
            sol_rows = {row["task_seed"]: row for row in evaluations["sol"]["episodes"]}
            lce_rows = {row["task_seed"]: row for row in evaluations["lce"]["episodes"]}
            sol_only = sum(sol_rows[key]["reward"] == 10 and lce_rows[key]["reward"] != 10 for key in sol_rows)
            lce_only = sum(lce_rows[key]["reward"] == 10 and sol_rows[key]["reward"] != 10 for key in sol_rows)
        objective = groups["objective_comparison"]
        continuation = lce_continuation_decision(stage,
            objective_signal_groups=objective["distinct_task_groups_with_max_advantage_difference_at_least_0_01"],
            ranking_reversals=objective["successful_sibling_ranking_reversals"],
            sol_correct=dev_sol, lce_correct=dev_lce, sol_only=sol_only, lce_only=lce_only,
            sol_nonzero_gradient_updates=groups["arms"]["sol"]["nonzero_gradient_updates"],
            lce_nonzero_gradient_updates=groups["arms"]["lce"]["nonzero_gradient_updates"],
            parity_passed=all(episode["parity"]["passed"] for result in evaluations.values()
                              for episode in result["episodes"]),
            checkpoint_integrity=all(item["completed_updates"] == target_updates and
                                     item["optimizer_state_present"] for item in checkpoint_checks.values()),
            projected_runtime_seconds=projected_total,
            runtime_cap_seconds=protocol["limits"]["cumulative_runtime_seconds"])
        if regional and stage == "G1" and min(
            groups["arms"][arm]["nonzero_gradient_updates"] for arm in ("sol", "lce")
        ) < 2:
            continuation.update(status="inconclusive_zero_learning_signal", eligible_for_owner_approval=False)
        result = {"stage": "G2" if regional and stage == "G3" else stage, "status": continuation["status"], "protocol_sha256": PROTOCOL_SHA256,
            "training_updates_per_arm": target_updates, "training": training,
            "evaluations": evaluations if stage == "G3" else {"initial_development": initial_dev,
                "sol": evaluations["sol"], "lce": evaluations["lce"]},
            "evaluation_metrics": metrics, "trajectory_diagnostics": groups,
            "checkpoint_integrity": checkpoint_checks, "continuation": continuation,
            "resource_accounting": {**counts, "sampled_output_token_cap": output_cap,
                "stage_runtime_seconds": elapsed_stage, "cumulative_runtime_seconds": elapsed_total,
                "estimated_actual_compute_usd": elapsed_total * rate,
                "estimated_remaining_compute_usd": projected_remaining * rate,
                "projected_total_compute_usd": projected_total * rate,
                "runtime_cap_seconds": protocol["limits"]["cumulative_runtime_seconds"],
                "projected_remaining_episodes": remaining_episodes}}
        if regional and stage == "G3":
            result["paired_statistics"] = qualification.regional_statistics(evaluations, protocol)
        atomic_write_json(stage_path, result)
        save_progress()
        return result
    except Exception as error:
        if persistence_ready:
            try:
                atomic_write_json(output_dir / "last-error.json", {"stage": stage,
                    "protocol_sha256": PROTOCOL_SHA256, "error_type": type(error).__name__, "error": str(error)})
                save_progress()
            except Exception as persistence_error:
                error.add_note(f"Could not persist failure diagnostics: {persistence_error}")
        raise
    finally:
        if alarm_handler is not None:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, alarm_handler)
        PROTOCOL_SHA256, TRAIN_TASK_SEEDS, DEVELOPMENT_TASK_SEEDS, EVAL_TASK_SEEDS = original


def _regional_g1_artifact_sampled_tokens(output_dir: Path) -> int:
    total = 0
    for arm in ("sol", "lce"):
        for path in sorted((output_dir / "groups" / arm).glob("update-*.json")):
            total += _sampled_token_count(load_complete_group(path))
    initial_path = output_dir / "initial-development.json"
    if initial_path.is_file():
        total += _sampled_token_count(json.loads(initial_path.read_text())["episodes"])
    for arm in ("sol", "lce"):
        final_path = output_dir / f"{arm}-evaluation-g1.json"
        if final_path.is_file():
            total += _sampled_token_count(json.loads(final_path.read_text())["episodes"])
        else:
            for path in sorted((output_dir / "evaluations" / "g1" / arm).glob("task-*.json")):
                record = json.loads(path.read_text())
                total += _sampled_token_count([record.get("episode", record)])
    qualification_path = output_dir / "stage-a" / "result.json"
    if qualification_path.is_file():
        total += int(json.loads(qualification_path.read_text())["metrics"]["sampled_output_tokens"])
    return total


def _validate_regional_episode(episode: dict[str, Any], task_seed: int,
                               expected_sampling_seed: int | None = None) -> None:
    task = make_task(task_seed)
    if (episode.get("task_seed") != task_seed or episode.get("dataset_sha256") != dataset_fingerprint(task) or
            episode.get("protocol_sha256") != LCE_REGIONAL_SHA256 or
            episode.get("model_revision") != MODEL_REVISION or episode.get("finished") is not True or
            (expected_sampling_seed is not None and episode.get("sampling_seed") != expected_sampling_seed)):
        raise ValueError("Regional trajectory provenance does not match the frozen task/model/protocol")
    turns = episode.get("turns")
    if not isinstance(turns, list) or not turns:
        raise ValueError("Regional trajectory has no persisted decoder turns")
    for turn in turns:
        sample = turn.get("sample")
        if (not isinstance(sample, list) or any(type(token) is not int for token in sample) or
                turn.get("action_mask") != [1] * len(sample) or
                len(turn.get("behavior_logprobs", [])) != len(sample)):
            raise ValueError("Regional trajectory token, behavior-logprob, and action-mask arrays do not align")
    if episode.get("parity", {}).get("tokens") != sum(len(turn["sample"]) for turn in turns):
        raise ValueError("Regional trajectory parity coverage does not match sampled tokens")
    _require_episode_parity(episode)
    _validate_retrieval_evidence(episode)


def _regional_g1_manifest(output_dir: Path, protocol: dict[str, Any], qualification: Any) -> dict[str, Any]:
    """Validate and fingerprint only the persisted G1 inputs; never open held-out episode data."""
    evidence_path = output_dir / "stage-a" / "result.json"
    evidence = json.loads(evidence_path.read_text())
    if (evidence.get("protocol_sha256") != LCE_REGIONAL_SHA256 or
            evidence.get("environment_fingerprint_sha256") != protocol["environment"]["fingerprint_sha256"] or
            evidence.get("model_revision") != MODEL_REVISION or
            evidence.get("seeds") != protocol["cohorts"]["qualification"]["seeds"] or
            not qualification._full_qualification_decision(evidence["metrics"], protocol)["passed"]):
        raise ValueError("Persisted regional qualification does not pass the frozen protocol")

    expected_training = tuple(protocol["cohorts"]["training"]["seeds"])
    initial_path = output_dir / "initial-development.json"
    initial = _cached_evaluation(initial_path, task_seeds=tuple(protocol["cohorts"]["development"]["seeds"]),
                                 updates=None, protocol_sha256=LCE_REGIONAL_SHA256)
    if initial is None or len(initial["episodes"]) != len(protocol["cohorts"]["development"]["seeds"]):
        raise ValueError("The persisted initial development evaluation is incomplete")
    for seed, episode in zip(DEVELOPMENT_TASK_SEEDS, initial["episodes"], strict=True):
        _validate_regional_episode(episode, seed, 20_261_408 + seed)

    sources = [evidence_path, initial_path]
    sol_metrics_path = output_dir / "sol-training.jsonl"
    sol_metrics = [json.loads(line) for line in sol_metrics_path.read_text().splitlines() if line.strip()]
    if len(sol_metrics) != 8 or [row.get("update") for row in sol_metrics] != list(range(1, 9)):
        raise ValueError("Persisted SOL training metrics do not establish eight completed updates")
    sources.append(sol_metrics_path)
    for index, task_seed in enumerate(expected_training[:8]):
        group_path = output_dir / "groups" / "sol" / f"update-{index:03d}.json"
        group = load_complete_group(group_path)
        if any(row["task_seed"] != task_seed for row in group):
            raise ValueError("Persisted SOL group schedule differs from the frozen cohort")
        sources.append(group_path)
    sol_checkpoint_path = output_dir / "checkpoints" / "sol" / "latest.pt"
    sol_checkpoint = torch.load(sol_checkpoint_path, map_location="cpu", weights_only=False)
    sol_cuda_rng_valid = bool(sol_checkpoint.get("cuda_rng")) and all(
        isinstance(state, torch.Tensor) and state.dtype == torch.uint8 for state in sol_checkpoint["cuda_rng"]
    )
    if (sol_checkpoint.get("arm") != "sol" or sol_checkpoint.get("completed_updates") != 8 or
            sol_checkpoint.get("protocol_sha256") != LCE_REGIONAL_SHA256 or
            sol_checkpoint.get("training_seeds") != list(expected_training) or
            not sol_checkpoint.get("optimizer") or not isinstance(sol_checkpoint.get("cpu_rng"), torch.Tensor) or
            sol_checkpoint["cpu_rng"].dtype != torch.uint8 or
            (torch.cuda.is_available() and not sol_cuda_rng_valid) or
            (not torch.cuda.is_available() and sol_checkpoint.get("cuda_rng") and not sol_cuda_rng_valid)):
        raise ValueError("SOL update-8 checkpoint is incomplete or has incompatible optimizer/RNG state")
    sources.append(sol_checkpoint_path)

    lce_group_path = output_dir / "groups" / "lce" / "update-000.json"
    lce_group = load_complete_group(lce_group_path)
    if any(row["task_seed"] != expected_training[0] for row in lce_group):
        raise ValueError("Persisted LCE first rollout group does not match the frozen schedule")
    sources.append(lce_group_path)
    lce_checkpoint_path = output_dir / "checkpoints" / "lce" / "latest.pt"
    completed_lce = 0
    if lce_checkpoint_path.is_file():
        lce_checkpoint = torch.load(lce_checkpoint_path, map_location="cpu", weights_only=False)
        completed_lce = int(lce_checkpoint.get("completed_updates", -1))
        lce_cuda_rng_valid = bool(lce_checkpoint.get("cuda_rng")) and all(
            isinstance(state, torch.Tensor) and state.dtype == torch.uint8 for state in lce_checkpoint["cuda_rng"]
        )
        if (lce_checkpoint.get("arm") != "lce" or not 0 <= completed_lce <= 8 or
                lce_checkpoint.get("protocol_sha256") != LCE_REGIONAL_SHA256 or
                lce_checkpoint.get("training_seeds") != list(expected_training) or
                not lce_checkpoint.get("optimizer") or not isinstance(lce_checkpoint.get("cpu_rng"), torch.Tensor) or
                lce_checkpoint["cpu_rng"].dtype != torch.uint8 or
                (torch.cuda.is_available() and not lce_cuda_rng_valid) or
                (not torch.cuda.is_available() and lce_checkpoint.get("cuda_rng") and not lce_cuda_rng_valid)):
            raise ValueError("Persisted LCE checkpoint has incompatible state")
        metrics_path = output_dir / "lce-training.jsonl"
        if completed_lce:
            rows = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
            if len(rows) != completed_lce or [row.get("update") for row in rows] != list(range(1, completed_lce + 1)):
                raise ValueError("LCE checkpoint and per-update training records disagree")
            for index, task_seed in enumerate(expected_training[:completed_lce]):
                path = output_dir / "groups" / "lce" / f"update-{index:03d}.json"
                if any(row["task_seed"] != task_seed for row in load_complete_group(path)):
                    raise ValueError("Persisted LCE group schedule differs from the frozen cohort")

    return {"protocol_sha256": LCE_REGIONAL_SHA256, "completed_sol_updates": 8,
            "completed_lce_updates": completed_lce,
            "initial_development_episodes": len(initial["episodes"]),
            "source_artifacts_sha256": {str(path.relative_to(output_dir)): hashlib.sha256(
                path.read_bytes()).hexdigest() for path in sources}}


def _regional_g1_resource_ledger(output_dir: Path, manifest: dict[str, Any], protocol: dict[str, Any],
                                 persist: Callable[[], None]) -> dict[str, Any]:
    path = output_dir / "regional-g1-resource-ledger.json"
    if path.is_file():
        ledger = json.loads(path.read_text())
        if (ledger.get("protocol_sha256") != LCE_REGIONAL_SHA256 or
                ledger.get("starting_artifacts_sha256") != manifest["source_artifacts_sha256"]):
            raise ValueError("Regional segment ledger inputs changed; refusing ambiguous continuation")
        return ledger
    old_runtime_path = output_dir / "runtime.json"
    old_runtime = 0.0
    if old_runtime_path.is_file():
        old = json.loads(old_runtime_path.read_text())
        if old.get("protocol_sha256", LCE_REGIONAL_SHA256) != LCE_REGIONAL_SHA256:
            raise ValueError("Existing runtime ledger has a different protocol")
        old_runtime = float(old.get("elapsed_seconds", 0.0))
    starting_runtime = max(REGIONAL_G1_START_RUNTIME_SECONDS, old_runtime)
    starting_sampled_tokens = REGIONAL_G1_START_SAMPLED_TOKENS
    persisted_tokens = _regional_g1_artifact_sampled_tokens(output_dir)
    ledger = {"protocol_sha256": LCE_REGIONAL_SHA256,
              "starting_runtime_seconds": starting_runtime,
              "starting_sampled_tokens": starting_sampled_tokens,
              "starting_artifact_sampled_tokens": persisted_tokens,
              "additional_segment_runtime_seconds": 0.0,
              "active_sampled_token_reservations": {}, "completed_operations": {},
              "starting_artifacts_sha256": manifest["source_artifacts_sha256"],
              "cumulative_runtime_cap_seconds": protocol["limits"]["cumulative_runtime_seconds"],
              "sampled_output_token_cap": protocol["limits"]["max_sampled_output_tokens"]}
    atomic_write_json(path, ledger)
    persist()
    return ledger


def _regional_g1_segment_budget_check(output_dir: Path, ledger: dict[str, Any]) -> dict[str, int]:
    artifact_tokens = _regional_g1_artifact_sampled_tokens(output_dir)
    incremental_tokens = max(0, artifact_tokens - ledger["starting_artifact_sampled_tokens"])
    cumulative_tokens = max(ledger["starting_sampled_tokens"],
                            ledger["starting_sampled_tokens"] + incremental_tokens)
    reserved_tokens = sum(int(value) for value in ledger["active_sampled_token_reservations"].values())
    cap = int(ledger["sampled_output_token_cap"])
    if cumulative_tokens + reserved_tokens > cap:
        raise ValueError("Cumulative sampled-token cap would be exceeded")
    return {"persisted_artifact_sampled_tokens": artifact_tokens,
            "incremental_sampled_tokens": incremental_tokens,
            "cumulative_sampled_tokens": cumulative_tokens,
            "reserved_sampled_tokens": reserved_tokens,
            "sampled_output_token_cap": cap}


def _regional_g1_training_status(output_dir: Path, arm: str, updates: int) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    checkpoint_path = output_dir / "checkpoints" / arm / "latest.pt"
    if not checkpoint_path.is_file():
        return None, []
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cuda_rng_valid = bool(state.get("cuda_rng")) and all(
        isinstance(rng, torch.Tensor) and rng.dtype == torch.uint8 for rng in state["cuda_rng"]
    )
    if (state.get("arm") != arm or state.get("protocol_sha256") != LCE_REGIONAL_SHA256 or
            state.get("training_seeds") != list(TRAIN_TASK_SEEDS) or
            not isinstance(state.get("completed_updates"), int) or state["completed_updates"] > updates or
            not state.get("optimizer") or not isinstance(state.get("cpu_rng"), torch.Tensor) or
            state["cpu_rng"].dtype != torch.uint8 or
            (torch.cuda.is_available() and not cuda_rng_valid) or
            (not torch.cuda.is_available() and state.get("cuda_rng") and not cuda_rng_valid)):
        raise ValueError(f"{arm} checkpoint failed regional resume validation")
    completed = state["completed_updates"]
    metrics_path = output_dir / f"{arm}-training.jsonl"
    metrics = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()] if metrics_path.exists() else []
    if len(metrics) != completed or [row.get("update") for row in metrics] != list(range(1, completed + 1)):
        raise ValueError(f"{arm} checkpoint update count does not match persisted metrics")
    for index in range(completed):
        group_path = output_dir / "groups" / arm / f"update-{index:03d}.json"
        episodes = load_complete_group(group_path)
        if any(episode["task_seed"] != TRAIN_TASK_SEEDS[index] for episode in episodes):
            raise ValueError(f"{arm} persisted group {index} does not match the frozen update schedule")
    return state, metrics


def _regional_g1_resumable_evaluation(output_dir: Path, arm: str, persist: Callable[[], None],
                                     deadline_monotonic: float) -> dict[str, Any]:
    from open_instruct import knowledge_work_lce_redesign  # noqa: PLC0415 - regional-only environment

    final_path = output_dir / f"{arm}-evaluation-g1.json"
    checkpoint_path = output_dir / "checkpoints" / arm / "latest.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if (checkpoint.get("completed_updates") != 8 or checkpoint.get("protocol_sha256") != LCE_REGIONAL_SHA256 or
            checkpoint.get("training_seeds") != list(TRAIN_TASK_SEEDS) or not checkpoint.get("optimizer")):
        raise ValueError(f"Cannot evaluate {arm}: update-8 checkpoint is incomplete")
    adapter_sha = _adapter_fingerprint(checkpoint["adapter"])
    cached = _cached_evaluation(final_path, task_seeds=DEVELOPMENT_TASK_SEEDS, updates=8,
                                protocol_sha256=LCE_REGIONAL_SHA256)
    if cached is not None:
        if cached.get("checkpoint_adapter_sha256") != adapter_sha:
            raise ValueError(f"Cached {arm} evaluation does not match the update-8 checkpoint")
        return cached

    episodes_dir = output_dir / "evaluations" / "g1" / arm
    episodes_dir.mkdir(parents=True, exist_ok=True)
    episode_rows: dict[int, dict[str, Any]] = {}
    for seed in DEVELOPMENT_TASK_SEEDS:
        episode_path = episodes_dir / f"task-{seed}.json"
        if not episode_path.is_file():
            continue
        row = json.loads(episode_path.read_text())
        if (row.get("protocol_sha256") != LCE_REGIONAL_SHA256 or row.get("arm") != arm or
                row.get("task_seed") != seed or row.get("checkpoint_adapter_sha256") != adapter_sha):
            raise ValueError(f"Persisted {arm} development episode has mismatched provenance")
        _validate_regional_episode(row.get("episode", {}), seed, 20_261_448 + seed)
        episode_rows[seed] = row["episode"]

    if len(episode_rows) != len(DEVELOPMENT_TASK_SEEDS):
        if time.monotonic() >= deadline_monotonic:
            raise TimeoutError("Regional cumulative runtime exhausted before evaluation model load")
        model, tokenizer = _load_policy(torch.device("cuda"))
        base_adapter_sha = _adapter_fingerprint(_adapter_state(model))
        _load_adapter_state(model, checkpoint["adapter"])
        model.eval()
        ledger_at_evaluation_start = set(json.loads(
            (output_dir / "regional-g1-resource-ledger.json").read_text()
        )["active_sampled_token_reservations"])
        for seed in DEVELOPMENT_TASK_SEEDS:
            if seed in episode_rows:
                continue
            episode_path = episodes_dir / f"task-{seed}.json"
            if time.monotonic() >= deadline_monotonic:
                raise TimeoutError("Regional cumulative runtime exhausted during development evaluation")
            reserve_key = f"evaluation:{arm}:{seed}"
            row_reserve = MAX_TURNS * MAX_ACTION_TOKENS
            ledger_path = output_dir / "regional-g1-resource-ledger.json"
            ledger = json.loads(ledger_path.read_text())
            reservations = ledger["active_sampled_token_reservations"]
            if reserve_key not in reservations:
                totals = _regional_g1_segment_budget_check(output_dir, ledger)
                if totals["cumulative_sampled_tokens"] + totals["reserved_sampled_tokens"] + row_reserve > \
                        totals["sampled_output_token_cap"]:
                    raise ValueError("Evaluation episode would exceed the aggregate sampled-token cap")
                reservations[reserve_key] = row_reserve
                atomic_write_json(ledger_path, ledger)
                persist()
            elif reserve_key in ledger_at_evaluation_start:
                totals = _regional_g1_segment_budget_check(output_dir, ledger)
                if totals["cumulative_sampled_tokens"] + totals["reserved_sampled_tokens"] + row_reserve > \
                        totals["sampled_output_token_cap"]:
                    raise ValueError("Evaluation retry would exceed the aggregate sampled-token cap")
                reservations[reserve_key] += row_reserve
                ledger_at_evaluation_start.remove(reserve_key)
                atomic_write_json(ledger_path, ledger)
                persist()
            episode_started = time.monotonic()
            episode = rollout(model, tokenizer, make_task(seed), seed=20_261_448 + seed,
                              greedy=True, env_factory=knowledge_work_lce_redesign.ProjectedAnalysisEnv,
                              prompt=knowledge_work_lce_redesign.PROMPT,
                              allow_early_submit=True)
            _validate_regional_episode(episode, seed, 20_261_448 + seed)
            task = make_task(seed)
            prediction, truth = _decimal(episode["prediction"]), _decimal(episode["ground_truth"])
            episode["task_family"] = task.family
            episode["numeric_error"] = None if prediction is None or truth is None else str(abs(prediction - truth))
            episode["calculation_completed"] = bool(episode["milestones"][1])
            episode["evaluation_wall_seconds"] = time.monotonic() - episode_started
            atomic_write_json(episode_path, {"protocol_sha256": LCE_REGIONAL_SHA256, "arm": arm,
                "task_seed": seed, "checkpoint_adapter_sha256": adapter_sha,
                "base_adapter_sha256": base_adapter_sha, "episode": episode})
            episode_rows[seed] = episode
            persist()
        del model
        torch.cuda.empty_cache()
    ordered = [episode_rows[seed] for seed in DEVELOPMENT_TASK_SEEDS]
    result = evaluate_result_from_episodes(tuple(DEVELOPMENT_TASK_SEEDS), ordered)
    base_hashes = {json.loads(path.read_text())["base_adapter_sha256"] for path in episodes_dir.glob("task-*.json")}
    if len(base_hashes) > 1:
        raise ValueError("Evaluation invocations initialized different base adapters")
    result.update({"arm": arm, "completed_updates": 8, "protocol_sha256": LCE_REGIONAL_SHA256,
                  "checkpoint_adapter_sha256": adapter_sha,
                  "base_adapter_sha256": next(iter(base_hashes), None)})
    atomic_write_json(final_path, result)
    persist()
    return result


def evaluate_result_from_episodes(task_seeds: tuple[int, ...], episodes: list[dict[str, Any]]) -> dict[str, Any]:
    if [episode.get("task_seed") for episode in episodes] != list(task_seeds):
        raise ValueError("Evaluation episodes are incomplete or out of cohort order")
    for episode in episodes:
        _require_episode_parity(episode)
        task = make_task(episode["task_seed"])
        predicted, truth = _decimal(episode["prediction"]), _decimal(episode["ground_truth"])
        episode["task_family"] = task.family
        episode["numeric_error"] = None if predicted is None or truth is None else str(abs(predicted - truth))
        episode["calculation_completed"] = bool(episode["milestones"][1])
    by_family = {}
    for family in sorted({episode["task_family"] for episode in episodes}):
        family_episodes = [episode for episode in episodes if episode["task_family"] == family]
        by_family[family] = {"tasks": len(family_episodes),
            "accuracy": sum(row["reward"] == 10 for row in family_episodes) / len(family_episodes),
            "mean_numeric_error": _mean_numeric_error(family_episodes),
            "mean_retrieval_coverage": sum(row["retrieved_fraction"] for row in family_episodes) /
            len(family_episodes),
            "calculation_completion_rate": sum(row["calculation_completed"] for row in family_episodes) /
            len(family_episodes)}
    return {"seeds": list(task_seeds), "accuracy": sum(row["reward"] == 10 for row in episodes) / len(episodes),
            "task_family_accuracy": by_family, "mean_numeric_error": _mean_numeric_error(episodes),
            "mean_retrieval_coverage": sum(row["retrieved_fraction"] for row in episodes) / len(episodes),
            "calculation_completion_rate": sum(row["calculation_completed"] for row in episodes) / len(episodes),
            "episodes": episodes}


def run_regional_g1_operation(output_dir: Path, *, operation: str,
                              persist: Callable[[], None]) -> dict[str, Any]:
    """Execute one resumable G1 operation. Operations never inspect sealed holdout episode data."""
    with regional_training_writer_lock(output_dir):
        global PROTOCOL_SHA256, TRAIN_TASK_SEEDS, DEVELOPMENT_TASK_SEEDS, EVAL_TASK_SEEDS
        original_globals = PROTOCOL_SHA256, TRAIN_TASK_SEEDS, DEVELOPMENT_TASK_SEEDS, EVAL_TASK_SEEDS
        from open_instruct import knowledge_work_lce_qualification as qualification  # noqa: PLC0415 - regional opt-in
        from open_instruct import knowledge_work_lce_redesign  # noqa: PLC0415 - regional opt-in

        protocol = qualification.verify_regional_protocol()
        PROTOCOL_SHA256 = LCE_REGIONAL_SHA256
        TRAIN_TASK_SEEDS = tuple(protocol["cohorts"]["training"]["seeds"])
        DEVELOPMENT_TASK_SEEDS = tuple(protocol["cohorts"]["development"]["seeds"])
        EVAL_TASK_SEEDS = tuple(protocol["cohorts"]["holdout"]["seeds"])
        try:
            manifest = _regional_g1_manifest(output_dir, protocol, qualification)
            ledger = _regional_g1_resource_ledger(output_dir, manifest, protocol, persist)
            if ledger["starting_runtime_seconds"] + ledger["additional_segment_runtime_seconds"] >= \
                    protocol["limits"]["cumulative_runtime_seconds"]:
                raise TimeoutError("Regional cumulative runtime cap is exhausted")
            operation_path = output_dir / "segments" / f"{operation}.json"
            if operation_path.is_file():
                result = json.loads(operation_path.read_text())
                if result.get("protocol_sha256") != LCE_REGIONAL_SHA256:
                    raise ValueError("Completed segment operation has a protocol mismatch")
                return result
            started = time.monotonic()
            operation_runtime_before = float(ledger["additional_segment_runtime_seconds"])
            reservations_at_operation_start = set(ledger["active_sampled_token_reservations"])
            deadline = started + protocol["limits"]["cumulative_runtime_seconds"] - \
                ledger["starting_runtime_seconds"] - operation_runtime_before

            def save_progress():
                current = json.loads((output_dir / "regional-g1-resource-ledger.json").read_text())
                reservations = current["active_sampled_token_reservations"]
                for key in list(reservations):
                    if key.startswith("training:lce:update-"):
                        update_index = int(key.rsplit("-", 1)[-1])
                        if (output_dir / "groups/lce" / f"update-{update_index:03d}.json").is_file():
                            reservations.pop(key)
                    elif key.startswith("evaluation:"):
                        _, arm_name, seed_text = key.split(":", 2)
                        if (output_dir / "evaluations/g1" / arm_name / f"task-{seed_text}.json").is_file():
                            reservations.pop(key)
                current["additional_segment_runtime_seconds"] = operation_runtime_before + time.monotonic() - started
                totals = _regional_g1_segment_budget_check(output_dir, current)
                current["resource_totals"] = totals
                if current["starting_runtime_seconds"] + current["additional_segment_runtime_seconds"] > \
                        current["cumulative_runtime_cap_seconds"]:
                    raise TimeoutError("Regional cumulative runtime cap is exhausted")
                atomic_write_json(output_dir / "regional-g1-resource-ledger.json", current)
                persist()

            if operation.startswith("lce-") and operation[4:].isdigit():
                target = int(operation[4:])
                if target not in REGIONAL_G1_SEGMENT_TARGETS:
                    raise ValueError("G1 LCE targets must be cumulative updates 2, 4, 6, or 8")
                state, metrics = _regional_g1_training_status(output_dir, "lce", 8)
                completed = 0 if state is None else state["completed_updates"]
                group_count = len(metrics)
                if completed >= target and group_count == completed:
                    result = {"operation": operation, "protocol_sha256": LCE_REGIONAL_SHA256,
                              "status": "already_complete", "completed_updates": completed,
                              "checkpoint_sha256": hashlib.sha256(
                                  (output_dir / "checkpoints/lce/latest.pt").read_bytes()).hexdigest()}
                    operation_path.parent.mkdir(parents=True, exist_ok=True)
                    atomic_write_json(operation_path, result)
                    persist()
                    return result
                if target > 2 and completed < target - 2:
                    raise ValueError(f"LCE target {target} requires the prior two-update boundary")
                if target == 2 and completed not in (0, 1):
                    raise ValueError("First LCE segment can only resume from update 0 or an interrupted update 1")
                if completed >= target:
                    raise ValueError("LCE checkpoint is beyond requested target but its metrics are incomplete")
                reserve_key = f"training:lce:{completed}-{target}"

                def reserve_next_group(update_index: int, _group_path: Path):
                    current = json.loads((output_dir / "regional-g1-resource-ledger.json").read_text())
                    reservations = current["active_sampled_token_reservations"]
                    group_reserve_key = f"training:lce:update-{update_index}"
                    if group_reserve_key not in reservations:
                        totals = _regional_g1_segment_budget_check(output_dir, current)
                        reserve = GROUP_SIZE * MAX_TURNS * MAX_ACTION_TOKENS
                        if totals["cumulative_sampled_tokens"] + totals["reserved_sampled_tokens"] + reserve > \
                                totals["sampled_output_token_cap"]:
                            raise ValueError("Training group would exceed aggregate sampled-token cap")
                        reservations[group_reserve_key] = reserve
                        atomic_write_json(output_dir / "regional-g1-resource-ledger.json", current)
                        persist()
                    elif group_reserve_key in reservations_at_operation_start:
                        totals = _regional_g1_segment_budget_check(output_dir, current)
                        reserve = GROUP_SIZE * MAX_TURNS * MAX_ACTION_TOKENS
                        if totals["cumulative_sampled_tokens"] + totals["reserved_sampled_tokens"] + reserve > \
                                totals["sampled_output_token_cap"]:
                            raise ValueError("Training retry would exceed aggregate sampled-token cap")
                        reservations[group_reserve_key] += reserve
                        reservations_at_operation_start.remove(group_reserve_key)
                        atomic_write_json(output_dir / "regional-g1-resource-ledger.json", current)
                        persist()

                initial_sha = None
                if state is not None:
                    initial_sha = state.get("initial_adapter_sha256")
                result = train_arm("lce", output_dir, updates=target,
                    expected_initial_adapter_sha256=initial_sha, deadline_monotonic=deadline,
                    persist=save_progress, before_group=reserve_next_group,
                    rollout_env_factory=knowledge_work_lce_redesign.ProjectedAnalysisEnv,
                    rollout_prompt=knowledge_work_lce_redesign.PROMPT, allow_early_submit=True)
                ledger_after = json.loads((output_dir / "regional-g1-resource-ledger.json").read_text())
                ledger_after["active_sampled_token_reservations"] = {
                    key: value for key, value in ledger_after["active_sampled_token_reservations"].items()
                    if not key.startswith("training:lce:")}
                atomic_write_json(output_dir / "regional-g1-resource-ledger.json", ledger_after)
                result = {"operation": operation, "protocol_sha256": LCE_REGIONAL_SHA256,
                          "status": "complete", "completed_updates": target,
                          "training": result, "checkpoint_sha256": hashlib.sha256(
                              (output_dir / "checkpoints/lce/latest.pt").read_bytes()).hexdigest()}
                operation_path.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_json(operation_path, result)
                save_progress()
                return result

            if operation in {"eval-sol", "eval-lce"}:
                arm = operation.removeprefix("eval-")
                state, metrics = _regional_g1_training_status(output_dir, arm, 8)
                if state is None or state["completed_updates"] != 8 or len(metrics) != 8:
                    raise ValueError(f"{arm} update-8 training must be complete before development evaluation")
                result = _regional_g1_resumable_evaluation(output_dir, arm, save_progress, deadline)
                receipt = {"operation": operation, "protocol_sha256": LCE_REGIONAL_SHA256,
                           "status": "complete", "accuracy": result["accuracy"],
                           "checkpoint_adapter_sha256": result["checkpoint_adapter_sha256"],
                           "base_adapter_sha256": result["base_adapter_sha256"],
                           "episodes": len(result["episodes"])}
                operation_path.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_json(operation_path, receipt)
                save_progress()
                return receipt

            if operation == "finalize-g1":
                result_path = output_dir / "G1-result.json"
                if result_path.is_file():
                    result = json.loads(result_path.read_text())
                    if result.get("protocol_sha256") != LCE_REGIONAL_SHA256:
                        raise ValueError("Existing G1 result has a protocol mismatch")
                    return result
                initial_dev = _cached_evaluation(output_dir / "initial-development.json",
                    task_seeds=DEVELOPMENT_TASK_SEEDS, updates=None, protocol_sha256=LCE_REGIONAL_SHA256)
                evaluations = {"initial": initial_dev}
                for arm in ("sol", "lce"):
                    evaluation_path = output_dir / f"{arm}-evaluation-g1.json"
                    evaluation = _cached_evaluation(evaluation_path, task_seeds=DEVELOPMENT_TASK_SEEDS,
                        updates=8, protocol_sha256=LCE_REGIONAL_SHA256)
                    if evaluation is None or len(evaluation["episodes"]) != len(DEVELOPMENT_TASK_SEEDS):
                        raise ValueError(f"G1 finalization requires complete persisted {arm} development evaluation")
                    state, metrics = _regional_g1_training_status(output_dir, arm, 8)
                    if state is None or state["completed_updates"] != 8 or len(metrics) != 8:
                        raise ValueError(f"G1 finalization requires {arm} update-8 checkpoint and metrics")
                    if evaluation.get("checkpoint_adapter_sha256") != _adapter_fingerprint(state["adapter"]):
                        raise ValueError(f"{arm} evaluation does not match its update-8 checkpoint")
                    evaluations[arm] = evaluation
                if evaluations["sol"].get("base_adapter_sha256") != evaluations["lce"].get("base_adapter_sha256"):
                    raise ValueError("SOL and LCE evaluation did not use the same deterministic initial adapter")
                groups = _lce_redesign_group_diagnostics(output_dir, 8)
                training = {}
                for arm in ("sol", "lce"):
                    metrics = groups["arms"][arm]["training_metrics"]
                    training[arm] = {"arm": arm, "completed_updates": 8, "training_rollouts": 32,
                        "initial_adapter_sha256": evaluations[arm]["base_adapter_sha256"],
                        "nonzero_gradient_steps": sum(bool(row["nonzero_gradient_step"]) for row in metrics),
                        "training_metrics": metrics}
                metrics = {arm: {**_lce_eval_metrics(evaluation), "accuracy": evaluation["accuracy"],
                    "per_family": evaluation["task_family_accuracy"],
                    "retrieval_completion": evaluation["mean_retrieval_coverage"],
                    "calculation_completion": evaluation["calculation_completion_rate"]}
                    for arm, evaluation in evaluations.items()}
                counts = _lce_redesign_resource_totals(output_dir, 8, reveal_holdout=False)
                qualification_evidence = json.loads((output_dir / "stage-a/result.json").read_text())
                counts["qualification_input_tokens"] = qualification_evidence["metrics"]["input_tokens"]
                counts["qualification_sampled_output_tokens"] = qualification_evidence["metrics"][
                    "sampled_output_tokens"]
                counts["qualification_episodes"] = qualification_evidence["metrics"]["trajectory_count"]
                counts["cumulative_input_tokens"] += counts["qualification_input_tokens"]
                counts["cumulative_output_tokens"] += counts["qualification_sampled_output_tokens"]
                counts["cumulative_inference_tokens"] = counts["cumulative_input_tokens"] + \
                    counts["cumulative_output_tokens"]
                if counts["cumulative_output_tokens"] > protocol["limits"]["max_sampled_output_tokens"]:
                    raise ValueError("G1 sampled-output token cap exceeded")
                checkpoint_checks = {}
                for arm in ("sol", "lce"):
                    state, _ = _regional_g1_training_status(output_dir, arm, 8)
                    checkpoint_path = output_dir / "checkpoints" / arm / "latest.pt"
                    checkpoint_checks[arm] = {"exists": True, "sha256": hashlib.sha256(
                        checkpoint_path.read_bytes()).hexdigest(), "completed_updates": state["completed_updates"],
                        "protocol_sha256": state["protocol_sha256"],
                        "adapter_sha256": _adapter_fingerprint(state["adapter"]),
                        "optimizer_state_present": bool(state.get("optimizer")),
                        "cpu_rng_state_valid": state["cpu_rng"].dtype == torch.uint8,
                        "cuda_rng_states_valid": all(rng.dtype == torch.uint8 for rng in state["cuda_rng"])}
                ledger = json.loads((output_dir / "regional-g1-resource-ledger.json").read_text())
                accounting = _regional_g1_segment_budget_check(output_dir, ledger)
                elapsed_total = ledger["starting_runtime_seconds"] + ledger[
                    "additional_segment_runtime_seconds"] + time.monotonic() - started
                rate = MODAL_L4_USD_PER_SECOND + MODAL_CPU_CORES * MODAL_CPU_USD_PER_CORE_SECOND + \
                    MODAL_MEMORY_GIB * MODAL_MEMORY_USD_PER_GIB_SECOND
                dev_sol = sum(row["reward"] == 10 for row in evaluations["sol"]["episodes"])
                dev_lce = sum(row["reward"] == 10 for row in evaluations["lce"]["episodes"])
                sol_rows = {row["task_seed"]: row for row in evaluations["sol"]["episodes"]}
                lce_rows = {row["task_seed"]: row for row in evaluations["lce"]["episodes"]}
                sol_only = sum(sol_rows[seed]["reward"] == 10 and lce_rows[seed]["reward"] != 10 for seed in sol_rows)
                lce_only = sum(lce_rows[seed]["reward"] == 10 and sol_rows[seed]["reward"] != 10 for seed in sol_rows)
                objective = groups["objective_comparison"]
                projected_remaining = max(0.0, protocol["runtime_estimate"]["planned_full_experiment_seconds"] -
                                          elapsed_total)
                projected_total = elapsed_total + projected_remaining
                continuation = lce_continuation_decision("G1",
                    objective_signal_groups=objective[
                        "distinct_task_groups_with_max_advantage_difference_at_least_0_01"],
                    ranking_reversals=objective["successful_sibling_ranking_reversals"],
                    sol_correct=dev_sol, lce_correct=dev_lce, sol_only=sol_only, lce_only=lce_only,
                    sol_nonzero_gradient_updates=groups["arms"]["sol"]["nonzero_gradient_updates"],
                    lce_nonzero_gradient_updates=groups["arms"]["lce"]["nonzero_gradient_updates"],
                    parity_passed=all(row["parity"]["passed"] for evaluation in evaluations.values()
                                      for row in evaluation["episodes"]),
                    checkpoint_integrity=all(item["completed_updates"] == 8 and
                                             item["optimizer_state_present"] for item in checkpoint_checks.values()),
                    projected_runtime_seconds=projected_total,
                    runtime_cap_seconds=protocol["limits"]["cumulative_runtime_seconds"])
                if min(groups["arms"][arm]["nonzero_gradient_updates"] for arm in ("sol", "lce")) < 2:
                    continuation.update(status="inconclusive_zero_learning_signal", eligible_for_owner_approval=False)
                result = {"stage": "G1", "status": continuation["status"],
                    "protocol_sha256": LCE_REGIONAL_SHA256, "training_updates_per_arm": 8,
                    "training": training,
                    "evaluations": {"initial_development": evaluations["initial"],
                                    "sol": evaluations["sol"], "lce": evaluations["lce"]},
                    "evaluation_metrics": metrics, "trajectory_diagnostics": groups,
                    "checkpoint_integrity": checkpoint_checks, "continuation": continuation,
                    "resource_accounting": {**counts, **accounting,
                        "starting_runtime_seconds": ledger["starting_runtime_seconds"],
                        "segmented_runtime_seconds": elapsed_total - ledger["starting_runtime_seconds"],
                        "cumulative_runtime_seconds": elapsed_total,
                        "estimated_actual_compute_usd": elapsed_total * rate,
                        "runtime_cap_seconds": protocol["limits"]["cumulative_runtime_seconds"],
                        "sampled_output_token_cap": protocol["limits"]["max_sampled_output_tokens"]},
                    "segment_manifest": manifest}
                result_path.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_json(result_path, result)
                atomic_write_json(operation_path, {"operation": operation,
                    "protocol_sha256": LCE_REGIONAL_SHA256, "status": "complete",
                    "result_path": result_path.name, "continuation": continuation})
                save_progress()
                return result

            raise ValueError("Unknown regional operation. Use lce-2/4/6/8, eval-sol, eval-lce, or finalize-g1")
        except Exception as error:
            save_progress_function = locals().get("save_progress")
            if save_progress_function is not None:
                try:
                    save_progress_function()
                except Exception as persistence_error:
                    error.add_note(f"Could not persist interruption accounting: {persistence_error}")
            raise
        finally:
            PROTOCOL_SHA256, TRAIN_TASK_SEEDS, DEVELOPMENT_TASK_SEEDS, EVAL_TASK_SEEDS = original_globals


def run_lce_redesigned_experiment(output_dir: Path, *, stage: str,
                                   persist: Callable[[], None], regional: bool = False) -> dict[str, Any]:
    """Entrypoint retained for legacy whole-gate execution, under the shared writer lock."""
    if not regional:
        return _run_lce_redesigned_experiment_unlocked(
            output_dir, stage=stage, persist=persist, regional=False,
        )
    with regional_training_writer_lock(output_dir):
        return _run_lce_redesigned_experiment_unlocked(
            output_dir, stage=stage, persist=persist, regional=True,
        )


def run_experiment(output_dir: Path, *, qualification_evidence_path: Path) -> dict[str, Any]:
    """Run the frozen matched expansion; prior qualification is provenance, not rerun data."""
    verify_protocol()
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "experiment-result.json"
    if result_path.exists():
        raise ValueError("Refusing to overwrite a completed research-scale experiment")
    qualification = verify_qualification_evidence(qualification_evidence_path)
    evidence_digest = qualification["sha256"]
    train_seeds, eval_seeds = split_task_seeds()
    if train_seeds != TRAIN_TASK_SEEDS or eval_seeds != EVAL_TASK_SEEDS:
        raise ValueError("Frozen training/evaluation seed split changed")
    status_path = output_dir / "experiment-status.json"
    atomic_write_json(status_path, {"status": "in_progress", "protocol_sha256": PROTOCOL_SHA256,
                                   "qualification_evidence_sha256": evidence_digest,
                                   "qualification_evidence": qualification,
                                   "training_updates_per_arm": UPDATES_PER_ARM,
                                   "required_completed_arms": ["baseline", "v3"]})
    try:
        model, tokenizer = _load_policy(torch.device("cuda"))
        initial_adapter_sha256 = _adapter_fingerprint(_adapter_state(model))
        pretraining = evaluate_policy(model, tokenizer, EVAL_TASK_SEEDS, seed_offset=20_261_210)
        pretraining_result = {"protocol_sha256": PROTOCOL_SHA256, "model_revision": MODEL_REVISION,
                              **pretraining}
        atomic_write_json(output_dir / "pretraining-evaluation.json", pretraining_result)
        del model
        torch.cuda.empty_cache()
        results = {}
        for arm in ("baseline", "v3"):
            results[arm] = train_arm(arm, output_dir, updates=UPDATES_PER_ARM,
                                     expected_initial_adapter_sha256=initial_adapter_sha256)
            results[arm]["evaluation"] = evaluate_arm(arm, output_dir)
        if results["baseline"]["initial_adapter_sha256"] != results["v3"]["initial_adapter_sha256"]:
            raise ValueError("Matched experiment arms did not start from identical adapter tensors")
        baseline_eval = results["baseline"]["evaluation"]
        v3_eval = results["v3"]["evaluation"]
        results["paired_accuracy"] = {
            "v3_minus_baseline": paired_accuracy_interval(baseline_eval, v3_eval),
            "baseline_minus_pretraining": paired_accuracy_interval(pretraining, baseline_eval),
            "v3_minus_pretraining": paired_accuracy_interval(pretraining, v3_eval),
        }
        results["pretraining"] = {"accuracy": pretraining_result["accuracy"],
                                  "task_family_accuracy": pretraining_result["task_family_accuracy"],
                                  "mean_numeric_error": pretraining_result["mean_numeric_error"],
                                  "mean_retrieval_coverage": pretraining_result["mean_retrieval_coverage"],
                                  "calculation_completion_rate": pretraining_result["calculation_completion_rate"],
                                  "episodes": pretraining_result["episodes"]}
        actual_training_tokens = sum(row["scored_tokens"] for arm in ("baseline", "v3")
                                     for row in results[arm]["training_metrics"])
        evaluation_tokens = (_sampled_token_count(pretraining["episodes"]) +
                             _sampled_token_count(baseline_eval["episodes"]) +
                             _sampled_token_count(v3_eval["episodes"]))
        results["resource_accounting"] = {
            "training_rollouts": TRAINING_EPISODES_TOTAL,
            "evaluation_episodes": EVALUATION_EPISODES_TOTAL,
            "sampled_tokens": actual_training_tokens + evaluation_tokens,
            "sampled_token_cap": MAX_EXPERIMENT_SAMPLED_TOKENS,
        }
        if (actual_training_tokens + evaluation_tokens) > MAX_EXPERIMENT_SAMPLED_TOKENS:
            raise ValueError("Experiment exceeded its derived aggregate sampled-token cap")
        results.update({"status": "complete", "protocol_sha256": PROTOCOL_SHA256,
                        "qualification_evidence_sha256": evidence_digest,
                        "model_revision": MODEL_REVISION})
        atomic_write_json(result_path, results)
        atomic_write_json(status_path, {"status": "complete", "protocol_sha256": PROTOCOL_SHA256,
                                       "experiment_result_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest()})
        return results
    except Exception as error:
        atomic_write_json(status_path, {"status": "incomplete", "protocol_sha256": PROTOCOL_SHA256,
                                       "error_type": type(error).__name__, "error": str(error)})
        raise


def run_submission_diagnostic(artifact_dir: Path, output_path: Path) -> dict[str, Any]:
    """Replay the 12 archived final-turn contexts under the frozen scalar instruction."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, revision=MODEL_REVISION,
                                                 torch_dtype=torch.float32, device_map="cpu").eval()
    results = []
    for task_seed in (40_003, 40_006, 40_007):
        archived = json.loads((artifact_dir / "groups" / f"task-{task_seed}.json").read_text())["episodes"]
        task = make_task(task_seed)
        for episode in archived:
            messages = [{"role": "system", "content": PROMPT},
                        {"role": "user", "content": DataAnalysisEnv(task).last_observation}]
            for turn in episode["turns"][:-1]:
                messages.extend([{"role": "assistant", "content": turn["text"]},
                                 {"role": "user", "content": turn["observation"]}])
            messages[-1]["content"] += "\n" + _final_turn_instruction(5, MAX_TURNS)
            prefix = _render_prefix(tokenizer, messages)
            generator = torch.Generator(device="cpu").manual_seed(episode["sampling_seed"])
            generated = sample_response(model, tokenizer, prefix, generator=generator)
            prediction = parse_numeric_answer(generated["text"])
            results.append({"seed": task_seed, "sampling_seed": episode["sampling_seed"],
                            "text": generated["text"], "prediction": None if prediction is None else str(prediction),
                            "ground_truth": episode["ground_truth"],
                            "archived_text": episode["turns"][-1]["text"],
                            "archived_prediction": episode["prediction"]})
    result = {"diagnostic_only": True, "model_revision": MODEL_REVISION,
              "protocol_sha256": PROTOCOL_SHA256, "results": results}
    atomic_write_json(output_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("feasibility", "experiment", "submission-diagnostic"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--archive-dir", type=Path)
    parser.add_argument("--qualification-evidence", type=Path)
    args = parser.parse_args()
    if args.mode == "feasibility":
        result = run_feasibility(args.output_dir)
        if not result["passed"]:
            raise SystemExit(1)
    elif args.mode == "experiment":
        if args.qualification_evidence is None:
            parser.error("--qualification-evidence is required for the research-scale experiment")
        result = run_experiment(args.output_dir, qualification_evidence_path=args.qualification_evidence)
    else:
        if args.archive_dir is None:
            parser.error("--archive-dir is required for submission-diagnostic")
        result = run_submission_diagnostic(args.archive_dir, args.output_dir / "submission-diagnostic.json")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

