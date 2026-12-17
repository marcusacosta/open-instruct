"""Staged, inference-only qualification for the projected SOL/LCE environment."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from open_instruct import knowledge_work_lce_redesign as redesign
from open_instruct import knowledge_work_v3 as kw

PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "docs/research/knowledge_work_lce_initial_policy_qualification_v1.json"
PROTOCOL_SHA256 = "9a30262af3a2ec874c733f85bd17bf8bda1490a167b078140f47d212f8149729"
COHORT_SEEDS = tuple(range(64_000, 64_016))
STAGE_SEEDS = {"A": COHORT_SEEDS[:8], "B": COHORT_SEEDS[8:]}
STAGE_TIMEOUT_SECONDS = 1345
TOTAL_TIMEOUT_SECONDS = 2700
MAX_TRAJECTORIES = 64
MAX_TOKENS_PER_TRAJECTORY = kw.MAX_TURNS * kw.MAX_ACTION_TOKENS
MAX_SAMPLED_TOKENS = MAX_TRAJECTORIES * MAX_TOKENS_PER_TRAJECTORY
ESTIMATED_USD_PER_SECOND = (kw.MODAL_L4_USD_PER_SECOND + kw.MODAL_CPU_USD_PER_CORE_SECOND * 4 +
                            kw.MODAL_MEMORY_USD_PER_GIB_SECOND * 8)


def environment_fingerprint() -> str:
    payload = {
        "base_environment": inspect.getsource(kw.DataAnalysisEnv),
        "projected_environment": inspect.getsource(redesign.ProjectedAnalysisEnv),
        "prompt": redesign.PROMPT,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def ordered_cohort_fingerprint(seeds: tuple[int, ...]) -> str:
    fingerprints = [kw.dataset_fingerprint(kw.make_task(seed)) for seed in seeds]
    return hashlib.sha256("".join(fingerprints).encode()).hexdigest()


def prior_cohort_seeds() -> tuple[int, ...]:
    seeds = set(kw.FEASIBILITY_TASK_SEEDS) | set(kw.TRAIN_TASK_SEEDS) | set(kw.DEVELOPMENT_TASK_SEEDS)
    seeds |= set(kw.EVAL_TASK_SEEDS)
    for cohort in kw.ARCHIVED_TASK_SEED_COHORTS.values():
        seeds.update(cohort)
    for cohort in redesign.COHORTS.values():
        seeds.update(cohort)
    for start, stop in ((44_000, 44_064), (52_000, 52_064), (54_000, 54_040), (55_000, 55_016),
                        (56_000, 56_064), (57_000, 57_040), (58_000, 58_064), (59_000, 59_008),
                        (60_000, 60_032)):
        seeds.update(range(start, stop))
    return tuple(sorted(seeds))


def verify_frozen_protocol() -> dict[str, Any]:
    payload = PROTOCOL_PATH.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != PROTOCOL_SHA256:
        raise ValueError("Inference qualification protocol hash mismatch")
    protocol = json.loads(payload)
    if protocol["environment"]["fingerprint_sha256"] != environment_fingerprint():
        raise ValueError("Inference qualification environment fingerprint mismatch")
    if protocol["model"] != kw.MODEL_NAME or protocol["model_revision"] != kw.MODEL_REVISION:
        raise ValueError("Inference qualification model revision changed")
    if protocol["cohort"]["seeds"] != list(COHORT_SEEDS):
        raise ValueError("Inference qualification cohort changed")
    old_seeds = prior_cohort_seeds()
    if set(COHORT_SEEDS) & set(old_seeds):
        raise ValueError("Inference qualification seed IDs overlap a prior cohort")
    old_fingerprints = {kw.dataset_fingerprint(kw.make_task(seed)) for seed in old_seeds}
    fresh_fingerprints = {kw.dataset_fingerprint(kw.make_task(seed)) for seed in COHORT_SEEDS}
    if len(fresh_fingerprints) != len(COHORT_SEEDS) or fresh_fingerprints & old_fingerprints:
        raise ValueError("Inference qualification task content overlaps a prior cohort")
    if protocol["cohort"]["prior_cohort_fingerprints_sha256"] != ordered_cohort_fingerprint(old_seeds):
        raise ValueError("Prior cohort fingerprint manifest changed")
    for stage, seeds in STAGE_SEEDS.items():
        if protocol["stages"][stage]["seeds"] != list(seeds):
            raise ValueError(f"Stage {stage} cohort changed")
        if protocol["stages"][stage]["ordered_dataset_fingerprints_sha256"] != ordered_cohort_fingerprint(seeds):
            raise ValueError(f"Stage {stage} dataset fingerprints changed")
    return protocol


def verify_regional_protocol() -> dict[str, Any]:
    payload = kw.LCE_REGIONAL_PATH.read_bytes()
    if hashlib.sha256(payload).hexdigest() != kw.LCE_REGIONAL_SHA256:
        raise ValueError("Frozen regional protocol hash mismatch")
    protocol = json.loads(payload)
    if (protocol["environment"]["fingerprint_sha256"] != environment_fingerprint() or
            protocol["revision"] != kw.MODEL_REVISION):
        raise ValueError("Regional environment or model revision changed")
    if (protocol["training"]["gates_cumulative_groups_per_arm"] != {"G1": 8, "G3": 24}
            or protocol["training"]["groups_per_arm"] != 24
            or protocol["limits"]["cumulative_runtime_seconds"] != 18000
            or protocol["limits"]["retries"] != 0
            or protocol["limits"]["max_sampled_output_tokens"] !=
            kw._lce_redesign_episode_budget(protocol) * MAX_TOKENS_PER_TRAJECTORY):
        raise ValueError("Invalid regional schedule or resource limits")
    seen = {kw.dataset_fingerprint(kw.make_task(seed)) for seed in (*prior_cohort_seeds(), *COHORT_SEEDS)}
    for name, count in {"qualification": 8, "training": 24, "development": 8, "holdout": 32}.items():
        cohort = protocol["cohorts"][name]
        seeds = tuple(cohort["seeds"])
        fingerprints = {kw.dataset_fingerprint(kw.make_task(seed)) for seed in seeds}
        if (len(fingerprints) != count or len(seeds) != count or fingerprints & seen or
                sorted(seed % 4 for seed in seeds) != [0] * (count // 2) + [1] * (count // 2) or
                ordered_cohort_fingerprint(seeds) != cohort["ordered_dataset_fingerprints_sha256"]):
            raise ValueError(f"Invalid regional cohort: {name}")
        seen.update(fingerprints)
    return protocol


def regional_statistics(evaluations, protocol):
    seeds = protocol["cohorts"]["holdout"]["seeds"]
    rows = {}
    for arm in ("initial", "sol", "lce"):
        episodes = evaluations[arm]["episodes"]
        rows[arm] = {e["task_seed"]: e for e in episodes}
        if len(episodes) != len(seeds) or set(rows[arm]) != set(seeds):
            raise ValueError("Incomplete paired holdout")
        for seed, episode in rows[arm].items():
            if episode["dataset_sha256"] != kw.dataset_fingerprint(kw.make_task(seed)):
                raise ValueError("Paired holdout dataset mismatch")

    def totals(arm, draw):
        episodes = [rows[arm][seed] for seed in draw]
        return sum(e["reward"] == 10 for e in episodes), _input_tokens(episodes) + _sampled_tokens(episodes)

    def scores(draw):
        sol, sol_tokens = totals("sol", draw)
        lce, lce_tokens = totals("lce", draw)
        return (lce - sol) / len(draw), (sol_tokens * lce - lce_tokens * sol) / (sol_tokens * lce) if sol and lce else None

    accuracy, savings = scores(seeds)
    rng = random.Random(kw.EVALUATION_BOOTSTRAP_SEED)
    strata = [[seed for seed in seeds if seed % 4 == family] for family in (0, 1)]
    draws = [scores([rng.choice(stratum) for stratum in strata for _ in stratum])
             for _ in range(kw.EVALUATION_BOOTSTRAP_SAMPLES)]

    def interval(values):
        if any(value is None for value in values):
            return None
        values = sorted(values)
        return [values[round((len(values) - 1) * q)] for q in (.025, .975)]

    sol_only = sum(rows["sol"][s]["reward"] == 10 and rows["lce"][s]["reward"] != 10 for s in seeds)
    lce_only = sum(rows["lce"][s]["reward"] == 10 and rows["sol"][s]["reward"] != 10 for s in seeds)
    discordant = sol_only + lce_only
    pvalue = min(1.0, 2 * sum(math.comb(discordant, i) for i in range(min(sol_only, lce_only) + 1))
                 / 2**discordant)
    accuracy_ok = accuracy >= 0 and totals("lce", seeds)[0] >= totals("initial", seeds)[0] - 1
    return {"accuracy_difference": accuracy, "accuracy_ci95": interval([a for a, _ in draws]),
            "token_savings_per_correct": savings, "token_savings_ci95": interval([b for _, b in draws]),
            "sol_only": sol_only, "lce_only": lce_only, "mcnemar_exact_pvalue": pvalue,
            "accuracy_safeguards_met": accuracy_ok,
            "practical_target_met": accuracy_ok and savings is not None and savings >= protocol["evaluation"]["practical_reduction"],
            "strong_target_met": accuracy_ok and savings is not None and savings >= protocol["evaluation"]["strong_reduction"]}


def _sampled_tokens(episodes: list[dict[str, Any]]) -> int:
    return sum(len(turn["sample"]) for episode in episodes for turn in episode["turns"])


def _input_tokens(episodes: list[dict[str, Any]]) -> int:
    return sum(len(turn["prefix"]) for episode in episodes for turn in episode["turns"])


def _group_metrics(groups: dict[int, list[dict[str, Any]]]) -> dict[str, Any]:
    episodes = [episode for group in groups.values() for episode in group]
    by_family: dict[str, dict[str, int]] = {}
    broad_families: set[str] = set()
    targeted_families: set[str] = set()
    broad = targeted = complete_retrieval = verified_calculation = parity_passes = invalid_actions = 0
    group_advantage_differences = 0
    successful_cost_spread_groups = 0
    successful_rank_reversals = 0
    group_rows = []
    for seed, group in sorted(groups.items()):
        task = kw.make_task(seed)
        family = task.family
        family_counts = by_family.setdefault(family, {"tasks": 0, "successes": 0, "episodes": 0})
        family_counts["tasks"] += 1
        family_counts["episodes"] += len(group)
        group_successes = sum(row["reward"] == 10 for row in group)
        family_counts["successes"] += group_successes
        family_counts["solved_tasks"] = family_counts.get("solved_tasks", 0) + bool(group_successes)
        for episode in group:
            parity_passes += bool(episode.get("parity", {}).get("passed"))
            complete_retrieval += episode.get("retrieved_fraction") == 1.0
            verified_calculation += bool(episode.get("milestones", [None, False])[1])
            for turn in episode["turns"]:
                try:
                    action = json.loads(turn["text"])
                except (TypeError, json.JSONDecodeError):
                    invalid_actions += 1
                    continue
                if not isinstance(action, dict) or not isinstance(action.get("arguments"), dict):
                    invalid_actions += 1
                    continue
                if turn.get("observation", "").startswith(("Action rejected.", "Invalid arguments",
                                                              "Invalid calculate arguments")):
                    invalid_actions += 1
                if action.get("tool") != "retrieve":
                    continue
                observation = turn.get("observation", "")
                if not observation.startswith("Retrieved "):
                    continue
                if "columns" in action.get("arguments", {}):
                    targeted += 1
                    targeted_families.add(family)
                else:
                    broad += 1
                    broad_families.add(family)
        sol_adv, _ = kw._group_advantages_with_info(group, v3=False, cost_mode="sol")
        lce_adv, _ = kw._group_advantages_with_info(group, v3=False, cost_mode="lce")
        difference = float((sol_adv - lce_adv).abs().max())
        group_advantage_differences += difference >= 0.01
        correct = [row for row in group if row["reward"] == 10]
        costs = [sum(len(turn["prefix"]) + len(turn["sample"]) for turn in row["turns"]) for row in correct]
        cost_spread = (max(costs) / min(costs) - 1.0) if len(costs) >= 2 and min(costs) else 0.0
        successful_cost_spread_groups += cost_spread >= 0.10
        for index, left in enumerate(correct):
            for right in correct[index + 1:]:
                sol_delta = sum(len(turn["sample"]) for turn in left["turns"]) - sum(
                    len(turn["sample"]) for turn in right["turns"]
                )
                lce_delta = sum(len(turn["prefix"]) + len(turn["sample"]) for turn in left["turns"]) - sum(
                    len(turn["prefix"]) + len(turn["sample"]) for turn in right["turns"]
                )
                successful_rank_reversals += sol_delta * lce_delta < 0
        success_costs = [{"sampling_seed": row["sampling_seed"],
                          "input_tokens": sum(len(turn["prefix"]) for turn in row["turns"]),
                          "sampled_output_tokens": sum(len(turn["sample"]) for turn in row["turns"]),
                          "total_inference_tokens": sum(len(turn["prefix"]) + len(turn["sample"])
                                                         for turn in row["turns"])} for row in correct]
        group_rows.append({"task_seed": seed, "task_family": family,
                           "successes": sum(row["reward"] == 10 for row in group),
                           "sol_lce_max_abs_advantage_difference": difference,
                           "successful_total_cost_spread_fraction": cost_spread,
                           "successful_sibling_costs": success_costs})

    success_rollouts = sum(row["reward"] == 10 for row in episodes)
    successful_tasks = sum(any(row["reward"] == 10 for row in group) for group in groups.values())
    total = len(episodes)
    output_tokens = _sampled_tokens(episodes)
    input_tokens = _input_tokens(episodes)
    for family_counts in by_family.values():
        family_counts["task_success_rate"] = family_counts["solved_tasks"] / family_counts["tasks"]
        family_counts["rollout_accuracy"] = family_counts["successes"] / family_counts["episodes"]
    parity_rows = [row.get("parity", {}) for row in episodes]
    return {
        "task_count": len(groups), "trajectory_count": total, "successful_trajectories": success_rollouts,
        "successful_tasks": successful_tasks, "rollout_accuracy": success_rollouts / total if total else 0.0,
        "task_success_rate": successful_tasks / len(groups) if groups else 0.0,
        "complete_retrieval_trajectories": complete_retrieval,
        "verified_calculation_trajectories": verified_calculation,
        "retrieval_completion_rate": complete_retrieval / total if total else 0.0,
        "verified_calculation_rate": verified_calculation / total if total else 0.0,
        "broad_retrieval_actions": broad, "targeted_retrieval_actions": targeted,
        "broad_retrieval_families": sorted(broad_families),
        "targeted_retrieval_families": sorted(targeted_families),
        "parity_passes": parity_passes, "parity_episodes": total,
        "parity_max_episode_mean_abs_error": max((row.get("mean_abs_error", float("inf"))
                                                   for row in parity_rows), default=float("inf")),
        "parity_max_episode_max_abs_error": max((row.get("max_abs_error", float("inf"))
                                                  for row in parity_rows), default=float("inf")),
        "input_tokens": input_tokens, "sampled_output_tokens": output_tokens,
        "total_logical_inference_tokens": input_tokens + output_tokens,
        "invalid_action_turns": invalid_actions,
        "truncated_trajectories": sum(bool(row.get("truncated")) for row in episodes),
        "task_family": by_family, "successful_cost_spread_groups_at_least_10_percent": successful_cost_spread_groups,
        "objective_contrast_groups_at_least_0_01": group_advantage_differences,
        "successful_sibling_cost_ranking_reversals": successful_rank_reversals,
        "groups": group_rows,
    }


def _stage_a_decision(metrics: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    criteria = protocol["stage_a_competence_screen"]
    checks = {
        "at_least_four_solved_tasks": metrics["successful_tasks"] >= criteria["minimum_successful_tasks"],
        "at_least_eight_successful_rollouts": metrics["successful_trajectories"] >= criteria["minimum_successful_trajectories"],
        "at_least_half_with_verified_calculation": metrics["verified_calculation_trajectories"] >=
            criteria["minimum_verified_calculation_trajectories"],
        "all_trajectories_pass_parity": metrics["parity_passes"] == metrics["trajectory_count"],
    }
    return {"status": "pass" if all(checks.values()) else "stop_inconclusive_competence",
            "checks": checks, "passed": all(checks.values())}


def _full_qualification_decision(metrics: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    criteria = protocol["full_qualification_criteria"]
    cost_spread_groups = sum(row["successful_total_cost_spread_fraction"] >=
                             criteria["minimum_successful_cost_spread_fraction"] for row in metrics["groups"])
    contrast_groups = sum(row["sol_lce_max_abs_advantage_difference"] >=
                          criteria["minimum_normalized_advantage_difference"] for row in metrics["groups"])
    checks = {
        "minimum_successful_tasks": metrics["successful_tasks"] >= criteria["minimum_successful_tasks"],
        "minimum_successful_trajectories": metrics["successful_trajectories"] >=
            criteria["minimum_successful_trajectories"],
        "minimum_complete_retrieval_trajectories": metrics["complete_retrieval_trajectories"] >=
            criteria["minimum_complete_retrieval_trajectories"],
        "broad_retrieval_exploration": (metrics["broad_retrieval_actions"] >= criteria["minimum_broad_retrieval_actions"]
            and len(metrics["broad_retrieval_families"]) >= criteria["minimum_retrieval_families"]),
        "targeted_retrieval_exploration": (metrics["targeted_retrieval_actions"] >= criteria["minimum_targeted_retrieval_actions"]
            and len(metrics["targeted_retrieval_families"]) >= criteria["minimum_retrieval_families"]),
        "successful_sibling_cost_variation": cost_spread_groups >= criteria["minimum_cost_spread_groups"],
        "sol_lce_objective_contrast": contrast_groups >= criteria["minimum_objective_contrast_groups"],
        "successful_sibling_ranking_reversal": metrics["successful_sibling_cost_ranking_reversals"] >=
            criteria["minimum_successful_sibling_ranking_reversals"],
        "all_trajectories_pass_parity": metrics["parity_passes"] == metrics["trajectory_count"] == (32 if "qualification" in protocol.get("cohorts", {}) else MAX_TRAJECTORIES),
    }
    return {"status": "pass" if all(checks.values()) else "inconclusive_qualification_coverage",
            "checks": checks, "passed": all(checks.values())}


def _qualification_report(stage, protocol_sha, seeds, metrics, runtime):
    return {"stage": stage, "protocol_sha256": protocol_sha,
            "environment_fingerprint_sha256": environment_fingerprint(),
            "model_name": kw.MODEL_NAME, "model_revision": kw.MODEL_REVISION,
            "seeds": list(seeds), "metrics": metrics, "runtime_seconds": runtime,
            "estimated_compute_usd": runtime * ESTIMATED_USD_PER_SECOND}


def recover_regional_report(stage_dir: Path) -> dict[str, Any]:
    """Rebuild a report from committed groups without loading a policy."""
    protocol = verify_regional_protocol()
    started = json.loads((stage_dir / "started.json").read_text())
    error = json.loads((stage_dir / "error.json").read_text())
    runtime = error["runtime_seconds"]
    if (started["protocol_sha256"] != kw.LCE_REGIONAL_SHA256 or started["stage"] != "A"
            or error["stage"] != "A" or error["error_type"] != "KeyError"
            or error["error"] != "'stage_a_competence_screen'" or not 0 < runtime <= STAGE_TIMEOUT_SECONDS):
        raise ValueError("Artifacts do not match the regional report-dispatch failure")
    seeds = protocol["cohorts"]["qualification"]["seeds"]
    groups = {}
    for seed in seeds:
        record = json.loads((stage_dir / "groups" / f"task-{seed}.json").read_text())
        if record["complete"] is not True or record["task_seed"] != seed or len(record["episodes"]) != kw.GROUP_SIZE:
            raise ValueError(f"Incomplete group: {seed}")
        for attempt, episode in enumerate(record["episodes"]):
            stored = json.loads((stage_dir / "attempts" / f"task-{seed}-attempt-{attempt}.json").read_text())
            if (episode != stored or episode["task_seed"] != seed
                    or episode["sampling_seed"] != kw.attempt_seed(seed, attempt)
                    or episode["dataset_sha256"] != kw.dataset_fingerprint(kw.make_task(seed))
                    or episode["model_revision"] != kw.MODEL_REVISION
                    or episode["protocol_sha256"] != kw.LCE_REGIONAL_SHA256
                    or episode["qualification_protocol_sha256"] != kw.LCE_REGIONAL_SHA256
                    or episode["finished"] is not True):
                raise ValueError(f"Mismatched attempt: {seed}/{attempt}")
            kw._validate_retrieval_evidence(episode)
            kw._require_episode_parity(episode)
            errors = [abs(a - b) for turn in episode["turns"] for a, b in zip(
                turn["behavior_logprobs"], turn["parity_logprobs"], strict=True)]
            if (len(errors) != _sampled_tokens([episode]) or not errors or not all(map(math.isfinite, errors))
                    or max(errors) > .25 or sum(errors) / len(errors) > .05):
                raise ValueError(f"Stored token parity failed: {seed}/{attempt}")
        groups[seed] = record["episodes"]
    metrics = _group_metrics(groups)
    result = _qualification_report("A", kw.LCE_REGIONAL_SHA256, seeds, metrics, runtime)
    result["qualification"] = _full_qualification_decision(metrics, protocol)
    result["status"] = result["qualification"]["status"]
    result["recovered_from_dispatch_failure"] = True
    return result


def run_stage(stage: str, output_dir: Path, *, persist: Callable[[], None] | None = None,
              regional: bool = False) -> dict[str, Any]:
    stage = stage.upper()
    if stage not in STAGE_SEEDS:
        raise ValueError("Qualification stage must be A or B")
    protocol = verify_regional_protocol() if regional else verify_frozen_protocol()
    if regional and stage != "A":
        raise ValueError("Regional qualification runs once")
    stage_seeds = tuple(protocol["cohorts"]["qualification"]["seeds"]) if regional else STAGE_SEEDS[stage]
    protocol_sha = kw.LCE_REGIONAL_SHA256 if regional else PROTOCOL_SHA256
    output_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = output_dir / f"stage-{stage.lower()}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    result_path = stage_dir / "result.json"
    started_path = stage_dir / "started.json"
    if result_path.exists() or started_path.exists():
        raise ValueError(f"Stage {stage} already started or completed; refusing an unplanned rerun")
    if stage == "B":
        stage_a_path = output_dir / "stage-a" / "result.json"
        if not stage_a_path.is_file():
            raise ValueError("Stage B requires persisted Stage A results")
        stage_a = json.loads(stage_a_path.read_text())
        if (stage_a.get("stage") != "A" or stage_a.get("protocol_sha256") != PROTOCOL_SHA256 or
                stage_a.get("environment_fingerprint_sha256") != environment_fingerprint() or
                stage_a.get("seeds") != list(STAGE_SEEDS["A"]) or
                stage_a.get("metrics", {}).get("trajectory_count") != 32 or
                stage_a.get("qualification", {}).get("passed") is not True):
            raise ValueError("Stage B is blocked because Stage A competence screen did not pass")
        previous_runtime = stage_a.get("runtime_seconds")
        if (not isinstance(previous_runtime, (int, float)) or previous_runtime < 0 or
                previous_runtime > STAGE_TIMEOUT_SECONDS):
            raise ValueError("Persisted Stage A runtime is invalid")
    started = time.monotonic()
    kw.atomic_write_json(started_path, {"protocol_sha256": protocol_sha, "stage": stage,
                                        "started_unix": time.time()})
    if persist:
        persist()
    original_protocol = (kw.PROTOCOL_SHA256, kw.TRAIN_TASK_SEEDS, kw.DEVELOPMENT_TASK_SEEDS, kw.EVAL_TASK_SEEDS)
    try:
        existing_protocol = protocol if regional else json.loads(kw.LCE_REDESIGN_PROTOCOL_PATH.read_text())
        kw.PROTOCOL_SHA256 = kw.LCE_REGIONAL_SHA256 if regional else kw.LCE_REDESIGN_PROTOCOL_SHA256
        kw.TRAIN_TASK_SEEDS = tuple(existing_protocol["cohorts"]["training"]["seeds"])
        kw.DEVELOPMENT_TASK_SEEDS = tuple(existing_protocol["cohorts"]["development"]["seeds"])
        kw.EVAL_TASK_SEEDS = tuple(existing_protocol["cohorts"]["holdout"]["seeds"])
        if kw.verify_protocol() != kw.PROTOCOL_SHA256:
            raise ValueError("Frozen projected-environment protocol did not verify")
        prior_groups = {}
        if stage == "B":
            for seed in STAGE_SEEDS["A"]:
                group_path = output_dir / "stage-a" / "groups" / f"task-{seed}.json"
                group = kw.load_complete_group(group_path)
                if any(row.get("qualification_protocol_sha256") != PROTOCOL_SHA256 for row in group):
                    raise ValueError("Persisted Stage A trajectory provenance is invalid")
                prior_groups[seed] = group
        model, tokenizer = kw._load_policy(torch.device("cuda"))
        groups: dict[int, list[dict[str, Any]]] = {}
        stage_attempt_dir = stage_dir / "attempts"
        stage_attempt_dir.mkdir(parents=True, exist_ok=True)
        for task_seed in stage_seeds:
            task = kw.make_task(task_seed)
            episodes = []
            for attempt in range(kw.GROUP_SIZE):
                if time.monotonic() - started >= STAGE_TIMEOUT_SECONDS:
                    raise TimeoutError(f"Stage {stage} exhausted its runtime allowance")
                used = sum(_sampled_tokens([json.loads(path.read_text())])
                           for path in (output_dir / "stage-a" / "attempts").glob("*.json")) if (
                           output_dir / "stage-a" / "attempts").exists() else 0
                used += sum(_sampled_tokens([json.loads(path.read_text())])
                            for path in (output_dir / "stage-b" / "attempts").glob("*.json")) if (
                            output_dir / "stage-b" / "attempts").exists() else 0
                if used + MAX_TOKENS_PER_TRAJECTORY > MAX_SAMPLED_TOKENS:
                    raise ValueError("Aggregate qualification sampled-token budget would be exceeded")
                token_path = stage_attempt_dir / f"task-{task_seed}-attempt-{attempt}.json"
                if token_path.exists():
                    raise ValueError("Partial attempt artifact exists; refusing trajectory regeneration")
                episode = kw.rollout(model, tokenizer, task, seed=kw.attempt_seed(task_seed, attempt),
                                     env_factory=redesign.ProjectedAnalysisEnv, prompt=redesign.PROMPT,
                                     allow_early_submit=True)
                episode["qualification_protocol_sha256"] = protocol_sha
                kw._require_episode_parity(episode)
                if len(episode["turns"]) > kw.MAX_TURNS or _sampled_tokens([episode]) > MAX_TOKENS_PER_TRAJECTORY:
                    raise ValueError("Trajectory exceeded frozen turn or sampled-token cap")
                kw.atomic_write_json(token_path, episode)
                if persist:
                    persist()
                episodes.append(episode)
            group_path = stage_dir / "groups" / f"task-{task_seed}.json"
            kw.save_complete_group(group_path, episodes)
            groups[task_seed] = episodes
        metrics = _group_metrics(groups)
        result = _qualification_report(stage, protocol_sha, stage_seeds, metrics, time.monotonic() - started)
        if regional:
            result["qualification"] = _full_qualification_decision(metrics, protocol)
        elif stage == "A":
            result["qualification"] = _stage_a_decision(metrics, protocol)
        else:
            all_groups = {**prior_groups, **groups}
            all_metrics = _group_metrics(all_groups)
            result["all_64_metrics"] = all_metrics
            result["qualification"] = _full_qualification_decision(all_metrics, protocol)
            stage_a_result = json.loads((output_dir / "stage-a" / "result.json").read_text())
            result["cumulative_runtime_seconds"] = (stage_a_result["runtime_seconds"] + result["runtime_seconds"])
            result["cumulative_estimated_compute_usd"] = (
                stage_a_result["estimated_compute_usd"] + result["estimated_compute_usd"]
            )
        result["status"] = result["qualification"]["status"]
        kw.atomic_write_json(result_path, result)
        if persist:
            persist()
        return result
    except Exception as error:
        kw.atomic_write_json(stage_dir / "error.json", {"stage": stage, "error_type": type(error).__name__,
                                                         "error": str(error),
                                                         "runtime_seconds": time.monotonic() - started})
        if persist:
            persist()
        raise
    finally:
        (kw.PROTOCOL_SHA256, kw.TRAIN_TASK_SEEDS, kw.DEVELOPMENT_TASK_SEEDS,
         kw.EVAL_TASK_SEEDS) = original_protocol
        if "model" in locals():
            del model
            torch.cuda.empty_cache()

