"""Review gates for the frozen outcome-only Standard/SLCO comparison."""

import hashlib
import json
import re
import time
from pathlib import Path

from scripts.research import slco_training_pilot as pilot

ARMS = ("standard", "slco")
STAGE_TIMEOUTS = {"smoke": 200, "train": 1380, "evaluate": 2050}
CLEANUP_SECONDS = 25
MATCH_TOLERANCE_NS = 65_000_000_000
STAGED_ROOT = "/results/slco/staged"


def make_manifest(protocol, image_id):
    # Freeze the gate code alongside the cohort and pinned runtime before smoke.
    repo = Path(__file__).resolve().parents[2]
    files = ("scripts/research/slco_staged_pilot.py", "scripts/research/slco_training_pilot.py",
             "scripts/research/slco_cpu_preflight.py", "scripts/research/slco_modal_worker.py",
             "scripts/research/slco_shadow_collect.py", "open_instruct/knowledge_work_v3.py",
             "open_instruct/cdpo_stage1.py", "open_instruct/incorrect_signal_recovery.py", "open_instruct/slco.py")
    sources = {name: hashlib.sha256((repo / name).read_bytes()).hexdigest() for name in files}
    return dict(protocol=protocol, image_id=image_id, sources=sources, regression_termination="disabled",
                training_cap_ns=pilot.TRAIN_NS, matching_tolerance_ns=MATCH_TOLERANCE_NS,
                timeouts_seconds=STAGE_TIMEOUTS, cleanup_seconds=CLEANUP_SECONDS)


def run_root(base, run_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", run_id):
        raise ValueError("Invalid staged run ID")
    return base / run_id


def read_artifact(root, stage):
    path = root / f"{stage}.json"
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def checkpoint_digest(root, arm):
    pointer = json.loads((root / arm / "latest.json").read_text())
    index = pointer["next_exposure"]
    if type(index) is not int or index <= 0 or pointer["file"] != f"state-{index % 2}.pt":
        raise ValueError(f"{arm}: invalid final checkpoint path")
    with (root / arm / pointer["file"]).open("rb") as checkpoint:
        return hashlib.file_digest(checkpoint, "sha256").hexdigest()


def require_stage(root, stage, manifest, review):
    """Check gate order before allocating a GPU and again in the worker."""
    if stage not in STAGE_TIMEOUTS:
        raise ValueError("Unknown GPU stage")
    if (root / f"{stage}-status.json").exists() or (root / f"{stage}.json").exists():
        raise ValueError(f"{stage} has already been attempted")
    if stage == "smoke":
        if root.exists() or review:
            raise ValueError("Smoke requires a new staged run ID")
        return None
    if json.loads((root / "manifest.json").read_text()) != manifest:
        raise ValueError("Staged manifest differs from reviewed smoke")
    previous = "smoke" if stage == "train" else "train"
    status = json.loads((root / f"{previous}-status.json").read_text())
    if status.get("status") != "passed":
        raise ValueError(f"{previous} did not pass")
    artifact, digest = read_artifact(root, previous)
    if artifact.get("passed") is not True or status.get("artifact_sha256") != digest:
        raise ValueError(f"{previous} did not pass with a verified artifact")
    if stage == "train" and review != digest:
        raise ValueError("Training requires the reviewed smoke artifact SHA-256")
    if stage == "evaluate" and (review or not training_matched(artifact)):
        raise ValueError("Evaluation requires two completed, compute-matched training arms")
    if stage == "evaluate" and any(checkpoint_digest(root, arm) != artifact["checkpoint_sha256"][arm] for arm in ARMS):
        raise ValueError("Final checkpoint bytes differ from matched training")
    return artifact


def training_matched(report):
    train = report.get("train", {})
    if report.get("matched") is not True or set(train) != set(ARMS):
        return False
    if any(row["deadline_interrupted"] or row["exposures"] <= 0 for row in train.values()):
        return False
    return all(
        pilot.matched(*(pilot.ComputeLedger(train[arm]["exposures"], elapsed(train[arm])) for arm in ARMS),
                      pilot.TRAIN_NS, MATCH_TOLERANCE_NS)
        for elapsed in (lambda row: row["measured_training_ns"], lambda row: row["ledger"]["elapsed_ns"])
    )


def smoke():
    started = time.monotonic()
    model, tokenizer = pilot.load_pilot_policy()
    startup = time.monotonic() - started
    item = pilot.exposure_at(pilot.TRAIN, pilot.PAIRED_SEED, 0)
    runs = {}
    turns = {}
    for arm in ARMS:
        controller = pilot.RolloutController(active=arm == "slco")
        before = time.monotonic()
        episode = pilot.kw.rollout(model, tokenizer, pilot.kw.make_task(item.task_seed),
                                   seed=item.sampling_seed, profile_timing=True, after_turn=controller.after_turn)
        pilot.kw._require_episode_parity(episode)
        turns[arm] = [{key: row[key] for key in ("prefix", "sample", "action_mask", "observation")}
                      for row in episode["turns"]]
        runs[arm] = dict(seconds=time.monotonic() - before, turns=len(episode["turns"]),
                         first_stop=controller.first_stop, reward=episode["reward"],
                         truncated=episode["truncated"], controller_ns=controller.controller_ns,
                         profiling=episode["profiling"], parity=episode["parity"])
    stop = runs["slco"]["first_stop"]
    if (turns["slco"] != turns["standard"][:len(turns["slco"])]
            or stop != runs["standard"]["first_stop"]
            or (stop is None and runs["standard"]["reward"] != runs["slco"]["reward"])
            or (stop is None and turns["slco"] != turns["standard"])
            or (stop is not None and (len(turns["slco"]) != stop or runs["slco"]["reward"] != 0
                                      or not runs["slco"]["truncated"]))):
        raise RuntimeError("Smoke rollouts failed paired-prefix or native outcome parity")
    return dict(passed=True, startup_seconds=startup, task_seed=item.task_seed,
                sampling_seed=item.sampling_seed, arms=runs)


def evaluate(root, manifest, training, *, deadline):
    before = time.monotonic()
    model, tokenizer = pilot.load_pilot_policy()
    startup = time.monotonic() - before
    initial_hash = pilot.kw._adapter_fingerprint(pilot.kw._adapter_state(model))
    if initial_hash != training["initial_adapter_sha256"]:
        raise ValueError("Evaluation model initial adapter differs from training")
    outcomes, seconds = {}, {}
    for arm in ARMS:
        ledger, state = pilot.read_checkpoint(root / arm, required=True)
        if (dict(next_exposure=ledger.next_exposure, elapsed_ns=ledger.elapsed_ns) != training["train"][arm]["ledger"]
                or state["signature"] != dict(manifest=manifest, arm=arm, initial_hash=initial_hash)):
            raise ValueError(f"{arm} checkpoint differs from matched training")
        pilot.kw._load_adapter_state(model, state["adapter"])
        before = time.monotonic()
        outcomes[arm] = pilot.evaluate_policy(model, tokenizer, arm, overall_deadline=deadline)
        seconds[arm] = time.monotonic() - before
        pilot.kw.atomic_write_json(root / f"heldout-{arm}.json", outcomes[arm])
    compute_gap = abs(training["train"]["standard"]["measured_training_ns"]
                      - training["train"]["slco"]["measured_training_ns"])
    return dict(passed=True, matched=True, startup_seconds=startup, evaluation_seconds=seconds,
                measured_compute_gap_ns=compute_gap, training_cap_ns=pilot.TRAIN_NS,
                matching_tolerance_ns=MATCH_TOLERANCE_NS,
                train=training["train"], correct_counts={arm: sum(outcomes[arm].values()) for arm in ARMS},
                paired_task_outcomes={str(seed): {arm: outcomes[arm][str(seed)] for arm in ARMS}
                                      for seed in pilot.HELDOUT})


def run_stage(root, stage, manifest, review, app_id):
    previous = require_stage(root, stage, manifest, review)
    if stage == "smoke":
        root.mkdir(parents=True, exist_ok=False)
        pilot.kw.atomic_write_json(root / "manifest.json", manifest)
    status_path = root / f"{stage}-status.json"
    status = dict(stage=stage, modal_app_id=app_id, complete=False)
    pilot.kw.atomic_write_json(status_path, dict(status, status="running"))
    print(json.dumps(dict(event="stage_started", stage=stage, modal_app_id=app_id)), flush=True)
    started = time.monotonic()
    deadline = started + STAGE_TIMEOUTS[stage] - CLEANUP_SECONDS
    try:
        if stage == "smoke":
            result = smoke()
        elif stage == "train":
            result = pilot.run_pilot(root, manifest, overall_deadline=deadline, training_only=True,
                                     tolerance_ns=MATCH_TOLERANCE_NS)
            result["passed"] = training_matched(result)
            if result["passed"]:
                result["checkpoint_sha256"] = {arm: checkpoint_digest(root, arm) for arm in ARMS}
                result["reviewed_smoke_sha256"] = review
        else:
            result = evaluate(root, manifest, previous, deadline=deadline)
            result["billed_all_in_cost_usd"] = None  # Modal billing can post after this container exits.
            result["prior_stages"] = {}
            for name in ("smoke", "train"):
                artifact, _ = read_artifact(root, name)
                result["prior_stages"][name] = {
                    key: artifact[key] for key in ("estimated_container_cost_usd", "modal_app_id", "wall_seconds")
                }
        elapsed = time.monotonic() - started
        result.update(stage=stage, modal_app_id=app_id, wall_seconds=elapsed,
                      estimated_container_cost_usd=elapsed * pilot.RATE)
        if stage == "evaluate":
            result["estimated_total_container_cost_usd"] = result["estimated_container_cost_usd"] + sum(
                row["estimated_container_cost_usd"] for row in result["prior_stages"].values()
            )
        pilot.kw.atomic_write_json(root / f"{stage}.json", result)
        _, digest = read_artifact(root, stage)
        passed = result["passed"]
        pilot.kw.atomic_write_json(status_path, dict(status, status="passed" if passed else "failed",
                                                    complete=passed and stage == "evaluate",
                                                    artifact_sha256=digest))
        print(json.dumps(dict(event="stage_finished", stage=stage, passed=passed, artifact_sha256=digest)), flush=True)
    except BaseException as exc:
        pilot.kw.atomic_write_json(status_path, dict(status, status="failed", error=repr(exc)))
        raise
