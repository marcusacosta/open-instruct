"""Single bounded SLCO pilot. The local preflight runs before GPU allocation."""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

import modal
from scripts.research import slco_staged_pilot as staged
from scripts.research import slco_training_pilot as pilot

ROOT = Path.cwd()
PROJECT = Path("/workspace/open-instruct")
DISCOVERY_REL = Path("cdpo-progress/small-feasibility-cdpo-seed0-trajectories.jsonl")
DISCOVERY_SOURCE = Path(os.environ.get("SLCO_DISCOVERY_JSONL", ROOT / DISCOVERY_REL)).expanduser().resolve()
PYTHON = PROJECT / ".venv/bin/python"
APP = modal.App("slco-training-pilot")
RESULTS = modal.Volume.from_name("knowledge-work-v3-poc")
CACHE = modal.Volume.from_name("knowledge-work-v3-model-cache")
IMAGE_ID = "im-Aym0mCxKYz0B3AjU2FlVHf"
IMAGE = modal.Image.from_id(IMAGE_ID)
FILES = [
    "open_instruct/knowledge_work_v3.py",
    "open_instruct/slco.py",
    "open_instruct/incorrect_signal_recovery.py",
    "open_instruct/cdpo_stage1.py",
    "scripts/research/slco_training_pilot.py",
    "scripts/research/slco_staged_pilot.py",
    "scripts/research/test_slco_staged_pilot.py",
    "scripts/research/slco_modal_worker.py",
    "scripts/research/test_slco_training_pilot.py",
    "scripts/research/slco_cpu_preflight.py",
    "scripts/research/slco_shadow_collect.py",
    "docs/research/cdpo_v3_llm_manifest.json",
    *[str(p.relative_to(ROOT)) for p in sorted((ROOT / "docs/research").glob("knowledge_work*.json"))],
]
for file in FILES:
    IMAGE = IMAGE.add_local_file(str(ROOT / file), str(PROJECT / file))
if DISCOVERY_SOURCE.is_file():
    IMAGE = IMAGE.add_local_file(str(DISCOVERY_SOURCE), str(PROJECT / DISCOVERY_REL))


def run_worker(manifest, *args, timeout, capture_stdout=False):
    print(f"SLCO runtime: {PYTHON}, PYTHONPATH={PROJECT}", flush=True)
    return subprocess.run(
        [str(PYTHON), "-m", "scripts.research.slco_modal_worker", json.dumps(manifest), *args],
        cwd=PROJECT,
        env={**os.environ, "PYTHONPATH": str(PROJECT), "KNOWLEDGE_WORK_MODEL_CACHE": "/model-cache"},
        check=True, timeout=timeout, text=True, stdout=subprocess.PIPE if capture_stdout else None,
    )


@APP.function(image=IMAGE, gpu="L4", cpu=4, memory=16384, timeout=3600, retries=0,
              volumes={"/results": RESULTS, "/model-cache": CACHE})
def collect_training_pilot(run_id: str, manifest: dict):
    try:
        run_worker(manifest, "--new", run_id, timeout=3500)
    finally:
        RESULTS.commit()
    return f"/results/slco/training/{run_id}/report.json"


@APP.function(image=IMAGE, cpu=2, memory=4096, timeout=300, retries=0,
              volumes={"/results": RESULTS, "/model-cache": CACHE})
def remote_preflight(manifest: dict, cpu_smoke: bool = False):
    run_worker(manifest, *(("--cpu-smoke",) if cpu_smoke else ()), timeout=60 if cpu_smoke else 180)
    return "passed"


@APP.function(image=IMAGE, cpu=2, memory=4096, timeout=300, retries=0,
              volumes={"/results": RESULTS, "/model-cache": CACHE})
def remote_resume_preflight(run_id: str, manifest: dict, budget_args: tuple[str, str]):
    RESULTS.reload()
    result = run_worker(manifest, "--resume-preflight", run_id, *budget_args, timeout=240, capture_stdout=True)
    return json.loads(result.stdout.splitlines()[-1])


@APP.function(image=IMAGE, gpu="L4", cpu=4, memory=16384, timeout=3600, retries=0,
              volumes={"/results": RESULTS, "/model-cache": CACHE})
def resume_training_pilot(run_id: str, manifest: dict, budget_args: tuple[str, str]):
    claims = modal.Dict.from_name("slco-pilot-resume-claims", create_if_missing=True)
    if not claims.put(run_id, "claimed", skip_if_exists=True):
        raise RuntimeError(f"An existing resume claim protects {run_id}")
    try:
        RESULTS.reload()
        run_worker(manifest, "--resume", run_id, *budget_args, timeout=3500)
    finally:
        RESULTS.commit()
        claims.pop(run_id)
    return f"/results/slco/training/{run_id}/report.json"


@APP.function(image=IMAGE, cpu=2, memory=4096, timeout=180, retries=0,
              volumes={"/results": RESULTS, "/model-cache": CACHE})
def staged_cpu_preflight(stage: str, run_id: str, manifest: dict, review: str):
    RESULTS.reload()
    run_worker(manifest, "--stage-preflight", stage, run_id, review, "", IMAGE_ID, timeout=155)


def execute_stage(stage, run_id, manifest, review, app_id):
    claims = modal.Dict.from_name("slco-staged-pilot-claims", create_if_missing=True)
    if not claims.put(run_id, app_id, skip_if_exists=True):
        raise RuntimeError(f"Another staged call already owns {run_id}")
    root = staged.run_root(Path(staged.STAGED_ROOT), run_id)
    try:
        RESULTS.reload()
        run_worker(manifest, "--stage", stage, run_id, review, app_id, IMAGE_ID,
                   timeout=staged.STAGE_TIMEOUTS[stage] - 10)
    except subprocess.TimeoutExpired:
        status = root / f"{stage}-status.json"
        if status.exists():
            pilot.kw.atomic_write_json(status, dict(stage=stage, status="failed", complete=False,
                                                   modal_app_id=app_id, error="Stage wall timeout"))
        raise
    finally:
        RESULTS.commit()
        claims.pop(run_id)


def gpu_gate(stage):
    return APP.function(image=IMAGE, gpu="L4", cpu=4, memory=16384, timeout=staged.STAGE_TIMEOUTS[stage],
                        retries=0, volumes={"/results": RESULTS, "/model-cache": CACHE})


@gpu_gate("smoke")
def staged_smoke(run_id: str, manifest: dict, review: str, app_id: str):
    execute_stage("smoke", run_id, manifest, review, app_id)


@gpu_gate("train")
def staged_training(run_id: str, manifest: dict, review: str, app_id: str):
    execute_stage("train", run_id, manifest, review, app_id)


@gpu_gate("evaluate")
def staged_evaluation(run_id: str, manifest: dict, review: str, app_id: str):
    execute_stage("evaluate", run_id, manifest, review, app_id)


def local_manifest():
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q",
         "open_instruct/test_slco.py",
         "scripts/research/test_slco_cpu_preflight.py",
         "scripts/research/test_slco_shadow_collect.py",
         "scripts/research/test_slco_training_pilot.py",
         "scripts/research/test_slco_staged_pilot.py"],
        cwd=ROOT, check=True, timeout=120,
    )
    if not DISCOVERY_SOURCE.is_file():
        raise FileNotFoundError("Set SLCO_DISCOVERY_JSONL to the original 16-record discovery archive")
    return pilot.preflight(DISCOVERY_SOURCE)


@APP.local_entrypoint()
def main(preflight_only: bool = False, run_id: str = "slco-g1-paired-v1", cpu_smoke: bool = False):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("Invalid run ID")
    manifest = local_manifest()
    remote_result = remote_preflight.remote(manifest, cpu_smoke)
    print({"local_cpu_preflight": "passed", "remote_preflight": remote_result,
           "container_ceiling_usd": manifest["container_cap_usd"]}, flush=True)
    if preflight_only or cpu_smoke:
        return
    print(collect_training_pilot.remote(run_id, manifest))


def resume_main():
    parser = argparse.ArgumentParser(description="Resume the existing SLCO pilot in a detached Modal app.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--prior-cost-upper-usd", required=True, type=float)
    parser.add_argument("--reference-eval-seconds", required=True, type=float)
    parser.add_argument("--launch", action="store_true", help="Submit a detached GPU call after CPU preflight passes.")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        parser.error("Invalid run ID")
    manifest = local_manifest()
    budget_args = (str(args.prior_cost_upper_usd), str(args.reference_eval_seconds))
    with modal.enable_output(), APP.run(detach=True):
        plan = remote_resume_preflight.remote(args.run_id, manifest, budget_args)
        print(json.dumps(plan, indent=2), flush=True)
        if args.launch and not plan["blockers"]:
            call = resume_training_pilot.spawn(args.run_id, manifest, budget_args)
            print(f"Detached GPU resume call: {call.object_id}", flush=True)
    if plan["blockers"]:
        parser.exit(1, "Resume blocked: " + "; ".join(plan["blockers"]) + "\n")


def submit_staged_gate(stage, run_id, manifest, review, *, attach=False):
    function = {"smoke": staged_smoke, "train": staged_training, "evaluate": staged_evaluation}[stage]
    # Keep the remote app alive on disconnect while an attached terminal waits with the app log stream open.
    with modal.enable_output(), APP.run(detach=True):
        staged_cpu_preflight.remote(stage, run_id, manifest, review)
        call = function.spawn(run_id, manifest, review, APP.app_id)
        print(json.dumps(dict(stage=stage, run_id=run_id, modal_app_id=APP.app_id,
                              call_id=call.object_id)), flush=True)
        if attach:
            call.get()
            print(json.dumps(dict(event="evaluation_complete", run_id=run_id,
                                  report=f"{staged.STAGED_ROOT}/{run_id}/evaluate.json")), flush=True)


def staged_main():
    parser = argparse.ArgumentParser(description="Submit one review gate for the staged SLCO pilot.")
    parser.add_argument("--stage", required=True, choices=("cpu", *staged.STAGE_TIMEOUTS))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--reviewed-smoke-sha256", default="")
    parser.add_argument("--attach", action="store_true", help="Wait for evaluation and stream live Modal logs.")
    args = parser.parse_args()
    staged.run_root(Path(staged.STAGED_ROOT), args.run_id)
    if args.attach and args.stage != "evaluate":
        parser.error("--attach applies to the evaluation gate")
    if args.stage == "train":
        if not re.fullmatch(r"[a-f0-9]{64}", args.reviewed_smoke_sha256):
            parser.error("Training requires --reviewed-smoke-sha256 from the reviewed smoke status")
    elif args.reviewed_smoke_sha256:
        parser.error("--reviewed-smoke-sha256 applies to the training gate")
    def cpu_timeout(*_):
        raise TimeoutError("Local CPU gate exceeded 120 seconds")

    previous = signal.signal(signal.SIGALRM, cpu_timeout)
    signal.alarm(120)
    try:
        manifest = staged.make_manifest(local_manifest(), IMAGE_ID)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    if args.stage == "cpu":
        print(json.dumps(dict(status="passed", run_id=args.run_id, manifest=manifest), indent=2))
        return
    submit_staged_gate(args.stage, args.run_id, manifest, args.reviewed_smoke_sha256, attach=args.attach)


if __name__ == "__main__":
    if "--stage" in sys.argv or any(arg.startswith("--stage=") for arg in sys.argv):
        staged_main()
    else:
        resume_main()
