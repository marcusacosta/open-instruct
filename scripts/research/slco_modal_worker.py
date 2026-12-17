"""SLCO worker executed by the KWA image's repository virtualenv."""

import json
import subprocess
import sys
import time
from pathlib import Path

import setuptools
import torch
from scripts.research import slco_staged_pilot as staged
from scripts.research import slco_training_pilot as pilot

from open_instruct import knowledge_work_v3 as kw

PROJECT = Path("/workspace/open-instruct")
DISCOVERY_REMOTE = PROJECT / "cdpo-progress/small-feasibility-cdpo-seed0-trajectories.jsonl"


def remote_hydration_preflight(pilot, kw, manifest):
    """Check packaged imports and mounted resources before arm initialization."""
    required = [
        kw.PROTOCOL_PATH,
        kw.PROTOCOL_PATH.parent / "cdpo_v3_llm_manifest.json",
        DISCOVERY_REMOTE,
        Path("/results"),
        Path("/model-cache"),
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Remote SLCO resources missing: {missing}")
    ready = Path("/model-cache") / f"{kw.MODEL_REVISION}.verified"
    if not ready.is_file():
        raise FileNotFoundError(f"Pinned model marker missing: {ready}")
    kw.verify_protocol()
    if pilot.preflight(DISCOVERY_REMOTE) != manifest:
        raise ValueError("Remote packaged manifest/configuration differs from local preflight")
    return [str(path) for path in required] + [str(ready)]


def main():
    manifest = json.loads(sys.argv[1])
    if len(sys.argv) > 2 and sys.argv[2] in ("--stage", "--stage-preflight"):
        mode, stage, run_id, review, app_id, image_id = sys.argv[2:]
        protocol = manifest["protocol"]
        remote_hydration_preflight(pilot, kw, protocol)
        if staged.make_manifest(protocol, image_id) != manifest:
            raise ValueError("Packaged staged configuration differs from the CPU manifest")
        root = staged.run_root(Path(staged.STAGED_ROOT), run_id)
        if mode == "--stage-preflight":
            if torch.cuda.is_available() or torch.cuda.device_count():
                raise RuntimeError("Staged preflight must run without CUDA")
            staged.require_stage(root, stage, manifest, review)
            print(json.dumps(dict(event="stage_preflight_passed", stage=stage, run_id=run_id)), flush=True)
        else:
            staged.run_stage(root, stage, manifest, review, app_id)
        return
    checked = remote_hydration_preflight(pilot, kw, manifest)
    if len(sys.argv) == 2 or sys.argv[2] == "--cpu-smoke":
        print(json.dumps(dict(status="passed", interpreter=sys.executable,
                              setuptools_version=setuptools.__version__, torch_version=torch.__version__,
                              kwa_import="passed", kwa_path=kw.__file__, resources_checked=checked)))
        if len(sys.argv) == 3:
            if torch.cuda.is_available() or torch.cuda.device_count():
                raise RuntimeError("CPU smoke unexpectedly has CUDA access")
            print("CUDA unavailable as expected for CPU smoke", flush=True)
            subprocess.run([sys.executable, "-m", "pytest", "-q",
                            "scripts/research/test_slco_training_pilot.py",
                            "-k", "native_rollout or missing_cuda"],
                           check=True, timeout=30)
        return
    started = time.monotonic()
    mode, run_id, *options = sys.argv[2:]
    root = Path("/results/slco/training") / run_id
    resume = mode in ("--resume", "--resume-preflight")
    if resume:
        if mode == "--resume-preflight" and (torch.cuda.is_available() or torch.cuda.device_count()):
            raise RuntimeError("Resume preflight must run without CUDA")
        prior_cost, reference_eval = map(float, options)
        plan = pilot.resume_plan(root, manifest, prior_cost_upper_usd=prior_cost,
                                 reference_eval_seconds=reference_eval)
        print(json.dumps(plan), flush=True)
        if mode == "--resume-preflight":
            return
        if plan["blockers"]:
            raise RuntimeError("Resume blocked: " + "; ".join(plan["blockers"]))
        kw.atomic_write_json(root / "resume-attempt.json", plan)
    else:
        if mode != "--new" or options:
            raise ValueError("Unexpected pilot worker arguments")
        root.mkdir(parents=True, exist_ok=False)
        kw.atomic_write_json(root / "manifest.json", manifest)
    status = root / "status.json"
    kw.atomic_write_json(status, {"status": "running", "complete": False})
    try:
        report = pilot.run_pilot(root, manifest, overall_deadline=started + pilot.WORKER_SECONDS, resume=resume)
    except BaseException as exc:
        kw.atomic_write_json(status, {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                                     "complete": False, "error": repr(exc)})
        raise
    report["estimated_container_cost_usd"] = (time.monotonic() - started) * pilot.RATE
    report["container_ceiling_usd_at_repo_rates"] = pilot.RATE * pilot.REMOTE_SECONDS
    report["billed_all_in_cost_usd"] = None
    report["billed_budget_verified"] = False
    kw.atomic_write_json(root / "report.json", report)
    kw.atomic_write_json(status, {"status": "completed", "complete": True})


if __name__ == "__main__":
    main()
