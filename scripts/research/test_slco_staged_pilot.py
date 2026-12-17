import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from scripts.modal import slco_training_pilot as launcher
from scripts.research import slco_staged_pilot as staged

pilot = staged.pilot
SECOND = 10**9


def matched_training():
    return {
        "matched": True,
        "train": {
            arm: dict(exposures=20, deadline_interrupted=False, measured_training_ns=560 * SECOND,
                      ledger=dict(next_exposure=20, elapsed_ns=559 * SECOND))
            for arm in staged.ARMS
        },
    }


def test_staged_paths_and_matching_policy():
    assert staged.run_root(staged.Path(staged.STAGED_ROOT), "review-v1").name == "review-v1"
    with pytest.raises(ValueError, match="Invalid staged run ID"):
        staged.run_root(staged.Path(staged.STAGED_ROOT), "../training")
    report = matched_training()
    assert staged.training_matched(report)
    report["train"]["standard"]["ledger"]["elapsed_ns"] = 534 * SECOND
    assert not staged.training_matched(report)
    report["train"]["standard"]["ledger"]["elapsed_ns"] = 559 * SECOND
    report["train"]["slco"]["deadline_interrupted"] = True
    assert not staged.training_matched(report)


def test_stages_require_review_and_only_evaluation_completes(tmp_path, monkeypatch, capsys):
    root = tmp_path / "review-v1"
    manifest = {"trial": "frozen"}
    monkeypatch.setattr(staged, "smoke", lambda: {"passed": True})
    monkeypatch.setattr(pilot, "run_pilot", lambda *_args, **_kwargs: matched_training())
    monkeypatch.setattr(staged, "checkpoint_digest", lambda _root, arm: arm + "-digest")
    monkeypatch.setattr(staged, "evaluate", lambda *_args, **_kwargs: {"passed": True, "matched": True})

    with pytest.raises(FileNotFoundError):
        staged.require_stage(root, "train", manifest, "")
    staged.run_stage(root, "smoke", manifest, "", "smoke-app")
    assert not (root / "train.json").exists()
    assert json.loads((root / "smoke-status.json").read_text())["complete"] is False
    with pytest.raises(ValueError, match="reviewed smoke artifact"):
        staged.run_stage(root, "train", manifest, "wrong", "train-app")
    _, review = staged.read_artifact(root, "smoke")
    staged.run_stage(root, "train", manifest, review, "train-app")
    assert json.loads((root / "train-status.json").read_text())["complete"] is False
    assert not (root / "evaluate.json").exists()
    with pytest.raises(ValueError, match="already been attempted"):
        staged.run_stage(root, "train", manifest, review, "train-app")
    with monkeypatch.context() as patch:
        patch.setattr(staged, "checkpoint_digest", lambda *_args: "wrong")
        with pytest.raises(ValueError, match="Final checkpoint bytes"):
            staged.require_stage(root, "evaluate", manifest, "")
    staged.run_stage(root, "evaluate", manifest, "", "eval-app")
    assert json.loads((root / "evaluate-status.json").read_text())["complete"] is True
    result, _ = staged.read_artifact(root, "evaluate")
    assert result["billed_all_in_cost_usd"] is None and result["estimated_total_container_cost_usd"] >= 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [event["stage"] for event in events if event["event"] == "stage_finished"] == [
        "smoke", "train", "evaluate",
    ]


def test_failed_smoke_persists_incomplete_and_blocks_training(tmp_path, monkeypatch):
    root = tmp_path / "review-v1"

    def fail():
        raise RuntimeError("CUDA unavailable")

    monkeypatch.setattr(staged, "smoke", fail)
    with pytest.raises(RuntimeError, match="CUDA unavailable"):
        staged.run_stage(root, "smoke", {}, "", "cpu-test")
    status = json.loads((root / "smoke-status.json").read_text())
    assert status["status"] == "failed" and status["complete"] is False
    with pytest.raises((ValueError, FileNotFoundError)):
        staged.require_stage(root, "train", {}, "")


def test_evaluation_uses_paired_seeds_without_controllers(monkeypatch):
    seeds = []

    def rollout(*_args, **kwargs):
        assert set(kwargs) == {"seed"}
        seeds.append(kwargs["seed"])
        return {"reward": 10}

    monkeypatch.setattr(pilot.kw, "rollout", rollout)
    for arm in staged.ARMS:
        result = pilot.evaluate_policy(None, None, arm, overall_deadline=pilot.time.monotonic() + 10)
        assert result == dict.fromkeys(map(str, pilot.HELDOUT), 1)
    expected = [pilot.kw.attempt_seed(seed, 0) for seed in pilot.HELDOUT]
    assert seeds == 2 * expected


@pytest.mark.parametrize("attach, fail", [(False, False), (True, False), (True, True)])
def test_attached_evaluation_waits_inside_live_log_context(monkeypatch, capsys, attach, fail):
    events = []

    @contextmanager
    def enable_output():
        events.append("logs_open")
        try:
            yield
        finally:
            events.append("logs_closed")

    @contextmanager
    def run(*, detach):
        assert detach is True
        events.append("app_open")
        try:
            yield
        finally:
            events.append("app_closed")

    def preflight(stage, run_id, manifest, review):
        assert (stage, run_id, manifest, review) == ("evaluate", "existing", {"frozen": True}, "")
        events.append("cpu_preflight")

    def wait():
        events.append("wait")
        if fail:
            raise RuntimeError("Evaluation failed")

    def spawn(run_id, manifest, review, app_id):
        assert (run_id, manifest, review, app_id) == ("existing", {"frozen": True}, "", "app")
        events.append("evaluation_submitted")
        return SimpleNamespace(get=wait, object_id="call")

    monkeypatch.setattr(launcher.modal, "enable_output", enable_output)
    monkeypatch.setattr(launcher, "APP", SimpleNamespace(run=run, app_id="app"))
    monkeypatch.setattr(launcher, "staged_cpu_preflight", SimpleNamespace(remote=preflight))
    monkeypatch.setattr(launcher, "staged_evaluation", SimpleNamespace(spawn=spawn))
    if fail:
        with pytest.raises(RuntimeError, match="Evaluation failed"):
            launcher.submit_staged_gate("evaluate", "existing", {"frozen": True}, "", attach=attach)
    else:
        launcher.submit_staged_gate("evaluate", "existing", {"frozen": True}, "", attach=attach)
    assert events == ["logs_open", "app_open", "cpu_preflight", "evaluation_submitted",
                      *(["wait"] if attach else []), "app_closed", "logs_closed"]
    assert ("evaluation_complete" in capsys.readouterr().out) == (attach and not fail)
