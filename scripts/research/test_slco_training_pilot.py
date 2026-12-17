import json
from dataclasses import asdict

import pytest
import torch
from scripts.research import slco_training_pilot as pilot


def turn(text='{"tool":"calculate","arguments":{"operation":"mean","column":"units"}}',
         observation="Calculation unavailable."):
    return {"text": text, "observation": observation, "prefix": [1],
            "sample": [2, 3], "action_mask": [1, 0]}


def test_same_stream_first_boundary_and_standard_continuation():
    standard, slco = pilot.RolloutController(False), pilot.RolloutController(True)
    turns = [turn() for _ in range(6)]
    for i, item in enumerate(turns, 1):
        assert not standard.after_turn(item, done=i == 6)
        if i <= 4:
            assert slco.after_turn(item, done=False) == (i == 4)
    assert standard.first_stop == slco.first_stop == 4
    assert len(standard.history) == 6 and len(slco.history) == 4
    assert all(item["action_mask"] == [1, 0] for item in turns)


def test_frozen_rule_abstains_on_changed_request_output_or_done():
    for fourth in (turn(observation="Calculation unavailable. "),
                   turn(text='{"tool":"calculate","arguments":{"operation":"sum","column":"units"}}'),
                   turn(text='{"tool":"retrieve","arguments":{"filters":[]}}')):
        controller = pilot.RolloutController(True)
        assert not any(controller.after_turn(item, done=False) for item in [turn()] * 3 + [fourth])
    controller = pilot.RolloutController(True)
    assert not any(controller.after_turn(turn(), done=i == 3) for i in range(4))


def test_shared_masked_learner_and_optimizer_on_identical_acquired_prefix(monkeypatch):
    # Fixed scores isolate the actual backward and optimizer path from LLM inference.
    monkeypatch.setattr(pilot.cdpo_stage1, "_teacher_forced_logprobs",
                        lambda model, *_: model.weight.flatten())
    monkeypatch.setattr(pilot.cdpo_stage1, "_cuda_synchronize", lambda: None)
    models = [torch.nn.Linear(2, 1, bias=False) for _ in range(2)]
    models[1].load_state_dict(models[0].state_dict())
    opt = [torch.optim.AdamW(m.parameters(), **pilot.kw.ADAMW_CONFIG) for m in models]
    for m, optimizer in zip(models, opt, strict=True):
        pilot.outcome_backward(m, [turn()] * 4, reward=0, baseline=0.5)
        torch.testing.assert_close(m.weight.grad, torch.tensor([[2., 0.]]))
        optimizer.step()
    torch.testing.assert_close(models[0].weight, models[1].weight, rtol=0, atol=0)


def test_budget_resume_and_unequal_exposures_at_equal_compute(tmp_path):
    tasks = (60_501, 60_502)
    left = pilot.ComputeLedger().completed(45, 5).completed(45, 5)
    right = pilot.ComputeLedger().completed(28, 5)
    checkpoint = tmp_path / "ledger.json"
    checkpoint.write_text(json.dumps(asdict(right)))
    resumed = pilot.ComputeLedger(**json.loads(checkpoint.read_text()))
    assert pilot.exposure_at(tasks, 42, resumed.next_exposure) == pilot.exposure_at(tasks, 42, 1)
    assert resumed.admits(100, 67) and not resumed.admits(100, 68)
    right = resumed.completed(28, 5).completed(29, 5)
    assert pilot.matched(left, right, 100, 5)
    assert (left.next_exposure, right.next_exposure) == (2, 3)
    assert not pilot.matched(left, right.completed(1, 0), 100, 5)


def test_native_rollout_stops_with_unsubmitted_failure(monkeypatch):
    kw = pilot.kw
    model = torch.nn.Linear(1, 1)
    unavailable = '{"tool":"calculate","arguments":{"operation":"mean","column":"units"}}'

    def sample(*args, **kwargs):
        return dict(text=unavailable, prefix=[1], sample=[2], sample_mask=[1], behavior_logprobs=[0.])

    monkeypatch.setattr(kw, "_render_prefix", lambda *_: [1])
    monkeypatch.setattr(kw, "sample_response", sample)
    monkeypatch.setattr(kw, "score_response", lambda *_: torch.tensor([0.]))
    task = kw.make_task(pilot.TRAIN[1])
    plain = kw.rollout(model, None, task, seed=1)
    shadow = pilot.RolloutController(False)
    standard = kw.rollout(model, None, task, seed=1, after_turn=shadow.after_turn)
    active = pilot.RolloutController(True)
    stopped = kw.rollout(model, None, task, seed=1, after_turn=active.after_turn)
    assert standard == plain
    assert shadow.first_stop == active.first_stop == 4
    assert stopped["turns"] == standard["turns"][:4]
    assert stopped["truncated"] and stopped["reward"] == 0
    assert all(t["action_mask"] == [1] for t in stopped["turns"])


def test_checkpoint_restores_adapter_adam_baseline_and_compute(tmp_path):
    model = torch.nn.Module()
    model.register_parameter("lora_weight", torch.nn.Parameter(torch.tensor([1.])))
    optimizer = torch.optim.AdamW(model.parameters(), **pilot.kw.ADAMW_CONFIG)
    model.lora_weight.sum().backward()
    optimizer.step()
    expected = model.lora_weight.detach().clone()
    checkpoint = pilot.save_checkpoint(
        tmp_path, {"arm": "standard"}, model, optimizer, pilot.ComputeLedger(),
        1, [{"correct": 1}], pilot.perf_counter_ns(),
    )
    with torch.no_grad():
        model.lora_weight.zero_()
    optimizer.state.clear()
    ledger, prior, rows = pilot.restore_checkpoint(tmp_path, {"arm": "standard"}, model, optimizer)
    assert (ledger, prior, rows) == (checkpoint, 1, [{"correct": 1}])
    assert optimizer.state[model.lora_weight]["step"].item() == 1
    torch.testing.assert_close(model.lora_weight, expected)


def test_missing_cuda_fails_before_loading_model(monkeypatch, tmp_path):
    monkeypatch.setattr(pilot.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(pilot.kw, "_load_policy", lambda *_: pytest.fail("Model loader was reached"))
    with pytest.raises(RuntimeError, match="requires exactly one visible CUDA device"):
        pilot.run_pilot(tmp_path, {}, overall_deadline=0)


@pytest.fixture
def interrupted_run(tmp_path):
    manifest = {"training": list(pilot.TRAIN), "paired_seed": pilot.PAIRED_SEED}
    pilot.kw.atomic_write_json(tmp_path / "manifest.json", manifest)
    pilot.kw.atomic_write_json(tmp_path / "status.json", {"status": "interrupted", "complete": False})
    pilot.kw.atomic_write_json(tmp_path / "eval-initial.json", {str(seed): 0 for seed in pilot.HELDOUT})
    for arm, elapsed, duration in (("standard", 554, 50), ("slco", 38, 35)):
        model = torch.nn.Module()
        model.register_parameter("lora_weight", torch.nn.Parameter(torch.tensor([1.])))
        opt = torch.optim.AdamW(model.parameters())
        model.lora_weight.sum().backward()
        opt.step()
        signature = {"arm": arm, "manifest": manifest, "initial_hash": "same"}
        row = dict(task_seed=pilot.TRAIN[0], sampling_seed=pilot.PAIRED_SEED * 1_000_000,
                   correct=0, elapsed_ns=duration * 10**9, stop=None, suffix_ns=0,
                   suffix_tokens=0, controller_ns=0)
        arm_root = tmp_path / arm
        pilot.save_checkpoint(arm_root, signature, model, opt, pilot.ComputeLedger(), 0, [row],
                              pilot.perf_counter_ns() - elapsed * 10**9)
        (arm_root / "state-0.pt.tmp").write_bytes(b"incomplete")
    return tmp_path, manifest


def test_resume_preflight_blocks_arm_below_matching_window(interrupted_run):
    root, manifest = interrupted_run
    plan = pilot.resume_plan(root, manifest, prior_cost_upper_usd=0.75, reference_eval_seconds=735)
    assert plan["arms"]["standard"]["next_exposure"] == plan["arms"]["slco"]["next_exposure"] == 1
    assert len(plan["blockers"]) == 1
    assert plan["blockers"][0].startswith("standard: ")
    assert not (root / "resume-attempt.json").exists()


def test_resume_preflight_passes_when_eligible_and_checks_time_and_cost(interrupted_run):
    root, manifest = interrupted_run
    pilot.kw.atomic_write_json(root / "standard/latest.json", {
        "file": "state-1.pt", "next_exposure": 1, "elapsed_ns": 575 * 10**9,
    })
    assert not pilot.resume_plan(root, manifest, prior_cost_upper_usd=0.75, reference_eval_seconds=735)["blockers"]
    assert len(pilot.resume_plan(root, manifest, prior_cost_upper_usd=1.5, reference_eval_seconds=1400)["blockers"]) == 2


def test_resume_preflight_requires_both_published_pointers(interrupted_run):
    root, manifest = interrupted_run
    pilot.kw.atomic_write_json(root / "slco/latest.json", {
        "file": "state-0.pt.tmp", "next_exposure": 1, "elapsed_ns": 38 * 10**9,
    })
    with pytest.raises(ValueError, match="Invalid checkpoint pointer"):
        pilot.resume_plan(root, manifest, prior_cost_upper_usd=0.75, reference_eval_seconds=735)


def test_run_pilot_resumes_both_snapshots_and_reuses_initial_eval(interrupted_run, monkeypatch):
    root, manifest = interrupted_run
    model = torch.nn.Module()
    model.register_parameter("lora_weight", torch.nn.Parameter(torch.tensor([9.])))
    initial_hash = pilot.kw._adapter_fingerprint(pilot.kw._adapter_state(model))
    established_standard_eval = root / "eval-standard.json"
    original_results = {str(seed): 0 for seed in pilot.HELDOUT}
    pilot.kw.atomic_write_json(established_standard_eval, original_results)
    for arm in ("standard", "slco"):
        arm_root = root / arm
        pointer = arm_root / "latest.json"
        meta = json.loads(pointer.read_text())
        state_file = arm_root / meta["file"]
        state = torch.load(state_file, map_location="cpu", weights_only=True)
        state["signature"]["initial_hash"] = initial_hash
        torch.save(state, state_file)
        meta["elapsed_ns"] = 590 * 10**9
        pilot.kw.atomic_write_json(pointer, meta)

    def rollout(loaded, *_args, **_kwargs):
        assert loaded.lora_weight.item() < 1
        return {"reward": 10}

    monkeypatch.setattr(pilot, "require_cuda", lambda: torch.device("cpu"))
    monkeypatch.setattr(pilot.kw, "_load_policy", lambda _device: (model, None))
    monkeypatch.setattr(pilot.kw, "rollout", rollout)
    report = pilot.run_pilot(root, manifest, overall_deadline=pilot.time.monotonic() + 30, resume=True)
    assert report["matched"] and report["correct_counts"] == {"initial": 0, "standard": 0, "slco": 32}
    assert [report["train"][arm]["exposures"] for arm in ("standard", "slco")] == [1, 1]
    assert json.loads(established_standard_eval.read_text()) == original_results
    assert (root / "eval-resumed-slco.json").is_file()
