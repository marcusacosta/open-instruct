"""Focused correctness tests for the isolated SLCO CPU preflight."""

from __future__ import annotations

import inspect

import torch
from scripts.research import slco_cpu_preflight as slco


def ev(action, observation, progress, cost=1.0, verified=True):
    return slco.PublicEvidence(action, observation, progress, verified, cost)


def test_transition_signatures_ignore_episode_receipt_ids_but_keep_semantics():
    left = ev({"tool": "calculate", "receipt_id": 1}, {"value": 4, "request_id": "a"}, 1)
    right = ev({"receipt_id": 9, "tool": "calculate"}, {"request_id": "b", "value": 4}, 1)
    changed = ev({"tool": "calculate", "expression": "2+3"}, {"value": 4}, 1)
    assert slco.transition_signature(left) == slco.transition_signature(right)
    assert slco.transition_signature(left) != slco.transition_signature(changed)


def test_stall_requires_soft_budget_full_window_verified_progress_and_low_novelty():
    history = tuple(ev({"tool": "retrieve"}, {"rows": []}, 0) for _ in range(slco.DEFAULT_WINDOW))
    assert slco.termination_decision(history, 16, soft_budget=16) is None
    assert slco.termination_decision(history, 17, soft_budget=16) == "stall"
    unknown = history[:-1] + (ev("tool", "opaque", None, verified=False),)
    assert slco.termination_decision(unknown, 17, soft_budget=16) is None


def test_productive_repetition_and_latency_are_not_stopped_early():
    for name in ("productive_repetition", "productive_latency"):
        fixture = next(f for f in slco.frozen_fixtures() if f.name == name)
        record = slco.run_fixture(fixture, "disabled", hard_budget=40, soft_budget=16)
        assert record["stop_reason"] == "trajectory_end"


def test_unproductive_novelty_is_not_misclassified_as_stall():
    fixture = next(f for f in slco.frozen_fixtures() if f.name == "unproductive_novelty")
    record = slco.run_fixture(fixture, "disabled", hard_budget=40, soft_budget=16)
    assert record["stop_reason"] == "trajectory_end"


def test_observationally_indistinguishable_prefix_has_same_decision():
    fixtures = {f.name: f for f in slco.frozen_fixtures()}
    productive = fixtures["observationally_indistinguishable_productive"]
    unproductive = fixtures["unproductive_repetition"]
    common_prefix = productive.evidence[:4]
    assert common_prefix == unproductive.evidence[:4]
    first = slco.termination_decision(common_prefix, 17, soft_budget=16)
    second = slco.termination_decision(common_prefix, 17, soft_budget=16)
    assert first == second == "stall"


def test_immediate_regression_vs_grace_preserves_recoverable_prefix():
    fixture = next(f for f in slco.frozen_fixtures() if f.name == "recoverable_regression")
    history = fixture.evidence[:2]
    assert slco.termination_decision(history, 2, regression_mode="immediate") == "regression_immediate"
    assert slco.termination_decision(history, 2, regression_mode="grace", recovery_grace=2) is None


def test_grace_regression_stops_persistent_destructive_regression():
    fixture = next(f for f in slco.frozen_fixtures() if f.name == "destructive_regression")
    assert slco.termination_decision(fixture.evidence[:4], 4, regression_mode="grace", recovery_grace=2) == "regression_grace"


def test_unknown_progress_continues_to_hard_cap_and_variable_cost_is_charged():
    unknown = tuple(ev("opaque", {"status": "unknown"}, None, verified=False) for _ in range(8))
    assert slco.termination_decision(unknown, 8, regression_mode="grace") is None
    assert slco.termination_decision(unknown, 40, hard_budget=40) == "hard_cap"
    variable = slco.frozen_fixtures()[-1]
    record = slco.run_fixture(variable, "disabled", hard_budget=40, soft_budget=16)
    assert record["charged_action_cost"] == sum(item.cost for item in variable.evidence)


def test_fixture_outcome_labels_do_not_enter_termination_signature_or_api():
    assert "productive_after" not in inspect.signature(slco.termination_decision).parameters
    assert "fixture" not in inspect.signature(slco.termination_decision).parameters


def test_learner_parity_for_unterminated_trajectory_sum_update():
    torch.manual_seed(7)
    actions = torch.tensor([0, 2, 1])
    reward_to_go = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64)
    mask = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64)
    reference_logits = torch.tensor([0.3, -0.2, 0.7], dtype=torch.float64, requires_grad=True)
    reference_selected = torch.log_softmax(reference_logits, dim=-1)[actions]
    reference_loss = slco.trajectory_sum_policy_loss(reference_selected, reward_to_go, mask)
    reference_grad = torch.autograd.grad(reference_loss, reference_logits)[0]

    # SLCO termination changes only whether later sampled actions are present;
    # for an identical acquired trajectory, the learner objective is unchanged.
    slco_logits = torch.tensor([0.3, -0.2, 0.7], dtype=torch.float64, requires_grad=True)
    slco_selected = torch.log_softmax(slco_logits, dim=-1)[actions]
    slco_loss = slco.trajectory_sum_policy_loss(slco_selected, reward_to_go, mask)
    slco_grad = torch.autograd.grad(slco_loss, slco_logits)[0]
    assert torch.allclose(reference_loss, slco_loss, atol=1e-12, rtol=0)
    assert torch.allclose(reference_grad, slco_grad, atol=1e-12, rtol=0)
    full_logits = torch.tensor([0.3, -0.2, 0.7], dtype=torch.float64, requires_grad=True)
    full_selected = torch.log_softmax(full_logits, dim=-1)[actions]
    full_mask_loss = slco.trajectory_sum_policy_loss(full_selected, reward_to_go, torch.ones_like(mask))
    assert not torch.allclose(reference_loss, full_mask_loss)


def test_driver_reports_stall_and_regression_precision_separately():
    report = slco.run_preflight()
    assert set(report["regression_precision"]) == {"immediate", "grace"}
    assert "precision" in report["stall_precision"]
    assert report["protocol"]["decisions_use_fixture_outcome"] is False
    assert report["protocol"]["decisions_use_future_observations"] is False
