"""Correctness-preserving proximity signals for binary-reward GRPO."""

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import math
from numbers import Real
from typing import Literal

import numpy as np

InvalidPredictionPolicy = Literal["exclude", "zero_fallback"]


@dataclass(frozen=True)
class RecoveryConfig:
    """Independent correctness-only recovery settings; disabled at trainer level by default."""

    recover_all_incorrect: bool = False
    refine_mixed: bool = False
    lambda_requested: float = 10.0
    rho: float = 0.75
    recovery_scale: float = 2.0
    invalid_prediction_policy: InvalidPredictionPolicy = "exclude"

    def __post_init__(self) -> None:
        for name in ("lambda_requested", "recovery_scale"):
            value = getattr(self, name)
            if not isinstance(value, Real) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not isinstance(self.rho, Real) or not math.isfinite(self.rho) or not 0 < self.rho < 1:
            raise ValueError("rho must be finite and strictly between zero and one")
        if self.invalid_prediction_policy not in ("exclude", "zero_fallback"):
            raise ValueError("invalid_prediction_policy must be 'exclude' or 'zero_fallback'")


def _as_finite_decimal(value: object) -> Decimal | None:
    if value is None:
        return None
    try:
        number = Decimal(str(value).replace(",", "").strip())
    except (InvalidOperation, ValueError):
        return None
    return number if number.is_finite() else None


def bounded_numeric_proximity(prediction: object, ground_truth: object) -> float | None:
    """Return bounded relative-error proximity, or None when either number is invalid."""
    pred = _as_finite_decimal(prediction)
    target = _as_finite_decimal(ground_truth)
    if pred is None or target is None or target == 0:
        return None
    try:
        score = Decimal(1) / (Decimal(1) + abs(pred / target - Decimal(1)))
    except (InvalidOperation, ArithmeticError, OverflowError):
        return None
    result = float(score)
    return result if math.isfinite(result) else None


def _group_proximities(
    predictions: list[object | None], ground_truth: object, policy: InvalidPredictionPolicy
) -> np.ndarray | None:
    values = [bounded_numeric_proximity(prediction, ground_truth) for prediction in predictions]
    if any(value is None for value in values):
        if policy == "exclude":
            return None
        return np.asarray([0.0 if value is None else value for value in values], dtype=np.float64)
    return np.asarray(values, dtype=np.float64)


def apply_incorrect_signal_recovery(
    correctness: list[bool] | np.ndarray,
    predictions: list[object | None],
    ground_truth: object,
    *,
    config: RecoveryConfig,
    baseline_scale: float = 10.0,
) -> tuple[np.ndarray, dict[str, object]]:
    """Transform one complete prompt group without post-normalization.

    Baseline advantages are always reconstructed from binary correctness as
    ``baseline_scale * (correctness - mean(correctness))``. Mixed-group updates
    alter incorrect advantages only and sum to zero over the incorrect subgroup.
    """
    correct = np.asarray(correctness, dtype=np.bool_)
    if correct.ndim != 1 or correct.size == 0 or len(predictions) != correct.size:
        raise ValueError("correctness and predictions must be aligned non-empty one-dimensional groups")
    if not isinstance(baseline_scale, Real) or not math.isfinite(baseline_scale) or baseline_scale <= 0:
        raise ValueError("baseline_scale must be finite and positive")

    baseline = float(baseline_scale) * (correct.astype(np.float64) - float(correct.mean()))
    advantages = baseline.copy()
    info: dict[str, object] = {
        "branch": "all_correct" if correct.all() else "all_incorrect" if not correct.any() else "mixed",
        "applied": False,
        "excluded_invalid": False,
        "zero_contrast": False,
        "lambda_max": None,
        "lambda_effective": 0.0,
        "proximities": None,
    }

    if correct.all() or (not correct.any() and not config.recover_all_incorrect) or (
        correct.any() and not correct.all() and not config.refine_mixed
    ):
        return advantages, info

    proximities = _group_proximities(predictions, ground_truth, config.invalid_prediction_policy)
    if proximities is None:
        info["excluded_invalid"] = True
        return advantages, info
    info["proximities"] = proximities.tolist()

    if not correct.any():
        if np.all(proximities == proximities[0]):
            info["zero_contrast"] = True
            return advantages, info
        advantages = config.recovery_scale * (proximities - proximities.mean())
        info["applied"] = bool(np.any(advantages != 0))
        return advantages, info

    wrong = ~correct
    wrong_proximities = proximities[wrong]
    contrasts = wrong_proximities - wrong_proximities.mean()
    if np.all(contrasts == 0):
        info["zero_contrast"] = True
        return advantages, info

    positive = contrasts > 0
    lambda_max = float(np.min(-baseline[wrong][positive] / contrasts[positive])) if np.any(positive) else math.inf
    lambda_effective = min(float(config.lambda_requested), float(config.rho) * lambda_max)
    delta = lambda_effective * contrasts
    advantages[wrong] += delta
    info.update(
        {
            "applied": bool(np.any(delta != 0)),
            "lambda_max": lambda_max,
            "lambda_effective": lambda_effective,
            "delta_sum": float(delta.sum()),
        }
    )
    if np.any(advantages[wrong] >= 0):
        raise ArithmeticError("strict mixed-group sign invariant violated")
    return advantages, info


def should_keep_zero_variance_recovery_group(
    correctness: list[bool] | np.ndarray,
    predictions: list[object | None],
    ground_truth: object,
    *,
    config: RecoveryConfig,
) -> bool:
    """Whether a zero-binary-variance all-wrong group can receive recovery signal."""
    correct = np.asarray(correctness, dtype=np.bool_)
    if not config.recover_all_incorrect or correct.size == 0 or correct.any():
        return False
    proximities = _group_proximities(predictions, ground_truth, config.invalid_prediction_policy)
    return proximities is not None and np.all(np.isfinite(proximities)) and not np.all(proximities == proximities[0])
