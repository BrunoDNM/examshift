"""Split conformal prediction with marginal, group-conditional, and weighted calibration.

The finite-sample marginal guarantee of split conformal requires exchangeability
between calibration and test points. Temporal deployment violates that
assumption. We therefore report empirical coverage on the target year and do
not describe it as a guaranteed coverage level under distribution shift.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, level: float) -> float:
    """Weighted empirical quantile with the usual conformal rank correction."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if len(values) == 0:
        raise ValueError("Cannot compute a quantile of an empty array.")
    if len(values) != len(weights):
        raise ValueError("values and weights must have the same length.")
    if np.any(weights < 0):
        raise ValueError("weights must be non-negative.")
    total = float(weights.sum())
    if total <= 0:
        return float(np.quantile(values, min(1.0, level), method="higher"))
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights) / total
    index = int(np.searchsorted(cumulative, min(1.0, level), side="left"))
    index = min(index, len(sorted_values) - 1)
    return float(sorted_values[index])


class ConformalPredictor:
    """Split conformal prediction with optional group and covariate weighting."""

    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = alpha
        self.nominal_coverage = 1.0 - alpha
        self.global_quantile_: float = 0.0
        self.group_quantiles_: Dict[str, float] = {}
        self.is_calibrated: bool = False
        self.weighted_: bool = False
        self.calibration_size_: int = 0
        self.group_calibration_sizes_: Dict[str, int] = {}

    def calibrate(
        self,
        y_true_cal: np.ndarray,
        y_pred_cal: np.ndarray,
        groups_cal: Optional[np.ndarray] = None,
        sample_weights: Optional[np.ndarray] = None,
    ) -> "ConformalPredictor":
        """Calibrate non-conformity scores on a held-out source calibration set.

        ``sample_weights`` implements weighted conformal calibration under an
        assumed covariate-shift model. It does not restore validity under
        concept shift.
        """
        residuals = np.abs(np.asarray(y_true_cal, dtype=float) - np.asarray(y_pred_cal, dtype=float))
        n = len(residuals)
        if n == 0:
            raise ValueError("Calibration set cannot be empty!")

        level = min(1.0, np.ceil((n + 1) * self.nominal_coverage) / n)
        if sample_weights is None:
            self.global_quantile_ = float(np.quantile(residuals, level, method="higher"))
            self.weighted_ = False
        else:
            self.global_quantile_ = _weighted_quantile(residuals, sample_weights, level)
            self.weighted_ = True

        self.group_quantiles_ = {}
        self.group_calibration_sizes_ = {}
        if groups_cal is not None:
            groups_cal = np.asarray(groups_cal)
            for group in np.unique(groups_cal):
                mask = groups_cal == group
                group_residuals = residuals[mask]
                n_group = len(group_residuals)
                self.group_calibration_sizes_[str(group)] = int(n_group)
                if n_group < 10:
                    self.group_quantiles_[str(group)] = self.global_quantile_
                    continue
                group_level = min(1.0, np.ceil((n_group + 1) * self.nominal_coverage) / n_group)
                if sample_weights is None:
                    self.group_quantiles_[str(group)] = float(
                        np.quantile(group_residuals, group_level, method="higher")
                    )
                else:
                    self.group_quantiles_[str(group)] = _weighted_quantile(
                        group_residuals, np.asarray(sample_weights)[mask], group_level
                    )

        self.calibration_size_ = int(n)
        self.is_calibrated = True
        return self

    def predict_intervals(
        self,
        y_pred: np.ndarray,
        groups: Optional[np.ndarray] = None,
        use_group_conditional: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not self.is_calibrated:
            raise ValueError("ConformalPredictor must be calibrated before generating intervals!")
        y_pred = np.asarray(y_pred, dtype=float)

        if use_group_conditional and groups is not None and self.group_quantiles_:
            groups = np.asarray(groups)
            half_widths = np.array(
                [self.group_quantiles_.get(str(group), self.global_quantile_) for group in groups],
                dtype=float,
            )
        else:
            half_widths = np.full_like(y_pred, fill_value=self.global_quantile_, dtype=float)

        return y_pred - half_widths, y_pred + half_widths

    def evaluate_coverage(
        self,
        y_true: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        groups: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Empirical coverage, mean width, and subgroup coverage disparities."""
        y_true = np.asarray(y_true)
        lower = np.asarray(lower)
        upper = np.asarray(upper)
        covered = (y_true >= lower) & (y_true <= upper)
        picp = float(np.mean(covered))
        mpiw = float(np.mean(upper - lower))

        results: Dict[str, Any] = {
            "nominal_coverage": self.nominal_coverage,
            "overall_picp": round(picp, 4),
            "overall_mpiw": round(mpiw, 2),
            "coverage_gap": round(picp - self.nominal_coverage, 4),
            "subgroup_metrics": {},
        }

        if groups is not None:
            groups = np.asarray(groups)
            subgroup_metrics: Dict[str, Any] = {}
            max_disparity = 0.0
            min_coverage = 1.0
            for group in np.unique(groups):
                mask = groups == group
                if not np.any(mask):
                    continue
                group_picp = float(np.mean(covered[mask]))
                group_mpiw = float(np.mean(upper[mask] - lower[mask]))
                subgroup_metrics[str(group)] = {
                    "n": int(np.sum(mask)),
                    "picp": round(group_picp, 4),
                    "mpiw": round(group_mpiw, 2),
                    "coverage_error": round(group_picp - self.nominal_coverage, 4),
                }
                max_disparity = max(max_disparity, abs(group_picp - self.nominal_coverage))
                min_coverage = min(min_coverage, group_picp)
            results["subgroup_metrics"] = subgroup_metrics
            results["worst_subgroup_coverage_disparity"] = round(max_disparity, 4)
            results["min_subgroup_coverage"] = round(min_coverage, 4)

        return results
