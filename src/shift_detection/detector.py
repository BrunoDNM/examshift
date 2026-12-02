"""Statistical distribution-shift detection: PSI, Wasserstein, KS, MMD, and domain AUC."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp, wasserstein_distance
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import pairwise_distances, rbf_kernel
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.utils.logger import get_logger

logger = get_logger("shift_detector")


def calculate_psi(
    source: np.ndarray,
    target: np.ndarray,
    num_bins: int = 10,
    epsilon: float = 1e-4,
) -> float:
    """Population Stability Index using source-quantile bins."""
    source_clean = np.asarray(source, dtype=float)
    target_clean = np.asarray(target, dtype=float)
    source_clean = source_clean[np.isfinite(source_clean)]
    target_clean = target_clean[np.isfinite(target_clean)]
    if len(source_clean) == 0 or len(target_clean) == 0:
        return 0.0

    percentiles = np.linspace(0, 100, num_bins + 1)
    bins = np.unique(np.percentile(source_clean, percentiles))
    if len(bins) < 2:
        return 0.0
    bins[0] = -np.inf
    bins[-1] = np.inf

    source_counts, _ = np.histogram(source_clean, bins=bins)
    target_counts, _ = np.histogram(target_clean, bins=bins)
    source_pct = (source_counts + epsilon) / (len(source_clean) + epsilon * len(source_counts))
    target_pct = (target_counts + epsilon) / (len(target_clean) + epsilon * len(target_counts))
    psi = np.sum((target_pct - source_pct) * np.log(target_pct / source_pct))
    return float(max(0.0, psi))


def mmd_rbf(
    source: np.ndarray,
    target: np.ndarray,
    max_samples: int = 2000,
    gamma: Optional[float] = None,
    seed: int = 42,
) -> float:
    """Unbiased squared maximum mean discrepancy with an RBF kernel.

    Features are standardized on the source sample before the kernel is
    computed. The estimator is descriptive; no asymptotic test is reported.
    """
    rng = np.random.RandomState(seed)
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    if len(source) == 0 or len(target) == 0:
        return 0.0
    if len(source) > max_samples:
        source = source[rng.choice(len(source), max_samples, replace=False)]
    if len(target) > max_samples:
        target = target[rng.choice(len(target), max_samples, replace=False)]

    mean = source.mean(axis=0)
    scale = source.std(axis=0)
    scale[scale == 0] = 1.0
    source = (source - mean) / scale
    target = (target - mean) / scale

    if gamma is None:
        combined = np.vstack([source, target])
        if len(combined) > 500:
            subset = combined[rng.choice(len(combined), 500, replace=False)]
        else:
            subset = combined
        pairwise = pairwise_distances(subset, squared=True)
        median = np.median(pairwise[pairwise > 0])
        gamma = 1.0 / max(median, 1e-8)

    k_xx = rbf_kernel(source, source, gamma=gamma)
    k_yy = rbf_kernel(target, target, gamma=gamma)
    k_xy = rbf_kernel(source, target, gamma=gamma)
    n, m = len(source), len(target)
    mmd = (k_xx.sum() - np.trace(k_xx)) / (n * (n - 1)) if n > 1 else 0.0
    mmd += (k_yy.sum() - np.trace(k_yy)) / (m * (m - 1)) if m > 1 else 0.0
    mmd -= 2.0 * k_xy.mean()
    return float(max(0.0, mmd))


def _numeric_encode(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    encoded = {}
    for column in columns:
        series = df[column]
        if pd.api.types.is_numeric_dtype(series):
            encoded[column] = pd.to_numeric(series, errors="coerce").fillna(-999).to_numpy()
        else:
            codes, _ = pd.factorize(series.astype(str), sort=True)
            encoded[column] = codes
    return pd.DataFrame(encoded)


def domain_classifier_auc(
    source: pd.DataFrame,
    target: pd.DataFrame,
    features: List[str],
    max_sample: int = 8000,
    seed: int = 42,
) -> Dict[str, float]:
    """Cross-validated AUC of a classifier distinguishing source from target.

    AUC near 0.5 means the marginal covariate distributions are hard to tell
    apart; AUC near 1 means severe covariate shift. This is a descriptive
    shift statistic, not a causal test.
    """
    available = [column for column in features if column in source.columns and column in target.columns]
    if not available:
        return {"auc": float("nan"), "n_source": 0, "n_target": 0}
    rng = np.random.RandomState(seed)
    source_sample = source[available].sample(
        n=min(len(source), max_sample // 2), random_state=seed
    )
    target_sample = target[available].sample(
        n=min(len(target), max_sample // 2), random_state=seed + 1
    )
    X = pd.concat([source_sample, target_sample], ignore_index=True)
    y = np.hstack([
        np.zeros(len(source_sample), dtype=int),
        np.ones(len(target_sample), dtype=int),
    ])
    X_encoded = _numeric_encode(X, available)
    classifier = HistGradientBoostingClassifier(
        max_iter=80,
        max_depth=4,
        learning_rate=0.08,
        random_state=seed,
    )
    try:
        probabilities = cross_val_predict(
            classifier,
            X_encoded,
            y,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
            method="predict_proba",
        )[:, 1]
        auc = float(roc_auc_score(y, probabilities))
    except Exception as error:
        logger.warning("Domain classifier failed: %s", error)
        auc = float("nan")
    return {
        "auc": round(auc, 4) if np.isfinite(auc) else None,
        "n_source": int(len(source_sample)),
        "n_target": int(len(target_sample)),
        "features": available,
    }


class DistributionShiftDetector:
    """Compute univariate and multivariate covariate/target shift statistics."""

    def compute_feature_drift(
        self,
        df_source: pd.DataFrame,
        df_target: pd.DataFrame,
        features: List[str],
        psi_bins: int = 10,
    ) -> pd.DataFrame:
        records = []
        for feature in features:
            if feature not in df_source.columns or feature not in df_target.columns:
                continue
            source_column = df_source[feature]
            target_column = df_target[feature]
            is_categorical = (
                not pd.api.types.is_numeric_dtype(source_column)
                or not pd.api.types.is_numeric_dtype(target_column)
                or source_column.nunique(dropna=True) <= 12
            )

            psi_value = 0.0
            wasserstein = None
            ks_p = None
            tv_distance = None
            chi2_p = None

            if is_categorical:
                categories = sorted(
                    set(source_column.dropna().astype(str).unique())
                    | set(target_column.dropna().astype(str).unique())
                )
                source_counts = source_column.astype(str).value_counts().reindex(categories, fill_value=0)
                target_counts = target_column.astype(str).value_counts().reindex(categories, fill_value=0)
                source_pct = (source_counts + 1e-4) / (source_counts.sum() + 1e-4 * len(categories))
                target_pct = (target_counts + 1e-4) / (target_counts.sum() + 1e-4 * len(categories))
                psi_value = float(np.sum((target_pct - source_pct) * np.log(target_pct / source_pct)))
                tv_distance = float(np.abs(target_pct - source_pct).sum() / 2.0)
                table = np.vstack([source_counts.to_numpy(), target_counts.to_numpy()])
                table = table[:, table.sum(axis=0) > 0]
                if table.shape[1] >= 2:
                    chi2_p = float(chi2_contingency(table)[1])
            else:
                source_values = pd.to_numeric(source_column, errors="coerce").dropna().to_numpy()
                target_values = pd.to_numeric(target_column, errors="coerce").dropna().to_numpy()
                if len(source_values) < 5 or len(target_values) < 5:
                    continue
                psi_value = calculate_psi(source_values, target_values, num_bins=psi_bins)
                wasserstein = float(wasserstein_distance(source_values, target_values))
                ks_p = float(ks_2samp(source_values, target_values)[1])

            if psi_value < 0.10:
                severity = "Negligible"
            elif psi_value < 0.25:
                severity = "Moderate"
            else:
                severity = "Significant"

            records.append(
                {
                    "feature": feature,
                    "type": "categorical" if is_categorical else "numeric",
                    "psi": round(float(max(0.0, psi_value)), 4),
                    "wasserstein_distance": round(wasserstein, 4) if wasserstein is not None else None,
                    "tv_distance": round(tv_distance, 4) if tv_distance is not None else None,
                    "ks_p_value": round(ks_p, 6) if ks_p is not None else None,
                    "chi2_p_value": round(chi2_p, 6) if chi2_p is not None else None,
                    "severity": severity,
                }
            )
        return pd.DataFrame(records).sort_values("psi", ascending=False)

    def compute_pair_shift(
        self,
        df_source: pd.DataFrame,
        df_target: pd.DataFrame,
        features: List[str],
        target_column: str = "NU_NOTA_MT",
        max_sample: int = 10000,
        mmd_max_sample: int = 2000,
        domain_max_sample: int = 8000,
        seed: int = 42,
    ) -> Dict[str, Any]:
        feature_table = self.compute_feature_drift(df_source, df_target, features)
        numeric_features = [
            feature for feature in features
            if feature in df_source.columns
            and pd.api.types.is_numeric_dtype(df_source[feature])
        ]
        if numeric_features:
            source_numeric = df_source[numeric_features].apply(pd.to_numeric, errors="coerce")
            target_numeric = df_target[numeric_features].apply(pd.to_numeric, errors="coerce")
            source_medians = source_numeric.median()
            source_means = source_numeric.mean()
            source_numeric = source_numeric.fillna(source_medians).to_numpy()
            target_numeric = target_numeric.fillna(source_means).to_numpy()
            mmd_value = mmd_rbf(source_numeric, target_numeric, max_samples=mmd_max_sample, seed=seed)
        else:
            mmd_value = None

        result: Dict[str, Any] = {
            "features": feature_table.to_dict(orient="records"),
            "mean_psi": round(float(feature_table["psi"].mean()), 4) if len(feature_table) else None,
            "max_psi": round(float(feature_table["psi"].max()), 4) if len(feature_table) else None,
            "n_significant_features": int((feature_table["psi"] >= 0.25).sum()) if len(feature_table) else 0,
            "n_moderate_features": int(((feature_table["psi"] >= 0.10) & (feature_table["psi"] < 0.25)).sum()) if len(feature_table) else 0,
            "mmd_rbf": round(mmd_value, 6) if mmd_value is not None else None,
            "domain_auc": domain_classifier_auc(
                df_source, df_target, features, max_sample=domain_max_sample, seed=seed
            ),
        }

        if target_column in df_source.columns and target_column in df_target.columns:
            source_target = pd.to_numeric(df_source[target_column], errors="coerce").dropna().to_numpy()
            target_target = pd.to_numeric(df_target[target_column], errors="coerce").dropna().to_numpy()
            if len(source_target) >= 5 and len(target_target) >= 5:
                result["target_shift"] = {
                    "source_mean": round(float(source_target.mean()), 3),
                    "target_mean": round(float(target_target.mean()), 3),
                    "standardized_mean_difference": round(
                        float((target_target.mean() - source_target.mean()) / max(source_target.std(), 1e-8)), 4
                    ),
                    "psi": round(calculate_psi(source_target, target_target), 4),
                    "wasserstein_distance": round(float(wasserstein_distance(source_target, target_target)), 4),
                    "ks_p_value": round(float(ks_2samp(source_target, target_target)[1]), 6),
                }
        return result
