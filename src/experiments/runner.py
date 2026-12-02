"""Configuration-driven experiment engine for ExamShift.

Design rules enforced here:

* A model never sees target-year labels during fitting, tuning, or calibration.
* Hyperparameters are selected on a source-only validation split.
* Conformal calibration uses a source-only held-out split.
* Every reported number is written to a JSON artifact alongside the exact
  configuration, seed, environment, and data provenance.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, config_fingerprint, ensure_directories, load_config
from src.evaluation.metrics import (
    bootstrap_ci,
    cluster_bootstrap_ci,
    compute_group_difficulty,
    compute_regression_metrics,
    compute_relative_performance_degradation,
    compute_subgroup_metrics,
    holm_correction,
    kruskal_wallis_test,
    paired_bootstrap_difference,
    paired_statistical_test,
)
from src.experiments.protocols import (
    TemporalProtocol,
    aggregate_seed_runs,
    group_mean_baseline,
    source_calibration_split,
    temporal_protocols,
    tuning_split,
)
from src.experiments.tracking import ExperimentTracker
from src.ingestion.extractor import ENEMExtractor
from src.models.registry import get_model
from src.models.tuning import tune_model
from src.preprocessing.preprocessor import ENEMPreprocessor
from src.robustness.conformal import ConformalPredictor
from src.robustness.earf import EARFRegressor
from src.shift_detection.detector import DistributionShiftDetector
from src.utils.constants import ALL_RAW_FEATURES, PRIMARY_TARGET, REGIONS
from src.utils.environment import environment_metadata, peak_rss_mb, write_json
from src.utils.logger import get_logger

logger = get_logger("experiment_runner")

GROUP_COLUMNS_FOR_ANALYSIS = [
    "INCOME_TIER",
    "PARENTAL_EDU_TIER",
    "NO_REGIAO",
    "NO_ESCOLA",
    "NO_DEPENDENCIA_ESC",
    "NO_LOCALIZACAO_ESC",
    "UF_PROVA",
]


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return str(value)


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


class ExperimentRunner:
    """Orchestrates temporal, geographic, socioeconomic, EARF, and shift experiments."""

    def __init__(
        self,
        config_path: str = "configs/research.yaml",
        profile: Optional[str] = None,
        output_dir: Optional[str] = None,
        force_recompute: bool = False,
        allow_synthetic: bool = False,
        models_override: Optional[Sequence[str]] = None,
        enable_mlflow: Optional[bool] = None,
    ) -> None:
        self.config = load_config(config_path, profile=profile)
        self.profile = str(self.config["profile"])
        self.paths = ensure_directories(self.config)
        if output_dir:
            self.paths["reports"] = Path(output_dir)
            self.paths["predictions"] = Path(output_dir) / "predictions"
            self.paths["reports"].mkdir(parents=True, exist_ok=True)
            self.paths["predictions"].mkdir(parents=True, exist_ok=True)

        self.force_recompute = force_recompute
        self.allow_synthetic = allow_synthetic
        self.models_override = list(models_override) if models_override else None
        self.extractor = ENEMExtractor(
            raw_base_dir=str(PROJECT_ROOT / self.config["data"].get("raw_dir", ".")),
            output_dir=str(self.paths["processed"]),
            manifests_dir=str(self.paths["manifests"]),
        )
        mlflow_enabled = (
            bool(enable_mlflow)
            if enable_mlflow is not None
            else bool(self.config.get("tracking", {}).get("mlflow", False))
        )
        self.tracker = ExperimentTracker(
            reports_dir=self.paths["reports"],
            profile=self.profile,
            enabled_mlflow=mlflow_enabled,
            experiment_name=self.config.get("tracking", {}).get("experiment_name", "examshift"),
            tracking_dir=self.paths["mlruns"],
        )
        self.datasets: Dict[int, pd.DataFrame] = {}
        self.environment = environment_metadata(PROJECT_ROOT)
        self.config_hash = config_fingerprint(self.config)
        self.data_source = "real"
        self.started_at = time.time()

    # ------------------------------------------------------------------
    # data loading and common helpers
    # ------------------------------------------------------------------
    def _individual_years(self) -> List[int]:
        return [int(year) for year in self.config["data"]["individual_years"]]

    def load_data(self, years: Iterable[int], force: Optional[bool] = None) -> Dict[int, pd.DataFrame]:
        for year in years:
            year = int(year)
            if year in self.datasets and not (force or self.force_recompute):
                continue
            frame = self.extractor.extract_year(
                year,
                profile=self.profile,
                force_recompute=bool(force or self.force_recompute),
                use_synthetic_fallback=self.allow_synthetic,
            )
            meta_path = self.paths["processed"] / f"enem_{year}_{self.profile}.meta.json"
            meta = _read_json(meta_path) or {}
            if meta.get("synthetic"):
                self.data_source = "synthetic_fallback"
            self.datasets[year] = frame
        return {year: self.datasets[year] for year in years}

    def _model_names(self, default: Sequence[str]) -> List[str]:
        return self.models_override or list(default)

    def _encode_strategy(self, model_name: str) -> str:
        return "onehot" if model_name in {"ridge", "elastic_net", "tabular_mlp"} else "ordinal"

    def _save_json(self, path: Path, payload: Dict[str, Any]) -> None:
        payload.setdefault("profile", self.profile)
        payload.setdefault("config_fingerprint", self.config_hash)
        payload.setdefault("environment", self.environment)
        payload.setdefault("data_source", self.data_source)
        payload.setdefault("peak_rss_mb", peak_rss_mb())
        write_json(path, payload)

    def _dataset_summary(self, years: Iterable[int]) -> Dict[str, Any]:
        summary = {}
        for year in years:
            if year not in self.datasets:
                continue
            frame = self.datasets[year]
            summary[str(year)] = {
                "rows": int(len(frame)),
                "target_mean": round(float(frame[PRIMARY_TARGET].mean()), 3),
                "target_std": round(float(frame[PRIMARY_TARGET].std()), 3),
                "regions": {
                    str(key): int(value)
                    for key, value in frame["NO_REGIAO"].value_counts().items()
                },
                "income_tiers": {
                    str(key): int(value)
                    for key, value in frame["INCOME_TIER"].value_counts().items()
                },
            }
        return summary

    # ------------------------------------------------------------------
    # single model run
    # ------------------------------------------------------------------
    def _run_single_model(
        self,
        model_name: str,
        fit_df: pd.DataFrame,
        calibration_df: pd.DataFrame,
        test_df: pd.DataFrame,
        seed: int,
        exclude_features: Optional[List[str]] = None,
        tune: bool = True,
        compute_ci: bool = False,
        alpha: float = 0.10,
    ) -> Dict[str, Any]:
        started = time.time()
        exclude_features = list(exclude_features or [])
        encode_strategy = self._encode_strategy(model_name)

        tune_train_df, validation_df = tuning_split(
            fit_df,
            validation_fraction=float(self.config["temporal"].get("source_validation_fraction", 0.2)),
            seed=seed,
        )
        tuning_result: Dict[str, Any] = {
            "enabled": bool(tune),
            "backend": "none",
            "best_params": {},
            "best_val_mae": None,
            "n_trials": 0,
        }

        tuning_preprocessor = ENEMPreprocessor(
            encode_strategy=encode_strategy,
            scale_numeric=encode_strategy == "onehot",
            exclude_features=exclude_features,
        )
        tuning_preprocessor.fit(tune_train_df)
        X_tune = tuning_preprocessor.transform(tune_train_df)
        y_tune = tune_train_df[PRIMARY_TARGET].to_numpy(dtype=float)
        X_validation = tuning_preprocessor.transform(validation_df)
        y_validation = validation_df[PRIMARY_TARGET].to_numpy(dtype=float)

        if tune and self.config.get("tuning", {}).get("enabled", True):
            tuning_result = tune_model(
                model_name,
                X_tune,
                y_tune,
                X_validation,
                y_validation,
                seed=seed,
                backend=self.config.get("tuning", {}).get("backend", "grid"),
                max_trials=int(self.config.get("tuning", {}).get("max_trials", 4)),
                timeout_sec=float(self.config.get("tuning", {}).get("timeout_sec", 180)),
            )
            tuning_result["enabled"] = True

        preprocessor = ENEMPreprocessor(
            encode_strategy=encode_strategy,
            scale_numeric=encode_strategy == "onehot",
            exclude_features=exclude_features,
        )
        preprocessor.fit(fit_df)
        X_fit = preprocessor.transform(fit_df)
        X_cal = preprocessor.transform(calibration_df)
        X_test = preprocessor.transform(test_df)
        y_fit = fit_df[PRIMARY_TARGET].to_numpy(dtype=float)
        y_cal = calibration_df[PRIMARY_TARGET].to_numpy(dtype=float)
        y_test = test_df[PRIMARY_TARGET].to_numpy(dtype=float)

        model = get_model(model_name, seed=seed, **tuning_result.get("best_params", {}))
        model.fit(X_fit, y_fit)
        calibration_predictions = model.predict(X_cal)
        test_predictions = model.predict(X_test)

        groups_cal = (
            calibration_df["INCOME_TIER"].astype(str).to_numpy()
            if "INCOME_TIER" in calibration_df.columns
            else None
        )
        groups_test = (
            test_df["INCOME_TIER"].astype(str).to_numpy()
            if "INCOME_TIER" in test_df.columns
            else None
        )
        conformal = ConformalPredictor(alpha=alpha)
        conformal.calibrate(y_cal, calibration_predictions, groups_cal=groups_cal)
        lower_marginal, upper_marginal = conformal.predict_intervals(
            test_predictions, groups=groups_test, use_group_conditional=False
        )
        lower_group, upper_group = conformal.predict_intervals(
            test_predictions, groups=groups_test, use_group_conditional=True
        )

        calibration_metrics = compute_regression_metrics(y_cal, calibration_predictions)
        test_metrics = compute_regression_metrics(y_test, test_predictions)
        rpd = compute_relative_performance_degradation(
            calibration_metrics["mae"], test_metrics["mae"]
        )
        gap = round(test_metrics["mae"] - calibration_metrics["mae"], 3)

        ci = None
        if compute_ci:
            clusters = (
                test_df["SG_UF_PROVA"].astype(str).to_numpy()
                if "SG_UF_PROVA" in test_df.columns
                else None
            )
            if clusters is not None and len(np.unique(clusters)) > 1:
                ci = cluster_bootstrap_ci(
                    y_test,
                    test_predictions,
                    clusters=clusters,
                    n_bootstraps=int(self.config["evaluation"].get("bootstrap_samples", 500)),
                    ci=float(self.config["evaluation"].get("confidence", 0.95)),
                    seed=seed,
                )
            else:
                ci = bootstrap_ci(
                    y_test,
                    test_predictions,
                    n_bootstraps=int(self.config["evaluation"].get("bootstrap_samples", 500)),
                    ci=float(self.config["evaluation"].get("confidence", 0.95)),
                    seed=seed,
                )

        subgroup_metrics = {}
        min_group_size = int(self.config["evaluation"].get("min_group_size", 100))
        for column in GROUP_COLUMNS_FOR_ANALYSIS:
            if column in test_df.columns:
                subgroup_metrics[column] = compute_subgroup_metrics(
                    y_test,
                    test_predictions,
                    test_df[column].astype(str).to_numpy(),
                    min_group_size=min_group_size,
                )

        coverage_marginal = conformal.evaluate_coverage(
            y_test, lower_marginal, upper_marginal, groups=groups_test
        )
        coverage_group = conformal.evaluate_coverage(
            y_test, lower_group, upper_group, groups=groups_test
        )

        predictions = pd.DataFrame(
            {
                "y_true": y_test,
                "y_pred": test_predictions,
                "lower_marginal": lower_marginal,
                "upper_marginal": upper_marginal,
                "lower_group": lower_group,
                "upper_group": upper_group,
            }
        )
        for column in GROUP_COLUMNS_FOR_ANALYSIS:
            if column in test_df.columns:
                predictions[column] = test_df[column].astype(str).to_numpy()
        if "NU_INSCRICAO" in test_df.columns:
            predictions["NU_INSCRICAO"] = test_df["NU_INSCRICAO"].astype(str).to_numpy()
        if "NU_ANO" in test_df.columns:
            predictions["NU_ANO"] = test_df["NU_ANO"].astype(int).to_numpy()

        elapsed = time.time() - started
        return {
            "model": model_name,
            "seed": seed,
            "n_train": int(len(fit_df)),
            "n_calibration": int(len(calibration_df)),
            "n_test": int(len(test_df)),
            "tuning": tuning_result,
            "source_calibration_metrics": calibration_metrics,
            "test_metrics": test_metrics,
            "test_mae_ci": ci,
            "rpd": rpd,
            "generalization_gap": gap,
            "subgroups": subgroup_metrics,
            "conformal": {
                "alpha": alpha,
                "marginal": coverage_marginal,
                "group_conditional": coverage_group,
                "global_quantile": round(float(conformal.global_quantile_), 3),
                "group_quantiles": {
                    key: round(float(value), 3) for key, value in conformal.group_quantiles_.items()
                },
            },
            "model_metadata": model.get_metadata(),
            "runtime_sec": round(elapsed, 3),
            "predictions": predictions,
        }

    # ------------------------------------------------------------------
    # Experiment A: temporal generalization
    # ------------------------------------------------------------------
    def run_temporal(
        self,
        model_names: Optional[Sequence[str]] = None,
        protocol_names: Optional[Sequence[str]] = None,
        output_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        protocols = temporal_protocols(self.config)
        if protocol_names:
            wanted = set(protocol_names)
            protocols = [protocol for protocol in protocols if protocol.name in wanted]
        models = self._model_names(model_names or self.config["temporal"]["models"])
        years = sorted({year for protocol in protocols for year in (*protocol.train_years, protocol.test_year)})
        self.load_data(years)

        all_predictions: List[pd.DataFrame] = []
        results: Dict[str, Any] = {
            "experiment": "A_temporal_generalization",
            "protocols": {},
            "models": models,
            "dataset": self._dataset_summary(years),
        }

        for protocol in protocols:
            logger.info("=== Temporal protocol %s: train %s -> test %s ===", protocol.name, protocol.train_years, protocol.test_year)
            train_df = pd.concat(
                [self.datasets[year] for year in protocol.train_years], ignore_index=True
            )
            test_df = self.datasets[protocol.test_year].copy()
            fit_df, calibration_df = source_calibration_split(
                train_df,
                calibration_fraction=float(self.config["earf"].get("internal_calibration_fraction", 0.15)),
                seed=int(self.config["project"]["seed"]),
                stratify_columns=("NU_ANO", "INCOME_TIER"),
            )
            is_final = protocol.test_year == max(item.test_year for item in protocols)
            seeds = (
                list(self.config["temporal"]["final_protocol_seeds"])
                if is_final
                else list(self.config["temporal"]["other_protocol_seeds"])
            )
            protocol_result: Dict[str, Any] = {
                "name": protocol.name,
                "train_years": list(protocol.train_years),
                "test_year": protocol.test_year,
                "n_train": int(len(fit_df)),
                "n_calibration": int(len(calibration_df)),
                "n_test": int(len(test_df)),
                "seeds": seeds,
                "models": {},
            }

            primary_frames: Dict[str, pd.DataFrame] = {}
            for model_name in models:
                seed_runs: List[Dict[str, Any]] = []
                prediction_frames: List[pd.DataFrame] = []
                for run_index, seed in enumerate(seeds):
                    run = self._run_single_model(
                        model_name,
                        fit_df,
                        calibration_df,
                        test_df,
                        seed=seed,
                        tune=True,
                        compute_ci=run_index == 0,
                    )
                    predictions = run.pop("predictions")
                    predictions["protocol"] = protocol.name
                    predictions["model"] = model_name
                    predictions["seed"] = seed
                    predictions["split"] = "test"
                    prediction_frames.append(predictions)
                    seed_runs.append(run)
                    logger.info(
                        "%s %s seed %s: test MAE %.2f (RPD %+.1f%%)",
                        protocol.name, model_name, seed, run["test_metrics"]["mae"], 100 * run["rpd"],
                    )

                aggregate = aggregate_seed_runs(seed_runs)
                rpds = [run["rpd"] for run in seed_runs]
                aggregate["rpd_mean"] = round(float(np.mean(rpds)), 4)
                aggregate["rpd_std"] = round(float(np.std(rpds, ddof=1)), 4) if len(rpds) > 1 else 0.0
                primary = seed_runs[0]
                protocol_result["models"][model_name] = {
                    "aggregate": aggregate,
                    "primary_seed": primary["seed"],
                    "source_calibration_metrics": primary["source_calibration_metrics"],
                    "test_metrics": primary["test_metrics"],
                    "test_mae_ci": primary["test_mae_ci"],
                    "rpd": primary["rpd"],
                    "generalization_gap": primary["generalization_gap"],
                    "subgroups": primary["subgroups"],
                    "conformal": primary["conformal"],
                    "tuning": primary["tuning"],
                    "model_metadata": primary["model_metadata"],
                    "runtime_sec": primary["runtime_sec"],
                    "seed_runs": seed_runs,
                }
                if prediction_frames:
                    combined_predictions = pd.concat(prediction_frames, ignore_index=True)
                    all_predictions.append(combined_predictions)
                    primary_frames[model_name] = combined_predictions[
                        combined_predictions["seed"] == primary["seed"]
                    ]

            # Pairwise statistical comparisons on the primary seed.
            primary_predictions = primary_frames
            comparisons = []
            p_values = []
            for i, model_a in enumerate(models):
                for model_b in models[i + 1:]:
                    frame_a = primary_predictions.get(model_a)
                    frame_b = primary_predictions.get(model_b)
                    if frame_a is None or frame_b is None or len(frame_a) != len(frame_b):
                        continue
                    errors_a = np.abs(frame_a["y_true"].to_numpy() - frame_a["y_pred"].to_numpy())
                    errors_b = np.abs(frame_b["y_true"].to_numpy() - frame_b["y_pred"].to_numpy())
                    test = paired_statistical_test(errors_a, errors_b)
                    comparisons.append(
                        {
                            "model_a": model_a,
                            "model_b": model_b,
                            "mae_a": round(float(errors_a.mean()), 3),
                            "mae_b": round(float(errors_b.mean()), 3),
                            "difference_a_minus_b": round(float(errors_a.mean() - errors_b.mean()), 3),
                            **test,
                        }
                    )
                    p_values.append(test["p_value"])
            adjusted = holm_correction(p_values)
            for comparison, adjusted_p in zip(comparisons, adjusted):
                comparison["p_value_holm"] = round(float(adjusted_p), 8)
            protocol_result["statistical_tests"] = comparisons
            results["protocols"][protocol.name] = protocol_result

        prediction_path = self.paths["predictions"] / f"temporal_{self.profile}.parquet"
        if all_predictions:
            pd.concat(all_predictions, ignore_index=True).to_parquet(prediction_path, index=False)
        results["predictions_file"] = str(prediction_path.relative_to(PROJECT_ROOT))
        results["summary"] = self._temporal_summary(results)

        output = self.paths["reports"] / (output_name or f"experiment_a_temporal_{self.profile}.json")
        self._save_json(output, results)
        self.tracker.log_run(
            "temporal",
            {"profile": self.profile, "protocols": [p.name for p in protocols], "models": models},
            results["summary"],
            {"report": str(output), "predictions": str(prediction_path)},
        )
        logger.info("Experiment A saved to %s", output)
        return results

    def _temporal_summary(self, results: Dict[str, Any]) -> Dict[str, Any]:
        rows = []
        for protocol_name, protocol in results["protocols"].items():
            for model_name, model_result in protocol["models"].items():
                rows.append(
                    {
                        "protocol": protocol_name,
                        "test_year": protocol["test_year"],
                        "model": model_name,
                        "mae": model_result["aggregate"].get("mae_mean"),
                        "rpd": model_result["aggregate"].get("rpd_mean"),
                        "worst_group_mae": model_result["subgroups"]
                        .get("INCOME_TIER", {})
                        .get("worst_group_mae"),
                        "disparity_ratio": model_result["subgroups"]
                        .get("INCOME_TIER", {})
                        .get("disparity_ratio"),
                    }
                )
        rpds = [row["rpd"] for row in rows if row["rpd"] is not None]
        model_rpd: Dict[str, List[float]] = {}
        for row in rows:
            if row["rpd"] is not None:
                model_rpd.setdefault(row["model"], []).append(float(row["rpd"]))
        model_ranges = {
            model: round(max(values) - min(values), 4)
            for model, values in model_rpd.items()
            if values
        }
        between_model_ranges = {}
        for protocol_name in results["protocols"]:
            protocol_rpds = [
                row["rpd"]
                for row in rows
                if row["protocol"] == protocol_name and row["rpd"] is not None
            ]
            if protocol_rpds:
                between_model_ranges[protocol_name] = round(
                    float(max(protocol_rpds) - min(protocol_rpds)), 4
                )
        disparity_values = [
            row["disparity_ratio"] for row in rows if row["disparity_ratio"] is not None
        ]
        return {
            "rows": rows,
            "mean_rpd": round(float(np.mean(rpds)), 4) if rpds else None,
            "min_rpd": round(float(np.min(rpds)), 4) if rpds else None,
            "max_rpd": round(float(np.max(rpds)), 4) if rpds else None,
            "positive_rpd_fraction": round(float(np.mean(np.array(rpds) > 0)), 4) if rpds else None,
            "model_rpd_ranges": model_ranges,
            "max_model_rpd_range": round(max(model_ranges.values()), 4) if model_ranges else None,
            "between_model_rpd_range_by_protocol": between_model_ranges,
            "max_between_model_rpd_range": round(
                max(between_model_ranges.values()), 4
            )
            if between_model_ranges
            else None,
            "mean_income_disparity_ratio": round(float(np.mean(disparity_values)), 4) if disparity_values else None,
            "max_income_disparity_ratio": round(float(np.max(disparity_values)), 4) if disparity_values else None,
        }

    # ------------------------------------------------------------------
    # Experiment B: geographic leave-one-region-out
    # ------------------------------------------------------------------
    def run_geographic(
        self,
        model_names: Optional[Sequence[str]] = None,
        output_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        config = self.config["geographic"]
        benchmark_year = int(config["benchmark_year"])
        models = self._model_names(model_names or config["models"])
        self.load_data([benchmark_year])
        df = self.datasets[benchmark_year]
        exclude_features = list(self.config["features"].get("exclude_for_loro", []))
        results: Dict[str, Any] = {
            "experiment": "B_geographical_loro",
            "benchmark_year": benchmark_year,
            "exclude_features": exclude_features,
            "folds": {},
            "models": models,
        }
        all_predictions: List[pd.DataFrame] = []

        for held_out_region in REGIONS:
            train_df = df[df["NO_REGIAO"] != held_out_region].reset_index(drop=True)
            test_df = df[df["NO_REGIAO"] == held_out_region].reset_index(drop=True)
            if len(test_df) < 200:
                logger.warning("Skipping held-out region %s (n=%d).", held_out_region, len(test_df))
                continue
            fit_df, calibration_df = source_calibration_split(
                train_df,
                calibration_fraction=float(config.get("source_validation_fraction", 0.2)),
                seed=int(self.config["project"]["seed"]),
                stratify_columns=("INCOME_TIER", "SG_UF_PROVA"),
            )
            fold: Dict[str, Any] = {
                "held_out_region": held_out_region,
                "n_train": int(len(fit_df)),
                "n_calibration": int(len(calibration_df)),
                "n_test": int(len(test_df)),
                "models": {},
            }
            for model_name in models:
                seed = int(config["seeds"][0])
                run = self._run_single_model(
                    model_name,
                    fit_df,
                    calibration_df,
                    test_df,
                    seed=seed,
                    exclude_features=exclude_features,
                    tune=True,
                    compute_ci=True,
                )
                predictions = run.pop("predictions")
                predictions["held_out_region"] = held_out_region
                predictions["model"] = model_name
                predictions["seed"] = seed
                all_predictions.append(predictions)
                fold["models"][model_name] = {
                    "test_metrics": run["test_metrics"],
                    "test_mae_ci": run["test_mae_ci"],
                    "rpd": run["rpd"],
                    "subgroups": run["subgroups"],
                    "conformal": run["conformal"],
                    "tuning": run["tuning"],
                    "runtime_sec": run["runtime_sec"],
                }
                per_uf = {}
                y_true_predictions = predictions["y_true"].to_numpy(dtype=float)
                y_pred_predictions = predictions["y_pred"].to_numpy(dtype=float)
                for uf in test_df["UF_PROVA"].dropna().unique():
                    mask = test_df["UF_PROVA"].to_numpy() == uf
                    if mask.sum() < 50:
                        continue
                    per_uf[str(uf)] = compute_regression_metrics(
                        y_true_predictions[mask],
                        y_pred_predictions[mask],
                    )
                fold["models"][model_name]["per_uf"] = per_uf
            results["folds"][held_out_region] = fold

        prediction_path = self.paths["predictions"] / f"geographic_{self.profile}.parquet"
        if all_predictions:
            pd.concat(all_predictions, ignore_index=True).to_parquet(prediction_path, index=False)
        results["predictions_file"] = str(prediction_path.relative_to(PROJECT_ROOT))
        results["summary"] = self._geographic_summary(results)
        output = self.paths["reports"] / (output_name or f"experiment_b_geographical_{self.profile}.json")
        self._save_json(output, results)
        self.tracker.log_run(
            "geographic",
            {"profile": self.profile, "benchmark_year": benchmark_year, "models": models},
            results["summary"],
            {"report": str(output), "predictions": str(prediction_path)},
        )
        logger.info("Experiment B saved to %s", output)
        return results

    def _geographic_summary(self, results: Dict[str, Any]) -> Dict[str, Any]:
        models = results["models"]
        summary: Dict[str, Any] = {"per_model": {}, "region_mae": {}}
        for model in models:
            region_maes = {}
            for region, fold in results["folds"].items():
                metrics = fold["models"].get(model, {}).get("test_metrics")
                if metrics:
                    region_maes[region] = metrics["mae"]
            if region_maes:
                summary["per_model"][model] = {
                    "mean_mae": round(float(np.mean(list(region_maes.values()))), 3),
                    "std_mae": round(float(np.std(list(region_maes.values()), ddof=1)), 3)
                    if len(region_maes) > 1
                    else 0.0,
                    "worst_region": max(region_maes, key=region_maes.get),
                    "worst_mae": max(region_maes.values()),
                    "best_region": min(region_maes, key=region_maes.get),
                    "best_mae": min(region_maes.values()),
                }
                summary["region_mae"][model] = region_maes
        return summary

    # ------------------------------------------------------------------
    # Experiment C: socioeconomic and intersectional analysis
    # ------------------------------------------------------------------
    def run_socioeconomic(
        self,
        model_names: Optional[Sequence[str]] = None,
        output_name: Optional[str] = None,
        reuse_temporal: bool = True,
    ) -> Dict[str, Any]:
        config = self.config["socioeconomic"]
        benchmark_year = int(config["benchmark_year"])
        temporal_report_path = self.paths["reports"] / f"experiment_a_temporal_{self.profile}.json"
        temporal_report = _read_json(temporal_report_path)
        if temporal_report is None or not reuse_temporal:
            logger.info("Temporal report missing; running the temporal protocol first.")
            temporal_report = self.run_temporal(protocol_names=["T2023"])

        predictions_path = self.paths["predictions"] / f"temporal_{self.profile}.parquet"
        if not predictions_path.exists():
            raise FileNotFoundError(
                f"Temporal predictions not found at {predictions_path}. Run Experiment A first."
            )
        predictions = pd.read_parquet(predictions_path)
        final_protocol = max(
            temporal_report["protocols"],
            key=lambda name: temporal_report["protocols"][name]["test_year"],
        )
        protocol_predictions = predictions[predictions["protocol"] == final_protocol].copy()
        models = self._model_names(model_names or list(temporal_report["protocols"][final_protocol]["models"]))
        test_df = self.datasets.get(benchmark_year)
        if test_df is None:
            self.load_data([benchmark_year])
            test_df = self.datasets[benchmark_year]
        train_years = list(temporal_report["protocols"][final_protocol]["train_years"])
        self.load_data(train_years)
        train_df = pd.concat([self.datasets[year] for year in train_years], ignore_index=True)

        min_group_size = int(config.get("min_group_size", 100))
        results: Dict[str, Any] = {
            "experiment": "C_socioeconomic_robustness",
            "benchmark_year": benchmark_year,
            "source": "temporal_predictions",
            "temporal_protocol": final_protocol,
            "min_group_size": min_group_size,
            "models": {},
        }

        for model_name in models:
            model_predictions = protocol_predictions[
                (protocol_predictions["model"] == model_name)
                & (protocol_predictions["seed"] == protocol_predictions["seed"].min())
            ].reset_index(drop=True)
            if model_predictions.empty:
                continue
            y_true = model_predictions["y_true"].to_numpy(dtype=float)
            y_pred = model_predictions["y_pred"].to_numpy(dtype=float)
            model_result: Dict[str, Any] = {
                "overall": compute_regression_metrics(y_true, y_pred),
                "groups": {},
            }
            for column in GROUP_COLUMNS_FOR_ANALYSIS:
                if column not in model_predictions.columns:
                    continue
                groups = model_predictions[column].astype(str).to_numpy()
                subgroup = compute_subgroup_metrics(
                    y_true, y_pred, groups, min_group_size=min_group_size
                )
                baseline = group_mean_baseline(train_df, model_predictions, column)
                difficulty = compute_group_difficulty(
                    y_true, y_pred, groups, baseline, min_group_size=min_group_size
                )
                subgroup["difficulty"] = difficulty
                subgroup["kruskal_wallis"] = kruskal_wallis_test(groups, np.abs(y_true - y_pred))
                model_result["groups"][column] = subgroup

            # Explicit intersectional groups with adequate sample size.
            intersections = {}
            for left, right in [
                ("INCOME_TIER", "NO_REGIAO"),
                ("INCOME_TIER", "NO_ESCOLA"),
                ("PARENTAL_EDU_TIER", "NO_ESCOLA"),
                ("INCOME_TIER", "NO_DEPENDENCIA_ESC"),
            ]:
                if left in model_predictions.columns and right in model_predictions.columns:
                    combined = (
                        model_predictions[left].astype(str)
                        + " | "
                        + model_predictions[right].astype(str)
                    ).to_numpy()
                    intersections[f"{left} x {right}"] = compute_subgroup_metrics(
                        y_true, y_pred, combined, min_group_size=min_group_size
                    )
            model_result["intersections"] = intersections

            # Conformal coverage by group.
            coverage = {}
            for column in ("INCOME_TIER", "PARENTAL_EDU_TIER", "NO_REGIAO", "NO_ESCOLA"):
                if column not in model_predictions.columns:
                    continue
                groups = model_predictions[column].astype(str).to_numpy()
                fake = ConformalPredictor(alpha=float(self.config["earf"].get("conformal_alpha", 0.1)))
                fake.is_calibrated = True
                coverage[column] = fake.evaluate_coverage(
                    y_true,
                    model_predictions["lower_marginal"].to_numpy(),
                    model_predictions["upper_marginal"].to_numpy(),
                    groups=groups,
                )
            model_result["conformal_coverage"] = coverage
            results["models"][model_name] = model_result

        results["summary"] = self._socioeconomic_summary(results)
        output = self.paths["reports"] / (output_name or f"experiment_c_socioeconomic_{self.profile}.json")
        self._save_json(output, results)
        self.tracker.log_run(
            "socioeconomic",
            {"profile": self.profile, "benchmark_year": benchmark_year, "models": models},
            results["summary"],
            {"report": str(output)},
        )
        logger.info("Experiment C saved to %s", output)
        return results

    def _socioeconomic_summary(self, results: Dict[str, Any]) -> Dict[str, Any]:
        rows = []
        for model, model_result in results["models"].items():
            for group_name, group_result in model_result["groups"].items():
                if group_result.get("worst_group_mae") is None:
                    continue
                rows.append(
                    {
                        "model": model,
                        "grouping": group_name,
                        "worst_group": group_result.get("worst_group"),
                        "worst_group_mae": group_result.get("worst_group_mae"),
                        "disparity_ratio": group_result.get("disparity_ratio"),
                        "group_mae_gap": group_result.get("group_mae_gap"),
                    }
                )
        ratios = [row["disparity_ratio"] for row in rows if row["disparity_ratio"] is not None]
        learned_ratios = [
            row["disparity_ratio"]
            for row in rows
            if row["disparity_ratio"] is not None and row["model"] != "mean"
        ]
        return {
            "rows": rows,
            "max_disparity_ratio": round(float(np.max(ratios)), 4) if ratios else None,
            "mean_disparity_ratio": round(float(np.mean(ratios)), 4) if ratios else None,
            "max_disparity_ratio_learned": round(float(np.max(learned_ratios)), 4)
            if learned_ratios
            else None,
            "mean_disparity_ratio_learned": round(float(np.mean(learned_ratios)), 4)
            if learned_ratios
            else None,
            "note": (
                "Descriptive subgroup disparity; not a causal effect. The mean predictor "
                "is retained as a reference but excluded from the learned-model summary."
            ),
        }

    # ------------------------------------------------------------------
    # Experiment D: EARF ablation
    # ------------------------------------------------------------------
    def run_earf(
        self,
        output_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        config = self.config["earf"]
        train_years = [int(year) for year in config["train_years"]]
        test_year = int(config["test_year"])
        self.load_data(train_years + [test_year])
        train_df = pd.concat([self.datasets[year] for year in train_years], ignore_index=True)
        test_df = self.datasets[test_year].copy()
        # EARF reserves its own internal validation and calibration folds, so it
        # can use the full source training set. This keeps its effective training
        # sample closer to the temporal baselines, which reserve a 15% external
        # calibration split.
        fit_df = train_df.reset_index(drop=True)
        preprocessor = ENEMPreprocessor(encode_strategy="onehot", scale_numeric=True)
        preprocessor.fit(fit_df)
        X_fit = preprocessor.transform(fit_df)
        X_test = preprocessor.transform(test_df)
        y_fit = fit_df[PRIMARY_TARGET].to_numpy(dtype=float)
        y_test = test_df[PRIMARY_TARGET].to_numpy(dtype=float)
        groups_fit = fit_df["INCOME_TIER"].astype(str).to_numpy()
        groups_test = test_df["INCOME_TIER"].astype(str).to_numpy()

        conditions = {
            "erm": {"mode": "erm", "target_access": "none", "conformal_mode": "marginal"},
            "weight_only": {"mode": "weight_only", "target_access": "unlabeled", "conformal_mode": "marginal"},
            "dro_only": {"mode": "dro_only", "target_access": "none", "conformal_mode": "marginal"},
            "dro_group_conformal": {"mode": "dro_only", "target_access": "none", "conformal_mode": "group"},
            "full_source_only": {"mode": "full_source_only", "target_access": "none", "conformal_mode": "group"},
            "full_transductive": {"mode": "full", "target_access": "unlabeled", "conformal_mode": "group"},
            "full_weighted_conformal": {"mode": "full", "target_access": "unlabeled", "conformal_mode": "group_weighted"},
        }
        seeds = [int(seed) for seed in config["seeds"]]
        results: Dict[str, Any] = {
            "experiment": "D_earf_ablation",
            "train_years": train_years,
            "test_year": test_year,
            "n_train": int(len(fit_df)),
            "n_test": int(len(test_df)),
            "seeds": seeds,
            "conditions": {},
        }
        all_predictions: List[pd.DataFrame] = []

        for condition_name, condition in conditions.items():
            condition_runs = []
            for seed in seeds:
                logger.info("EARF condition %s seed %s", condition_name, seed)
                model = EARFRegressor(
                    mode=condition["mode"],
                    target_access=condition["target_access"],
                    conformal_mode=condition["conformal_mode"],
                    dro_step_size=float(config.get("dro_step_size", 0.05)),
                    lambda_group_var=float(config.get("lambda_group_var", 0.5)),
                    lr=float(config.get("lr", 0.001)),
                    weight_decay=float(config.get("weight_decay", 0.0001)),
                    epochs=int(config.get("epochs", 40)),
                    batch_size=int(config.get("batch_size", 256)),
                    conformal_alpha=float(config.get("conformal_alpha", 0.1)),
                    internal_validation_fraction=float(config.get("internal_validation_fraction", 0.15)),
                    internal_calibration_fraction=float(config.get("internal_calibration_fraction", 0.15)),
                    seed=seed,
                )
                model.fit(
                    X_fit,
                    y_fit,
                    groups=groups_fit,
                    X_target_unlabeled=X_test if condition["target_access"] == "unlabeled" else None,
                )
                predictions = model.predict(X_test)
                lower, upper = model.predict_interval(X_test, groups=groups_test)
                metrics = compute_regression_metrics(y_test, predictions)
                subgroups = compute_subgroup_metrics(
                    y_test, predictions, groups_test,
                    min_group_size=int(self.config["evaluation"].get("min_group_size", 100)),
                )
                coverage = model.conformal.evaluate_coverage(y_test, lower, upper, groups=groups_test)
                run = {
                    "seed": seed,
                    "test_metrics": metrics,
                    "subgroups": subgroups,
                    "conformal": coverage,
                    "group_weights": model.group_weights_,
                    "best_epoch": model.best_epoch_,
                    "training_history": model.training_history_,
                    "runtime_sec": model.train_time_sec,
                    "target_access": model.target_access,
                    "conformal_mode": model.conformal_mode,
                }
                condition_runs.append(run)
                frame = pd.DataFrame(
                    {
                        "y_true": y_test,
                        "y_pred": predictions,
                        "lower": lower,
                        "upper": upper,
                        "condition": condition_name,
                        "seed": seed,
                        "model": "EARF",
                    }
                )
                frame["INCOME_TIER"] = groups_test
                frame["NO_REGIAO"] = test_df["NO_REGIAO"].astype(str).to_numpy()
                frame["UF_PROVA"] = test_df["UF_PROVA"].astype(str).to_numpy()
                all_predictions.append(frame)

            condition_summary = {
                "condition": condition_name,
                "mode": condition["mode"],
                "target_access": condition["target_access"],
                "conformal_mode": condition["conformal_mode"],
                "n_seeds": len(condition_runs),
                "mae_mean": round(float(np.mean([run["test_metrics"]["mae"] for run in condition_runs])), 3),
                "mae_std": round(float(np.std([run["test_metrics"]["mae"] for run in condition_runs], ddof=1)), 3)
                if len(condition_runs) > 1
                else 0.0,
                "rmse_mean": round(float(np.mean([run["test_metrics"]["rmse"] for run in condition_runs])), 3),
                "r2_mean": round(float(np.mean([run["test_metrics"]["r2"] for run in condition_runs])), 4),
                "worst_group_mae_mean": round(float(np.mean([run["subgroups"]["worst_group_mae"] for run in condition_runs])), 3),
                "disparity_ratio_mean": round(float(np.mean([run["subgroups"]["disparity_ratio"] for run in condition_runs])), 4),
                "picp_mean": round(float(np.mean([run["conformal"]["overall_picp"] for run in condition_runs])), 4),
                "mpiw_mean": round(float(np.mean([run["conformal"]["overall_mpiw"] for run in condition_runs])), 2),
                "group_weights_mean": {
                    group: round(float(np.mean([run["group_weights"].get(group, 0.0) for run in condition_runs])), 4)
                    for group in sorted(condition_runs[0]["group_weights"])
                },
                "runs": condition_runs,
            }
            results["conditions"][condition_name] = condition_summary

        prediction_path = self.paths["predictions"] / f"earf_{self.profile}.parquet"
        if all_predictions:
            pd.concat(all_predictions, ignore_index=True).to_parquet(prediction_path, index=False)
        results["predictions_file"] = str(prediction_path.relative_to(PROJECT_ROOT))
        results["comparisons"] = self._earf_comparisons(results, all_predictions)
        results["baseline_comparison"] = self._earf_baseline_comparison()
        results["summary"] = self._earf_summary(results)
        output = self.paths["reports"] / (output_name or f"experiment_d_earf_ablation_{self.profile}.json")
        self._save_json(output, results)
        self.tracker.log_run(
            "earf_ablation",
            {"profile": self.profile, "train_years": train_years, "test_year": test_year, "conditions": list(conditions)},
            results["summary"],
            {"report": str(output), "predictions": str(prediction_path)},
        )
        logger.info("Experiment D saved to %s", output)
        return results

    def _earf_comparisons(
        self, results: Dict[str, Any], all_predictions: List[pd.DataFrame]
    ) -> List[Dict[str, Any]]:
        if not all_predictions:
            return []
        combined = pd.concat(all_predictions, ignore_index=True)
        baseline = combined[combined["condition"] == "erm"]
        comparisons = []
        for condition in results["conditions"]:
            if condition == "erm":
                continue
            treatment = combined[combined["condition"] == condition]
            for seed in sorted(treatment["seed"].unique()):
                baseline_seed = baseline[baseline["seed"] == seed]
                treatment_seed = treatment[treatment["seed"] == seed]
                if len(baseline_seed) != len(treatment_seed):
                    continue
                errors_baseline = np.abs(baseline_seed["y_true"].to_numpy() - baseline_seed["y_pred"].to_numpy())
                errors_treatment = np.abs(treatment_seed["y_true"].to_numpy() - treatment_seed["y_pred"].to_numpy())
                test = paired_statistical_test(errors_baseline, errors_treatment)
                diff = paired_bootstrap_difference(
                    baseline_seed["y_true"].to_numpy(),
                    treatment_seed["y_pred"].to_numpy(),
                    baseline_seed["y_pred"].to_numpy(),
                    clusters=baseline_seed["UF_PROVA"].astype(str).to_numpy()
                    if "UF_PROVA" in baseline_seed.columns
                    else None,
                    n_bootstraps=200,
                    seed=int(seed),
                )
                comparisons.append(
                    {
                        "condition": condition,
                        "seed": int(seed),
                        "delta_mae": round(float(errors_treatment.mean() - errors_baseline.mean()), 3),
                        **test,
                        **diff,
                    }
                )
        p_values = [item["p_value"] for item in comparisons]
        adjusted = holm_correction(p_values)
        for item, adjusted_p in zip(comparisons, adjusted):
            item["p_value_holm"] = round(float(adjusted_p), 8)
        return comparisons

    def _earf_baseline_comparison(self) -> Dict[str, Any]:
        """Attach the matching temporal-protocol baselines, if available."""
        temporal = _read_json(self.paths["reports"] / f"experiment_a_temporal_{self.profile}.json")
        if not temporal:
            return {}
        protocols = temporal.get("protocols", {})
        if not protocols:
            return {}
        final_name = max(protocols, key=lambda name: protocols[name]["test_year"])
        final = protocols[final_name]
        baselines = {}
        for model_name, model_result in final.get("models", {}).items():
            baselines[model_name] = {
                "protocol": final_name,
                "test_year": final["test_year"],
                "mae": model_result["aggregate"].get("mae_mean"),
                "r2": model_result["test_metrics"].get("r2"),
                "worst_group_mae": model_result["subgroups"]
                .get("INCOME_TIER", {})
                .get("worst_group_mae"),
                "disparity_ratio": model_result["subgroups"]
                .get("INCOME_TIER", {})
                .get("disparity_ratio"),
            }
        return baselines

    def _earf_summary(self, results: Dict[str, Any]) -> Dict[str, Any]:
        conditions = results["conditions"]
        erm = conditions.get("erm", {})
        full = conditions.get("full_transductive", {})
        dro = conditions.get("dro_only", {})
        source_only = conditions.get("full_source_only", {})
        comparisons = results.get("comparisons", [])

        def delta(condition_name: str, metric: str) -> Optional[float]:
            condition = conditions.get(condition_name)
            if not condition or erm.get(metric) is None or condition.get(metric) is None:
                return None
            return round(float(condition[metric] - erm[metric]), 4)

        deltas = {
            name: delta(name, "worst_group_mae_mean")
            for name in conditions
            if name != "erm"
        }
        full_seed_deltas = {}
        erm_runs = {run["seed"]: run for run in conditions.get("erm", {}).get("runs", [])}
        for run in conditions.get("full_transductive", {}).get("runs", []):
            baseline = erm_runs.get(run["seed"])
            if baseline is None:
                continue
            full_seed_deltas[str(run["seed"])] = round(
                float(
                    run["subgroups"]["worst_group_mae"]
                    - baseline["subgroups"]["worst_group_mae"]
                ),
                4,
            )
        return {
            "erm_mae": erm.get("mae_mean"),
            "full_transductive_mae": full.get("mae_mean"),
            "dro_only_mae": dro.get("mae_mean"),
            "full_source_only_mae": source_only.get("mae_mean"),
            "delta_worst_group_mae": deltas,
            "full_seed_worst_group_deltas": full_seed_deltas,
            "full_seed_deltas_all_negative": (
                all(value < 0 for value in full_seed_deltas.values())
                if full_seed_deltas
                else None
            ),
            "full_vs_dro_delta": round(float(full.get("mae_mean", np.nan) - dro.get("mae_mean", np.nan)), 4)
            if full and dro
            else None,
            "full_vs_source_only_delta": round(float(full.get("mae_mean", np.nan) - source_only.get("mae_mean", np.nan)), 4)
            if full and source_only
            else None,
            "n_comparisons": len(comparisons),
            "baseline_comparison": results.get("baseline_comparison", {}),
            "note": (
                "EARF is a composite baseline. The ablation reports which components "
                "change accuracy and subgroup error; it does not establish a novel algorithm."
            ),
        }

    # ------------------------------------------------------------------
    # Distribution shift analysis
    # ------------------------------------------------------------------
    def run_shift(self, output_name: Optional[str] = None) -> Dict[str, Any]:
        config = self.config["shift"]
        years = [int(year) for year in config["years"]]
        self.load_data(years)
        detector = DistributionShiftDetector()
        results: Dict[str, Any] = {
            "experiment": "E_distribution_shift",
            "years": years,
            "pairs": {},
        }
        for i, source_year in enumerate(years):
            for target_year in years[i + 1:]:
                logger.info("Shift analysis: %s -> %s", source_year, target_year)
                source_df = self.datasets[source_year]
                target_df = self.datasets[target_year]
                max_sample = int(config.get("max_sample", 10000))
                if len(source_df) > max_sample:
                    source_df = source_df.sample(max_sample, random_state=int(self.config["project"]["seed"]))
                if len(target_df) > max_sample:
                    target_df = target_df.sample(max_sample, random_state=int(self.config["project"]["seed"]) + 1)
                pair = detector.compute_pair_shift(
                    source_df,
                    target_df,
                    features=ALL_RAW_FEATURES,
                    target_column=PRIMARY_TARGET,
                    max_sample=max_sample,
                    mmd_max_sample=int(config.get("mmd_max_sample", 2000)),
                    domain_max_sample=int(config.get("domain_classifier_max_sample", 8000)),
                    seed=int(self.config["project"]["seed"]),
                )
                pair["source_year"] = source_year
                pair["target_year"] = target_year
                results["pairs"][f"{source_year}->{target_year}"] = pair

        output = self.paths["reports"] / (output_name or f"shift_analysis_{self.profile}.json")
        self._save_json(output, results)
        self.tracker.log_run(
            "distribution_shift",
            {"profile": self.profile, "years": years},
            {"n_pairs": len(results["pairs"])},
            {"report": str(output)},
        )
        logger.info("Shift analysis saved to %s", output)
        return results

    # ------------------------------------------------------------------
    # 2024/2025 aggregate analysis
    # ------------------------------------------------------------------
    def run_aggregate(self, output_name: Optional[str] = None) -> Dict[str, Any]:
        aggregate_years = [int(year) for year in self.config["data"].get("aggregate_only_years", [])]
        results: Dict[str, Any] = {
            "experiment": "F_aggregate_2024_2025",
            "years": aggregate_years,
            "linkage": "none",
            "editions": {},
        }
        for year in aggregate_years:
            summary_path = self.paths["processed"] / f"aggregate_{year}_summary.json"
            try:
                if not summary_path.exists():
                    logger.info("Aggregate summary missing for %s; computing it.", year)
                    self.extractor.extract_aggregate_year(year)
                results["editions"][str(year)] = json.loads(summary_path.read_text(encoding="utf-8"))
            except Exception as error:
                logger.warning("Aggregate analysis unavailable for %s: %s", year, error)
                results["editions"][str(year)] = {
                    "year": year,
                    "status": "unavailable",
                    "error": str(error),
                    "linkage": "none",
                }

        # 2023 reference sample from the harmonized individual data.
        if 2023 not in self.datasets:
            self.load_data([2023])
        reference = self.datasets[2023]
        results["reference_2023"] = {
            "rows_sample": int(len(reference)),
            "target_mean": round(float(reference[PRIMARY_TARGET].mean()), 3),
            "target_std": round(float(reference[PRIMARY_TARGET].std()), 3),
            "income_marginals": {
                str(key): int(value) for key, value in reference["INCOME_TIER"].value_counts().items()
            },
            "region_marginals": {
                str(key): int(value) for key, value in reference["NO_REGIAO"].value_counts().items()
            },
        }
        results["comparison"] = {
            "note": (
                "2024/2025 score distributions and participant marginals are computed "
                "from separate official files. They are not linked to individual SES "
                "or to each other, so no individual-level model evaluation is possible."
            ),
            "score_means": {
                "2023_sample": results["reference_2023"]["target_mean"],
                "2024": results["editions"].get("2024", {}).get("result_summary", {}).get("NU_NOTA_MT", {}).get("mean"),
                "2025": results["editions"].get("2025", {}).get("result_summary", {}).get("NU_NOTA_MT", {}).get("mean"),
            },
        }
        output = self.paths["reports"] / (output_name or f"aggregate_shift_{self.profile}.json")
        self._save_json(output, results)
        self.tracker.log_run(
            "aggregate_2024_2025",
            {"profile": self.profile, "years": aggregate_years},
            {"score_means": results["comparison"]["score_means"]},
            {"report": str(output)},
        )
        logger.info("Aggregate analysis saved to %s", output)
        return results

    # ------------------------------------------------------------------
    # Summary and orchestration
    # ------------------------------------------------------------------
    def build_summary(self) -> Dict[str, Any]:
        if not self.datasets:
            # A summary-only invocation starts with an empty in-memory cache.
            # Load the cached extracts so the dataset extent is populated.
            self.load_data(self._individual_years())
        temporal = _read_json(self.paths["reports"] / f"experiment_a_temporal_{self.profile}.json")
        socioeconomic = _read_json(self.paths["reports"] / f"experiment_c_socioeconomic_{self.profile}.json")
        earf = _read_json(self.paths["reports"] / f"experiment_d_earf_ablation_{self.profile}.json")
        geographic = _read_json(self.paths["reports"] / f"experiment_b_geographical_{self.profile}.json")
        shift = _read_json(self.paths["reports"] / f"shift_analysis_{self.profile}.json")
        aggregate = _read_json(self.paths["reports"] / f"aggregate_shift_{self.profile}.json")

        summary: Dict[str, Any] = {
            "profile": self.profile,
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "config_fingerprint": self.config_hash,
            "environment": self.environment,
            "data_source": self.data_source,
            "datasets": self._dataset_summary(self._individual_years()),
            "artifacts": {
                "temporal": temporal is not None,
                "geographic": geographic is not None,
                "socioeconomic": socioeconomic is not None,
                "earf": earf is not None,
                "shift": shift is not None,
                "aggregate_2024_2025": aggregate is not None,
            },
            "hypotheses": {},
            "limitations": [
                "2019 is absent from the local collection.",
                "2024 and 2025 cannot be linked at the individual level.",
                "Temporal test years are not exchangeable with source calibration data.",
                "Observational associations are not causal effects.",
            ],
        }

        if temporal:
            temporal_summary = temporal.get("summary", {})
            if "max_between_model_rpd_range" not in temporal_summary:
                rows = temporal_summary.get("rows", [])
                ranges = {}
                for row in rows:
                    if row.get("rpd") is None:
                        continue
                    ranges.setdefault(row["protocol"], []).append(float(row["rpd"]))
                between = {
                    protocol: round(max(values) - min(values), 4)
                    for protocol, values in ranges.items()
                    if values
                }
                temporal_summary["between_model_rpd_range_by_protocol"] = between
                temporal_summary["max_between_model_rpd_range"] = (
                    round(max(between.values()), 4) if between else None
                )
            mean_rpd = temporal_summary.get("mean_rpd")
            positive_fraction = temporal_summary.get("positive_rpd_fraction")
            summary["hypotheses"]["H1_temporal_degradation"] = {
                "status": "observed" if (mean_rpd is not None and mean_rpd > 0 and (positive_fraction or 0) >= 0.5) else "not_observed",
                "mean_rpd": mean_rpd,
                "positive_rpd_fraction": positive_fraction,
                "min_rpd": temporal_summary.get("min_rpd"),
                "max_rpd": temporal_summary.get("max_rpd"),
                "evidence": "Experiment A; expanding-window forward evaluation.",
            }
            between_model_range = temporal_summary.get("max_between_model_rpd_range")
            summary["hypotheses"]["H3_model_divergence"] = {
                "status": "observed"
                if (between_model_range or 0.0) > 0.10
                else "inconclusive",
                "max_between_model_rpd_range": between_model_range,
                "between_model_rpd_range_by_protocol": temporal_summary.get(
                    "between_model_rpd_range_by_protocol"
                ),
                "model_rpd_ranges_across_years": temporal_summary.get("model_rpd_ranges"),
                "note": (
                    "H3 is operationalized as a between-model RPD range above 0.10 "
                    "within a protocol. A value below that threshold means the models "
                    "do not diverge substantially, even if a particular pair differs. "
                    "The earlier prototype's strong claim that the MLP degrades much "
                    "more than linear models is not reproduced in this run."
                ),
            }

        if socioeconomic:
            socioeconomic_summary = socioeconomic.get("summary", {})
            max_disparity = socioeconomic_summary.get("max_disparity_ratio_learned")
            summary["hypotheses"]["H2_subgroup_disparity"] = {
                "status": "observed" if (max_disparity or 1.0) > 1.05 else "inconclusive",
                "max_disparity_ratio_learned": max_disparity,
                "mean_disparity_ratio_learned": socioeconomic_summary.get(
                    "mean_disparity_ratio_learned"
                ),
                "max_disparity_ratio_all_models": socioeconomic_summary.get(
                    "max_disparity_ratio"
                ),
                "note": (
                    "Disparity ratios are descriptive and depend on group definitions. "
                    "The mean-predictor reference is excluded from the learned-model "
                    "summary."
                ),
            }

        if earf:
            earf_summary = earf.get("summary", {})
            deltas = earf_summary.get("delta_worst_group_mae", {}) or {}
            full_delta = deltas.get("full_transductive")
            seed_deltas = earf_summary.get("full_seed_worst_group_deltas", {})
            all_negative = earf_summary.get("full_seed_deltas_all_negative")
            summary["hypotheses"]["H4_earf"] = {
                "status": (
                    "supported"
                    if full_delta is not None and full_delta < 0 and all_negative
                    else "not_supported"
                    if full_delta is not None
                    else "not_tested"
                ),
                "delta_worst_group_mae": full_delta,
                "full_seed_worst_group_deltas": seed_deltas,
                "full_seed_deltas_all_negative": all_negative,
                "erm_mae": earf_summary.get("erm_mae"),
                "full_transductive_mae": earf_summary.get("full_transductive_mae"),
                "dro_only_mae": earf_summary.get("dro_only_mae"),
                "note": (
                    "A negative delta means the condition reduced worst-group MAE vs ERM. "
                    "Support requires the mean delta and every seed delta to be negative; "
                    "the paired confidence intervals are reported separately."
                ),
            }

        if shift:
            pairs = shift.get("pairs", {})
            mean_auc = [
                pair.get("domain_auc", {}).get("auc")
                for pair in pairs.values()
                if pair.get("domain_auc", {}).get("auc") is not None
            ]
            summary["distribution_shift"] = {
                "n_pairs": len(pairs),
                "mean_domain_auc": round(float(np.mean(mean_auc)), 4) if mean_auc else None,
                "max_mean_psi": max(
                    [pair.get("mean_psi") for pair in pairs.values() if pair.get("mean_psi") is not None],
                    default=None,
                ),
            }

        if aggregate:
            summary["aggregate_2024_2025"] = aggregate.get("comparison", {})

        output = self.paths["reports"] / f"summary_{self.profile}.json"
        previous = _read_json(output) or {}
        summary["peak_rss_mb"] = max(
            float(peak_rss_mb()),
            float(previous.get("peak_rss_mb") or 0.0),
        )
        summary["peak_rss_mb_note"] = (
            "This is the peak RSS of the process that wrote the summary. "
            "The main-suite peak is recorded in reports/run_metadata.json."
        )
        self._save_json(output, summary)
        return summary

    def run_all(self) -> Dict[str, Any]:
        logger.info("Starting full experimental suite for profile '%s'.", self.profile)
        temporal = self.run_temporal()
        geographic = self.run_geographic()
        socioeconomic = self.run_socioeconomic(reuse_temporal=True)
        earf = self.run_earf()
        shift = self.run_shift()
        aggregate = self.run_aggregate()
        summary = self.build_summary()
        logger.info(
            "Full suite complete in %.1fs. Summary: %s",
            time.time() - self.started_at, self.paths["reports"] / f"summary_{self.profile}.json",
        )
        return {
            "temporal": temporal,
            "geographic": geographic,
            "socioeconomic": socioeconomic,
            "earf": earf,
            "shift": shift,
            "aggregate": aggregate,
            "summary": summary,
        }
