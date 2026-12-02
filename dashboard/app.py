"""ExamShift interactive research dashboard.

Every number shown here is read from a generated report or Parquet artifact.
Missing artifacts are reported as missing; the dashboard does not fabricate
results and does not display candidate identifiers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
PROCESSED = ROOT / "data" / "processed"

st.set_page_config(
    page_title="ExamShift | Research Dashboard",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="expanded",
)

css_path = Path(__file__).parent / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)


# ----------------------------------------------------------------------
# data access
# ----------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_json(path: str) -> Optional[Dict[str, Any]]:
    file = Path(path)
    if not file.exists():
        return None
    with file.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_data(show_spinner=False)
def load_parquet(path: str, columns: Optional[list[str]] = None) -> pd.DataFrame:
    file = Path(path)
    if not file.exists():
        return pd.DataFrame()
    return pd.read_parquet(file, columns=columns)


def profile_artifacts(profile: str) -> Dict[str, Optional[Dict[str, Any]]]:
    return {
        "summary": load_json(str(REPORTS / f"summary_{profile}.json")),
        "temporal": load_json(str(REPORTS / f"experiment_a_temporal_{profile}.json")),
        "geographic": load_json(str(REPORTS / f"experiment_b_geographical_{profile}.json")),
        "socioeconomic": load_json(str(REPORTS / f"experiment_c_socioeconomic_{profile}.json")),
        "earf": load_json(str(REPORTS / f"experiment_d_earf_ablation_{profile}.json")),
        "shift": load_json(str(REPORTS / f"shift_analysis_{profile}.json")),
        "aggregate": load_json(str(REPORTS / f"aggregate_shift_{profile}.json")),
    }


def available_profiles() -> list[str]:
    profiles = []
    for candidate in ("development", "research", "full"):
        if (REPORTS / f"summary_{candidate}.json").exists() or (REPORTS / f"experiment_a_temporal_{candidate}.json").exists():
            profiles.append(candidate)
    return profiles or ["development"]


def missing_artifact(message: str, command: str) -> None:
    st.warning(message)
    st.code(command, language="bash")


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):,.{digits}f}"
    return str(value)


def status_badge(status: Optional[str]) -> str:
    palette = {
        "observed": "#166534",
        "supported": "#166534",
        "not_observed": "#92400e",
        "inconclusive": "#92400e",
        "not_supported": "#991b1b",
        "not_tested": "#475569",
    }
    label = (status or "not_tested").replace("_", " ").upper()
    color = palette.get(status or "not_tested", "#475569")
    return f"<span style='background:{color};color:white;padding:2px 8px;border-radius:10px;font-size:0.75rem;'>{label}</span>"


# ----------------------------------------------------------------------
# sidebar
# ----------------------------------------------------------------------
st.sidebar.markdown(
    """
    <div style='text-align:center;padding:0.8rem 0 0.4rem 0;'>
      <div style='font-size:1.7rem;font-weight:700;color:#1e3a8a;'>📐 ExamShift</div>
      <div style='color:#64748b;font-size:0.82rem;'>Distribution shift in ENEM microdata</div>
    </div>
    """,
    unsafe_allow_html=True,
)
profiles = available_profiles()
default_profile = "research" if "research" in profiles else profiles[0]
profile = st.sidebar.selectbox(
    "Artifact profile", profiles, index=profiles.index(default_profile)
)
artifacts = profile_artifacts(profile)
summary = artifacts["summary"]

nav_options = [
    "Overview",
    "Dataset Explorer",
    "Model Comparison",
    "Distribution Shift",
    "Regional Analysis",
    "Socioeconomic Analysis",
    "EARF Laboratory",
    "Statistical Validation",
    "Research Report",
]
section = st.sidebar.radio("Section", nav_options)

st.sidebar.markdown("---")
if summary:
    st.sidebar.caption(
        f"Config `{summary.get('config_fingerprint', '—')}`  \n"
        f"Data: `{summary.get('data_source', '—')}`  \n"
        f"Generated: `{summary.get('generated_at_utc', '—')}`"
    )
st.sidebar.caption(
    "Target: `NU_NOTA_MT` (Mathematics).  \n"
    "No candidate identifiers are displayed.  \n"
    "Results are observational, not causal."
)


# ----------------------------------------------------------------------
# Overview
# ----------------------------------------------------------------------
if section == "Overview":
    st.markdown(
        """
        <div class="paper-header">
          <div class="paper-title">Robustness and subgroup performance of machine-learning models on Brazilian ENEM microdata</div>
          <div class="paper-subtitle">Temporal, geographic, and socioeconomic distribution shift in a national high-school assessment</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        ### Research question
        > Can models trained on historical educational data maintain predictive accuracy,
        > calibration, and subgroup robustness when deployed across different years,
        > regions, and socioeconomic populations?

        The task is to predict a candidate's **Mathematics score** from information
        available before the exam. Scores from other tests, answer strings, answer keys,
        and booklet codes are excluded from the primary predictor set.
        """
    )
    if not summary:
        missing_artifact(
            f"No summary artifact for profile `{profile}`.",
            f"python scripts/run_experiments.py --profile {profile} --experiment all",
        )
    else:
        st.markdown("### Hypothesis status")
        hypotheses = summary.get("hypotheses", {})
        labels = {
            "H1_temporal_degradation": "H1 — temporal degradation",
            "H2_subgroup_disparity": "H2 — subgroup disparity",
            "H3_model_divergence": "H3 — model divergence",
            "H4_earf": "H4 — EARF composite",
        }
        rows = []
        for key, label in labels.items():
            info = hypotheses.get(key, {})
            rows.append(
                {
                    "Hypothesis": label,
                    "Status": info.get("status", "not_tested"),
                    "Evidence": json.dumps(
                        {k: v for k, v in info.items() if k not in {"status", "note"}},
                        ensure_ascii=False,
                    )[:220],
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption(
            "Statuses are assigned mechanically from the saved artifacts. "
            "'Observed' means the pre-specified description was observed in this run; "
            "it is not a causal claim or a confirmatory hypothesis test."
        )

        st.markdown("### Data scope")
        datasets = summary.get("datasets", {})
        if datasets:
            data_rows = []
            for year, info in sorted(datasets.items()):
                data_rows.append(
                    {
                        "Year": year,
                        "Rows (sample)": info.get("rows"),
                        "Math mean": info.get("target_mean"),
                        "Math std": info.get("target_std"),
                    }
                )
            st.dataframe(pd.DataFrame(data_rows), width="stretch", hide_index=True)
        st.info(
            "2019 is absent from the local collection. 2024 and 2025 are released as "
            "separate PARTICIPANTES and RESULTADOS files with no valid individual key; "
            "they are used only for aggregate analyses."
        )

        st.markdown("### Artifact status")
        artifact_rows = [
            {"Artifact": name, "Available": "yes" if value is not None else "no"}
            for name, value in artifacts.items()
        ]
        st.dataframe(pd.DataFrame(artifact_rows), width="stretch", hide_index=True)


# ----------------------------------------------------------------------
# Dataset Explorer
# ----------------------------------------------------------------------
elif section == "Dataset Explorer":
    st.header("Dataset Explorer")
    st.caption("Real harmonized ENEM extracts. No identifiers are shown in tables.")
    candidate_years = sorted(
        int(path.stem.split("_")[1])
        for path in PROCESSED.glob(f"enem_*_{profile}.parquet")
        if len(path.stem.split("_")) >= 3
    )
    if not candidate_years:
        missing_artifact(
            "No processed Parquet extracts found.",
            f"python scripts/run_experiments.py --profile {profile} --experiment a",
        )
    else:
        year = st.selectbox("Cohort year", candidate_years, index=len(candidate_years) - 1)
        frame = load_parquet(str(PROCESSED / f"enem_{year}_{profile}.parquet"))
        if frame.empty:
            st.warning("Extract is empty or unreadable.")
        else:
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Candidates in extract", f"{len(frame):,}")
            col2.metric("Math mean", fmt(frame["NU_NOTA_MT"].mean(), 1))
            col3.metric("Math std", fmt(frame["NU_NOTA_MT"].std(), 1))
            col4.metric("Income groups", frame["INCOME_TIER"].nunique())
            c1, c2 = st.columns(2)
            with c1:
                fig = px.histogram(
                    frame, x="NU_NOTA_MT", color="INCOME_TIER",
                    nbins=50, barmode="overlay", opacity=0.65,
                    title=f"Mathematics score by income tier ({year})",
                    color_discrete_map={"Low": "#dc2626", "Medium": "#d97706", "High": "#059669"},
                )
                fig.update_layout(template="plotly_white", legend_title="Income tier")
                st.plotly_chart(fig, width="stretch")
            with c2:
                fig = px.box(
                    frame, x="NO_REGIAO", y="NU_NOTA_MT", color="NO_REGIAO",
                    title=f"Mathematics score by macroregion ({year})",
                )
                fig.update_layout(template="plotly_white", showlegend=False)
                st.plotly_chart(fig, width="stretch")

            st.markdown("#### Missingness")
            missing = frame.isna().mean().sort_values(ascending=False)
            missing = missing[missing > 0].head(20)
            if len(missing):
                fig = px.bar(
                    x=missing.values, y=missing.index, orientation="h",
                    labels={"x": "missing fraction", "y": "feature"},
                    title="Features with missing values",
                )
                fig.update_layout(template="plotly_white", yaxis={"autorange": "reversed"})
                st.plotly_chart(fig, width="stretch")
            else:
                st.success("No missing values in the displayed extract.")

            quality_path = PROCESSED / f"quality_{year}_{profile}.json"
            quality = load_json(str(quality_path))
            if quality:
                with st.expander("Data quality report"):
                    st.json(quality)

            st.markdown("#### Pre-exam feature preview")
            preview_columns = [
                column for column in [
                    "NU_ANO", "NO_REGIAO", "INCOME_TIER", "PARENTAL_EDU_TIER",
                    "NO_ESCOLA", "NO_DEPENDENCIA_ESC", "NO_LOCALIZACAO_ESC",
                    "Q025", "NU_NOTA_MT",
                ] if column in frame.columns
            ]
            st.dataframe(frame[preview_columns].head(20), width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("2024 and 2025 aggregate-only editions")
    aggregate_editions = []
    for year in (2024, 2025):
        aggregate = load_json(str(PROCESSED / f"aggregate_{year}_summary.json"))
        if aggregate:
            aggregate_editions.append((year, aggregate))
    if not aggregate_editions:
        st.info("No aggregate summaries available.")
    else:
        selected = st.selectbox("Aggregate edition", [year for year, _ in aggregate_editions])
        aggregate = next(item for year, item in aggregate_editions if year == selected)
        st.warning(
            "PARTICIPANTES and RESULTADOS cannot be linked at the individual level. "
            "The values below are marginal distributions only."
        )
        summary_table = pd.DataFrame(
            [
                {"Metric": key, "Value": value}
                for key, value in aggregate.get("result_summary", {}).get("NU_NOTA_MT", {}).items()
            ]
        )
        st.dataframe(summary_table, width="stretch", hide_index=True)
        marginals = aggregate.get("participant_marginals", {}).get("Q006", {})
        if marginals:
            marginal_df = pd.DataFrame(
                {"Q006": list(marginals.keys()), "count": list(marginals.values())}
            ).sort_values("Q006")
            fig = px.bar(
                marginal_df, x="Q006", y="count",
                title=f"Household-income bracket counts ({selected} participants)",
            )
            fig.update_layout(template="plotly_white")
            st.plotly_chart(fig, width="stretch")


# ----------------------------------------------------------------------
# Model Comparison
# ----------------------------------------------------------------------
elif section == "Model Comparison":
    st.header("Temporal Model Comparison")
    temporal = artifacts["temporal"]
    if not temporal:
        missing_artifact(
            "Temporal report not found.",
            f"python scripts/run_experiments.py --profile {profile} --experiment a",
        )
    else:
        selected_protocols = st.multiselect(
            "Protocols", list(temporal["protocols"].keys()), default=list(temporal["protocols"].keys())
        )
        rows = []
        for protocol_name in selected_protocols:
            protocol = temporal["protocols"][protocol_name]
            for model_name, model_result in protocol["models"].items():
                rows.append(
                    {
                        "Protocol": protocol_name,
                        "Test year": protocol["test_year"],
                        "Model": model_name,
                        "Test MAE": model_result["aggregate"].get("mae_mean"),
                        "MAE seed sd": model_result["aggregate"].get("mae_std"),
                        "R²": model_result["test_metrics"].get("r2"),
                        "RPD vs source cal.": model_result["rpd"],
                        "Worst income MAE": model_result["subgroups"]
                        .get("INCOME_TIER", {})
                        .get("worst_group_mae"),
                        "PICP (90%)": model_result["conformal"]["marginal"]["overall_picp"],
                    }
                )
        metrics_df = pd.DataFrame(rows)
        st.dataframe(metrics_df, width="stretch", hide_index=True)
        if not metrics_df.empty:
            fig = px.bar(
                metrics_df, x="Model", y="Test MAE", color="Protocol", barmode="group",
                title="Forward temporal generalization by model and protocol",
            )
            fig.update_layout(template="plotly_white", xaxis_tickangle=-30)
            st.plotly_chart(fig, width="stretch")
            fig = px.line(
                metrics_df, x="Test year", y="RPD vs source cal.", color="Model", markers=True,
                title="Relative performance degradation (RPD) relative to held-out source calibration",
            )
            fig.add_hline(y=0, line_dash="dot", line_color="#64748b")
            fig.update_layout(template="plotly_white")
            st.plotly_chart(fig, width="stretch")

        with st.expander("Tuning and source-calibration details"):
            for protocol_name in selected_protocols:
                protocol = temporal["protocols"][protocol_name]
                st.markdown(f"**{protocol_name}** — train {protocol['train_years']} → test {protocol['test_year']}")
                tuning_rows = []
                for model_name, model_result in protocol["models"].items():
                    tuning = model_result.get("tuning", {})
                    tuning_rows.append(
                        {
                            "Model": model_name,
                            "Best params": json.dumps(tuning.get("best_params", {})),
                            "Best validation MAE": tuning.get("best_val_mae"),
                            "Source calibration MAE": model_result["source_calibration_metrics"].get("mae"),
                            "Generalization gap": model_result.get("generalization_gap"),
                        }
                    )
                st.dataframe(pd.DataFrame(tuning_rows), width="stretch", hide_index=True)


# ----------------------------------------------------------------------
# Distribution Shift
# ----------------------------------------------------------------------
elif section == "Distribution Shift":
    st.header("Distribution Shift Explorer")
    shift = artifacts["shift"]
    if not shift:
        missing_artifact(
            "Shift report not found.",
            f"python scripts/run_experiments.py --profile {profile} --experiment shift",
        )
    else:
        pair_names = list(shift["pairs"].keys())
        pair_name = st.selectbox("Source → target", pair_names, index=min(3, len(pair_names) - 1))
        pair = shift["pairs"][pair_name]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mean PSI", fmt(pair.get("mean_psi")))
        c2.metric("Max PSI", fmt(pair.get("max_psi")))
        c3.metric("MMD (RBF)", fmt(pair.get("mmd_rbf"), 5))
        c4.metric("Domain-classifier AUC", fmt(pair.get("domain_auc", {}).get("auc")))
        if pair.get("target_shift"):
            target = pair["target_shift"]
            st.markdown(
                f"**Target shift:** source mean {fmt(target['source_mean'])}, "
                f"target mean {fmt(target['target_mean'])}, "
                f"standardized difference {fmt(target['standardized_mean_difference'])}, "
                f"Wasserstein {fmt(target['wasserstein_distance'])}."
            )
        features = pd.DataFrame(pair.get("features", []))
        if not features.empty:
            fig = px.bar(
                features.head(15), x="psi", y="feature", orientation="h", color="severity",
                color_discrete_map={"Negligible": "#059669", "Moderate": "#d97706", "Significant": "#dc2626"},
                title=f"Largest feature shifts: {pair_name}",
            )
            fig.update_layout(template="plotly_white", yaxis={"autorange": "reversed"})
            st.plotly_chart(fig, width="stretch")
            st.dataframe(features, width="stretch", hide_index=True)
        st.caption(
            "PSI thresholds are descriptive conventions (0.10, 0.25). "
            "Categorical features use chi-square p-values; numeric features use KS p-values."
        )


# ----------------------------------------------------------------------
# Regional Analysis
# ----------------------------------------------------------------------
elif section == "Regional Analysis":
    st.header("Geographic Generalization (Leave-One-Region-Out)")
    geographic = artifacts["geographic"]
    if not geographic:
        missing_artifact(
            "Geographic report not found.",
            f"python scripts/run_experiments.py --profile {profile} --experiment b",
        )
    else:
        st.caption(
            f"Benchmark year {geographic['benchmark_year']}. Region identifiers "
            f"excluded from predictors: {geographic.get('exclude_features', [])}."
        )
        rows = []
        for region, fold in geographic["folds"].items():
            for model, result in fold["models"].items():
                rows.append(
                    {
                        "Held-out region": region,
                        "Model": model,
                        "n test": fold["n_test"],
                        "MAE": result["test_metrics"]["mae"],
                        "RMSE": result["test_metrics"]["rmse"],
                        "R²": result["test_metrics"]["r2"],
                        "RPD vs cal.": result["rpd"],
                        "Worst income MAE": result["subgroups"]
                        .get("INCOME_TIER", {})
                        .get("worst_group_mae"),
                        "PICP (90%)": result["conformal"]["marginal"]["overall_picp"],
                    }
                )
        region_df = pd.DataFrame(rows)
        st.dataframe(region_df, width="stretch", hide_index=True)
        if not region_df.empty:
            fig = px.bar(
                region_df, x="Held-out region", y="MAE", color="Model", barmode="group",
                title="Leave-one-region-out error transfer",
            )
            fig.update_layout(template="plotly_white")
            st.plotly_chart(fig, width="stretch")

        summary_data = geographic.get("summary", {}).get("per_model", {})
        if summary_data:
            st.markdown("#### Regional error variability")
            summary_df = pd.DataFrame(
                [
                    {
                        "Model": model,
                        "Mean MAE": info["mean_mae"],
                        "Between-region SD": info["std_mae"],
                        "Worst region": info["worst_region"],
                        "Worst MAE": info["worst_mae"],
                        "Best region": info["best_region"],
                        "Best MAE": info["best_mae"],
                    }
                    for model, info in summary_data.items()
                ]
            )
            st.dataframe(summary_df, width="stretch", hide_index=True)

        st.markdown("#### Per-state error (held-out fold)")
        uf_rows = []
        for region, fold in geographic["folds"].items():
            for model, result in fold["models"].items():
                for uf, metrics in result.get("per_uf", {}).items():
                    uf_rows.append(
                        {"Region": region, "UF": uf, "Model": model, "MAE": metrics["mae"], "n": metrics["n"]}
                    )
        uf_df = pd.DataFrame(uf_rows)
        if not uf_df.empty:
            selected_model = st.selectbox("Model", sorted(uf_df["Model"].unique()))
            display = uf_df[uf_df["Model"] == selected_model]
            fig = px.bar(
                display, x="UF", y="MAE", color="Region",
                title=f"Per-state MAE for {selected_model} (out-of-region evaluation)",
            )
            fig.update_layout(template="plotly_white")
            st.plotly_chart(fig, width="stretch")
            st.dataframe(display, width="stretch", hide_index=True)


# ----------------------------------------------------------------------
# Socioeconomic Analysis
# ----------------------------------------------------------------------
elif section == "Socioeconomic Analysis":
    st.header("Socioeconomic and Intersectional Analysis")
    socioeconomic = artifacts["socioeconomic"]
    if not socioeconomic:
        missing_artifact(
            "Socioeconomic report not found.",
            f"python scripts/run_experiments.py --profile {profile} --experiment c",
        )
    else:
        model_names = list(socioeconomic["models"].keys())
        model_name = st.selectbox("Model", model_names)
        model_result = socioeconomic["models"][model_name]
        st.caption(
            f"Benchmark year {socioeconomic['benchmark_year']}, source protocol "
            f"{socioeconomic['temporal_protocol']}. Minimum group size "
            f"{socioeconomic['min_group_size']}."
        )
        grouping = st.selectbox(
            "Grouping", list(model_result["groups"].keys()), index=0
        )
        group = model_result["groups"][grouping]
        table = pd.DataFrame(
            [
                {
                    "Group": key,
                    "n": group["group_counts"].get(key),
                    "MAE": value,
                    "RMSE": group["per_group_rmse"].get(key),
                    "R²": group["per_group_r2"].get(key),
                    "Group-mean baseline MAE": group.get("difficulty", {})
                    .get("per_group", {})
                    .get(key, {})
                    .get("group_mean_baseline_mae"),
                    "Excess MAE over baseline": group.get("difficulty", {})
                    .get("per_group", {})
                    .get(key, {})
                    .get("excess_mae"),
                }
                for key, value in group["per_group_mae"].items()
            ]
        )
        st.dataframe(table, width="stretch", hide_index=True)
        st.markdown(
            f"**Worst group:** {group.get('worst_group')} — MAE {fmt(group.get('worst_group_mae'))}; "
            f"**disparity ratio:** {fmt(group.get('disparity_ratio'))}; "
            f"**Kruskal–Wallis p:** {fmt(group.get('kruskal_wallis', {}).get('p_value'), 4)}."
        )
        if not table.empty:
            fig = px.bar(
                table, x="Group", y="MAE", color="Group",
                title=f"{model_name}: MAE by {grouping}",
            )
            fig.add_hline(
                y=model_result["overall"]["mae"], line_dash="dot",
                annotation_text="overall MAE", line_color="#475569",
            )
            fig.update_layout(template="plotly_white", showlegend=False, xaxis_tickangle=-30)
            st.plotly_chart(fig, width="stretch")

        st.markdown("#### Intersectional groups")
        intersection_names = list(model_result.get("intersections", {}).keys())
        if intersection_names:
            intersection_name = st.selectbox("Intersection", intersection_names)
            intersection = model_result["intersections"][intersection_name]
            inter_table = pd.DataFrame(
                [
                    {"Group": key, "n": intersection["group_counts"].get(key), "MAE": value}
                    for key, value in intersection["per_group_mae"].items()
                ]
            )
            st.dataframe(inter_table, width="stretch", hide_index=True)
            st.caption(
                f"Worst group: {intersection.get('worst_group')} "
                f"(MAE {fmt(intersection.get('worst_group_mae'))})."
            )
        else:
            st.info("No intersectional group had enough observations.")

        st.markdown("#### Conformal coverage by group")
        coverage = model_result.get("conformal_coverage", {})
        if coverage:
            coverage_group = st.selectbox("Coverage grouping", list(coverage.keys()))
            coverage_data = coverage[coverage_group]
            coverage_table = pd.DataFrame(
                [
                    {
                        "Group": key,
                        "n": value["n"],
                        "PICP": value["picp"],
                        "MPIW": value["mpiw"],
                        "Coverage error": value["coverage_error"],
                    }
                    for key, value in coverage_data["subgroup_metrics"].items()
                ]
            )
            st.dataframe(coverage_table, width="stretch", hide_index=True)
            st.caption(
                "Nominal coverage is 90%. Empirical coverage on a future year is not "
                "a finite-sample guarantee because temporal exchangeability fails."
            )


# ----------------------------------------------------------------------
# EARF Laboratory
# ----------------------------------------------------------------------
elif section == "EARF Laboratory":
    st.header("EARF Laboratory and Ablation")
    earf = artifacts["earf"]
    if not earf:
        missing_artifact(
            "EARF report not found.",
            f"python scripts/run_experiments.py --profile {profile} --experiment d",
        )
    else:
        st.markdown(
            """
            **ExamShift Adaptive Robustness Framework (EARF)** is an experimental composite of
            covariate-shift density weighting, Group-DRO, a subgroup-variance penalty, and
            group-aware conformal calibration. The ablation asks which components change
            accuracy and subgroup error. It is not presented as a novel algorithm merely
            because the components are combined.

            `source_only` conditions never see target covariates. `transductive` conditions
            use unlabeled target covariates for density weights; target labels are never used.
            """
        )
        condition_rows = []
        for name, condition in earf["conditions"].items():
            condition_rows.append(
                {
                    "Condition": name,
                    "Mode": condition["mode"],
                    "Target access": condition["target_access"],
                    "Conformal": condition["conformal_mode"],
                    "MAE": condition["mae_mean"],
                    "MAE seed sd": condition["mae_std"],
                    "R²": condition["r2_mean"],
                    "Worst-group MAE": condition["worst_group_mae_mean"],
                    "Disparity ratio": condition["disparity_ratio_mean"],
                    "PICP (90%)": condition["picp_mean"],
                    "MPIW": condition["mpiw_mean"],
                }
            )
        condition_df = pd.DataFrame(condition_rows)
        st.dataframe(condition_df, width="stretch", hide_index=True)
        fig = px.bar(
            condition_df, x="Condition", y="Worst-group MAE", color="Condition",
            title="Ablation: worst-group MAE by condition",
        )
        fig.update_layout(template="plotly_white", showlegend=False, xaxis_tickangle=-30)
        st.plotly_chart(fig, width="stretch")

        baseline_comparison = earf.get("baseline_comparison", {})
        if baseline_comparison:
            st.markdown("#### Temporal baselines on the same target year")
            baseline_rows = [
                {"Model": model, **values} for model, values in baseline_comparison.items()
            ]
            st.dataframe(pd.DataFrame(baseline_rows), width="stretch", hide_index=True)

        comparisons = pd.DataFrame(earf.get("comparisons", []))
        if not comparisons.empty:
            st.markdown("#### Paired comparisons against ERM")
            st.dataframe(comparisons, width="stretch", hide_index=True)
            st.caption(
                "Negative `difference` means the condition has lower MAE than ERM. "
                "Confidence intervals use a cluster bootstrap by state."
            )
        else:
            st.info("No paired comparisons were generated.")

        with st.expander("Group weights and training histories"):
            for name, condition in earf["conditions"].items():
                st.markdown(
                    f"**{name}** — mean group weights: `{json.dumps(condition['group_weights_mean'])}`"
                )
                histories = []
                for run in condition["runs"]:
                    for entry in run.get("training_history", []):
                        histories.append({"seed": run["seed"], **entry})
                if histories:
                    history_df = pd.DataFrame(histories)
                    fig = px.line(
                        history_df, x="epoch", y="val_mae", color="seed",
                        title=f"{name}: source-validation MAE",
                    )
                    fig.update_layout(template="plotly_white")
                    st.plotly_chart(fig, width="stretch")

        st.warning(
            "The full/transductive conditions are not uniformly better. Report the "
            "observed direction, the confidence interval, and the failed conditions; "
            "do not select a winner using the target-year labels."
        )


# ----------------------------------------------------------------------
# Statistical Validation
# ----------------------------------------------------------------------
elif section == "Statistical Validation":
    st.header("Statistical Validation")
    temporal = artifacts["temporal"]
    if not temporal:
        missing_artifact(
            "Temporal report not found.",
            f"python scripts/run_experiments.py --profile {profile} --experiment a",
        )
    else:
        ci_rows = []
        for protocol_name, protocol in temporal["protocols"].items():
            for model_name, model_result in protocol["models"].items():
                ci = model_result.get("test_mae_ci")
                if ci:
                    ci_rows.append(
                        {
                            "Protocol": protocol_name,
                            "Model": model_name,
                            "MAE": ci[0],
                            "95% lower": ci[1],
                            "95% upper": ci[2],
                            "CI width": round(ci[2] - ci[1], 3),
                        }
                    )
        ci_df = pd.DataFrame(ci_rows)
        st.markdown("#### Cluster-bootstrap confidence intervals for test MAE")
        st.dataframe(ci_df, width="stretch", hide_index=True)

        st.markdown("#### Pairwise tests with Holm correction")
        test_rows = []
        for protocol_name, protocol in temporal["protocols"].items():
            for comparison in protocol.get("statistical_tests", []):
                test_rows.append({"Protocol": protocol_name, **comparison})
        test_df = pd.DataFrame(test_rows)
        if not test_df.empty:
            st.dataframe(test_df, width="stretch", hide_index=True)
            st.caption(
                "Wilcoxon signed-rank tests compare paired absolute errors on the same "
                "test rows. Holm correction controls the family-wise error rate within "
                "each protocol. Statistical significance is not practical significance."
            )
        else:
            st.info("No pairwise tests available.")

        st.markdown("#### Conformal coverage")
        coverage_rows = []
        for protocol_name, protocol in temporal["protocols"].items():
            for model_name, model_result in protocol["models"].items():
                marginal = model_result["conformal"]["marginal"]
                group = model_result["conformal"]["group_conditional"]
                coverage_rows.append(
                    {
                        "Protocol": protocol_name,
                        "Model": model_name,
                        "Marginal PICP": marginal["overall_picp"],
                        "Marginal MPIW": marginal["overall_mpiw"],
                        "Worst-group coverage error": group.get("worst_subgroup_coverage_disparity"),
                    }
                )
        st.dataframe(pd.DataFrame(coverage_rows), width="stretch", hide_index=True)


# ----------------------------------------------------------------------
# Research Report
# ----------------------------------------------------------------------
elif section == "Research Report":
    st.header("Research Report Synthesis")
    if not summary:
        missing_artifact(
            "Summary artifact not found.",
            f"python scripts/run_experiments.py --profile {profile} --experiment summary",
        )
    else:
        st.markdown(
            f"""
            ### Scope
            This report summarizes the `{profile}` profile run. It uses real ENEM
            editions 2018 and 2020–2023 for individual-level modelling, and 2024–2025
            only for aggregate score/marginal analyses. The local collection does not
            include 2019. The 2024/2025 PARTICIPANTES and RESULTADOS files are not
            linkable at the individual level.

            ### What was measured
            - Primary target: Mathematics score (`NU_NOTA_MT`).
            - Predictors: pre-exam demographic, school-context, and socioeconomic
              questionnaire fields only.
            - Temporal protocols: expanding-window forward evaluation.
            - Geographic protocol: leave-one-macroregion-out.
            - Socioeconomic protocol: income, parental education, school type,
              dependency, location, and selected intersections.
            - Uncertainty: split conformal intervals calibrated on source data.
            - EARF: component ablation under source-only and transductive-unlabeled access.
            """
        )
        hypotheses = summary.get("hypotheses", {})
        for key, info in hypotheses.items():
            st.markdown(f"**{key.replace('_', ' ')}** — {status_badge(info.get('status'))}")
            st.json(info)
        st.markdown("### Limitations")
        for limitation in summary.get("limitations", []):
            st.markdown(f"- {limitation}")
        st.markdown("### Next steps")
        st.markdown(
            """
            1. Obtain the 2019 edition and re-run the expanding-window protocol.
            2. Ask INEP for a legally linkable 2024/2025 release or use only aggregate
               ecological analyses.
            3. Pre-register the primary metric and subgroup definitions before the next
               confirmatory run.
            4. Repeat the study on a second national assessment to test external validity.
            5. If a genuinely novel method is proposed, compare it against Group-DRO,
               importance weighting, and conformal baselines under the same access protocol.
            """
        )
        st.caption(
            "This dashboard does not report causal effects of socioeconomic variables. "
            "All subgroup results are descriptive associations under distribution shift."
        )

st.markdown("---")
st.caption(
    "ExamShift · open-source research software · no commercial services · "
    "raw microdata are not redistributed."
)
