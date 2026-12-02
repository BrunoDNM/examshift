#!/usr/bin/env python3
"""Generate EXPERIMENT_LOG.md from actual saved artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def load(name: str, profile: str) -> Dict[str, Any] | None:
    path = ROOT / "reports" / name.format(profile=profile)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def md(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No data._"
    try:
        return df.to_markdown(index=False)
    except Exception:
        return "```\n" + df.to_string(index=False) + "\n```"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="research")
    args = parser.parse_args()
    profile = args.profile
    summary = load("summary_{profile}.json", profile) or {}
    temporal = load("experiment_a_temporal_{profile}.json", profile) or {}
    geographic = load("experiment_b_geographical_{profile}.json", profile) or {}
    socioeconomic = load("experiment_c_socioeconomic_{profile}.json", profile) or {}
    earf = load("experiment_d_earf_ablation_{profile}.json", profile) or {}
    shift = load("shift_analysis_{profile}.json", profile) or {}
    aggregate = load("aggregate_shift_{profile}.json", profile) or {}

    lines: List[str] = []
    lines.append("# Experiment Execution Log — ExamShift\n")
    lines.append(
        "This file is generated from the actual JSON artifacts by "
        "`scripts/build_experiment_log.py`. It contains no simulated values.\n"
    )
    lines.append("## 1. Environment and configuration\n")
    env = summary.get("environment", {})
    lines.append(f"- **Profile:** `{profile}`")
    lines.append(f"- **Config fingerprint:** `{summary.get('config_fingerprint', '—')}`")
    lines.append(f"- **Data source:** `{summary.get('data_source', '—')}`")
    lines.append(f"- **Generated at (UTC):** `{summary.get('generated_at_utc', '—')}`")
    lines.append(f"- **Python:** `{env.get('python', '—').splitlines()[0]}`")
    lines.append(f"- **Platform:** `{env.get('platform', '—')}`")
    lines.append(f"- **CPU count:** `{env.get('cpu_count', '—')}`")
    lines.append(f"- **Git commit:** `{env.get('git_commit', '—')}`")
    packages = env.get("packages", {})
    if packages:
        lines.append("- **Packages:** " + ", ".join(f"`{key}={value}`" for key, value in sorted(packages.items())))
    lines.append("")

    lines.append("## 2. Dataset extent\n")
    dataset_rows = []
    for year, info in sorted(summary.get("datasets", {}).items()):
        dataset_rows.append(
            {
                "Year": year,
                "Rows": info.get("rows"),
                "Math mean": info.get("target_mean"),
                "Math std": info.get("target_std"),
            }
        )
    lines.append(md(pd.DataFrame(dataset_rows)))
    lines.append("")

    lines.append("## 3. Experiment A — temporal generalization\n")
    rows = []
    for protocol_name, protocol in temporal.get("protocols", {}).items():
        for model_name, model in protocol.get("models", {}).items():
            rows.append(
                {
                    "Protocol": protocol_name,
                    "Test year": protocol.get("test_year"),
                    "Model": model_name,
                    "Test MAE": model.get("aggregate", {}).get("mae_mean"),
                    "MAE SD": model.get("aggregate", {}).get("mae_std"),
                    "R2": model.get("test_metrics", {}).get("r2"),
                    "RPD": model.get("rpd"),
                    "Worst income MAE": model.get("subgroups", {})
                    .get("INCOME_TIER", {})
                    .get("worst_group_mae"),
                    "PICP90": model.get("conformal", {})
                    .get("marginal", {})
                    .get("overall_picp"),
                }
            )
    lines.append(md(pd.DataFrame(rows)))
    lines.append("")
    if temporal.get("summary"):
        temporal_summary = temporal["summary"]
        lines.append(
            "- Mean RPD: "
            f"`{temporal_summary.get('mean_rpd')}`; positive fraction: "
            f"`{temporal_summary.get('positive_rpd_fraction')}`; "
            f"range: `{temporal_summary.get('min_rpd')}` to "
            f"`{temporal_summary.get('max_rpd')}`."
        )
        between = temporal_summary.get("between_model_rpd_range_by_protocol")
        if between is None:
            grouped = {}
            for row in temporal_summary.get("rows", []):
                if row.get("rpd") is not None:
                    grouped.setdefault(row["protocol"], []).append(float(row["rpd"]))
            between = {
                protocol: round(max(values) - min(values), 4)
                for protocol, values in grouped.items()
                if values
            }
        lines.append(
            "- Between-model RPD range by protocol: "
            f"`{between}`."
        )
    lines.append("")

    lines.append("## 4. Experiment B — geographic leave-one-region-out\n")
    rows = []
    for region, fold in geographic.get("folds", {}).items():
        for model_name, model in fold.get("models", {}).items():
            rows.append(
                {
                    "Held-out region": region,
                    "Model": model_name,
                    "n test": fold.get("n_test"),
                    "MAE": model.get("test_metrics", {}).get("mae"),
                    "R2": model.get("test_metrics", {}).get("r2"),
                    "PICP90": model.get("conformal", {}).get("marginal", {}).get("overall_picp"),
                }
            )
    lines.append(md(pd.DataFrame(rows)))
    lines.append("")

    lines.append("## 5. Experiment C — socioeconomic analysis\n")
    rows = []
    for model_name, model in socioeconomic.get("models", {}).items():
        for grouping, result in model.get("groups", {}).items():
            rows.append(
                {
                    "Model": model_name,
                    "Grouping": grouping,
                    "Worst group": result.get("worst_group"),
                    "Worst-group MAE": result.get("worst_group_mae"),
                    "Disparity ratio": result.get("disparity_ratio"),
                    "KW p": result.get("kruskal_wallis", {}).get("p_value"),
                }
            )
    lines.append(md(pd.DataFrame(rows)))
    lines.append("")

    lines.append("## 6. Experiment D — EARF ablation\n")
    rows = []
    for name, condition in earf.get("conditions", {}).items():
        rows.append(
            {
                "Condition": name,
                "Access": condition.get("target_access"),
                "Conformal": condition.get("conformal_mode"),
                "MAE": condition.get("mae_mean"),
                "MAE SD": condition.get("mae_std"),
                "R2": condition.get("r2_mean"),
                "Worst-group MAE": condition.get("worst_group_mae_mean"),
                "PICP90": condition.get("picp_mean"),
                "MPIW": condition.get("mpiw_mean"),
            }
        )
    lines.append(md(pd.DataFrame(rows)))
    lines.append("")
    if earf.get("summary"):
        earf_summary = earf["summary"]
        lines.append(
            "- Worst-group MAE deltas vs ERM: "
            f"`{earf_summary.get('delta_worst_group_mae')}`."
        )
        lines.append(
            "- Full-transductive seed deltas: "
            f"`{earf_summary.get('full_seed_worst_group_deltas')}`; "
            f"all negative: `{earf_summary.get('full_seed_deltas_all_negative')}`."
        )
    lines.append("")

    lines.append("## 7. Distribution shift\n")
    rows = []
    for pair, result in shift.get("pairs", {}).items():
        rows.append(
            {
                "Pair": pair,
                "Mean PSI": result.get("mean_psi"),
                "Max PSI": result.get("max_psi"),
                "MMD": result.get("mmd_rbf"),
                "Domain AUC": result.get("domain_auc", {}).get("auc"),
                "Target standardized shift": result.get("target_shift", {}).get(
                    "standardized_mean_difference"
                ),
            }
        )
    lines.append(md(pd.DataFrame(rows)))
    lines.append("")

    lines.append("## 8. 2024/2025 aggregate analysis\n")
    if aggregate:
        lines.append("```json\n" + json.dumps(aggregate.get("comparison", {}), indent=2) + "\n```")
    else:
        lines.append("_Not available._")
    lines.append("")

    lines.append("## 9. Hypothesis statuses (as stored)\n")
    for key, info in summary.get("hypotheses", {}).items():
        lines.append(f"### {key}\n")
        lines.append(f"- Status: **{info.get('status')}**")
        for metric, value in info.items():
            if metric in {"status", "note"}:
                continue
            lines.append(f"- {metric}: `{value}`")
        if info.get("note"):
            lines.append(f"- Note: {info['note']}")
        lines.append("")

    lines.append("## 10. Limitations recorded with the run\n")
    for limitation in summary.get("limitations", []):
        lines.append(f"- {limitation}")
    lines.append("")
    lines.append("## 11. Verification\n")
    lines.append("Run `python scripts/verify_reports.py --profile " + profile + "`.")
    lines.append("")

    output = ROOT / "EXPERIMENT_LOG.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
