#!/usr/bin/env python3
"""Generate Markdown summary tables from saved experiment artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def load(name: str, profile: str):
    path = ROOT / "reports" / name.format(profile=profile)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def markdown(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="research")
    args = parser.parse_args()
    profile = args.profile
    out_dir = ROOT / "reports" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    temporal = load("experiment_a_temporal_{profile}.json", profile)
    if temporal:
        rows = []
        for protocol_name, protocol in temporal["protocols"].items():
            for model_name, model in protocol["models"].items():
                rows.append(
                    {
                        "Protocol": protocol_name,
                        "Test year": protocol["test_year"],
                        "Model": model_name,
                        "Test MAE": model["aggregate"].get("mae_mean"),
                        "MAE SD": model["aggregate"].get("mae_std"),
                        "R2": model["test_metrics"].get("r2"),
                        "RPD": model["rpd"],
                        "Worst income MAE": model["subgroups"].get("INCOME_TIER", {}).get("worst_group_mae"),
                        "PICP90": model["conformal"]["marginal"].get("overall_picp"),
                    }
                )
        frame = pd.DataFrame(rows)
        (out_dir / f"temporal_{profile}.md").write_text(markdown(frame), encoding="utf-8")
        print(f"Wrote temporal table with {len(frame)} rows")

    geographic = load("experiment_b_geographical_{profile}.json", profile)
    if geographic:
        rows = []
        for region, fold in geographic["folds"].items():
            for model_name, model in fold["models"].items():
                rows.append(
                    {
                        "Held-out region": region,
                        "Model": model_name,
                        "n": fold["n_test"],
                        "MAE": model["test_metrics"].get("mae"),
                        "R2": model["test_metrics"].get("r2"),
                        "PICP90": model["conformal"]["marginal"].get("overall_picp"),
                    }
                )
        frame = pd.DataFrame(rows)
        (out_dir / f"geographic_{profile}.md").write_text(markdown(frame), encoding="utf-8")
        print(f"Wrote geographic table with {len(frame)} rows")

    socioeconomic = load("experiment_c_socioeconomic_{profile}.json", profile)
    if socioeconomic:
        rows = []
        for model_name, model in socioeconomic["models"].items():
            for grouping, result in model["groups"].items():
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
        frame = pd.DataFrame(rows)
        (out_dir / f"socioeconomic_{profile}.md").write_text(markdown(frame), encoding="utf-8")
        print(f"Wrote socioeconomic table with {len(frame)} rows")

    earf = load("experiment_d_earf_ablation_{profile}.json", profile)
    if earf:
        rows = []
        for name, condition in earf["conditions"].items():
            rows.append(
                {
                    "Condition": name,
                    "Access": condition["target_access"],
                    "Conformal": condition["conformal_mode"],
                    "MAE": condition["mae_mean"],
                    "MAE SD": condition["mae_std"],
                    "R2": condition["r2_mean"],
                    "Worst-group MAE": condition["worst_group_mae_mean"],
                    "PICP90": condition["picp_mean"],
                    "MPIW": condition["mpiw_mean"],
                }
            )
        frame = pd.DataFrame(rows)
        (out_dir / f"earf_{profile}.md").write_text(markdown(frame), encoding="utf-8")
        print(f"Wrote EARF table with {len(frame)} rows")

    shift = load("shift_analysis_{profile}.json", profile)
    if shift:
        rows = []
        for pair, result in shift["pairs"].items():
            rows.append(
                {
                    "Pair": pair,
                    "Mean PSI": result.get("mean_psi"),
                    "Max PSI": result.get("max_psi"),
                    "MMD": result.get("mmd_rbf"),
                    "Domain AUC": result.get("domain_auc", {}).get("auc"),
                    "Target mean shift": result.get("target_shift", {}).get("standardized_mean_difference"),
                }
            )
        frame = pd.DataFrame(rows)
        (out_dir / f"shift_{profile}.md").write_text(markdown(frame), encoding="utf-8")
        print(f"Wrote shift table with {len(frame)} rows")


if __name__ == "__main__":
    main()
