#!/usr/bin/env python3
"""Export publication-style Plotly HTML figures from saved artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.visualization.figures import (
    ablation_figure,
    rpd_figure,
    shift_figure,
    subgroup_figure,
    temporal_mae_figure,
)

ROOT = Path(__file__).resolve().parent.parent


def load(name: str, profile: str):
    path = ROOT / "reports" / name.format(profile=profile)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="research")
    args = parser.parse_args()
    profile = args.profile
    out_dir = ROOT / "reports" / "figures"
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
                        "RPD": model["rpd"],
                    }
                )
        frame = pd.DataFrame(rows)
        temporal_mae_figure(frame).write_html(out_dir / f"temporal_mae_{profile}.html", include_plotlyjs="cdn")
        rpd_figure(frame).write_html(out_dir / f"temporal_rpd_{profile}.html", include_plotlyjs="cdn")

    socioeconomic = load("experiment_c_socioeconomic_{profile}.json", profile)
    if socioeconomic:
        model_name = next(iter(socioeconomic["models"]))
        group = socioeconomic["models"][model_name]["groups"].get("INCOME_TIER")
        if group:
            table = pd.DataFrame(
                [{"Group": key, "MAE": value} for key, value in group["per_group_mae"].items()]
            )
            subgroup_figure(
                table,
                "income tier",
                socioeconomic["models"][model_name]["overall"]["mae"],
            ).write_html(out_dir / f"income_mae_{profile}.html", include_plotlyjs="cdn")

    earf = load("experiment_d_earf_ablation_{profile}.json", profile)
    if earf:
        conditions = pd.DataFrame(
            [
                {
                    "Condition": name,
                    "Worst-group MAE": condition["worst_group_mae_mean"],
                }
                for name, condition in earf["conditions"].items()
            ]
        )
        ablation_figure(conditions).write_html(out_dir / f"earf_ablation_{profile}.html", include_plotlyjs="cdn")

    shift = load("shift_analysis_{profile}.json", profile)
    if shift:
        pair_name = next(iter(shift["pairs"]))
        features = pd.DataFrame(shift["pairs"][pair_name]["features"])
        shift_figure(features, pair_name).write_html(out_dir / f"shift_{profile}.html", include_plotlyjs="cdn")

    print(f"Figures written to {out_dir}")


if __name__ == "__main__":
    main()
