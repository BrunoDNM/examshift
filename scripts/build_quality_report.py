#!/usr/bin/env python3
"""Combine per-edition quality reports and the data manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features.catalog import availability_summary, feature_availability_table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="research")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--manifests-dir", default="data/manifests")
    parser.add_argument("--reports-dir", default="reports")
    args = parser.parse_args()

    processed = Path(args.processed_dir)
    reports = Path(args.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    quality = {}
    for path in sorted(processed.glob(f"quality_*_{args.profile}.json")):
        quality[path.stem.replace(f"_{args.profile}", "")] = json.loads(
            path.read_text(encoding="utf-8")
        )
    manifest_path = Path(args.manifests_dir) / "data_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
    payload = {
        "profile": args.profile,
        "editions": quality,
        "manifest": manifest,
        "feature_catalog": availability_summary(),
        "feature_availability": feature_availability_table().to_dict(orient="records"),
    }
    output = reports / f"data_quality_{args.profile}.json"
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
