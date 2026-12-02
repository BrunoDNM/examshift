#!/usr/bin/env bash
set -euo pipefail
PROFILE="${1:-research}"
PYTHON="${PYTHON:-.venv/bin/python}"

"$PYTHON" scripts/build_quality_report.py --profile "$PROFILE"
"$PYTHON" scripts/build_experiment_log.py --profile "$PROFILE"
"$PYTHON" scripts/build_tables.py --profile "$PROFILE"
"$PYTHON" scripts/export_figures.py --profile "$PROFILE"
"$PYTHON" scripts/build_static_report.py --profile "$PROFILE"
"$PYTHON" scripts/build_paper_results.py --profile "$PROFILE"
"$PYTHON" scripts/download_data.py --check > "reports/logs/manifest_${PROFILE}.log"
"$PYTHON" scripts/verify_reports.py --profile "$PROFILE"
echo "Finalization complete for profile: $PROFILE"
