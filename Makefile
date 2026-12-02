PYTHON ?= .venv/bin/python
PROFILE ?= research

.PHONY: install test dev research verify dashboard tables figures static-report manifest quality clean

install:
	python3 -m venv .venv
	.venv/bin/pip install -e .

test:
	$(PYTHON) -m pytest tests/ -q

dev:
	$(PYTHON) scripts/run_experiments.py --profile development --experiment all

research:
	$(PYTHON) scripts/run_experiments.py --profile $(PROFILE) --experiment all

verify:
	$(PYTHON) scripts/verify_reports.py --profile $(PROFILE)

dashboard:
	.venv/bin/streamlit run dashboard/app.py

tables:
	$(PYTHON) scripts/build_tables.py --profile $(PROFILE)

figures:
	$(PYTHON) scripts/export_figures.py --profile $(PROFILE)

static-report:
	$(PYTHON) scripts/build_static_report.py --profile $(PROFILE)

manifest:
	$(PYTHON) scripts/download_data.py --check

quality:
	$(PYTHON) scripts/build_quality_report.py --profile $(PROFILE)
