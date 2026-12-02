# ExamShift

Can a model trained on past editions of Brazil’s national high-school exam still make reliable predictions for later candidates? ExamShift uses information available before the exam to estimate mathematics scores. It measures how prediction errors change over time and across regions and socioeconomic groups. Such changes matter when people use educational data to make comparisons across populations.

## What the study found

- Across the tested models and year splits, prediction error was about **9.5% higher on average** than on held-out data from the training period.
- Intervals designed to cover 90% of 2023 scores covered about **86%**. The full adaptation method also produced higher worst-income-group error than its ordinary training baseline, **91.99 versus 90.68 score points**.
- Errors differed across income and parental education groups. Groups also differed in how spread out their scores were, which limits what raw error gaps can tell us.

The research run sampled 50,000 candidates per edition for 2018 and 2020–2023. The 2024 and 2025 releases were used in separate aggregate comparisons. Changes in error alone cannot establish what caused the differences.

[Open the archived interactive report](dashboard/static_report.html) by downloading it and opening it in a browser, or launch the local dashboard:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

See the [technical guide](TECHNICAL.md), [experiment log](EXPERIMENT_LOG.md), and [limitations](LIMITATIONS.md). The code is under the [MIT License](LICENSE).
