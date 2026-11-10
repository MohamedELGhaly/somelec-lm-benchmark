"""Assemble somelec_lm_benchmark.ipynb from the modules in src/ (one code cell per module)."""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent
SRC = HERE / "src"

INTRO = """# Language models for PV power and wind speed forecasting: SOMELEC benchmark

This notebook runs every experiment of the paper *Language models for solar power and wind speed forecasting: A zero-shot and fine-tuning benchmark on utility data from Mauritania* (Sections 4 and 5): the references, LightGBM, the LSTM, Chronos-T5, Chronos-Bolt and Chronos-2 (zero-shot and fine-tuned), the frozen GPT-2 backbone with its two ablations, and LLMTime with Qwen2.5-7B. It writes each results table of the paper as a CSV file and as LaTeX rows, the skill figure, the cost table and the package versions.

**The SOMELEC data are not public.** They are not distributed with this notebook; see the README for how to request them or how to use your own data in the same format.

## How the paper's results were produced
The first full run took two sessions (11 h and 6 h, with `PREV_RESULTS` for the second). A third, short session (8 min) re-ran the conventional baselines after two corrections: LightGBM and the LSTM now divide PV power by the plant's recent clear-sky peak (the capacity scale), the LSTM forecasts the change from the last observed value, and the neural models on T2 use batches of 16 and more epochs. That session used `REDO` (settings cell) with `PREV_RESULTS` pointing to the first run; the first-run forecasts of the re-run models are kept as `<model>_v1`. A run from scratch needs `REDO = {}` (the default).

## Before running
1. **Data.** *Add Input* → *Datasets* → *Your Datasets* → a private dataset holding the three CSV files. The notebook finds the three CSV files by itself.
2. **Settings** (right-hand panel): *Accelerator* → **GPU T4 x2**; *Internet* → **On** (this needs a phone-verified Kaggle account). Do not choose the P100: recent PyTorch builds no longer support it, and Qwen2.5-7B needs the memory of the two T4 cards.
3. **Smoke test.** The settings cell starts with `QUICK = True`. Run all cells (about 30 min), then check that `results_quick/logs/errors.log` is absent or empty and read the summary printed by the last cell.
4. **Full run.** Set `QUICK = False`, then *Save Version* → *Save & Run All (Commit)*. A committed run continues after the browser is closed.

## Run time and sessions
The full benchmark takes about 12 to 16 GPU hours, so plan two sessions. The longest parts are the 20 sample paths of Chronos-T5 (zero-shot and three fine-tuned runs: about 5 h, measured at 0.18 s per forecast on the T4 in the smoke test), LLMTime (about 2 h) and the GPT-2 backbone (about 1.5 h). Kaggle stops a session after 12 h, so the notebook starts no new model after `TIME_BUDGET_H = 10` hours and always ends with the report. To continue in a new session: open this notebook, *Add Input* → *Your Work* → this notebook (the output of the finished version), put the path of its `results` folder in `PREV_RESULTS` (settings cell), and commit again. Models already done are skipped. `FT_SEEDS = [0]` saves about 4 h.

## Outputs (in `/kaggle/working`)
- `results/tables/`: a CSV file and a `.tex` file of LaTeX rows for each table of the paper (`tab_t1_nrmse`, `tab_t2`, `tab_t3_rmse`, `tab_robust`, `tab_prob`, `tab_cost`, `tab_subset_llmtime`, and the skill scores of T1 and T3).
- `results/figures/fig_skill.pdf`: skill score against horizon (figure `fig:skill`).
- `results/metrics/all_metrics.csv`: every score by task, period, curtailment mask, horizon and model, with the Diebold-Mariano p-values.
- `results/results_summary.md`, `results/versions.json`, `results/timing/`, `results/logs/`.
- `results_small.zip` (everything except the forecasts, a few MB) and `results.zip` (everything, forecasts included).

`results.zip` holds the forecasts, which allow new analyses without running the models again.
"""

INSTALL = '''# ============================================================================
# 0. Packages: chronos-forecasting 2.3.2 (Chronos-T5, Chronos-Bolt, Chronos-2) and peft (LoRA for Chronos-2).
#    torch, transformers, accelerate, lightgbm, scipy and matplotlib are preinstalled on Kaggle.
# ============================================================================
import subprocess, sys
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "chronos-forecasting==2.3.2", "peft>=0.18.1,<1"],
                   capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
# Kaggle ships torchao 0.10, which peft refuses to import (LoRA fails). Nothing here uses torchao: remove it.
r = subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], capture_output=True, text=True)
print(r.stdout[-300:], r.stderr[-300:])
import importlib.metadata as md
for p in ["torch", "transformers", "accelerate", "chronos-forecasting", "peft", "lightgbm", "pandas", "numpy"]:
    try:
        print(f"{p:20s} {md.version(p)}")
    except Exception as e:
        print(f"{p:20s} not installed ({e})")
'''

RUN_MD = """## Run
Each stage below saves the forecasts of every model as soon as the model is done (`results/preds`). A failure is written to `results/logs/errors.log` and the run moves on to the next model. Progress is printed and kept in `results/logs/run.log`."""

REPORT_MD = """## Report
Computes all scores on the test period (and on the periods before and after the September 2022 capacity drop, the uncurtailed targets, the curtailment window and the 500-origin subsets), then writes the tables, the figure, the versions and the two zip files."""

END_MD = """## After the run
Download `results_small.zip` from the *Output* tab of the committed version. If a stage failed, `results/logs/errors.log` (inside the zip) says which one and why."""


def main():
    nb = nbf.v4.new_notebook()
    cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_code_cell(INSTALL)]
    for f in sorted(SRC.glob("*.py")):
        code = f.read_text().rstrip() + "\n"
        if f.name.startswith("10_"):
            cells.append(nbf.v4.new_markdown_cell(RUN_MD))
        if f.name.startswith("11_"):
            cells.append(nbf.v4.new_markdown_cell(REPORT_MD))
            code += ('\nstage("report", run_report, tasks)\n_s = OUT / "results_summary.md"\n'
                     'print(_s.read_text() if _s.exists() else "No summary: see results/logs/errors.log")\n')
        cells.append(nbf.v4.new_code_cell(code))
    cells.append(nbf.v4.new_markdown_cell(END_MD))
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True,
                   "language": "python", "sourceType": "notebook"},
    }
    out = HERE / "somelec_lm_benchmark.ipynb"
    nbf.write(nb, out)
    print("wrote", out, len(cells), "cells")


if __name__ == "__main__":
    main()
