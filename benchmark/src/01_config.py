# ============================================================================
# 1. Settings: the only cell you normally edit
# ============================================================================
import os, sys, glob, json, time, math, shutil, warnings, traceback, platform, random
from pathlib import Path

T_START = time.time()
os.environ.setdefault("HF_HOME", "/tmp/hf")              # model downloads stay out of the saved output
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# Smoke test: True runs every stage on a few hundred origins with tiny training budgets (about 30 min on
# Kaggle; outputs go to results_quick). Run it once first, check results_quick/logs/errors.log, then set
# QUICK = False and commit the notebook for the full benchmark.
QUICK = True
QUICK = QUICK or os.environ.get("SOMELEC_QUICK") == "1"

# Stages. Every model saves its forecasts as soon as it is done and is skipped next time if they exist,
# so a long run can be split over several Kaggle sessions.
RUN = {
    "references": True,   # persistence, smart/diurnal persistence, 14-day profile, climatology, CH-PeEn (CPU)
    "lightgbm": True,     # point and quantile models (CPU)
    "lstm": True,
    "gpt2": True,         # route B: frozen GPT-2 backbone and its two ablations
    "chronos_zs": True,   # route A zero-shot: Chronos-T5, Chronos-Bolt, Chronos-2 (+ covariates)
    "chronos_ft": True,   # route A fine-tuned (AutoGluon-TimeSeries settings)
    "llmtime": True,      # route C: Qwen2.5-7B on the 500-origin subsets (needs the two T4 GPUs)
    "cpu_timing": True,   # CPU time of 1,000 T1 forecasts for the neural and Chronos models
    "report": True,       # metrics, tables, LaTeX rows, figure, results.zip
}
TASKS = ["T1", "T2", "T3"]

SEEDS = [0, 1, 2]          # LSTM and GPT-2 backbone (the paper averages three seeds)
FT_SEEDS = [0, 1, 2]       # Chronos fine-tuning seeds ([0] saves about 2 GPU hours)
FORCE = False              # True: recompute forecasts even if they exist
# Models recomputed even when PREV_RESULTS already holds their forecasts (their earlier forecasts are kept as
# <model>_v1). The paper's baseline revision run used
# REDO = {"T1": ["lightgbm", "lstm"], "T2": ["lightgbm", "lstm", "gpt2", "gpt2rand", "noblocks"], "T3": ["lstm"]}
# with PREV_RESULTS = the results of the first full run. A run from scratch needs REDO = {}.
REDO = {}

# Kaggle stops a session after 12 h. No new model is started after this many hours, so the run always ends
# cleanly with its results saved; the next session continues where this one stopped (see PREV_RESULTS).
TIME_BUDGET_H = 10.0

# Hugging Face model ids (the notebook needs "Internet on").
MODELS = {
    "chronos_t5": "amazon/chronos-t5-small",
    "chronos_bolt": "amazon/chronos-bolt-small",
    "chronos2": "amazon/chronos-2",
    "gpt2": "gpt2",
    "llm": "Qwen/Qwen2.5-7B",            # base model, not the -Instruct version
}
for _k in MODELS:   # local copies can be given as MODEL_CHRONOS_T5=/path etc. (only for runs outside Kaggle)
    MODELS[_k] = os.environ.get("MODEL_" + _k.upper(), MODELS[_k])


def _find_data_dir():
    hits = glob.glob("/kaggle/input/**/solar_forecasting_dataset_10min.csv", recursive=True)
    if hits:
        return Path(hits[0]).parent
    return Path(os.environ.get("SOMELEC_DATA", "data"))


DATA_DIR = _find_data_dir()
OUT = Path(os.environ.get("SOMELEC_OUT", "/kaggle/working/results" if Path("/kaggle/working").exists() else "results"))
if QUICK:                  # smoke-test outputs never mix with the real ones
    OUT = OUT.parent / (OUT.name + "_quick")
TMP = Path(os.environ.get("SOMELEC_TMP", "/tmp/somelec"))     # large temporary files (not saved)

# To continue an earlier session: open that notebook version's output as an input of this notebook
# ("Add Input" -> "Your Work" -> this notebook) and put the path of its results folder here.
PREV_RESULTS = None   # e.g. "/kaggle/input/notebooks/<user>/somelec-lm-benchmark/results/"

for sub in ["preds", "metrics", "timing", "logs", "tables", "figures"]:
    (OUT / sub).mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)
if PREV_RESULTS and Path(PREV_RESULTS).exists():
    n_copied = 0
    for f in Path(PREV_RESULTS).rglob("*"):
        if f.is_file() and f.name != "errors.log":
            dst = OUT / f.relative_to(PREV_RESULTS)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)
                n_copied += 1
    print(f"copied {n_copied} files from the earlier session in {PREV_RESULTS}")
if REDO and not QUICK:
    # revision run: it must start from the complete earlier results, or it would redo hours of GPU work
    need = [f"preds/{t}/llmtime__subset.npz" for t in ("T1", "T3")] + \
           [f"preds/{t}/{m}_ft_s{max(FT_SEEDS)}__test.npz" for t in TASKS for m in ("chronos_t5", "chronos_bolt", "chronos2")]
    missing = [p for p in need if not (OUT / p).exists()]
    if missing:
        raise RuntimeError(
            "REDO is set, but the earlier results are incomplete or not found (missing: " + ", ".join(missing[:4]) +
            ("..." if len(missing) > 4 else "") + "). Add the output of the finished version (Version 3) as an input "
            "and put the path of its results folder in PREV_RESULTS, or set REDO = {} for a run from scratch.")
    print("earlier results complete: only", {k: v for k, v in REDO.items()}, "will be recomputed")

QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
SUBSET_N = 500             # origins for route C (and the matching comparison), fixed seed
SUBSET_SEED = 2026

if QUICK:
    SEEDS, FT_SEEDS = [0], [0]
    SUBSET_N = 6
    MODELS["llm"] = os.environ.get("MODEL_LLM_QUICK", "Qwen/Qwen2.5-0.5B")   # small model, tests the code path


def time_left_h():
    return TIME_BUDGET_H - (time.time() - T_START) / 3600


print("data:", DATA_DIR.resolve(), "| results:", OUT.resolve(), "| QUICK =", QUICK)
