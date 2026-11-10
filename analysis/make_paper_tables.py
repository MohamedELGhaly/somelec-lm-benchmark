"""Write the results tables of the paper (LaTeX rows) from the notebook outputs and insert them into main.tex.

Usage: python make_paper_tables.py <results dir from the Kaggle notebook> <main.tex>

Every table body sits between the lines "% AUTO-BEGIN <key>" and "% AUTO-END <key>" in main.tex and is
rewritten on each run, so the paper always shows the numbers of one results folder. Conventions: the best
value of each column is in bold (after rounding); an asterisk marks a squared error that differs from the
reference's at the 5 % level (daily Diebold-Mariano test).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(sys.argv[1])
TEX = Path(sys.argv[2])
# Booktabs layout (no vertical rules) when the target file uses \toprule; otherwise \hline rules.
BOOKTABS = "\\toprule" in TEX.read_text()
RULE = "\\midrule" if BOOKTABS else "\\hline"
NA = "\\multicolumn{4}{c}{n/a}" if BOOKTABS else "\\multicolumn{4}{c|}{not applicable}"
df = pd.read_csv(RES / "metrics" / "all_metrics.csv")
df["horizon"] = df["horizon"].astype(str)
IX = {(r.task, r.view, r.mask, r.horizon, r.model): r for r in df.itertuples(index=False)}
H = ["1", "3", "6", "12", "18", "36"]


def get(task, view, mask, h, model, col):
    r = IX.get((task, view, mask, str(h), model))
    v = getattr(r, col, np.nan) if r is not None else np.nan
    try:
        v = float(v)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def fmt(v, d):
    if not np.isfinite(v):
        return "--"
    s = f"{v:.{d}f}"
    if float(s) == 0 and d > 0 and abs(v) < 0.5 * 10 ** -d:
        return "0"
    if BOOKTABS and s.startswith("-"):        # typographic minus sign in the MLWA version
        return "$-$" + s[1:]
    return s


def table(spec, cols):
    """spec: list of (label, [models]) or a raw LaTeX string; cols: dicts with get(model), d, best, sig(model)."""
    best = {}
    for j, c in enumerate(cols):
        vals = [round(c["get"](m), c["d"]) for s in spec if not isinstance(s, str) for m in s[1]]
        vals = [v for v in vals if np.isfinite(v)]
        if c.get("best") and vals:
            best[j] = min(vals) if c["best"] == "min" else max(vals)
    lines = []
    for s in spec:
        if isinstance(s, str):
            lines.append(s)
            continue
        label, ms = s
        cells = []
        for j, c in enumerate(cols):
            if c.get("fixed") is not None:
                cells.append(c["fixed"](label))
                continue
            parts = []
            for m in ms:
                v = c["get"](m)
                t = fmt(v, c["d"])
                if np.isfinite(v) and c.get("sig") and c["sig"](m):
                    t += "$^{*}$"
                if np.isfinite(v) and j in best and round(v, c["d"]) == best[j]:
                    t = "\\textbf{" + t + "}"
                parts.append(t)
            cells.append(" / ".join(parts))
        lines.append(label + " & " + " & ".join(cells) + " \\\\")
    return "\n".join(lines)


def sig(task, view, mask, h):
    return lambda m: get(task, view, mask, h, m, "DM_p") < 0.05


blocks = {}

# ---------------------------------------------------------------- Table t1: T1 nRMSE by horizon
t1 = [("Persistence", ["persistence"]), ("Smart persistence (reference)", ["smart_persistence"]),
      ("LightGBM", ["lightgbm"]), ("LSTM", ["lstm"]), RULE,
      ("Chronos-T5 Small, ZS", ["chronos_t5_zs"]), ("Chronos-T5 Small, FT", ["chronos_t5_ft"]),
      ("Chronos-Bolt Small, ZS", ["chronos_bolt_zs"]), ("Chronos-Bolt Small, FT", ["chronos_bolt_ft"]),
      ("Chronos-2, ZS", ["chronos2_zs"]), ("Chronos-2, ZS with covariates", ["chronos2_cov_zs"]),
      ("Chronos-2, FT", ["chronos2_ft"]), RULE,
      ("GPT-2 backbone", ["gpt2"]), ("\\quad ablation: random frozen blocks", ["gpt2rand"]),
      ("\\quad ablation: no GPT-2 blocks", ["noblocks"])]
blocks["tab:t1"] = table(t1, [dict(d=2, best="min", sig=sig("T1", "test", "all", h),
                                   get=(lambda m, h=h: get("T1", "test", "all", h, m, "RMSE"))) for h in H])

# ---------------------------------------------------------------- Table t2t3 (a): T2
TSFM_ROWS = [("Chronos-T5 Small, ZS", ["chronos_t5_zs"]), ("Chronos-T5 Small, FT", ["chronos_t5_ft"]),
             ("Chronos-Bolt Small, ZS", ["chronos_bolt_zs"]), ("Chronos-Bolt Small, FT", ["chronos_bolt_ft"]),
             ("Chronos-2, ZS", ["chronos2_zs"]), ("Chronos-2, ZS with covariates", ["chronos2_cov_zs"]),
             ("Chronos-2, FT", ["chronos2_ft"])]
GPT_ROWS = [("GPT-2 backbone", ["gpt2"]), ("\\quad ablation: random frozen blocks", ["gpt2rand"]),
            ("\\quad ablation: no GPT-2 blocks", ["noblocks"])]
t2 = [("Diurnal persistence (reference)", ["diurnal_persistence"]), ("14-day mean profile", ["profile14"]),
      ("LightGBM", ["lightgbm"]), ("LSTM", ["lstm"]), RULE, *TSFM_ROWS, RULE, *GPT_ROWS]
t2cols = [dict(d=2, best="min", get=lambda m: get("T2", "test", "all", "all", m, "MAE")),
          dict(d=2, best="min", sig=sig("T2", "test", "all", "all"),
               get=lambda m: get("T2", "test", "all", "all", m, "RMSE"))]
for v in ["test", "test_A", "test_B"]:
    t2cols.append(dict(d=2, best="max", get=(lambda m, v=v: 0.0 if m == "diurnal_persistence"
                                             else get("T2", v, "all", "all", m, "SS"))))
rows = table(t2, t2cols).splitlines()
rows = [r[: -len(" \\\\")] + " & \\\\" if r.endswith("\\\\") else r for r in rows]        # empty 7th column of Table t2t3
rows = [re.sub(r" & 0\.00 & 0\.00 & 0\.00 & \\\\$", r" & 0 & 0 & 0 & \\\\", r) if r.startswith("Diurnal") else r for r in rows]
blocks["tab:t2"] = "\n".join(rows)

# ---------------------------------------------------------------- Table t2t3 (b): T3 RMSE by horizon
t3 = [("Persistence (reference)", ["persistence"]), ("Climatology", ["climatology"]),
      ("LightGBM", ["lightgbm"]), ("LSTM", ["lstm"]), RULE, *TSFM_ROWS, RULE, *GPT_ROWS]
blocks["tab:t3"] = table(t3, [dict(d=2, best="min", sig=sig("T3", "test", "all", h),
                                   get=(lambda m, h=h: get("T3", "test", "all", h, m, "RMSE"))) for h in H])

# ---------------------------------------------------------------- Table robust (T1, 1 h and 3 h)
rob = [("Smart persistence", ["smart_persistence"]), ("LightGBM", ["lightgbm"]),
       ("LightGBM, fixed $\\Pref$", ["lightgbm_v1"]), ("LSTM", ["lstm"]),
       ("Chronos-T5, ZS", ["chronos_t5_zs"]), ("Chronos-Bolt, ZS", ["chronos_bolt_zs"]),
       ("Chronos-2, ZS", ["chronos2_zs"]), ("Chronos-Bolt, FT", ["chronos_bolt_ft"]),
       ("Chronos-2, FT", ["chronos2_ft"]), ("GPT-2 backbone", ["gpt2"])]
ZS_ONLY = {"smart_persistence", "chronos_t5_zs", "chronos_bolt_zs", "chronos2_zs"}
rcols = []
for view, mask in [("test", "all"), ("test", "uncurt"), ("zs_curtail", "curt"), ("zs_curtail", "uncurt")]:
    for h in ["6", "18"]:
        rcols.append(dict(d=2, best="min", view=view,
                          get=(lambda m, v=view, k=mask, h=h: get("T1", v, k, h, m, "RMSE"))))
for view in ["test_A", "test_B"]:
    for h in ["6", "18"]:
        rcols.append(dict(d=2, best="max", get=(lambda m, v=view, h=h: 0.0 if m == "smart_persistence"
                                                else get("T1", v, "all", h, m, "SS"))))
rows = []
best = {}
for j, c in enumerate(rcols):
    vals = [round(c["get"](ms[0]), c["d"]) for _, ms in rob if not (c.get("view") == "zs_curtail" and ms[0] not in ZS_ONLY)]
    vals = [v for v in vals if np.isfinite(v)]
    best[j] = (min(vals) if c["best"] == "min" else max(vals)) if vals else None
for label, ms in rob:
    m = ms[0]
    if m == "lightgbm_v1" and not np.isfinite(get("T1", "test", "all", "6", m, "RMSE")):
        continue
    cells = []
    j = 0
    while j < len(rcols):
        c = rcols[j]
        if c.get("view") == "zs_curtail" and m not in ZS_ONLY:
            cells.append(NA)
            j += 4
            continue
        v = c["get"](m)
        t = fmt(v, c["d"])
        if np.isfinite(v) and best[j] is not None and round(v, c["d"]) == best[j] and m != "lightgbm_v1":
            t = "\\textbf{" + t + "}"
        cells.append(t)
        j += 1
    rows.append(label + " & " + " & ".join(cells) + " \\\\")
rows = [re.sub(r"(& (?:\\textbf\{)?-?0\.00\}?){4} \\\\$", "& 0 & 0 & 0 & 0 \\\\", r) if r.startswith("Smart") else r for r in rows]
blocks["tab:robust"] = "\n".join(rows)

# ---------------------------------------------------------------- Table prob
pr = [("CH-PeEn / clim. deciles", {"T1": ["chpeen"], "T2": ["chpeen"], "T3": ["clim_deciles"]}),
      ("LightGBM, quantile", {t: ["lightgbm"] for t in ["T1", "T2", "T3"]})]
pr += [(lab, {t: [m] for t in ["T1", "T2", "T3"]}) for lab, m in
       [("Chronos-T5 Small, ZS", "chronos_t5_zs"), ("Chronos-T5 Small, FT", "chronos_t5_ft"),
        ("Chronos-Bolt Small, ZS", "chronos_bolt_zs"), ("Chronos-Bolt Small, FT", "chronos_bolt_ft"),
        ("Chronos-2, ZS", "chronos2_zs"), ("Chronos-2, FT", "chronos2_ft")]]
pcols = []
for task, h in [("T1", "6"), ("T2", "all"), ("T3", "6")]:
    pcols += [dict(task=task, c="CRPS", d=3 if task == "T3" else 2, best="min", h=h),
              dict(task=task, c="PICP", d=1, best=None, h=h), dict(task=task, c="PINAW", d=1, best=None, h=h)]
best = {}
for j, c in enumerate(pcols):
    if c["best"]:
        vals = [round(get(c["task"], "test", "all", c["h"], m, c["c"]), c["d"]) for _, mm in pr for m in mm[c["task"]]]
        vals = [v for v in vals if np.isfinite(v)]
        best[j] = min(vals) if vals else None
rows = []
for label, mm in pr:
    cells = []
    for j, c in enumerate(pcols):
        parts = []
        for m in mm[c["task"]]:
            v = get(c["task"], "test", "all", c["h"], m, c["c"])
            t = fmt(v, c["d"])
            if np.isfinite(v) and best.get(j) is not None and round(v, c["d"]) == best[j]:
                t = "\\textbf{" + t + "}"
            parts.append(t)
        cells.append(" / ".join(parts))
    rows.append(label + " & " + " & ".join(cells) + " \\\\")
blocks["tab:prob"] = "\n".join(rows)

# ---------------------------------------------------------------- Table cost (T1)
def timing(model):
    f = RES / "timing" / f"T1__{model}.json"
    return json.loads(f.read_text()) if f.exists() else {}


def mean_over_seeds(base, key):
    vals = [timing(f"{base}_s{s}").get(key) for s in range(3)]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else np.nan


def num(v, sig=2):
    """Seconds or minutes with about two significant digits (no 0.0 for small values)."""
    if v is None or not np.isfinite(v):
        return "--"
    if v >= 100:
        return f"{v:,.0f}"
    if v >= 10:
        return f"{v:.0f}"
    if v >= 1:
        return f"{v:.1f}"
    s = f"{v:.{sig}g}"
    return "1.0" if s == "1" else s


def params(n):
    if n is None or not np.isfinite(n):
        return "--"
    return f"{n / 1e9:.1f}B" if n >= 1e9 else (f"{n / 1e6:.0f}M" if n >= 1e6 else f"{n / 1e6:.2f}M")


lgb = timing("lightgbm")
rows = [f"LightGBM & -- & {num(lgb.get('train_min', np.nan))} & -- & {num(lgb.get('infer_cpu_s_per_1000', np.nan))} & -- \\\\"]
ls = timing("lstm_s0")
rows.append(f"LSTM & {params(ls.get('params', np.nan))} & {num(mean_over_seeds('lstm', 'train_min'))} & "
            f"{num(ls.get('infer_gpu_s_per_1000', np.nan))} & {num(ls.get('infer_cpu_s_per_1000', np.nan))} & "
            f"{num(ls.get('peak_gpu_gb', np.nan))} \\\\")
for label, key in [("Chronos-T5 Small", "chronos_t5"), ("Chronos-Bolt Small", "chronos_bolt"), ("Chronos-2", "chronos2")]:
    zs = timing(f"{key}_zs")
    ft_min = mean_over_seeds(f"{key}_ft", "train_min")
    ft_peak = np.nanmax([timing(f"{key}_ft_s{s}").get("peak_gpu_gb", np.nan) for s in range(3)])
    peak = max(zs.get("peak_gpu_gb", np.nan), ft_peak)
    rows.append(f"{label} (ZS / FT) & {params(zs.get('params', np.nan))} & -- / {num(ft_min)} & "
                f"{num(zs.get('infer_gpu_s_per_1000', np.nan))} & {num(zs.get('infer_cpu_s_per_1000', np.nan))} & "
                f"{num(zs.get('peak_gpu_gb', np.nan))} / {num(ft_peak)} \\\\")
g = timing("gpt2_s0")
rows.append(f"GPT-2 backbone & {params(g.get('params', np.nan))} & {num(mean_over_seeds('gpt2', 'train_min'))} & "
            f"{num(g.get('infer_gpu_s_per_1000', np.nan))} & {num(g.get('infer_cpu_s_per_1000', np.nan))} & "
            f"{num(g.get('peak_gpu_gb', np.nan))} \\\\")
q = timing("llmtime")
rows.append(f"Qwen2.5-7B, LLMTime & {params(q.get('params', np.nan))} & -- & "
            f"{num(q.get('infer_gpu_s_per_1000', np.nan))} & -- & {num(q.get('peak_gpu_gb', np.nan))} \\\\")
blocks["tab:cost"] = "\n".join(rows)

# ---------------------------------------------------------------- insert
tex = TEX.read_text()
for key, body in blocks.items():
    pat = re.compile(r"(% AUTO-BEGIN " + re.escape(key) + r"\n)(.*?)(% AUTO-END " + re.escape(key) + r"\n)", re.S)
    if not pat.search(tex):
        print("marker missing:", key)
        continue
    tex = pat.sub(lambda m: m.group(1) + body + "\n" + m.group(3), tex)
    print(f"{key}: {body.count(chr(10)) + 1} rows")
TEX.write_text(tex)
