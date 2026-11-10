"""Print the numbers that the text of Sections 5-7 and the abstract cite, from a results folder.

Usage: python text_numbers.py <results dir>
Used to fill and check the text after each run; every number in the prose should appear here.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(sys.argv[1])
df = pd.read_csv(RES / "metrics" / "all_metrics.csv")
df["horizon"] = df["horizon"].astype(str)
H = ["1", "3", "6", "12", "18", "36"]


def g(task, view, mask, h, m, c):
    d = df[(df.task == task) & (df.view == view) & (df["mask"] == mask) & (df.horizon == str(h)) & (df.model == m)]
    return float(d[c].iloc[0]) if len(d) else np.nan


def row(task, m, c="SS", view="test", mask="all", hs=H, d=3):
    return " ".join(f"{g(task, view, mask, h, m, c):.{d}f}" for h in hs)


print("== T1 test nRMSE / SS / DM_p")
for m in ["persistence", "smart_persistence", "lightgbm", "lightgbm_v1", "lstm", "chronos_t5_zs", "chronos_t5_ft",
          "chronos_bolt_zs", "chronos_bolt_ft", "chronos2_zs", "chronos2_cov_zs", "chronos2_ft", "gpt2", "gpt2rand", "noblocks"]:
    print(f"{m:18s} RMSE {row('T1', m, 'RMSE', d=2)} | SS {row('T1', m)} | p {row('T1', m, 'DM_p', d=3)}")
best = {h: min((g("T1", "test", "all", h, m, "RMSE"), m) for m in df[df.task == "T1"].model.unique()
               if not m.endswith("_v1") and np.isfinite(g("T1", "test", "all", h, m, "RMSE"))) for h in H}
print("best per horizon:", {h: (round(v, 2), m) for h, (v, m) in best.items()})
gap = {h: round(g("T1", "test", "all", h, "chronos2_zs", "RMSE") - best[h][0], 3) for h in H}
print("Chronos-2 ZS minus best:", gap)
print("Chronos-2 ZS vs plain persistence at 10 min:",
      round(1 - g("T1", "test", "all", 1, "chronos2_zs", "RMSE") / g("T1", "test", "all", 1, "persistence", "RMSE"), 3))

print("\n== T2 test: nMAE nRMSE SS(test, A, B) RMSE_sd")
for m in ["diurnal_persistence", "profile14", "lightgbm", "lightgbm_v1", "lstm", "lstm_v1", "chronos_t5_zs", "chronos_t5_ft",
          "chronos_bolt_zs", "chronos_bolt_ft", "chronos2_zs", "chronos2_cov_zs", "chronos2_ft", "gpt2", "gpt2_v1",
          "gpt2rand", "noblocks"]:
    print(f"{m:20s} {g('T2','test','all','all',m,'MAE'):.2f} {g('T2','test','all','all',m,'RMSE'):.2f} "
          f"SS {g('T2','test','all','all',m,'SS'):.3f} {g('T2','test_A','all','all',m,'SS'):.3f} "
          f"{g('T2','test_B','all','all',m,'SS'):.3f} sd {g('T2','test','all','all',m,'RMSE_sd'):.3f}")

print("\n== T3 test RMSE / SS / DM_p")
for m in ["persistence", "climatology", "lightgbm", "lstm", "chronos_t5_zs", "chronos_t5_ft", "chronos_bolt_zs",
          "chronos_bolt_ft", "chronos2_zs", "chronos2_cov_zs", "chronos2_ft", "gpt2", "gpt2rand", "noblocks"]:
    print(f"{m:18s} RMSE {row('T3', m, 'RMSE', d=3)} | SS {row('T3', m)} | p {row('T3', m, 'DM_p', d=3)}")

print("\n== Robustness (T1, 1 h and 3 h)")
for m in ["smart_persistence", "lightgbm", "lightgbm_v1", "lstm", "chronos_t5_zs", "chronos_bolt_zs", "chronos2_zs",
          "chronos_bolt_ft", "chronos2_ft", "gpt2"]:
    a = [g("T1", "test", k, h, m, "RMSE") for k in ["all", "uncurt"] for h in ["6", "18"]]
    b = [g("T1", "zs_curtail", k, h, m, "RMSE") for k in ["curt", "uncurt"] for h in ["6", "18"]]
    c = [g("T1", v, "all", h, m, "SS") for v in ["test_A", "test_B"] for h in ["6", "18"]]
    print(f"{m:18s} all/uncurt {np.round(a, 2)} max diff {max(abs(a[0]-a[2]), abs(a[1]-a[3])):.3f} | window {np.round(b, 2)} | SS A/B {np.round(c, 3)}")

print("\n== Probabilistic: CRPS PICP PINAW (T1 1 h, T2, T3 1 h)")
for m in ["chpeen", "clim_deciles", "lightgbm", "chronos_t5_zs", "chronos_t5_ft", "chronos_bolt_zs", "chronos_bolt_ft",
          "chronos2_zs", "chronos2_ft"]:
    out = []
    for t, h in [("T1", "6"), ("T2", "all"), ("T3", "6")]:
        out.append(f"{t}: {g(t,'test','all',h,m,'CRPS'):.3f} {g(t,'test','all',h,m,'PICP'):.1f} {g(t,'test','all',h,m,'PINAW'):.1f}")
    print(f"{m:16s}", " | ".join(out))

print("\n== Subset (LLMTime): T1 nRMSE 1 h / 6 h, T3 RMSE 1 h / 6 h, DM_p")
for m in ["smart_persistence", "persistence", "lightgbm", "lstm", "chronos_bolt_zs", "chronos2_zs", "llmtime"]:
    print(f"{m:18s} T1 {g('T1','subset','all',6,m,'RMSE'):.2f} {g('T1','subset','all',36,m,'RMSE'):.2f} "
          f"T3 {g('T3','subset','all',6,m,'RMSE'):.3f} {g('T3','subset','all',36,m,'RMSE'):.3f} "
          f"p {g('T1','subset','all',6,m,'DM_p'):.3g} {g('T3','subset','all',6,m,'DM_p'):.3g} {g('T3','subset','all',36,m,'DM_p'):.3g}")
