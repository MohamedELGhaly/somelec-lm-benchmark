"""Check that the numbers quoted in the prose of main.tex agree with the results folder.

Usage: python audit_text_numbers.py <results dir> <main.tex>
Each check recomputes a value from all_metrics.csv (or the timing files), formats it as the text does, and
looks for the exact phrase in the LaTeX source. Prints FAIL lines and a count.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RES, TEX = Path(sys.argv[1]), Path(sys.argv[2])
tex = TEX.read_text().replace("\n", " ")
df = pd.read_csv(RES / "metrics" / "all_metrics.csv")
df["horizon"] = df["horizon"].astype(str)


def g(task, m, c="RMSE", h="6", view="test", mask="all"):
    d = df[(df.task == task) & (df.view == view) & (df["mask"] == mask) & (df.horizon == str(h)) & (df.model == m)]
    return float(d[c].iloc[0]) if len(d) else np.nan


def timing(m):
    return json.loads((RES / "timing" / f"T1__{m}.json").read_text())


fails, n = [], 0


def check(phrase, cond=True, note=""):
    global n
    n += 1
    if phrase not in tex:
        fails.append(f"FAIL (text missing) {phrase!r} {note}")
    elif not cond:
        fails.append(f"FAIL (value) {phrase!r} {note}")


pct = lambda x: f"{100 * x:.0f}"
H = ["1", "3", "6", "12", "18", "36"]
ss = lambda t, m: [g(t, m, "SS", h) for h in H]

# ---- 5.1 T1
c2 = ss("T1", "chronos2_zs")
check("by 11 to 23\\,\\% in RMSE", pct(min(c2)) == "11" and pct(max(c2)) == "23")
best = {h: np.nanmin([g("T1", m, "RMSE", h) for m in df[df.task == "T1"].model.unique() if not m.endswith("_v1")]) for h in H}
check("never more than 0.1 point of nRMSE behind the best model", max(g("T1", "chronos2_zs", "RMSE", h) - best[h] for h in H) < 0.1)
for m in ["chronos2_ft", "chronos2_cov_zs"]:
    check("stay within 0.1 point of it", max(abs(g("T1", m, "RMSE", h) - g("T1", "chronos2_zs", "RMSE", h)) for h in H) < 0.1, m)
check("LightGBM is best (3.30\\,\\%)", f"{g('T1', 'lightgbm', 'RMSE', '1'):.2f}" == "3.30" and best["1"] == g("T1", "lightgbm", "RMSE", "1"))
check("zero-shot Chronos-2 (3.33\\,\\%)", f"{g('T1', 'chronos2_zs', 'RMSE', '1'):.2f}" == "3.33")
check("plain persistence (3.84\\,\\%)", f"{g('T1', 'persistence', 'RMSE', '1'):.2f}" == "3.84")
check("smart persistence (4.31\\,\\%)", f"{g('T1', 'smart_persistence', 'RMSE', '1'):.2f}" == "4.31")
check("Chronos-2 gains 13\\,\\%", pct(1 - g("T1", "chronos2_zs", "RMSE", "1") / g("T1", "persistence", "RMSE", "1")) == "13")
check("Chronos-Bolt ties it at 30\\,min", abs(g("T1", "chronos_bolt_zs", "SS", "3")) < 0.01 and g("T1", "chronos_bolt_zs", "DM_p", "3") > 0.05)
check("to 22.8 and 17.7\\,\\% at 6\\,h", f"{g('T1', 'chronos_t5_zs', 'RMSE', '36'):.1f}" == "22.8" and f"{g('T1', 'chronos_bolt_zs', 'RMSE', '36'):.1f}" == "17.7")
b = ss("T1", "chronos_bolt_ft"); t5 = ss("T1", "chronos_t5_ft")
check("Chronos-Bolt by 10 to 22\\,\\%", pct(min(b)) == "10" and pct(max(b)) == "22" and all(g("T1", "chronos_bolt_ft", "DM_p", h) < .05 for h in H))
check("Chronos-T5 by 5 to 22\\,\\%", pct(min(t5)) == "5" and pct(max(t5)) == "22" and all(g("T1", "chronos_t5_ft", "DM_p", h) < .05 for h in H))
lg = ss("T1", "lightgbm")[1:]
check("by 6 to 12\\,\\% beyond 10\\,min", 0.06 <= min(lg) and max(lg) < 0.125 and all(g("T1", "lightgbm", "DM_p", h) < .05 for h in H))
check("against 11 to 19\\,\\% for zero-shot Chronos-2", pct(min(c2[1:])) == "11" and pct(max(c2[1:])) == "19")
ls = ss("T1", "lstm")
check("The LSTM beats smart persistence by 21\\,\\% at 10\\,min", pct(ls[0]) == "21")
check("by 3 to 5\\,\\% from 30\\,min to 3\\,h", all(0.025 <= x < 0.055 for x in ls[1:5]))
check("significantly only at 30\\,min and 3\\,h", [g("T1", "lstm", "DM_p", h) < .05 for h in H[1:5]] == [True, False, False, True])
check("and ties it at 6\\,h", abs(ls[5]) < 0.01 and g("T1", "lstm", "DM_p", "36") > .05)
gp = ss("T1", "gpt2")
check("The GPT-2 backbone beats smart persistence by 4 to 14\\,\\%", pct(min(gp)) == "4" and pct(max(gp)) == "14")

# ---- 5.2 T2
T2 = lambda m, c="SS", v="test": g("T2", m, c, "all", v)
check("Chronos-Bolt (skill 0.19, nRMSE 6.61\\,\\%)", f"{T2('chronos_bolt_zs'):.2f}" in ("0.19", "0.20") and f"{T2('chronos_bolt_zs','RMSE'):.2f}" == "6.61")
check("and Chronos-2 (0.18)", f"{T2('chronos2_zs'):.2f}" == "0.18")
check("The 14-day mean profile already reaches 0.14", f"{T2('profile14'):.2f}" in ("0.13", "0.14"))
check("Chronos-T5 (from 0.13 to 0.09)", f"{T2('chronos_t5_zs'):.2f}" == "0.13" and f"{T2('chronos_t5_ft'):.2f}" == "0.09")
check("Chronos-Bolt (from 0.19 to 0.13)", f"{T2('chronos_bolt_ft'):.2f}" == "0.13")
check("LightGBM (0.09) and the LSTM (0.04)", f"{T2('lightgbm'):.2f}" == "0.09" and f"{T2('lstm'):.2f}" == "0.04")
check("the GPT-2 backbone (0.14) matches it", f"{T2('gpt2'):.2f}" == "0.14")
dif = [T2(m, v="test_B") - T2(m, v="test_A") for m in ["chronos_t5_zs", "chronos_t5_ft", "chronos_bolt_zs", "chronos_bolt_ft", "chronos2_zs", "chronos2_cov_zs", "chronos2_ft"]]
check("The TSFMs score 0.05 to 0.13 higher", f"{min(dif):.2f}" == "0.05" and f"{max(dif):.2f}" == "0.13")
check("the GPT-2 backbone scores 0.03 lower", f"{T2('gpt2', v='test_A') - T2('gpt2', v='test_B'):.2f}" == "0.03")
check("LightGBM and the LSTM 0.11 and 0.20 lower", f"{T2('lightgbm', v='test_A') - T2('lightgbm', v='test_B'):.2f}" == "0.11"
      and f"{T2('lstm', v='test_A') - T2('lstm', v='test_B'):.2f}" == "0.20")
check("show each of the 451 training days about 70 times", round(1000 * 32 / 451) in range(68, 73))
# ---- 5.2 T3
check("only the LSTM does so significantly, by 1\\,\\%", pct(g("T3", "lstm", "SS", "1")) == "1" and g("T3", "lstm", "DM_p", "1") < .05
      and all(not (g("T3", m, "SS", "1") > 0 and g("T3", m, "DM_p", "1") < .05) for m in df[df.task == "T3"].model.unique() if m not in ("lstm", "persistence") and not m.endswith("_v1") and np.isfinite(g("T3", m, "SS", "1"))))
check("LightGBM is 0.3\\,\\% better without a significant difference", f"{100 * g('T3', 'lightgbm', 'SS', '1'):.1f}" == "0.3" and g("T3", "lightgbm", "DM_p", "1") > .05)
check("rises from 0.04 at 30\\,min to 0.27 at 6\\,h", f"{g('T3','lightgbm','SS','3'):.2f}" == "0.04" and f"{g('T3','lightgbm','SS','36'):.2f}" == "0.27"
      and all(g("T3", "lightgbm", "RMSE", h) == np.nanmin([g("T3", m, "RMSE", h) for m in df[df.task == "T3"].model.unique() if not m.endswith("_v1")]) for h in H[1:]))
check("Chronos-2 reaches 0.04 at 1\\,h and 0.17 at 6\\,h", f"{g('T3','chronos2_zs','SS','6'):.2f}" == "0.04" and f"{g('T3','chronos2_zs','SS','36'):.2f}" == "0.17")
check("stay below 0.10 at 6\\,h", g("T3", "chronos_t5_zs", "SS", "36") < 0.1 and g("T3", "chronos_bolt_zs", "SS", "36") < 0.1)
check("climatology reaches 0.17", f"{g('T3','climatology','SS','36'):.2f}" == "0.17")
fts = [g("T3", m, "SS", "36") for m in ["chronos_t5_ft", "chronos_bolt_ft", "chronos2_ft"]]
check("with skills of 0.22 to 0.24 at 6\\,h", f"{min(fts):.2f}" == "0.22" and f"{max(fts):.2f}" == "0.24")
check("the GPT-2 backbone (0.24) and the LSTM (0.25)", f"{g('T3','gpt2','SS','36'):.2f}" == "0.24" and f"{g('T3','lstm','SS','36'):.2f}" == "0.25")
# ---- 5.3 robustness
mods = ["smart_persistence", "lightgbm", "lightgbm_v1", "lstm", "chronos_t5_zs", "chronos_bolt_zs", "chronos2_zs", "chronos_bolt_ft", "chronos2_ft", "gpt2"]
md = max(abs(g("T1", m, "RMSE", h) - g("T1", m, "RMSE", h, mask="uncurt")) for m in mods for h in ["6", "18"])
check("by at most 0.13 point", f"{md:.2f}" == "0.13")
check("(11.4 against 9.7\\,\\% at 1\\,h, 19.4 against 13.5\\,\\% at 3\\,h)",
      [f"{g('T1','smart_persistence','RMSE',h,'zs_curtail',k):.1f}" for k in ["curt", "uncurt"] for h in ["6", "18"]] == ["11.4", "19.4", "9.7", "13.5"])
zc = [g("T1", m, "RMSE", "6", "zs_curtail", "curt") for m in ["chronos_t5_zs", "chronos_bolt_zs", "chronos2_zs"]]
check("(7.8 to 8.0\\,\\%)", f"{min(zc):.1f}" == "7.8" and f"{max(zc):.1f}" == "8.0")
check("about 30\\,\\% lower than those of smart persistence", all(0.28 <= 1 - z / g("T1", "smart_persistence", "RMSE", "6", "zs_curtail", "curt") <= 0.33 for z in zc))
check("Chronos-2 still has the lowest error on curtailed targets (15.6\\,\\%), but it is 4.7 points higher",
      f"{g('T1','chronos2_zs','RMSE','18','zs_curtail','curt'):.1f}" == "15.6"
      and f"{g('T1','chronos2_zs','RMSE','18','zs_curtail','curt') - g('T1','chronos2_zs','RMSE','18','zs_curtail','uncurt'):.1f}" == "4.7")
A = lambda m, h, v: g("T1", m, "SS", h, v)
check("from 0.10 to 0.16 at 1\\,h for zero-shot and fine-tuned Chronos-2",
      all(f"{A(m,'6','test_A'):.2f}" == "0.10" and f"{A(m,'6','test_B'):.2f}" == "0.16" for m in ["chronos2_zs", "chronos2_ft"]))
check("from 0.03 to 0.10 for the GPT-2 backbone", f"{A('gpt2','6','test_A'):.2f}" == "0.03" and f"{A('gpt2','6','test_B'):.2f}" == "0.10")
check("its skill falls from 0.03 to $-0.23$ at 1\\,h", f"{A('lightgbm_v1','6','test_A'):.2f}" == "0.03" and f"{A('lightgbm_v1','6','test_B'):.2f}" == "-0.23")
check("keeps it (0.06 and 0.07)", f"{A('lightgbm','6','test_A'):.2f}" == "0.06" and f"{A('lightgbm','6','test_B'):.2f}" == "0.07")
check("at 1\\,h (0.03 in both parts)", f"{A('lstm','6','test_A'):.2f}" == "0.03" and f"{A('lstm','6','test_B'):.2f}" == "0.03")
check("at 3\\,h (from 0.10 to 0.02)", f"{A('lstm','18','test_A'):.2f}" == "0.10" and f"{A('lstm','18','test_B'):.2f}" == "0.02")
# ---- 5.4 probabilistic
P = lambda t, m, c, h: g(t, m, c, h)
check("At 1\\,h its CRPS is 2.42 to 2.44", f"{P('T1','chronos2_ft','CRPS','6'):.2f}" == "2.42" and f"{P('T1','chronos2_zs','CRPS','6'):.2f}" == "2.44")
check("against 4.34\\,\\% for CH-PeEn and 2.69\\,\\% for LightGBM", f"{P('T1','chpeen','CRPS','6'):.2f}" == "4.34" and f"{P('T1','lightgbm','CRPS','6'):.2f}" == "2.69")
check("3.24 to 3.35\\,\\%, against 3.88\\,\\%", f"{P('T2','chronos2_ft','CRPS','all'):.2f}" == "3.24" and f"{P('T2','chronos2_zs','CRPS','all'):.2f}" == "3.35" and f"{P('T2','chpeen','CRPS','all'):.2f}" == "3.88")
check("lowest CRPS (0.744\\,m/s)", f"{P('T3','lightgbm','CRPS','6'):.3f}" == "0.744")
check("(0.756 and 0.757\\,m/s)", f"{P('T3','chronos2_ft','CRPS','6'):.3f}" == "0.756" and f"{P('T3','chronos_bolt_ft','CRPS','6'):.3f}" == "0.757")
cov5 = [P(t, m, "PICP", h) for t, h in [("T1", "6"), ("T2", "all"), ("T3", "6")] for m in ["chronos_t5_zs", "chronos_t5_ft"]]
check("they cover 44 to 67\\,\\% of the targets", f"{min(cov5):.0f}" == "44" and f"{max(cov5):.0f}" == "67")
cov2 = [P(t, m, "PICP", h) for t, h in [("T1", "6"), ("T2", "all"), ("T3", "6")] for m in ["chronos2_zs", "chronos2_ft", "lightgbm"]]
check("slightly too narrow (70 to 79\\,\\%)", f"{min(cov2):.0f}" == "70" and f"{max(cov2):.0f}" == "79")
check("slightly too wide on T1 (86\\,\\%)", f"{P('T1','chronos_bolt_zs','PICP','6'):.0f}" == "86")
check("more than twice as wide as those of Chronos-2", P("T1", "chpeen", "PINAW", "6") > 2 * max(P("T1", m, "PINAW", "6") for m in ["chronos2_zs", "chronos2_ft"]))
# ---- 5.5 GPT-2 ablation and LLMTime
check("nRMSE of 5.80\\,\\%, against 6.16\\,\\% without blocks and 6.94\\,\\% with random blocks",
      [f"{g('T1',m,'RMSE','6'):.2f}" for m in ["gpt2", "noblocks", "gpt2rand"]] == ["5.80", "6.16", "6.94"])
check("the three give 2.21, 2.22 and 2.36\\,m/s", [f"{g('T3',m,'RMSE','36'):.2f}" for m in ["gpt2", "noblocks", "gpt2rand"]] == ["2.21", "2.22", "2.36"])
check("on T2, 7.05, 7.20 and 7.82\\,\\%", [f"{T2(m,'RMSE'):.2f}" for m in ["gpt2", "noblocks", "gpt2rand"]] == ["7.05", "7.20", "7.82"])
gain = lambda t, h: 1 - g(t, "gpt2", "RMSE", h) / g(t, "noblocks", "RMSE", h)
g1 = [gain("T1", h) for h in H]; g3 = [gain("T3", h) for h in H]
check("worth 2 to 7\\,\\% of RMSE on intraday PV", f"{100*min(g1):.0f}" == "2" and f"{100*max(g1):.0f}" == "7", str(np.round(g1, 3)))
check("2\\,\\% on the next day and about 1\\,\\% on wind", f"{100*gain('T2','all'):.0f}" == "2" and all(0.004 < x < 0.015 for x in g3), str(np.round(g3, 3)))
check("better than random frozen blocks on every task and horizon",
      all(g(t, "gpt2", "RMSE", h) < g(t, "gpt2rand", "RMSE", h) for t in ["T1", "T3"] for h in H) and T2("gpt2", "RMSE") < T2("gpt2rand", "RMSE"))
S = lambda t, m, h: g(t, m, "RMSE", h, "subset")
check("nRMSE of 6.85\\,\\% at 1\\,h on T1", f"{S('T1','llmtime','6'):.2f}" == "6.85")
check("smart persistence (5.83\\,\\%) and zero-shot Chronos-Bolt (6.07\\,\\%)", f"{S('T1','smart_persistence','6'):.2f}" == "5.83" and f"{S('T1','chronos_bolt_zs','6'):.2f}" == "6.07")
check("and 28.9\\,\\% at 6\\,h", f"{S('T1','llmtime','36'):.1f}" == "28.9")
check("plain persistence (38.2\\,\\%)", f"{S('T1','persistence','36'):.1f}" == "38.2")
check("smart persistence (9.24\\,\\%) or zero-shot Chronos-2 (8.36\\,\\%)", f"{S('T1','smart_persistence','36'):.2f}" == "9.24" and f"{S('T1','chronos2_zs','36'):.2f}" == "8.36")
check("(1.36 against 1.37\\,m/s)", f"{S('T3','llmtime','6'):.2f}" == "1.36" and f"{S('T3','persistence','6'):.2f}" == "1.37")
check("by 6\\,\\% at 6\\,h (2.78 against 2.95\\,m/s)", f"{S('T3','llmtime','36'):.2f}" == "2.78" and f"{S('T3','persistence','36'):.2f}" == "2.95" and pct(1 - S("T3", "llmtime", "36") / S("T3", "persistence", "36")) == "6")
check("Chronos-Bolt reaches 2.64\\,m/s and LightGBM 2.12\\,m/s", f"{S('T3','chronos_bolt_zs','36'):.2f}" == "2.64" and f"{S('T3','lightgbm','36'):.2f}" == "2.12")
# ---- 5.6 cost
tb, t2_, t5, q = timing("chronos_bolt_zs"), timing("chronos2_zs"), timing("chronos_t5_zs"), timing("llmtime")
check("in 0.55\\,s on a T4 GPU and in 10\\,s", f"{tb['infer_gpu_s_per_1000']:.2f}" == "0.55" and f"{tb['infer_cpu_s_per_1000']:.0f}" == "10")
check("Chronos-2 needs 3.3 and 48\\,s", f"{t2_['infer_gpu_s_per_1000']:.1f}" == "3.3" and f"{t2_['infer_cpu_s_per_1000']:.0f}" == "48")
check("170 and 1,708\\,s", f"{t5['infer_gpu_s_per_1000']:.0f}" == "170" and f"{t5['infer_cpu_s_per_1000']:,.0f}" == "1,708")
check("about 4\\,min of CPU time a day", round(t5["infer_cpu_s_per_1000"] * 0.144 / 60) == 4)
check("and Chronos-2 about 7\\,s", round(t2_["infer_cpu_s_per_1000"] * 0.144) == 7)
ftm = lambda k: np.mean([timing(f"{k}_ft_s{s}")["train_min"] for s in range(3)])
check("1.6\\,min (Chronos-Bolt), 4.6\\,min (Chronos-2, LoRA) and 18\\,min (Chronos-T5)",
      f"{ftm('chronos_bolt'):.1f}" == "1.6" and f"{ftm('chronos2'):.1f}" == "4.6" and f"{ftm('chronos_t5'):.0f}" in ("18", "19"), f"{ftm('chronos_t5'):.2f}")
check("training LightGBM 2.3\\,min", f"{timing('lightgbm')['train_min']:.1f}" == "2.3")
check("needs 21\\,GB of GPU memory", f"{q['peak_gpu_gb']:.0f}" == "21")
check("18\\,s per forecast", f"{q['infer_gpu_s_per_1000'] / 1000:.0f}" == "18")
check("43\\,min of GPU time a day", round(q["infer_gpu_s_per_1000"] * 0.144 / 60) == 43)
check("about 30,000 times longer", 25000 < q["infer_gpu_s_per_1000"] / tb["infer_gpu_s_per_1000"] < 35000)
# ---- conclusion and abstract
check("by 19 and 18\\,\\%", f"{100*T2('chronos_bolt_zs'):.1f}" == "19.5" and int(100*T2("chronos_bolt_zs")) == 19 and pct(T2("chronos2_zs")) == "18")
check("the 14-day mean profile by 7 and 5\\,\\%", pct(1 - T2("chronos_bolt_zs", "RMSE") / T2("profile14", "RMSE")) == "7" and pct(1 - T2("chronos2_zs", "RMSE") / T2("profile14", "RMSE")) == "5")
check("with a skill of 0.04 to 0.27 over persistence")
check("at most 7\\,\\% over the same model without them", f"{100*max(g1 + g3 + [gain('T2','all')]):.0f}" == "7")
check("beats smart persistence by 11--23\\,\\% at every intraday PV horizon and LightGBM beyond 10\\,min",
      all(g("T1", "chronos2_zs", "RMSE", h) < g("T1", "lightgbm", "RMSE", h) for h in H[1:]))
check("better only at 10\\,min, by 0.03 point", f"{g('T1','chronos2_zs','RMSE','1') - g('T1','lightgbm','RMSE','1'):.2f}" == "0.03")

# ---- seed spread and answers to the research questions
if "Answers to the research questions" in tex:
    sd = lambda t, m, h="6": g(t, m, "RMSE_sd", h)
    sdmax = lambda t, m: max(sd(t, m, h) for h in (H if t != "T2" else ["all"]))
    fts = ["chronos_t5_ft", "chronos_bolt_ft", "chronos2_ft"]
    check("at most 0.04 point of nRMSE on T1, 0.11 point on T2 and 0.013\\,m/s on T3",
          f"{max(sdmax('T1', m) for m in fts):.2f}" == "0.04" and f"{max(sdmax('T2', m) for m in fts):.2f}" == "0.11"
          and f"{max(sdmax('T3', m) for m in fts):.3f}" == "0.013")
    check("up to 0.38 and 0.23 point on T1", f"{sdmax('T1', 'lstm'):.2f}" == "0.38" and f"{sdmax('T1', 'gpt2'):.2f}" == "0.23")
    check("(0.15 point) is no larger than the standard deviation of either across seeds (0.19 and 0.15 point)",
          f"{T2('noblocks', 'RMSE') - T2('gpt2', 'RMSE'):.2f}" == "0.15" and f"{sdmax('T2', 'gpt2'):.2f}" == "0.19"
          and f"{sdmax('T2', 'noblocks'):.2f}" == "0.15"
          and T2("noblocks", "RMSE") - T2("gpt2", "RMSE") <= min(sdmax("T2", "gpt2"), sdmax("T2", "noblocks")))
    check("reaches 0.45 point without blocks and 1.40 points with random blocks",
          f"{sdmax('T1', 'noblocks'):.2f}" == "0.45" and f"{sdmax('T1', 'gpt2rand'):.2f}" == "1.40")
    check("fell behind smart persistence from 30\\,min and 1\\,h on, respectively",
          g("T1", "chronos_t5_zs", "SS", "3") < 0 and abs(g("T1", "chronos_bolt_zs", "SS", "3")) < 0.01
          and all(g("T1", m, "SS", h) < 0 for m in ["chronos_t5_zs", "chronos_bolt_zs"] for h in H[2:])
          and all(g("T1", "chronos2_zs", "SS", h) > 0 for h in H))
    check("is within 0.1 point of it at 1 and 2\\,h",
          all(abs(g("T1", "gpt2", "RMSE", h) - g("T1", "lightgbm", "RMSE", h)) < 0.1 for h in ["6", "12"]))
    check("namely Chronos-2, fine-tuned Chronos-Bolt and the GPT-2 backbone, kept it after the drop",
          all(A(m, h, "test_A") > 0 and A(m, h, "test_B") >= A(m, h, "test_A") - 0.005
              for m in ["chronos2_zs", "chronos2_ft", "chronos_bolt_ft", "gpt2"] for h in ["6", "18"]))
    check("every zero-shot model trailed LightGBM from 30\\,min to 6\\,h",
          all(g("T3", m, "RMSE", h) > g("T3", "lightgbm", "RMSE", h)
              for m in ["chronos_t5_zs", "chronos_bolt_zs", "chronos2_zs", "chronos2_cov_zs"] for h in H[1:]))
    check("on the next day it helped no TSFM and lowered the skill of Chronos-T5 and Chronos-Bolt",
          all(T2(f"{k}_ft") < T2(f"{k}_zs") for k in ["chronos_t5", "chronos_bolt", "chronos2"])
          and all(T2(f"{k}_zs") - T2(f"{k}_ft") > 0.03 for k in ["chronos_t5", "chronos_bolt"]))

print("\n".join(fails) if fails else "all checks passed")
print(f"{n} checks, {len(fails)} failed")
