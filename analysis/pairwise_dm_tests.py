"""Pairwise Diebold-Mariano tests between the main models, with the same rules as the paper's evaluation
(squared-error loss, daily means, HLN correction, seed-averaged squared errors, scored targets only).
The output also holds a Newey-West p-value (7 daily lags) and the lag-1 autocorrelation of the daily series.
The Holm correction is applied afterwards to the tests reported in the paper (Table 7 and Section 5.3).
Usage: python pairwise_dm_tests.py <benchmark/src> <data dir> <results dir> <out csv>"""
import os, sys, re
from pathlib import Path
SRC, DATA, RES, OUTCSV = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
os.environ["SOMELEC_DATA"] = DATA; os.environ["SOMELEC_OUT"] = RES
g = {"__name__": "pairwise_ns"}
for f in ["01_config.py", "02_protocol.py", "03_data.py", "04_refs.py", "05_eval.py"]:
    code = (SRC / f).read_text()
    if f == "01_config.py":
        assert "QUICK = True\n" in code
        code = code.replace("QUICK = True\n", "QUICK = False\n", 1)
    exec(compile(code, str(SRC / f), "exec"), g)
np, pd = g["np"], g["pd"]
assert not g["QUICK"] and str(g["OUT"]) == RES, (g["QUICK"], g["OUT"])
tasks, P_REF = g["build_tasks"]()
dm_test, _collect, _views, HOR = g["dm_test"], g["_collect"], g["_views"], g["HORIZONS_10MIN"]
metrics = pd.read_csv(Path(RES) / "metrics" / "all_metrics.csv"); metrics["horizon"] = metrics["horizon"].astype(str)

PAIRS = {"T1": [("chronos2_zs", "lightgbm"), ("chronos2_zs", "chronos_bolt_ft"), ("chronos2_zs", "gpt2"),
                ("chronos2_zs", "chronos2_ft"), ("chronos2_zs", "lstm"), ("gpt2", "lightgbm"), ("gpt2", "noblocks"), ("gpt2", "gpt2rand")],
         "T2": [("chronos_bolt_zs", "chronos2_zs"), ("chronos_bolt_zs", "profile14"), ("chronos2_zs", "profile14"),
                ("chronos_bolt_zs", "lightgbm"), ("chronos2_zs", "lightgbm"), ("chronos2_zs", "chronos2_ft"),
                ("chronos_bolt_zs", "chronos_bolt_ft"), ("gpt2", "noblocks"), ("gpt2", "gpt2rand")],
         "T3": [("lightgbm", "chronos2_zs"), ("lightgbm", "chronos2_ft"), ("lightgbm", "chronos_bolt_ft"),
                ("lightgbm", "gpt2"), ("lightgbm", "lstm"), ("chronos2_ft", "chronos2_zs"), ("gpt2", "noblocks"), ("gpt2", "gpt2rand")]}
from scipy import stats as _st
def nw(d, days, L=7):
    x = pd.Series(d).groupby(np.asarray(days)).mean().values; n = len(x); e = x - x.mean()
    g0 = (e @ e) / n; lrv = g0
    for k in range(1, L + 1):
        lrv += 2 * (1 - k / (L + 1)) * (e[k:] @ e[:-k]) / n
    r1 = (e[1:] @ e[:-1]) / n / g0
    if lrv <= 0: return np.nan, r1
    t = x.mean() / np.sqrt(lrv / n)
    return float(2 * _st.t.sf(abs(t), df=n - 1)), float(r1)
rows, check = [], []
for name in ["T1", "T2", "T3"]:
    td = tasks[name]; scale = 100.0 if td.solar else 1.0; ref = g["REFERENCE"][name]
    hsets = {"all": list(range(td.H))} if name == "T2" else {str(h): [h - 1] for h in HOR}
    for view in ["test", "test_A", "test_B"]:
        if view not in td.origins: continue
        V = td.origins[view]; groups = _collect(name, view, V)
        Y, Sc = td.tgt(V), td.scored(V); day = td.idx[V].normalize().values
        for hl, cols in hsets.items():
            sel = Sc[:, cols]; y = Y[:, cols][sel]; days = np.broadcast_to(day[:, None], sel.shape)[sel]
            def se(m):
                return np.mean([(p["point"][:, cols][sel] - y) ** 2 for p in groups[m]], axis=0)
            def rmse(m):
                return float(np.mean([np.sqrt(((p["point"][:, cols][sel] - y) ** 2).mean()) for p in groups[m]]) * scale)
            if view == "test":   # validation against the published metrics: RMSE and DM p-value versus the reference
                for m in sorted(set(sum([list(p) for p in PAIRS[name]], []))):
                    r = metrics[(metrics.task == name) & (metrics.view == "test") & (metrics["mask"] == "all") & (metrics.horizon == hl) & (metrics.model == m)].iloc[0]
                    p = dm_test(se(m) - se(ref), days)
                    check.append((abs(rmse(m) - r.RMSE), abs(p - r.DM_p)))
            for a, b in PAIRS[name]:
                d = se(a) - se(b)
                p_nw, r1 = nw(d, days)
                rows.append(dict(task=name, view=view, horizon=hl, a=a, b=b, p_nw=p_nw, r1=r1, rmse_a=rmse(a), rmse_b=rmse(b),
                                 gain_pct=100 * (1 - rmse(a) / rmse(b)), p=dm_test(d, days), n=int(len(y)), n_days=int(len(np.unique(days)))))
c = np.array(check); print("validation against all_metrics.csv: %d cases, max |RMSE diff| = %.2e, max |p diff| = %.2e" % (len(c), c[:, 0].max(), c[:, 1].max()))
out = pd.DataFrame(rows); out.to_csv(OUTCSV, index=False); print("rows", len(out))
