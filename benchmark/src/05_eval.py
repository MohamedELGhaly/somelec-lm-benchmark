# ============================================================================
# 5. Evaluation (Section 4.4): nMAE/nRMSE (or MAE/RMSE), skill, CRPS, PICP/PINAW, Diebold-Mariano
# ============================================================================
import re
from scipy import stats

REFERENCE = {"T1": "smart_persistence", "T2": "diurnal_persistence", "T3": "persistence"}
PROB_REFERENCE = {"T1": "chpeen", "T2": "chpeen", "T3": "clim_deciles"}
# where the forecasts of each evaluation view come from
VIEW_SOURCES = {"test": ["test"], "test_A": ["test"], "test_B": ["test"], "subset": ["test", "subset"],
                "zs_curtail": ["zs_curtail"], "val": ["val"]}


def _views(td):
    v = {k: td.origins[k] for k in ["test", "test_A", "test_B", "subset", "zs_curtail", "val"] if k in td.origins}
    return v


def _rows(o, V):
    p = pd.Index(o).get_indexer(V)
    return None if (p < 0).any() else p


def _collect(name, view, V):
    """{base model: [one dict per seed with point (n,H) and q (n,H,9)]}, restricted and ordered to origins V.
    Negative forecasts are set to zero and quantiles sorted (no crossing)."""
    d = OUT / "preds" / name
    out, seen = {}, set()
    for src in VIEW_SOURCES[view]:
        for f in sorted(d.glob(f"*__{src}.npz")):
            m = f.name[: -len(f"__{src}.npz")]
            if m in seen:
                continue
            z = load_pred(name, m, src)
            idx = _rows(z["origins"], V)
            if idx is None:
                continue
            seen.add(m)
            p = {"model": m, "point": np.maximum(z["point"][idx], 0.0)}
            if "q" in z:
                p["q"] = np.sort(np.maximum(z["q"][idx].astype(np.float32), 0.0), axis=-1)
            out.setdefault(re.sub(r"_s\d+$", "", m), []).append(p)
    return out


def dm_test(d, days):
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold correction, applied to the daily means of the
    loss differential d (one value per target). Returns the two-sided p-value."""
    s = pd.Series(d).groupby(np.asarray(days)).mean().values
    n = len(s)
    if n < 10:
        return np.nan
    var = s.var(ddof=0)
    if not var > 0:
        return np.nan
    dm = s.mean() / np.sqrt(var / n)
    hln = dm * np.sqrt((n - 1) / n)          # h = 1 for daily means
    return float(2 * stats.t.sf(abs(hln), df=n - 1))


def prob_scores(q, y, scale, width_norm):
    """q (N, 9) sorted deciles, y (N,). CRPS ~ (2/9) sum of quantile scores; PICP and PINAW of [q0.1, q0.9]."""
    tau = np.asarray(QUANTILES)[None, :]
    qs = ((y[:, None] < q).astype(np.float32) - tau) * (q - y[:, None])
    crps = 2.0 * qs.mean(1).mean() * scale     # (2/9) * sum over 9 deciles = 2 * mean
    lo, hi = q[:, 0], q[:, -1]
    picp = 100.0 * np.mean((y >= lo) & (y <= hi))
    pinaw = 100.0 * np.mean(hi - lo) / width_norm
    return {"CRPS": crps, "PICP": picp, "PINAW": pinaw}


def evaluate(tasks):
    rows = []
    for name in TASKS:
        td = tasks[name]
        scale = 100.0 if td.solar else 1.0
        ref, pref = REFERENCE[name], PROB_REFERENCE[name]
        hsets = {"all": list(range(td.H))} if name == "T2" else {str(h): [h - 1] for h in HORIZONS_10MIN}
        for view, V in _views(td).items():
            groups = _collect(name, view, V)
            if ref not in groups:
                continue
            Y, S = td.tgt(V), td.scored(V)
            masks = {"all": S}
            if name == "T1":
                C = td.curtailed(V)
                masks["uncurt"], masks["curt"] = S & ~C, S & C
            day = td.idx[V].normalize().values
            for mk, M in masks.items():
                for hl, cols in hsets.items():
                    sel = M[:, cols]
                    if sel.sum() < 2:
                        continue
                    y = Y[:, cols][sel]
                    days = np.broadcast_to(day[:, None], sel.shape)[sel]
                    wnorm = 1.0 if td.solar else float(y.max() - y.min())
                    ref_se = (groups[ref][0]["point"][:, cols][sel] - y) ** 2
                    rmse_ref = float(np.sqrt(ref_se.mean()))
                    crps_ref = None
                    if pref in groups and "q" in groups[pref][0]:
                        crps_ref = prob_scores(groups[pref][0]["q"][:, cols][sel], y, scale, wnorm)["CRPS"]
                    for base, members in groups.items():
                        per_seed, se = [], []
                        for p in members:
                            e = p["point"][:, cols][sel] - y
                            if np.isnan(e).any():
                                break                      # model without forecasts at this horizon
                            r = {"MAE": float(np.abs(e).mean() * scale), "RMSE": float(np.sqrt((e ** 2).mean()) * scale)}
                            if "q" in p and not np.isnan(p["q"][:, cols][sel]).any():
                                r.update(prob_scores(p["q"][:, cols][sel], y, scale, wnorm))
                            per_seed.append(r)
                            se.append(e ** 2)
                        if len(per_seed) != len(members):
                            continue
                        avg = {k: float(np.mean([r[k] for r in per_seed])) for k in per_seed[0]}
                        avg["SS"] = 1.0 - avg["RMSE"] / (rmse_ref * scale) if rmse_ref > 0 else np.nan
                        if crps_ref and "CRPS" in avg:
                            avg["CRPSS"] = 1.0 - avg["CRPS"] / crps_ref
                        dlt = np.mean(se, axis=0) - ref_se
                        avg["DM_p"] = np.nan if base == ref else dm_test(dlt, days)
                        avg["DM_better"] = bool(dlt.mean() < 0)
                        if len(per_seed) > 1:
                            avg["RMSE_sd"] = float(np.std([r["RMSE"] for r in per_seed], ddof=1))
                        rows.append(dict(task=name, view=view, mask=mk, horizon=hl, model=base, n=int(len(y)),
                                         n_seeds=len(members), **avg))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "metrics" / "all_metrics.csv", index=False)
    log(f"evaluation: {len(df)} rows -> metrics/all_metrics.csv")
    return df
