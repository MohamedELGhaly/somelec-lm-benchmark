# ============================================================================
# 3. Data: series, origins, windows, empirical clear-sky power, covariates
# ============================================================================
def log(*a):
    msg = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(OUT / "logs" / "run.log", "a") as f:
        f.write(msg + "\n")


def interp_rows(X):
    """Linear interpolation of NaNs inside each row (a context window); edges take the nearest value.
    Only values of the same window are used, so nothing from after the origin leaks in."""
    X = np.array(X, dtype=np.float32, copy=True)
    bad = np.isnan(X)
    rows = np.where(bad.any(axis=1))[0]
    xs = np.arange(X.shape[1])
    for r in rows:
        m = ~bad[r]
        if m.sum() == 0:
            X[r] = 0.0
        else:
            X[r, ~m] = np.interp(xs[~m], xs[m], X[r, m])
    return X


class TaskData:
    """Everything a model needs for one task. Positions refer to the regular time grid `idx`."""

    def __init__(self, name, idx, y, L, H, solar, zen=None, csghi=None, curt=None):
        self.name, self.idx, self.L, self.H, self.solar = name, idx, L, H, solar
        self.y = np.asarray(y, dtype=np.float32)
        self.ypad = np.concatenate([self.y, np.full(H, np.nan, np.float32)])
        self.steps_per_day = int(pd.Timedelta("1D") / (idx[1] - idx[0]))
        self.zen = None if zen is None else np.asarray(zen, dtype=np.float32)
        self.csghi = None if csghi is None else np.asarray(csghi, dtype=np.float32)
        self.curt = None if curt is None else np.asarray(curt, dtype=bool)
        self.day = ((idx - idx[0].normalize()) // pd.Timedelta("1D")).values.astype(int)
        self.slot = np.arange(len(idx)) % self.steps_per_day
        self.origins = {}
        if solar:
            self._build_pcs()

    # ---------- windows
    def ctx(self, pos, L=None):
        L = L or self.L
        pos = np.asarray(pos)
        w = np.lib.stride_tricks.sliding_window_view(self.y, L)
        return interp_rows(w[pos - L + 1])

    def tgt(self, pos):
        pos = np.asarray(pos)
        w = np.lib.stride_tricks.sliding_window_view(self.ypad, self.H)
        return np.array(w[pos + 1], dtype=np.float32)

    def tpos(self, pos):
        return np.asarray(pos)[:, None] + 1 + np.arange(self.H)[None, :]

    def scored(self, pos):
        """(n, H) mask: target observed and, for solar, in daytime."""
        tp = np.minimum(self.tpos(pos), len(self.y) - 1)
        ok = ~np.isnan(self.tgt(pos))
        if self.solar:
            ok &= self.zen[tp] < DAYTIME_ZENITH_MAX
        return ok

    def curtailed(self, pos):
        tp = np.minimum(self.tpos(pos), len(self.y) - 1)
        return self.curt[tp] if self.curt is not None else np.zeros(tp.shape, bool)

    # ---------- empirical clear-sky power (Section 4.2): per day, the 95th percentile of the power at each time of
    # day over the 30 most recent days with data before that day
    def _build_pcs(self, n_days=30, q=95):
        spd = self.steps_per_day
        D = self.y.reshape(-1, spd)
        Z = self.zen.reshape(-1, spd) < DAYTIME_ZENITH_MAX
        cov = (np.isfinite(D) & Z).sum(1) / np.maximum(Z.sum(1), 1)
        valid = np.where(cov >= 0.5)[0]
        tab = np.full(D.shape, np.nan, np.float32)
        for d in range(D.shape[0]):
            prev = valid[valid < d][-n_days:]
            if len(prev) >= 3:
                tab[d] = np.nanpercentile(D[prev], q, axis=0)
        tab = np.where(Z, tab, 0.0)                     # zero at night
        self.pcs_tab = np.nan_to_num(tab, nan=0.0).astype(np.float32)
        # capacity scale of each day: the peak of its P_cs table, i.e. the plant's recent clear-sky output
        # (about 0.95 P_ref in 2019-21, 0.55 after the September 2022 capacity loss); carried forward over
        # days without a table
        cap = self.pcs_tab.max(1)
        cap = pd.Series(np.where(cap > 0.05, cap, np.nan)).ffill().bfill().fillna(1.0).values
        self.cap = cap.astype(np.float32)
        # daily mean clear-sky index of each day (used for the sunrise rule of smart persistence)
        P = np.where(Z & np.isfinite(D) & (self.pcs_tab > 0.05), D, np.nan)
        C = np.where(np.isfinite(P), self.pcs_tab, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            k = np.nansum(P, 1) / np.nansum(C, 1)
        k[(np.isfinite(P).sum(1) < spd // 8)] = np.nan
        self.kday = k.astype(np.float32)

    def tday(self, origin_pos):
        """Day whose P_cs table a forecast may use: the day of the first target. Every day before it is complete
        when the forecast is issued (the context ends at the start of the first target interval)."""
        return self.day[np.minimum(np.asarray(origin_pos) + 1, len(self.y) - 1)]

    def scale(self, origin_pos):
        """Capacity scale of each forecast (solar: peak of the forecast day's P_cs table; wind: 1)."""
        if not self.solar:
            return np.ones(len(np.atleast_1d(origin_pos)), np.float32)
        return self.cap[self.tday(origin_pos)]

    def pcs_at(self, origin_pos, target_pos):
        """P_cs at the given times, from the table of the forecast's day. Shapes broadcast."""
        d = self.tday(origin_pos)
        s = self.slot[np.clip(np.asarray(target_pos), 0, len(self.y) - 1)]
        return self.pcs_tab[d[..., None] if np.ndim(target_pos) > np.ndim(origin_pos) else d, s]

    def kprev(self, origin_pos):
        """Mean clear-sky index of the most recent previous day that has one (up to 7 days back), else 1."""
        d = self.tday(origin_pos)
        out = np.full(len(d), np.nan, np.float32)
        for back in range(1, 8):
            k = self.kday[np.maximum(d - back, 0)]
            out = np.where(np.isnan(out), k, out)
        return np.nan_to_num(out, nan=1.0)

    # ---------- covariates known at any time (deterministic)
    def static_cov(self):
        """Covariates that depend only on the time stamp, for every grid position: array (N, k) and names."""
        if getattr(self, "_scov", None) is None:
            t = self.idx
            tod = ((t.hour * 60 + t.minute) / 1440.0).values
            doy = ((t.dayofyear - 1) / 365.25).values
            cols = [np.sin(2 * np.pi * tod), np.cos(2 * np.pi * tod), np.sin(2 * np.pi * doy), np.cos(2 * np.pi * doy)]
            names = ["tod_sin", "tod_cos", "doy_sin", "doy_cos"]
            if self.solar:
                cols += [self.zen / 90.0, self.csghi / 1000.0]
                names += ["zenith", "cs_ghi"]
            self._scov = (np.stack(cols, 1).astype(np.float32), names)
        return self._scov

    def covariates(self, pos_matrix, origin_pos):
        """dict name -> array shaped like pos_matrix: time of day and day of year (sin, cos) and, for solar,
        zenith angle, clear-sky GHI and P_cs from the forecast day's table. All are known in advance."""
        pm = np.clip(np.asarray(pos_matrix), 0, len(self.y) - 1)
        S, names = self.static_cov()
        cov = {n: S[pm, i] for i, n in enumerate(names)}
        if self.solar:
            d = self.tday(origin_pos).reshape(-1, *([1] * (pm.ndim - 1)))
            cov["pcs"] = self.pcs_tab[np.broadcast_to(d, pm.shape), self.slot[pm]]
        return cov


def build_tasks():
    s10 = load_solar_10min(DATA_DIR / "solar_forecasting_dataset_10min.csv")
    s1h = load_solar_hourly(DATA_DIR / "solar_forecasting_dataset_hourly.csv")
    w10 = load_wind_10min(DATA_DIR / "wind_metmast_10min.csv")
    P_REF = p_ref_kw(s10)
    log(f"P_ref = {P_REF:.1f} kW")
    tasks = {}
    t1 = TaskData("T1", s10.index, s10["P_site_kW"].values / P_REF, CONTEXT_10MIN, H_INTRADAY, True,
                  s10["solar_zenith_deg"].values, s10["clearsky_ghi_W_m2"].values,
                  (s10["curtailed_share"].fillna(0) > 0).values)
    t2 = TaskData("T2", s1h.index, s1h["P_site_kW"].values / P_REF, CONTEXT_HOURLY, H_DAYAHEAD, True,
                  s1h["solar_zenith_deg"].values, s1h["clearsky_ghi_W_m2"].values)
    t3 = TaskData("T3", w10.index, w10["m1_h1_ws_mean"].values, CONTEXT_10MIN, H_INTRADAY, False)
    pos_of = lambda td, ts: td.idx.get_indexer(ts)
    for td, kind in [(t1, "solar"), (t3, "wind")]:
        s = pd.Series(td.y, index=td.idx)
        for split, (a, b) in SPLITS[kind].items():
            o = hourly_origins(td.idx, a, b)
            o = o[context_ok(s, o, td.L)]
            td.origins[split] = pos_of(td, o)
        for split in ["train", "val"]:
            a, b = SPLITS[kind][split]
            o = all_origins(td.idx, a, b)
            o = o[context_ok(s, o, td.L)]
            td.origins[split + "_all"] = pos_of(td, o)
    # T2: one forecast per target day d, issued at 00:00 of d. The context ends with the hourly mean of
    # 23:00-24:00 on day d-1 (the origin position), and the 24 targets are the hours 00:00-23:00 of day d.
    s = pd.Series(t2.y, index=t2.idx)
    for split, (a, b) in SPLITS["solar"].items():
        if split == "zs_curtail":
            continue
        o = dayahead_origins(t2.idx, a, b)
        o = o[context_ok(s, o, t2.L)]
        t2.origins[split] = pos_of(t2, o)
    t2.origins["train_all"], t2.origins["val_all"] = t2.origins["train"], t2.origins["val"]
    for td in (t1, t2, t3):
        tasks[td.name] = td
    # 500-origin subsets for route C (origins with at least one scored target at the scored horizons)
    rng = np.random.default_rng(SUBSET_SEED)
    for name in ["T1", "T3"]:
        td = tasks[name]
        o = td.origins["test"]
        sc = td.scored(o)[:, [h - 1 for h in HORIZONS_10MIN]].any(1)
        cand = o[sc]
        td.origins["subset"] = np.sort(rng.choice(cand, size=min(SUBSET_N, len(cand)), replace=False))
    if QUICK:   # small, evenly spread samples; test_A, test_B and the subset stay inside the sampled test set
        f = float(os.environ.get("SOMELEC_QUICK_SCALE", "1"))     # < 1 only for tests on a laptop CPU
        for td in tasks.values():
            for k, v in td.origins.items():
                if k in ("test_A", "test_B", "subset"):
                    continue
                n = int({"train_all": 3000, "val_all": 800}.get(k, 300) * f)
                if td.name == "T2":
                    n = min(n, 120)
                if len(v) > n:
                    td.origins[k] = v[np.linspace(0, len(v) - 1, n).astype(int)]
            for k in ("test_A", "test_B", "subset"):
                if k in td.origins:
                    td.origins[k] = np.intersect1d(td.origins[k], td.origins["test"])
            if "subset" in td.origins:
                td.origins["subset"] = td.origins["test"][np.linspace(0, len(td.origins["test"]) - 1, SUBSET_N).astype(int)]
    return tasks, P_REF


def describe(tasks):
    rows = []
    for td in tasks.values():
        for k, v in td.origins.items():
            r = {"task": td.name, "origins": k, "n": len(v)}
            if td.name in ("T1", "T3") and k in ("train", "val", "test", "test_A", "test_B", "zs_curtail"):
                sc = td.scored(v)
                for h in HORIZONS_10MIN:
                    r[f"scored_h{h}"] = int(sc[:, h - 1].sum())
                    if td.name == "T1":
                        r[f"curt_h{h}"] = int((sc[:, h - 1] & td.curtailed(v)[:, h - 1]).sum())
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "metrics" / "origins_and_targets.csv", index=False)
    return df
