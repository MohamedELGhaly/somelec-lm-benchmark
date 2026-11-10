# ============================================================================
# 4. Reference forecasts (Section 4.2): persistence, smart persistence, diurnal persistence,
#    14-day mean profile, climatology, CH-PeEn and climatological deciles
# ============================================================================
import re

SUNRISE_PCS = 0.05   # if mean P_cs over the last hour < 0.05 P_ref, use the previous day's clear-sky index


def save_pred(task, model, split, origins, point, q=None, extra=None):
    d = OUT / "preds" / task
    d.mkdir(parents=True, exist_ok=True)
    arrs = {"origins": np.asarray(origins), "point": np.asarray(point, np.float32)}
    if q is not None:
        arrs["q"] = np.asarray(q, np.float16)      # deciles in half precision keep the output small
    if extra:
        arrs.update(extra)
    np.savez_compressed(d / f"{model}__{split}.npz", **arrs)
    _REDONE.add((task, model, split))


_REDONE = set()


def have_pred(task, model, split):
    """True if the forecasts exist (and are not to be recomputed, see FORCE and REDO in the settings).
    Forecasts that REDO recomputes are first kept under the name <model>_v1 (e.g. lstm_v1_s0), so the report
    can compare the first and the revised version."""
    f = OUT / "preds" / task / f"{model}__{split}.npz"
    base = re.sub(r"_s\d+$", "", model)
    if base in REDO.get(task, []) and (task, model, split) not in _REDONE:
        seed = model[len(base):]
        old = OUT / "preds" / task / f"{base}_v1{seed}__{split}.npz"
        if f.exists() and not old.exists():
            shutil.copy2(f, old)
        return False
    return f.exists() and not FORCE


def load_pred(task, model, split):
    f = OUT / "preds" / task / f"{model}__{split}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return {k: z[k] for k in z.files}


def save_timing(task, model, **kw):
    """Cost record of one model and task (merged with earlier records of the same model)."""
    f = OUT / "timing" / f"{task}__{model}.json"
    rec = json.loads(f.read_text()) if f.exists() else {}
    for k, v in kw.items():
        rec[k] = v.item() if isinstance(v, np.generic) else v
    rec.update(task=task, model=model)
    f.write_text(json.dumps(rec, indent=1))


def guard(label, fn, *a, **kw):
    """Run one unit of work; log and keep going if it fails."""
    try:
        return fn(*a, **kw)
    except Exception as e:
        log(f"FAILED {label}: {e!r}")
        with open(OUT / "logs" / "errors.log", "a") as f:
            f.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} {label}\n{traceback.format_exc()}\n")
        return None


def ref_persistence(td, pos):
    last = td.ctx(pos)[:, -1]
    return np.repeat(last[:, None], td.H, axis=1)


def ref_smart_persistence(td, pos):
    """Eq. (1): clear-sky index averaged over the last hour (6 steps) times P_cs at the target time."""
    pos = np.asarray(pos)
    past = pos[:, None] - np.arange(5, -1, -1)[None, :]
    P = td.ctx(pos)[:, -6:]
    Pcs_past = td.pcs_at(pos, past)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = P.sum(1) / Pcs_past.sum(1)
    use_prev = (Pcs_past.mean(1) < SUNRISE_PCS) | ~np.isfinite(k)
    k = np.maximum(np.where(use_prev, td.kprev(pos), k), 0.0)
    return k[:, None] * td.pcs_at(pos, td.tpos(pos))


def ref_diurnal_persistence(td, pos):
    """T2: the hourly values of the previous day (the last 24 values of the context)."""
    return td.ctx(pos)[:, -24:].copy()


def ref_profile14(td, pos):
    """T2: mean of each hour over the 14 days of the context."""
    c = td.ctx(pos)
    return c.reshape(len(c), td.L // 24, 24).mean(1)


class Climatology:
    """T3: hour-of-day x month mean (point) and deciles (probabilistic) of the training period."""

    def __init__(self, td):
        a, b = SPLITS["wind"]["train"]
        m = (td.idx >= pd.Timestamp(a)) & (td.idx <= pd.Timestamp(b)) & np.isfinite(td.y)
        df = pd.DataFrame({"y": td.y[m], "mo": td.idx[m].month, "h": td.idx[m].hour})
        g = df.groupby(["mo", "h"])["y"]
        self.mean = np.full((13, 24), np.nan, np.float32)
        self.dec = np.full((13, 24, len(QUANTILES)), np.nan, np.float32)
        for (mo, h), s in g:
            self.mean[mo, h] = s.mean()
            self.dec[mo, h] = np.quantile(s.values, QUANTILES)
        allm = df["y"].mean()
        self.mean = np.where(np.isfinite(self.mean), self.mean, allm)
        self.dec = np.where(np.isfinite(self.dec), self.dec, np.quantile(df["y"], QUANTILES))
        self.td = td

    def predict(self, pos):
        tp = np.minimum(self.td.tpos(pos), len(self.td.y) - 1)
        t = self.td.idx[tp.ravel()]
        mo, h = t.month.values.reshape(tp.shape), t.hour.values.reshape(tp.shape)
        return self.mean[mo, h], self.dec[mo, h]


class CHPeEn:
    """Complete-history persistence ensemble (Yang 2019): deciles of the training clear-sky index at the same
    time of day, multiplied by P_cs at the target time."""

    def __init__(self, td):
        a, b = SPLITS["solar"]["train"]
        m = (td.idx >= pd.Timestamp(a)) & (td.idx <= pd.Timestamp(b))
        pcs_own = td.pcs_tab[td.day, td.slot]
        ok = m & np.isfinite(td.y) & (td.zen < DAYTIME_ZENITH_MAX) & (pcs_own > SUNRISE_PCS)
        k = td.y[ok] / pcs_own[ok]
        slots = td.slot[ok]
        spd = td.steps_per_day
        dec = np.full((spd, len(QUANTILES)), np.nan, np.float32)
        for s in range(spd):
            v = k[slots == s]
            if len(v) >= 20:
                dec[s] = np.quantile(v, QUANTILES)
        # slots without enough data (around sunrise/sunset): copy the nearest slot that has data
        good = np.where(np.isfinite(dec[:, 0]))[0]
        for s in range(spd):
            if not np.isfinite(dec[s, 0]) and len(good):
                dec[s] = dec[good[np.argmin(np.abs(good - s))]]
        self.dec, self.td = dec, td

    def predict(self, pos):
        tp = np.minimum(self.td.tpos(pos), len(self.td.y) - 1)
        pcs = self.td.pcs_at(pos, tp)
        q = self.dec[self.td.slot[tp]] * pcs[..., None]
        return q[..., 4], q


def run_references(tasks):
    for name in TASKS:
        td = tasks[name]
        splits = ["test", "zs_curtail"] if name == "T1" else ["test"]
        if name == "T1":
            ch = CHPeEn(td)
            models = {"persistence": lambda p: (ref_persistence(td, p), None),
                      "smart_persistence": lambda p: (ref_smart_persistence(td, p), None),
                      "chpeen": ch.predict}
        elif name == "T2":
            ch = CHPeEn(td)
            models = {"diurnal_persistence": lambda p: (ref_diurnal_persistence(td, p), None),
                      "profile14": lambda p: (ref_profile14(td, p), None),
                      "chpeen": ch.predict}
        else:
            cl = Climatology(td)
            models = {"persistence": lambda p: (ref_persistence(td, p), None),
                      "climatology": lambda p: (cl.predict(p)[0], None),
                      "clim_deciles": lambda p: cl.predict(p)}
        for split in splits + ["val"]:
            pos = td.origins[split]
            for m, f in models.items():
                if have_pred(name, m, split):
                    continue
                point, q = f(pos)
                save_pred(name, m, split, pos, point, q)
        log(f"references done for {name}")
