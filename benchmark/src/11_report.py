# ============================================================================
# 11. Report: metrics, paper tables (CSV + LaTeX rows), skill figure, versions, results.zip
# ============================================================================
import zipfile

H_COLS = [str(h) for h in HORIZONS_10MIN]
H_LABEL = {"1": "10 min", "3": "30 min", "6": "1 h", "12": "2 h", "18": "3 h", "36": "6 h", "all": "all hours"}
NAMES = {
    "persistence": "Persistence", "smart_persistence": "Smart persistence", "diurnal_persistence": "Diurnal persistence",
    "profile14": "14-day mean profile", "climatology": "Climatology", "chpeen": "CH-PeEn",
    "clim_deciles": "Climatological deciles", "lightgbm": "LightGBM", "lstm": "LSTM",
    "chronos_t5_zs": "Chronos-T5 Small, ZS", "chronos_t5_ft": "Chronos-T5 Small, FT",
    "chronos_bolt_zs": "Chronos-Bolt Small, ZS", "chronos_bolt_ft": "Chronos-Bolt Small, FT",
    "chronos2_zs": "Chronos-2, ZS", "chronos2_cov_zs": "Chronos-2, ZS with covariates", "chronos2_ft": "Chronos-2, FT",
    "gpt2": "GPT-2 backbone", "gpt2rand": "GPT-2 ablation: random frozen blocks",
    "noblocks": "GPT-2 ablation: no GPT-2 blocks", "llmtime": "Qwen2.5-7B, LLMTime",
    "lightgbm_v1": "LightGBM, fixed P_ref scaling (first run)", "lstm_v1": "LSTM (first run)",
    "gpt2_v1": "GPT-2 backbone (first run)", "gpt2rand_v1": "GPT-2 random blocks (first run)",
    "noblocks_v1": "GPT-2 no blocks (first run)",
}


class M:
    """Lookup in the long metrics table."""

    def __init__(self, df):
        self.df = df.copy()
        self.df["horizon"] = self.df["horizon"].astype(str)
        self.ix = {(r.task, r.view, r.mask, r.horizon, r.model): r for r in self.df.itertuples(index=False)}

    def get(self, task, view, mask, horizon, model, col):
        r = self.ix.get((task, view, mask, str(horizon), model))
        v = getattr(r, col, np.nan) if r is not None else np.nan
        return float(v) if v is not None and np.isfinite(v) else np.nan


def _fmt(v, d):
    return "--" if not np.isfinite(v) else f"{v:.{d}f}"


def make_table(fname, spec, cols):
    """spec: list of (label, [models]) (several models are printed 'a / b'); cols: list of dicts with
    'name', 'get'(model) -> value, 'best' ('min', 'max' or None), 'd' (decimals), optional 'sig'(model) -> bool.
    Writes tables/<fname>.csv (one row per model) and tables/<fname>.tex (LaTeX rows for the paper)."""
    best = {}
    for c in cols:
        vals = np.array([c["get"](m) for _, ms in spec for m in ms], float)
        vals = np.round(vals[np.isfinite(vals)], c["d"])
        best[c["name"]] = (vals.min() if c["best"] == "min" else vals.max()) if c.get("best") and len(vals) else None
    tex, csv = [], []
    for label, ms in spec:
        cells = []
        for c in cols:
            parts = []
            for m in ms:
                v = c["get"](m)
                s = _fmt(v, c["d"])
                if np.isfinite(v) and c.get("sig") and c["sig"](m):
                    s += "$^{*}$"
                if np.isfinite(v) and best[c["name"]] is not None and round(v, c["d"]) == best[c["name"]]:
                    s = "\\textbf{" + s + "}"
                parts.append(s)
            cells.append(" / ".join(parts))
        tex.append(label + " & " + " & ".join(cells) + " \\\\")
        for m in ms:
            csv.append({"model": m, **{c["name"]: c["get"](m) for c in cols}})
    pd.DataFrame(csv).to_csv(OUT / "tables" / f"{fname}.csv", index=False)
    (OUT / "tables" / f"{fname}.tex").write_text("\n".join(tex) + "\n")
    return pd.DataFrame(csv)


def _sig(mt, task, view, mask, h):
    return lambda m: mt.get(task, view, mask, h, m, "DM_p") < 0.05


def report_tables(mt):
    out = {}
    # Table tab:t1, T1 nRMSE by horizon (full test period)
    spec = [("Persistence", ["persistence"]), ("Smart persistence (reference)", ["smart_persistence"]),
            ("LightGBM", ["lightgbm"]), ("LSTM", ["lstm"]),
            ("Chronos-T5 Small, ZS", ["chronos_t5_zs"]), ("Chronos-T5 Small, FT", ["chronos_t5_ft"]),
            ("Chronos-Bolt Small, ZS", ["chronos_bolt_zs"]), ("Chronos-Bolt Small, FT", ["chronos_bolt_ft"]),
            ("Chronos-2, ZS", ["chronos2_zs"]), ("Chronos-2, ZS with covariates", ["chronos2_cov_zs"]),
            ("Chronos-2, FT", ["chronos2_ft"]), ("GPT-2 backbone", ["gpt2"]),
            ("\\quad ablation: random frozen blocks", ["gpt2rand"]), ("\\quad ablation: no GPT-2 blocks", ["noblocks"])]
    cols = [dict(name=f"nRMSE_{H_LABEL[h]}", d=2, best="min", sig=_sig(mt, "T1", "test", "all", h),
                 get=(lambda m, h=h: mt.get("T1", "test", "all", h, m, "RMSE"))) for h in H_COLS]
    out["t1"] = make_table("tab_t1_nrmse", spec, cols)
    cols = [dict(name=f"SS_{H_LABEL[h]}", d=3, best="max",
                 get=(lambda m, h=h: mt.get("T1", "test", "all", h, m, "SS"))) for h in H_COLS]
    make_table("tab_t1_skill", spec, cols)

    # Table tab:t2t3 (a), T2
    spec = [("Diurnal persistence (reference)", ["diurnal_persistence"]), ("14-day mean profile", ["profile14"]),
            ("LightGBM", ["lightgbm"]), ("LSTM", ["lstm"]),
            ("Chronos-T5 Small, ZS / FT", ["chronos_t5_zs", "chronos_t5_ft"]),
            ("Chronos-Bolt Small, ZS / FT", ["chronos_bolt_zs", "chronos_bolt_ft"]),
            ("Chronos-2, ZS / ZS+cov. / FT", ["chronos2_zs", "chronos2_cov_zs", "chronos2_ft"]),
            ("GPT-2 backbone", ["gpt2"]), ("\\quad ablation: random frozen blocks", ["gpt2rand"]),
            ("\\quad ablation: no GPT-2 blocks", ["noblocks"])]
    cols = [dict(name="nMAE", d=2, best="min", get=lambda m: mt.get("T2", "test", "all", "all", m, "MAE")),
            dict(name="nRMSE", d=2, best="min", sig=_sig(mt, "T2", "test", "all", "all"),
                 get=lambda m: mt.get("T2", "test", "all", "all", m, "RMSE"))]
    for v, lab in [("test", "SS_test"), ("test_A", "SS_test_A"), ("test_B", "SS_test_B")]:
        cols.append(dict(name=lab, d=3, best="max", get=(lambda m, v=v: mt.get("T2", v, "all", "all", m, "SS"))))
    out["t2"] = make_table("tab_t2", spec, cols)

    # Table tab:t2t3 (b), T3 RMSE by horizon
    spec = [("Persistence (reference)", ["persistence"]), ("Climatology", ["climatology"]),
            ("LightGBM", ["lightgbm"]), ("LSTM", ["lstm"]),
            ("Chronos-T5 Small, ZS / FT", ["chronos_t5_zs", "chronos_t5_ft"]),
            ("Chronos-Bolt Small, ZS / FT", ["chronos_bolt_zs", "chronos_bolt_ft"]),
            ("Chronos-2, ZS / ZS+cov. / FT", ["chronos2_zs", "chronos2_cov_zs", "chronos2_ft"]),
            ("GPT-2 backbone", ["gpt2"]), ("\\quad ablation: random frozen blocks", ["gpt2rand"]),
            ("\\quad ablation: no GPT-2 blocks", ["noblocks"])]
    cols = [dict(name=f"RMSE_{H_LABEL[h]}", d=2, best="min", sig=_sig(mt, "T3", "test", "all", h),
                 get=(lambda m, h=h: mt.get("T3", "test", "all", h, m, "RMSE"))) for h in H_COLS]
    out["t3"] = make_table("tab_t3_rmse", spec, cols)
    cols = [dict(name=f"SS_{H_LABEL[h]}", d=3, best="max",
                 get=(lambda m, h=h: mt.get("T3", "test", "all", h, m, "SS"))) for h in H_COLS]
    make_table("tab_t3_skill", spec, cols)

    # Table tab:robust, T1 at 1 h and 3 h
    spec = [("Smart persistence", ["smart_persistence"]), ("LightGBM", ["lightgbm"]), ("LSTM", ["lstm"]),
            ("Chronos-T5, ZS", ["chronos_t5_zs"]), ("Chronos-Bolt, ZS", ["chronos_bolt_zs"]),
            ("Chronos-2, ZS", ["chronos2_zs"]), ("Chronos-Bolt, FT", ["chronos_bolt_ft"]),
            ("Chronos-2, FT", ["chronos2_ft"]), ("GPT-2 backbone", ["gpt2"])]
    cols = []
    for view, mask, lab, kind in [("test", "all", "test_all", "RMSE"), ("test", "uncurt", "test_uncurt", "RMSE"),
                                  ("zs_curtail", "curt", "window_curt", "RMSE"),
                                  ("zs_curtail", "uncurt", "window_uncurt", "RMSE"),
                                  ("test_A", "all", "SS_test_A", "SS"), ("test_B", "all", "SS_test_B", "SS")]:
        for h in ["6", "18"]:
            cols.append(dict(name=f"{lab}_{H_LABEL[h]}", d=2 if kind == "RMSE" else 3,
                             best="min" if kind == "RMSE" else None,
                             get=(lambda m, v=view, k=mask, h=h, c=kind: mt.get("T1", v, k, h, m, c))))
    df = make_table("tab_robust", spec, cols)
    # trained models have no forecasts on the curtailment window: print 'not applicable' in the LaTeX rows
    lines = (OUT / "tables" / "tab_robust.tex").read_text().splitlines()
    lines = [l.replace(" & -- & -- & -- & --", " & \\multicolumn{4}{c|}{not applicable}", 1) for l in lines]
    (OUT / "tables" / "tab_robust.tex").write_text("\n".join(lines) + "\n")

    # Table tab:prob
    spec = [("CH-PeEn / climatology", ["REF"]), ("LightGBM, quantile", ["lightgbm"]),
            ("Chronos-T5, ZS / FT", ["chronos_t5_zs", "chronos_t5_ft"]),
            ("Chronos-Bolt, ZS / FT", ["chronos_bolt_zs", "chronos_bolt_ft"]),
            ("Chronos-2, ZS / FT", ["chronos2_zs", "chronos2_ft"])]
    cols = []
    for task, h in [("T1", "6"), ("T2", "all"), ("T3", "6")]:
        for c, d, b in [("CRPS", 2 if task != "T3" else 3, "min"), ("PICP", 1, None), ("PINAW", 1, None)]:
            cols.append(dict(name=f"{task}_{c}", d=d, best=b,
                             get=(lambda m, t=task, h=h, c=c: mt.get(t, "test", "all", h,
                                                                       PROB_REFERENCE[t] if m == "REF" else m, c))))
    out["prob"] = make_table("tab_prob", spec, cols)

    # Route C comparison on the 500-origin subsets (reported in the text)
    spec = [(NAMES.get(m, m), [m]) for m in ["smart_persistence", "persistence", "lightgbm", "lstm", "chronos_t5_zs",
                                             "chronos_bolt_zs", "chronos2_zs", "chronos2_cov_zs", "chronos_t5_ft",
                                             "chronos_bolt_ft", "chronos2_ft", "gpt2", "llmtime"]]
    cols = []
    for task, lab in [("T1", "nRMSE"), ("T3", "RMSE")]:
        for h in ["6", "36"]:
            cols.append(dict(name=f"{task}_{lab}_{H_LABEL[h]}", d=2, best="min",
                             sig=(lambda m, t=task, h=h: mt.get(t, "subset", "all", h, m, "DM_p") < 0.05),
                             get=(lambda m, t=task, h=h: mt.get(t, "subset", "all", h, m, "RMSE"))))
    out["subset"] = make_table("tab_subset_llmtime", spec, cols)
    return out


def _timing(task, model):
    files = sorted((OUT / "timing").glob(f"{task}__{model}.json")) + \
        sorted((OUT / "timing").glob(f"{task}__{model}_s*.json"))
    recs = [json.loads(f.read_text()) for f in files]

    def avg(k):
        v = [r[k] for r in recs if r.get(k) is not None]
        return float(np.mean(v)) if v else np.nan
    return avg


def report_cost():
    def p(n):
        return "--" if not np.isfinite(n) else (f"{n / 1e9:.1f}B" if n >= 1e9 else f"{n / 1e6:.0f}M" if n >= 1e6
                                                 else f"{n / 1e6:.2f}M")
    rows, tex = [], []
    spec = [("LightGBM", "lightgbm", None), ("LSTM", "lstm", None),
            ("Chronos-T5 Small (ZS / FT)", "chronos_t5_zs", "chronos_t5_ft"),
            ("Chronos-Bolt Small (ZS / FT)", "chronos_bolt_zs", "chronos_bolt_ft"),
            ("Chronos-2 (ZS / FT)", "chronos2_zs", "chronos2_ft"),
            ("GPT-2 backbone", "gpt2", None), ("Qwen2.5-7B with LLMTime", "llmtime", None)]
    for label, m, mft in spec:
        a = _timing("T1", m)
        f = _timing("T1", mft) if mft else None
        train = f"-- / {_fmt(f('train_min'), 1)}" if mft else _fmt(a("train_min"), 1)
        gpu = _fmt(a("infer_gpu_s_per_1000"), 1)
        cpu = _fmt(a("infer_cpu_s_per_1000"), 1)
        mem = _fmt(max(a("peak_gpu_gb"), f("peak_gpu_gb") if mft else -1), 1) if np.isfinite(a("peak_gpu_gb")) else "--"
        rows.append(dict(model=label, params=a("params"), trainable=(f or a)("trainable"),
                         train_min=a("train_min") if not mft else f("train_min"),
                         infer_gpu_s_per_1000=a("infer_gpu_s_per_1000"), infer_cpu_s_per_1000=a("infer_cpu_s_per_1000"),
                         peak_gpu_gb=a("peak_gpu_gb"), ft_peak_gpu_gb=f("peak_gpu_gb") if mft else np.nan))
        tex.append(f"{label} & {p(a('params'))} & {train} & {gpu} & {cpu} & {mem} \\\\")
    pd.DataFrame(rows).to_csv(OUT / "tables" / "tab_cost.csv", index=False)
    (OUT / "tables" / "tab_cost.tex").write_text("\n".join(tex) + "\n")


def report_figure(mt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # categorical palette (validated for colour-vision deficiency, light background); markers carry identity too
    fam = [("lightgbm", "LightGBM", "#2a78d6", "o"), ("lstm", "LSTM", "#eb6834", "s"),
           ("chronos_t5", "Chronos-T5", "#1baf7a", "^"), ("chronos_bolt", "Chronos-Bolt", "#eda100", "v"),
           ("chronos2", "Chronos-2", "#e87ba4", "D"), ("gpt2", "GPT-2 backbone", "#008300", "P")]
    styles = {"": "-", "_ft": "-", "_zs": "--", "_cov_zs": ":"}
    x = np.arange(len(H_COLS))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=False)
    for ax, (task, title) in zip(axes, [("T1", "(a) T1, PV power vs smart persistence"),
                                         ("T3", "(b) T3, wind speed vs persistence")]):
        ax.axhline(0, color="#52514e", lw=0.8)
        for key, lab, col, mk in fam:
            sfx = [""] if key in ("lightgbm", "lstm", "gpt2") else (["_zs", "_cov_zs", "_ft"] if key == "chronos2" else ["_zs", "_ft"])
            for s in sfx:
                ys = [mt.get(task, "test", "all", h, key + s, "SS") for h in H_COLS]
                if not np.isfinite(ys).any():
                    continue
                name = lab + {"": "", "_zs": ", ZS", "_ft": ", FT", "_cov_zs": ", ZS + cov."}[s]
                ax.plot(x, ys, styles[s], color=col, marker=mk, ms=4, lw=1.4, label=name,
                        mfc="white" if s.endswith("zs") else col)
        ax.set_xticks(x, [H_LABEL[h] for h in H_COLS], fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Horizon", fontsize=8)
        ax.grid(axis="y", color="#e6e5e0", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Skill score", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    h2, l2 = axes[1].get_legend_handles_labels()
    for hh, ll in zip(h2, l2):
        if ll not in l:
            h.append(hh)
            l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.savefig(OUT / "figures" / "fig_skill.pdf", bbox_inches="tight")
    fig.savefig(OUT / "figures" / "fig_skill.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def report_versions():
    import importlib.metadata as md
    v = {"python": platform.python_version(), "platform": platform.platform(), "cpu_count": os.cpu_count(),
         "quick": QUICK, "seeds": SEEDS, "ft_seeds": FT_SEEDS, "models": MODELS, "p_ref_kw": P_REF}
    for pkg in ["torch", "transformers", "chronos-forecasting", "peft", "accelerate", "lightgbm", "numpy", "pandas",
                "scipy", "einops"]:
        try:
            v[pkg] = md.version(pkg)
        except Exception:
            v[pkg] = None
    try:
        import torch
        v["cuda"] = torch.version.cuda
        v["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        pass
    (OUT / "versions.json").write_text(json.dumps(v, indent=1))
    return v


def report_summary(mt, versions):
    L = ["# Results summary", "", f"Generated {time.strftime('%Y-%m-%d %H:%M')} UTC. QUICK = {QUICK}.", ""]
    for task, unit in [("T1", "nRMSE %"), ("T3", "RMSE m/s")]:
        L.append(f"## {task}: best model per horizon (test period, {unit})")
        for h in H_COLS:
            d = mt.df[(mt.df.task == task) & (mt.df.view == "test") & (mt.df["mask"] == "all") & (mt.df.horizon == h)
                      & ~mt.df.model.str.endswith("_v1")]
            if len(d):
                b = d.loc[d.RMSE.idxmin()]
                ref = d[d.model == REFERENCE[task]]
                L.append(f"- {H_LABEL[h]}: {NAMES.get(b.model, b.model)} {b.RMSE:.2f} (SS {b.SS:.3f}, "
                         f"DM p {b.DM_p:.3g}); reference {ref.RMSE.iloc[0]:.2f}" if len(ref) else "")
        L.append("")
    d = mt.df[(mt.df.task == "T2") & (mt.df.view == "test") & (mt.df["mask"] == "all")]
    if len(d):
        L.append("## T2 (test period, all hours; _v1 = first run, before the baseline revision)")
        for r in d.sort_values("RMSE").itertuples():
            L.append(f"- {NAMES.get(r.model, r.model)}: nMAE {r.MAE:.2f}, nRMSE {r.RMSE:.2f}, SS {r.SS:.3f}")
        L.append("")
    L.append("## Versions")
    L.append("```\n" + json.dumps(versions, indent=1) + "\n```")
    errs = OUT / "logs" / "errors.log"
    if errs.exists():
        L += ["", "## Errors", "See logs/errors.log; failed units:",
              *[l for l in errs.read_text().splitlines() if l.startswith("---")]]
    (OUT / "results_summary.md").write_text("\n".join(L) + "\n")


def run_report(tasks):
    df = evaluate(tasks)
    mt = M(df)
    report_tables(mt)
    report_cost()
    guard("figure", report_figure, mt)
    v = report_versions()
    report_summary(mt, v)
    # results.zip: everything; results_small.zip: everything except the forecasts (a few MB, easy to share)
    base = OUT.parent
    for zname, skip_preds in [("results.zip", False), ("results_small.zip", True)]:
        with zipfile.ZipFile(base / (OUT.name + zname[len("results"):]), "w", zipfile.ZIP_DEFLATED) as z:
            for f in OUT.rglob("*"):
                if f.is_file() and not (skip_preds and "preds" in f.relative_to(OUT).parts):
                    z.write(f, f.relative_to(OUT.parent))
    log(f"report written: {OUT}/tables, {OUT}/figures, {base}/{OUT.name}.zip and {OUT.name}_small.zip")
