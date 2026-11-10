"""Descriptive statistics and data figures for the paper's Data and Methods sections.

No forecasting is done here. Outputs:
  out/data_stats.json            numbers quoted in the paper
  figs/fig_coverage.pdf          record coverage with the train / validation / test periods
  figs/fig_operations.pdf        monthly peak power and monthly curtailed share
  figs/fig_example_days.pdf      three typical days (clear, variable, curtailed)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_pipeline"))   # solar_geometry.py from the data pipeline
sys.path.insert(0, str(ROOT / "analysis"))
import protocol as P                              # noqa: E402
from solar_geometry import solar_position         # noqa: E402

DATA, FIGS, OUT = ROOT / "data", ROOT / "figs", ROOT / "out"
FIGS.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)

# validated categorical slots (dataviz reference palette, light mode) + ink
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight",
})

stats = {}

# ------------------------------------------------------------------ load
s10 = P.load_solar_10min(DATA / "solar_forecasting_dataset_10min.csv")
s1h = P.load_solar_hourly(DATA / "solar_forecasting_dataset_hourly.csv")
w10 = P.load_wind_10min(DATA / "wind_metmast_10min.csv")
P_REF = P.p_ref_kw(s10)
stats["P_ref_kW_train_p999_daytime"] = round(P_REF, 1)
stats["P_max_kW_all"] = round(float(s10.P_site_kW.max()), 1)

# ------------------------------------------------------------------ stream summaries
def stream(series: pd.Series, name: str):
    v = series.dropna()
    return {"name": name, "first": str(v.index.min()), "last": str(v.index.max()),
            "n_valid_10min": int(v.size)}

stats["streams"] = [
    stream(s10.P_site_kW, "PV AC power"),
    stream(s10.irr_plant_W_m2, "plane-of-array irradiance"),
    stream(s10.wx_t_air_C, "weather station air temperature"),
    stream(w10.m1_h1_ws_mean, "mast 1 top-level wind speed"),
]
for k in ["train", "val", "test", "test_A", "test_B"]:
    a, b = P.SPLITS["solar"][k]
    x = s10.loc[a:b]
    day = x.solar_zenith_deg < P.DAYTIME_ZENITH_MAX
    stats[f"solar_{k}_daytime_power_values"] = int((x.P_site_kW.notna() & day).sum())
    stats[f"solar_{k}_days_with_power"] = int(x.P_site_kW.notna().groupby(x.index.date).any().sum())
for k in ["train", "val", "test"]:
    a, b = P.SPLITS["wind"][k]
    x = w10.loc[a:b, "m1_h1_ws_mean"]
    stats[f"wind_{k}_values"] = int(x.notna().sum())
    stats[f"wind_{k}_coverage_pct"] = round(100 * x.notna().mean(), 1)
    stats[f"wind_{k}_mean_m_s"] = round(float(x.mean()), 2)
    stats[f"wind_{k}_std_m_s"] = round(float(x.std()), 2)

# ------------------------------------------------------------------ forecast origins and scored targets
def solar_origin_counts(split):
    a, b = P.SPLITS["solar"][split]
    o = P.hourly_origins(s10.index, a, b)
    o = o[P.context_ok(s10.P_site_kW, o, P.CONTEXT_10MIN)]
    res = {"origins": int(len(o))}
    for h in P.HORIZONS_10MIN:
        t = P.target_index(o, h)
        sc = P.solar_scored(s10, t)
        cu = P.curtailed(s10, t) & sc
        res[f"h{h}_scored"] = int(sc.sum())
        res[f"h{h}_scored_curtailed"] = int(cu.sum())
    return res

for split in ["test", "test_A", "test_B", "val", "train", "zs_curtail"]:
    stats[f"T1_{split}"] = solar_origin_counts(split)

def dayahead_counts(split):
    a, b = P.SPLITS["solar"][split]
    o = P.dayahead_origins(s1h.index, a, b)
    ok = P.context_ok(s1h.P_site_kW, o, P.CONTEXT_HOURLY)
    o = o[ok]
    n_sc = 0
    for h in range(1, 25):
        t = o + pd.Timedelta(hours=h)
        tt = s1h.reindex(t)
        n_sc += int(((tt.solar_zenith_deg < P.DAYTIME_ZENITH_MAX) & tt.P_site_kW.notna()).sum())
    return {"days": int(len(o)), "scored_hours": n_sc}

for split in ["test", "test_A", "test_B", "val", "train"]:
    stats[f"T2_{split}"] = dayahead_counts(split)

for split in ["train", "val", "test"]:
    a, b = P.SPLITS["wind"][split]
    o = P.hourly_origins(w10.index, a, b)
    o = o[P.context_ok(w10.m1_h1_ws_mean, o, P.CONTEXT_10MIN)]
    stats[f"T3_{split}"] = {"origins": int(len(o))}
    for h in P.HORIZONS_10MIN:
        t = P.target_index(o, h)
        stats[f"T3_{split}"][f"h{h}_scored"] = int(w10.m1_h1_ws_mean.reindex(t).notna().sum())

# share of scored daytime 10-min targets that are curtailed, per evaluation window
for split in ["test", "zs_curtail"]:
    a, b = P.SPLITS["solar"][split]
    x = s10.loc[a:b]
    d = x[(x.solar_zenith_deg < P.DAYTIME_ZENITH_MAX) & x.P_site_kW.notna()]
    stats[f"{split}_daytime_10min_curtailed_pct"] = round(100 * float((d.curtailed_share.fillna(0) > 0).mean()), 2)

# ------------------------------------------------------------------ curtailment by month (1-min flags)
f1 = pd.read_csv(DATA / "solar_curtailment_flag_1min.csv.gz", index_col=0, parse_dates=True)["curtailed_flag"]
zen = solar_position(f1.index)["solar_zenith_deg"].values
day_min = pd.Series(zen < 75, index=f1.index)          # same daytime rule as the curtailment detector
monthly_curt = (f1[day_min].groupby(f1[day_min].index.to_period("M")).mean() * 100).round(2)
monthly_curt = monthly_curt[f1[day_min].groupby(f1[day_min].index.to_period("M")).size() > 3000]
stats["curtailed_share_pct_by_month"] = {str(k): float(v) for k, v in monthly_curt.items()}
ts = s10.loc[P.SPLITS["solar"]["test"][0]:P.SPLITS["solar"]["test"][1]]
dts = ts[(ts.solar_zenith_deg < P.DAYTIME_ZENITH_MAX) & ts.P_site_kW.notna()]
stats["T1_test_daytime_10min_curtailed_pct"] = round(100 * float((dts.curtailed_share.fillna(0) > 0).mean()), 2)

peaks = pd.read_csv(DATA / "_monthly_peak_power.csv")
peaks = peaks[peaks.solar_coverage_pct >= 30]
stats["monthly_peak_MW"] = dict(zip(peaks.timestamp_utc, peaks.P_p99_MW_irr_gt_800))

json.dump(stats, open(OUT / "data_stats.json", "w"), indent=1)
print(json.dumps(stats, indent=1))

# ================================================================== FIGURE 1: coverage and splits
def segments(series: pd.Series, min_frac=0.5):
    """Contiguous runs of days with >= min_frac of values observed."""
    cov = series.notna().groupby(series.index.floor("D")).mean()
    on = cov >= min_frac
    segs, start, prev = [], None, None
    for d, v in on.items():
        if v and start is None:
            start = d
        if (not v) and start is not None:
            segs.append((start, prev + pd.Timedelta("1D"))); start = None
        prev = d
    if start is not None:
        segs.append((start, prev + pd.Timedelta("1D")))
    return segs

rows = [("PV AC power", s10.P_site_kW), ("POA irradiance", s10.irr_plant_W_m2),
        ("Weather station", s10.wx_t_air_C), ("Mast wind speed", w10.m1_h1_ws_mean)]
fig, ax = plt.subplots(figsize=(6.4, 2.35))
ax.grid(False)
yy = {name: i for i, (name, _) in enumerate(rows[::-1])}
split_cols = {"train": BLUE, "val": ORANGE, "test": AQUA}
for name, ser in rows:
    y = yy[name]
    for a0, b0 in segments(ser):
        ax.broken_barh([(mdates.date2num(a0), mdates.date2num(b0) - mdates.date2num(a0))], (y - 0.28, 0.56),
                       facecolors=INK2, linewidth=0)
# split shading: solar periods behind the three solar rows, wind periods behind the wind row
for task, rows_y in [("solar", (yy["Weather station"] - 0.45, 3 - 0.1)), ("wind", (yy["Mast wind speed"] - 0.45, 0.9))]:
    for k in ["train", "val", "test"]:
        a, b = P.SPLITS[task][k]
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), ymin=(rows_y[0] + 0.5) / 4, ymax=(rows_y[0] + 0.5 + rows_y[1]) / 4,
                   color=split_cols[k], alpha=0.22, linewidth=0)
ax.set_yticks(list(yy.values())); ax.set_yticklabels(list(yy.keys()))
ax.set_ylim(-0.5, len(rows) - 0.5)
ax.set_xlim(pd.Timestamp("2015-08-01"), pd.Timestamp("2023-07-01"))
ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=INK2, label="data recorded"),
                   Patch(color=BLUE, alpha=0.35, label="training"),
                   Patch(color=ORANGE, alpha=0.35, label="validation"),
                   Patch(color=AQUA, alpha=0.35, label="test")],
          ncol=4, loc="lower center", bbox_to_anchor=(0.45, 1.0), fontsize=8, handlelength=1.2)
fig.savefig(FIGS / "fig_coverage.pdf"); fig.savefig(FIGS / "fig_coverage.png", dpi=160)
plt.close(fig)

# ================================================================== FIGURE 2: operations (two panels, one axis each)
pk = pd.Series(stats["monthly_peak_MW"]); pk.index = pd.PeriodIndex(pk.index, freq="M").to_timestamp() + pd.Timedelta("14D")
cu = monthly_curt.copy(); cu.index = cu.index.to_timestamp() + pd.Timedelta("14D")
fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 3.4), sharex=True, gridspec_kw={"height_ratios": [1.25, 1]})
# break the line across the 2021-2022 data gap
for part in [pk[: "2021-12-31"], pk["2022-01-01":]]:
    a1.plot(part.index, part.values, color=BLUE, linewidth=2, marker="o", markersize=4)
a1.set_ylabel("Peak AC power (MW)")
a1.set_ylim(15, 40)
a1.annotate("Sep 2022: about 21 MW", xy=(pd.Timestamp("2022-09-15"), 21.2), xytext=(pd.Timestamp("2021-08-20"), 18.0),
            fontsize=8, color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8))
a1.set_title("a) Monthly 99th-percentile power when POA irradiance > 800 W/m²", loc="left", fontsize=9, color=INK)
for part in [cu[: "2021-12-31"], cu["2022-01-01":]]:
    a2.bar(part.index, part.values, width=22, color=ORANGE, linewidth=0)
a2.set_ylabel("Curtailed (%)")
a2.set_title("b) Share of daytime minutes flagged as curtailed", loc="left", fontsize=9, color=INK)
a2.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
a2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.setp(a2.get_xticklabels(), rotation=0, fontsize=7.5)
a2.set_xlim(pd.Timestamp("2020-09-15"), pd.Timestamp("2023-06-15"))
a2.axvspan(pd.Timestamp("2021-07-20"), pd.Timestamp("2022-06-01"), color=GRID, alpha=0.6, linewidth=0)
a2.text(pd.Timestamp("2021-12-10"), a2.get_ylim()[1] * 0.8, "no data", ha="center", fontsize=8, color=MUTED)
a1.axvspan(pd.Timestamp("2021-07-20"), pd.Timestamp("2022-06-01"), color=GRID, alpha=0.6, linewidth=0)
fig.tight_layout(h_pad=0.6)
fig.savefig(FIGS / "fig_operations.pdf"); fig.savefig(FIGS / "fig_operations.png", dpi=160)
plt.close(fig)

# ================================================================== FIGURE 3: three typical days
x = s10.loc["2020-10-01":].copy()
x["date"] = x.index.date
g = x[x.solar_zenith_deg < 80].groupby("date")
daily = pd.DataFrame({
    "n": g.P_site_kW.count(),
    "poa_kwh": g.irr_plant_W_m2.sum() / 6000.0,
    "rough": g.irr_plant_W_m2.apply(lambda v: np.nanmean(np.abs(np.diff(v.values))) if v.notna().sum() > 2 else np.nan),
    "rough_p": g.P_site_kW.apply(lambda v: np.nanmean(np.abs(np.diff(v.values))) / P_REF * 1000 if v.notna().sum() > 2 else np.nan),
    "curt": g.curtailed_share.apply(lambda v: np.nansum(v.values)),
})
daily = daily[daily.n >= 60]
cand = daily[(daily.curt == 0) & (daily.poa_kwh > daily.poa_kwh.quantile(0.6))]
clear_day = (cand.rough + cand.rough_p).sort_values().index[0]   # smooth irradiance AND smooth power
var_day = daily[(daily.curt == 0)].sort_values("rough", ascending=False).index[0]
curt_day = daily.sort_values("curt", ascending=False).index[0]
stats["example_days"] = {"clear": str(clear_day), "variable": str(var_day), "curtailed": str(curt_day)}
json.dump(stats, open(OUT / "data_stats.json", "w"), indent=1)

fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.25), sharey=True)
for ax, (lab, day) in zip(axs, [("Clear", clear_day), ("Variable", var_day), ("Curtailed", curt_day)]):
    dd = x[x.date == day]
    dd = dd[(dd.index.hour >= 6) & (dd.index.hour <= 20)]
    hrs = dd.index.hour + dd.index.minute / 60
    ax.plot(hrs, dd.irr_plant_W_m2 / 1000.0, color=ORANGE, linewidth=1.6, linestyle="--", label="POA irradiance / 1000 W/m²")
    ax.plot(hrs, dd.P_site_kW / P_REF, color=BLUE, linewidth=2, label="AC power / $P_{ref}$")
    ax.set_title(f"{lab}: {pd.Timestamp(day):%d %b %Y}", fontsize=8.5, color=INK, loc="left")
    ax.set_xlim(6, 20); ax.set_xticks([8, 12, 16, 20]); ax.set_xlabel("Hour (UTC)")
    ax.set_ylim(0, 1.15)
axs[0].set_ylabel("Per unit")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h[::-1], l[::-1], ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.98), fontsize=8)
fig.tight_layout(w_pad=0.8)
fig.savefig(FIGS / "fig_example_days.pdf"); fig.savefig(FIGS / "fig_example_days.png", dpi=160)
plt.close(fig)
print("example days", stats["example_days"])
