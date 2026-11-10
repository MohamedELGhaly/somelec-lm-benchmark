"""Shared experimental protocol for the paper (used by data_stats.py and copied into the Kaggle notebook).

Everything that defines *what is evaluated* lives here, so the paper text, the statistics and the
experiments cannot drift apart: series, splits, horizons, forecast origins, masks and the normalising
constant.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- tasks
STEP = pd.Timedelta("10min")
HORIZONS_10MIN = [1, 3, 6, 12, 18, 36]            # 10 min, 30 min, 1 h, 2 h, 3 h, 6 h ahead
HORIZON_LABELS = {1: "10 min", 3: "30 min", 6: "1 h", 12: "2 h", 18: "3 h", 36: "6 h"}
CONTEXT_10MIN = 512                               # 85.3 h of history (Chronos-T5 context limit)
CONTEXT_HOURLY = 336                              # 14 days of hourly history for next-day forecasts
MIN_CONTEXT_FRACTION = 0.9                        # an origin needs >= 90 % of its context observed
DAYTIME_ZENITH_MAX = 85.0                         # solar targets scored only when zenith < 85 deg

SPLITS = {
    "solar": {  # tasks T1 (10-min intraday) and T2 (hourly next-day)
        "train": ("2019-07-14", "2021-04-30 23:59"),
        "val": ("2021-05-01", "2021-07-13 23:59"),
        "test": ("2022-06-07", "2023-05-23 23:59"),
        "test_A": ("2022-06-07", "2022-08-31 23:59"),   # before the September 2022 capacity loss
        "test_B": ("2022-09-01", "2023-05-23 23:59"),   # after it
        # zero-shot models only: the curtailment-rich period (inside train/val, so never used for trained models)
        "zs_curtail": ("2020-10-01", "2021-07-13 23:59"),
    },
    "wind": {   # task T3 (10-min intraday wind speed, mast 1 top level)
        "train": ("2015-09-01", "2017-08-31 23:59"),
        "val": ("2017-09-01", "2017-11-30 23:59"),
        "test": ("2021-01-01", "2023-05-23 23:59"),
    },
}


def load_solar_10min(path: str) -> pd.DataFrame:
    """10-min solar table on a complete 10-min grid (gaps become NaN rows)."""
    d = pd.read_csv(path, index_col=0, parse_dates=True)
    grid = pd.date_range("2019-07-14 00:00", "2023-05-23 23:50", freq=STEP)
    d = d.reindex(grid)
    d["P_site_kW"] = d["P_site_kW"].clip(lower=0)   # night-time auxiliary consumption (about -138 kW) -> 0
    # solar geometry and clear-sky irradiance are deterministic: recompute them for the gap rows
    from solar_geometry import solar_position, clearsky_ghi_haurwitz  # noqa: E402  (pipeline module)
    sp = solar_position(grid)
    d["solar_zenith_deg"] = sp["solar_zenith_deg"].values
    d["clearsky_ghi_W_m2"] = clearsky_ghi_haurwitz(d["solar_zenith_deg"].values)
    return d


def load_solar_hourly(path: str) -> pd.DataFrame:
    d = pd.read_csv(path, index_col=0, parse_dates=True)
    grid = pd.date_range("2019-07-14 00:00", "2023-05-23 23:00", freq="1h")
    d = d.reindex(grid)
    d["P_site_kW"] = d["P_site_kW"].clip(lower=0)
    from solar_geometry import solar_position, clearsky_ghi_haurwitz  # noqa: E402
    sp = solar_position(grid + pd.Timedelta("30min"))   # hourly means: geometry at mid-hour
    d["solar_zenith_deg"] = sp["solar_zenith_deg"].values
    d["clearsky_ghi_W_m2"] = clearsky_ghi_haurwitz(d["solar_zenith_deg"].values)
    return d


def load_wind_10min(path: str) -> pd.DataFrame:
    d = pd.read_csv(path, index_col=0, parse_dates=True)
    grid = pd.date_range("2015-09-01 00:00", "2023-05-23 23:50", freq=STEP)
    d = d.reindex(grid)
    # Top-anemometer spike check: the 10-min mean of level 1 is removed when it exceeds 15 m/s while every
    # available lower level of the same mast reads less than one eighth of it (a sensor or logger fault; real
    # gust fronts raise all levels together). It removes 2 values, on 13 Aug 2022 (gust 46.6 m/s, levels 2-3 at 1.5 m/s).
    low = d[["m1_h2_ws_mean", "m1_h3_ws_mean"]].max(axis=1)
    bad = (d["m1_h1_ws_mean"] > 15) & low.notna() & (d["m1_h1_ws_mean"] > 8 * low)
    d.loc[bad, ["m1_h1_ws_mean", "m1_h1_ws_max", "m1_h1_ws_min"]] = np.nan
    return d


def p_ref_kw(solar10: pd.DataFrame) -> float:
    """Normalising constant: 99.9th percentile of daytime AC power in the solar TRAINING period."""
    a, b = SPLITS["solar"]["train"]
    x = solar10.loc[a:b]
    day = x["solar_zenith_deg"] < DAYTIME_ZENITH_MAX
    return float(x.loc[day, "P_site_kW"].quantile(0.999))


def hourly_origins(index: pd.DatetimeIndex, start: str, end: str) -> pd.DatetimeIndex:
    o = pd.date_range(pd.Timestamp(start).ceil("1h"), pd.Timestamp(end).floor("1h"), freq="1h")
    return o.intersection(index)


def dayahead_origins(index: pd.DatetimeIndex, start: str, end: str) -> pd.DatetimeIndex:
    """T2: one forecast per target day d, issued at 00:00 of d. The origin is the last hourly value of day d-1
    (23:00-24:00), so the context ends at 00:00 and the 24 targets are the hours 00:00-23:00 of day d."""
    days = pd.date_range(pd.Timestamp(start).ceil("1D"), pd.Timestamp(end).floor("1D"), freq="1D")
    return (days - pd.Timedelta("1h")).intersection(index)


def context_ok(series: pd.Series, origins: pd.DatetimeIndex, context_len: int,
               min_frac: float = MIN_CONTEXT_FRACTION) -> np.ndarray:
    """True where the `context_len` values ending AT the origin (inclusive) are >= min_frac observed."""
    obs = series.notna().astype(float)
    frac = obs.rolling(context_len, min_periods=context_len).mean()
    return (frac.reindex(origins) >= min_frac).fillna(False).values


def target_index(origins: pd.DatetimeIndex, h: int, step: pd.Timedelta = STEP) -> pd.DatetimeIndex:
    return origins + h * step


def solar_scored(d: pd.DataFrame, targets: pd.DatetimeIndex) -> np.ndarray:
    """A solar target is scored when it is daytime (zenith < 85 deg) and the power is observed."""
    t = d.reindex(targets)
    return ((t["solar_zenith_deg"] < DAYTIME_ZENITH_MAX) & t["P_site_kW"].notna()).values


def curtailed(d: pd.DataFrame, targets: pd.DatetimeIndex) -> np.ndarray:
    """A target counts as curtailed when any minute of its interval was flagged (flag exists from Oct 2020)."""
    return (d.reindex(targets)["curtailed_share"].fillna(0) > 0).values
