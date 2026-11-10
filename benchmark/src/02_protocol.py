# ============================================================================
# 2. Protocol (same rules as analysis/protocol.py and the paper, Sections 3.4 and 4.1)
# ============================================================================
STEP = pd.Timedelta("10min")
HORIZONS_10MIN = [1, 3, 6, 12, 18, 36]            # 10 min, 30 min, 1 h, 2 h, 3 h, 6 h ahead
HORIZON_LABELS = {1: "10 min", 3: "30 min", 6: "1 h", 12: "2 h", 18: "3 h", 36: "6 h"}
H_INTRADAY = 36                                   # T1 and T3 forecast 36 steps (6 h)
H_DAYAHEAD = 24                                   # T2 forecasts 24 hourly values
CONTEXT_10MIN = 512                               # 85.3 h of history (Chronos-T5 context limit)
CONTEXT_HOURLY = 336                              # 14 days of hourly history for next-day forecasts
MIN_CONTEXT_FRACTION = 0.9                        # an origin needs >= 90 % of its context observed
DAYTIME_ZENITH_MAX = 85.0                         # solar targets scored only when zenith < 85 deg

SPLITS = {
    "solar": {
        "train": ("2019-07-14", "2021-04-30 23:59"),
        "val": ("2021-05-01", "2021-07-13 23:59"),
        "test": ("2022-06-07", "2023-05-23 23:59"),
        "test_A": ("2022-06-07", "2022-08-31 23:59"),   # before the September 2022 capacity loss
        "test_B": ("2022-09-01", "2023-05-23 23:59"),   # after it
        "zs_curtail": ("2020-10-01", "2021-07-13 23:59"),  # zero-shot models and references only
    },
    "wind": {
        "train": ("2015-09-01", "2017-08-31 23:59"),
        "val": ("2017-09-01", "2017-11-30 23:59"),
        "test": ("2021-01-01", "2023-05-23 23:59"),
    },
}

# ---- solar geometry (Spencer series) and Haurwitz clear-sky GHI; timestamps are UTC
LAT, LON = 18.093, -15.891


def solar_zenith(idx):
    idx = pd.DatetimeIndex(idx)
    doy = idx.dayofyear.values
    hr = idx.hour.values + idx.minute.values / 60
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
           - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    tst = hr * 60 + eot + 4 * LON
    ha = np.deg2rad(tst / 4 - 180)
    la = np.deg2rad(LAT)
    cosz = np.clip(np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha), -1, 1)
    return np.rad2deg(np.arccos(cosz))


def clearsky_ghi_haurwitz(zen_deg):
    cz = np.cos(np.deg2rad(zen_deg))
    return np.where(cz > 0, 1098 * cz * np.exp(-0.057 / np.where(cz > 0, cz, 1)), 0.0)


def load_solar_10min(path):
    d = pd.read_csv(path, index_col=0, parse_dates=True)
    grid = pd.date_range("2019-07-14 00:00", "2023-05-23 23:50", freq=STEP)
    d = d.reindex(grid)
    d["P_site_kW"] = d["P_site_kW"].clip(lower=0)   # night-time auxiliary consumption -> 0
    d["solar_zenith_deg"] = solar_zenith(grid)
    d["clearsky_ghi_W_m2"] = clearsky_ghi_haurwitz(d["solar_zenith_deg"].values)
    return d


def load_solar_hourly(path):
    d = pd.read_csv(path, index_col=0, parse_dates=True)
    grid = pd.date_range("2019-07-14 00:00", "2023-05-23 23:00", freq="1h")
    d = d.reindex(grid)
    d["P_site_kW"] = d["P_site_kW"].clip(lower=0)
    d["solar_zenith_deg"] = solar_zenith(grid + pd.Timedelta("30min"))   # hourly means: geometry at mid-hour
    d["clearsky_ghi_W_m2"] = clearsky_ghi_haurwitz(d["solar_zenith_deg"].values)
    return d


def load_wind_10min(path):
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


def p_ref_kw(solar10):
    """Normalising constant: 99.9th percentile of daytime AC power in the solar TRAINING period."""
    a, b = SPLITS["solar"]["train"]
    x = solar10.loc[a:b]
    day = x["solar_zenith_deg"] < DAYTIME_ZENITH_MAX
    return float(x.loc[day, "P_site_kW"].quantile(0.999))


def hourly_origins(index, start, end):
    o = pd.date_range(pd.Timestamp(start).ceil("1h"), pd.Timestamp(end).floor("1h"), freq="1h")
    return o.intersection(index)


def all_origins(index, start, end):
    """Every 10-min (or hourly) time stamp of the period: origins for training the trained models."""
    return index[(index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))]


def dayahead_origins(index, start, end):
    """T2: one forecast per target day d, issued at 00:00 of d. The origin is the last hourly value of day d-1
    (23:00-24:00), so the context ends at 00:00 and the 24 targets are the hours 00:00-23:00 of day d."""
    days = pd.date_range(pd.Timestamp(start).ceil("1D"), pd.Timestamp(end).floor("1D"), freq="1D")
    return (days - pd.Timedelta("1h")).intersection(index)


def context_ok(series, origins, context_len, min_frac=MIN_CONTEXT_FRACTION):
    """True where the `context_len` values ending AT the origin (inclusive) are >= min_frac observed."""
    obs = series.notna().astype(float)
    frac = obs.rolling(context_len, min_periods=context_len).mean()
    return (frac.reindex(origins) >= min_frac).fillna(False).values
