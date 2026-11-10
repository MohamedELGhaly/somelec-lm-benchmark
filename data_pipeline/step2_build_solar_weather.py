"""Step 2: merge cached 1-min tables into clean solar + weather datasets (1-min, 10-min, hourly, daily) and run QC."""
import sys, glob, pickle, json
from pathlib import Path
import numpy as np, pandas as pd
from common import data_root, circ_resample
from solar_geometry import solar_position, clearsky_ghi_haurwitz
ROOT = data_root(); cache = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT/'processed'/'_cache'
OUT = ROOT / 'processed'; OUT.mkdir(exist_ok=True)
def load(prefixes):
    fr = [pickle.load(open(p, 'rb'))[0] for p in sorted(cache.glob('*.pkl')) if p.name.split('__')[0] in prefixes]
    df = pd.concat(fr).groupby(level=0).mean().sort_index()
    df.index.name = 'timestamp_utc'; return df
summary = {}
# ---------------- SOLAR ----------------
sol = load(['solarA', 'solarB', 'solarC', 'solarD'])
cols = ['P_site_kW', 'P_A_kW', 'P_B_kW', 'P_C_kW', 'irr_plant_W_m2', 'poa_W_m2', 'ghi_W_m2', 't_module_C', 't_air_C', 'E_A_counter', 'E_B_counter', 'E_C_counter']
sol = sol[[c for c in cols if c in sol.columns]]
dead = [c for c in sol.columns if sol[c].abs().max() == 0]          # e.g. POA/GHI tags of 2019-2020 are zero everywhere
sol = sol.drop(columns=dead); summary['dropped_all_zero_columns'] = dead
for c, (lo, hi) in {'P_site_kW': (-2000, 45000), 'P_A_kW': (-1000, 16000), 'P_B_kW': (-1000, 16000), 'P_C_kW': (-1000, 16000),
                    'irr_plant_W_m2': (-10, 1500), 't_module_C': (0, 85), 't_air_C': (5, 50)}.items():
    if c in sol: bad = (sol[c] < lo) | (sol[c] > hi); summary[c + '_out_of_range_set_NaN'] = int(bad.sum()); sol.loc[bad, c] = np.nan
sp = solar_position(sol.index)
sol['solar_zenith_deg'] = sp['solar_zenith_deg'].round(3).values
sol['clearsky_ghi_W_m2'] = clearsky_ghi_haurwitz(sp['solar_zenith_deg'].values).round(1)
sol.round(3).to_csv(OUT / 'solar_plant_1min.csv.gz', compression='gzip')
s10 = circ_resample(sol.drop(columns=['solar_zenith_deg', 'clearsky_ghi_W_m2']), '10min', 0.5)
s10 = s10.reindex(pd.date_range(s10.index.min(), s10.index.max(), freq='10min', name='timestamp_utc'))
sp10 = solar_position(s10.index + pd.Timedelta('5min'))  # geometry at window centre
s10['solar_zenith_deg'] = sp10['solar_zenith_deg'].round(3).values; s10['clearsky_ghi_W_m2'] = clearsky_ghi_haurwitz(sp10['solar_zenith_deg'].values).round(1)
s10.round(3).to_csv(OUT / 'solar_plant_10min.csv')
s60 = circ_resample(sol.drop(columns=['solar_zenith_deg', 'clearsky_ghi_W_m2']), '60min', 0.5)
s60 = s60.reindex(pd.date_range(s60.index.min(), s60.index.max(), freq='60min', name='timestamp_utc'))
sp60 = solar_position(s60.index + pd.Timedelta('30min'))
s60['solar_zenith_deg'] = sp60['solar_zenith_deg'].round(3).values; s60['clearsky_ghi_W_m2'] = clearsky_ghi_haurwitz(sp60['solar_zenith_deg'].values).round(1)
s60.round(3).to_csv(OUT / 'solar_plant_hourly.csv')
# daily energy (kWh) from 1-min power, only for days with >= 95% of daytime minutes present
day = sol[sol.solar_zenith_deg < 90]
dE = (day['P_site_kW'].clip(lower=0).resample('1D').sum() / 60).rename('E_site_kWh_from_P')
cov = (day['P_site_kW'].resample('1D').count() / day['solar_zenith_deg'].resample('1D').count()).rename('daytime_coverage')
irrE = (day['irr_plant_W_m2'].clip(lower=0).resample('1D').sum() / 60 / 1000).rename('H_plant_kWh_m2')
daily = pd.concat([dE, irrE, cov], axis=1); daily = daily[daily.daytime_coverage > 0]
daily.loc[daily.daytime_coverage < 0.95, ['E_site_kWh_from_P', 'H_plant_kWh_m2']] = np.nan
daily.round(3).to_csv(OUT / 'solar_plant_daily.csv')
# ---------------- WEATHER ----------------
wx = load(['wx1', 'wx2'])
wx = wx[['t_air_C', 't_module_C', 'rh_pct', 'p_hPa', 'ws_m_s', 'wd_deg', 'precip_counter']]
for c, (lo, hi) in {'t_air_C': (5, 50), 't_module_C': (0, 85), 'rh_pct': (0, 100.5), 'p_hPa': (980, 1040), 'ws_m_s': (0, 40), 'wd_deg': (0, 360)}.items():
    bad = (wx[c] < lo) | (wx[c] > hi); summary['wx_' + c + '_out_of_range_set_NaN'] = int(bad.sum()); wx.loc[bad, c] = np.nan
wx.round(3).to_csv(OUT / 'weather_station_1min.csv.gz', compression='gzip')
w10 = circ_resample(wx, '10min', 0.5); w10 = w10.reindex(pd.date_range(w10.index.min(), w10.index.max(), freq='10min', name='timestamp_utc'))
w10.round(3).to_csv(OUT / 'weather_station_10min.csv')
w60 = circ_resample(wx, '60min', 0.5); w60 = w60.reindex(pd.date_range(w60.index.min(), w60.index.max(), freq='60min', name='timestamp_utc'))
w60.round(3).to_csv(OUT / 'weather_station_hourly.csv')
# ---------------- MERGED forecasting tables (solar + weather) ----------------
for tag, a, b in [('10min', s10, w10), ('hourly', s60, w60)]:
    m = a[['P_site_kW', 'irr_plant_W_m2', 'solar_zenith_deg', 'clearsky_ghi_W_m2']].join(
        b.add_prefix('wx_'), how='left')
    m = m[m[['P_site_kW', 'irr_plant_W_m2']].notna().any(axis=1) | m.filter(like='wx_').notna().any(axis=1)]
    m.round(3).to_csv(OUT / f'solar_forecasting_dataset_{tag}.csv')
    summary[f'merged_{tag}_rows'] = len(m)
# ---------------- QC / understanding ----------------
d = sol[sol.solar_zenith_deg < 85]
summary['solar_1min_rows'] = len(sol); summary['weather_1min_rows'] = len(wx)
for c in [c for c in ['P_site_kW', 'P_A_kW', 'P_B_kW', 'P_C_kW', 'irr_plant_W_m2', 't_module_C', 't_air_C'] if c in sol]:
    s = sol[c].dropna()
    summary[c] = {'first': str(s.index.min()), 'last': str(s.index.max()), 'n_min': len(s), 'p01': round(s.quantile(.01), 1),
                  'p50_day': round(d[c].dropna().median(), 1), 'p99': round(s.quantile(.99), 1), 'p999': round(s.quantile(.999), 1), 'max': round(s.max(), 1)}
night = sol[sol.solar_zenith_deg > 100]['P_site_kW'].dropna()
summary['P_site_night_median_kW'] = round(night.median(), 1)
# time-zone check: irradiance-weighted centre of each clear-ish day vs theoretical solar noon (UTC)
res = []
for col in ['irr_plant_W_m2', 'P_site_kW']:
    x = sol[[col, 'solar_zenith_deg']].dropna(); x = x[x[col] > 20]
    g = x.groupby(x.index.date)
    for dte, grp in g:
        if len(grp) < 500: continue
        mins = grp.index.hour * 60 + grp.index.minute
        centre = np.average(mins, weights=grp[col])
        noon = solar_position(pd.DatetimeIndex([pd.Timestamp(dte) + pd.Timedelta('12h')]))['solar_noon_utc_min'].iloc[0]
        res.append((col, centre - noon))
r = pd.DataFrame(res, columns=['var', 'offset_min'])
summary['solar_noon_offset_minutes(median, data-centre minus theoretical UTC noon)'] = r.groupby('var')['offset_min'].median().round(1).to_dict()
# which sensor is irr_plant? compare monthly 99th-percentile around noon
noon_win = sol[(sol.solar_zenith_deg < 60)]
mm = noon_win.groupby(noon_win.index.month)[['irr_plant_W_m2', 'clearsky_ghi_W_m2']].quantile(.99).round(0)
summary['monthly_p99_irradiance_by_sensor'] = mm.to_dict()
# coverage per month
cov_tab = pd.DataFrame({
  'solar_P_min': sol['P_site_kW'].resample('MS').count(),
  'solar_irr_plant_min': sol['irr_plant_W_m2'].resample('MS').count(),
  'solar_tmodule_2019_2020_min': sol['t_module_C'].resample('MS').count(),
  'weather_min': wx['t_air_C'].resample('MS').count()}).fillna(0)
cov_tab = (cov_tab.div(cov_tab.index.days_in_month * 1440, axis=0) * 100).round(1)
cov_tab.to_csv(OUT / '_coverage_by_month_percent_solar_weather.csv')
summary['weather_stats'] = {c: {'p01': round(wx[c].quantile(.01), 2), 'p50': round(wx[c].median(), 2), 'p99': round(wx[c].quantile(.99), 2)} for c in ['t_air_C', 't_module_C', 'rh_pct', 'p_hPa', 'ws_m_s']}
summary['daily_energy_MWh'] = {'n_full_days': int(daily.E_site_kWh_from_P.notna().sum()), 'median': round(daily.E_site_kWh_from_P.median()/1000, 1), 'p95': round(daily.E_site_kWh_from_P.quantile(.95)/1000, 1)}
json.dump(summary, open(OUT / '_qc_summary_solar_weather.json', 'w'), indent=1, default=str)
print(json.dumps(summary, indent=1, default=str)); print(cov_tab.to_string())
