"""Step 4: build clean wind-farm datasets from cached parses + QC summary."""
import sys, pickle, json
from pathlib import Path
import numpy as np, pandas as pd
from common import data_root
ROOT = data_root(); cache = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT/'processed'/'_cache'
OUT = ROOT / 'processed'
fr = [pickle.load(open(p, 'rb')) for p in sorted(cache.glob('wind__metmast_*.pkl'))]
m = pd.concat(fr).groupby(level=0).mean().sort_index(); m.index.name = 'timestamp_utc'
m.index = m.index.round('10min'); m = m.groupby(level=0).mean()
qc = {'raw_10min_rows': len(m)}
flags = {}
for mast in (1, 2):
    for h in (1, 2, 3):
        p = f'm{mast}_h{h}_'
        if p + 'ws_mean' in m:
            dead = (m[p + 'ws_mean'] == 0) & (m.get(p + 'ws_max', 0) == 0)
            flags[p + 'ws_dead'] = int(dead.sum())
            m.loc[dead, [c for c in m.columns if c.startswith(p + 'ws')]] = np.nan
            bad = (m[p + 'ws_mean'] < 0) | (m[p + 'ws_mean'] > 40); m.loc[bad, [c for c in m.columns if c.startswith(p + 'ws')]] = np.nan
        if p + 'wd_mean' in m:
            dead = (m[p + 'wd_mean'] == 0) & (m.get(p + 'wd_std', 0) == 0)
            flags[p + 'wd_dead'] = int(dead.sum())
            m.loc[dead | (m[p + 'wd_mean'] < 0) | (m[p + 'wd_mean'] > 360), [c for c in m.columns if c.startswith(p + 'wd')]] = np.nan
    for v, lo, hi in [('t_C', 5, 50), ('rh_pct', 0, 100.5), ('p_hPa', 980, 1040), ('rho_kg_m3', 1.0, 1.3)]:
        c = f'm{mast}_{v}'
        if c in m: bad = (m[c] < lo) | (m[c] > hi); flags[c + '_out_of_range'] = int(bad.sum()); m.loc[bad, c] = np.nan
m = m.dropna(axis=1, how='all')
order = sorted(m.columns, key=lambda c: (c[:2], c[3:5] if c[3] == 'h' else 'z', c))
m = m[order]
parts = []
for a, b in [('2015-09-01', '2017-11-10 23:50'), ('2021-01-01', '2023-05-23 23:50')]:
    parts.append(m.loc[a:b].reindex(pd.date_range(a, b, freq='10min', name='timestamp_utc')))
mm = pd.concat(parts)
mm.round(3).to_csv(OUT / 'wind_metmast_10min.csv')
qc['flags'] = flags; qc['columns'] = list(mm.columns)
cov = mm.filter(regex=r'_ws_mean$').resample('MS').count().div(mm.resample('MS').size(), axis=0).mul(100).round(1)
cov = cov[cov.sum(axis=1) > 0]; cov.to_csv(OUT / '_coverage_by_month_percent_wind_masts.csv')
qc['mean_ws_by_height'] = {p: {c: round(mm.loc[a:b, c].mean(), 2) for c in mm.filter(regex=r'_ws_mean$').columns}
                           for p, (a, b) in {'2015-2017': ('2015', '2017'), '2021-2023': ('2021', '2023')}.items()}
qc['valid_10min_by_height'] = {c: int(mm[c].notna().sum()) for c in mm.filter(regex=r'_ws_mean$').columns}
qc['corr_m1h1_vs_m2h1'] = round(mm['m1_h1_ws_mean'].corr(mm['m2_h1_ws_mean']), 3) if 'm2_h1_ws_mean' in mm else None
qc['corr_m1h1_vs_m2h2'] = round(mm['m1_h1_ws_mean'].corr(mm['m2_h2_ws_mean']), 3) if 'm2_h2_ws_mean' in mm else None
# --- turbine daily energy
td = pickle.load(open(cache / 'wind__turbine_daily.pkl', 'rb')).astype(float)
td.index = pd.to_datetime(td.index); td.index.name = 'date'
td.to_csv(OUT / 'wind_turbine_daily_energy_kWh_RAW.csv')
cap = 2000 * 24
invalid = (td < 0) | (td > cap * 1.02)
qc['turbine_invalid_values'] = {k: int(v) for k, v in invalid.sum().items()}
qc['turbine_missing_days'] = {k: int(v) for k, v in td.isna().sum().items()}
tc = td.mask(invalid)
tc.to_csv(OUT / 'wind_turbine_daily_energy_kWh_CLEAN.csv')
qc['turbine_capacity_factor_pct_clean'] = {k: round(100 * tc[k].mean() / cap, 1) for k in tc.columns}
qc['farm_days_all15_valid'] = int(tc.notna().all(axis=1).sum())
qc['farm_capacity_factor_pct_all15_valid_days'] = round(100 * tc[tc.notna().all(axis=1)].sum(axis=1).mean() / (15 * cap), 1)
# daily join: farm energy + mast daily means
dm = mm.loc['2021':].filter(regex=r'_(ws_mean|wd_mean|t_C|rh_pct|p_hPa|rho_kg_m3)$')
cnt = dm.filter(regex=r'_ws_mean$').resample('1D').count()
dmean = dm.resample('1D').mean().where(cnt.reindex(columns=dm.columns, fill_value=144).min(axis=1).ge(0), np.nan)
dws = dm.filter(regex=r'_ws_mean$').resample('1D').mean().where(cnt >= 120)
daily = pd.concat([tc.add_prefix('E_').add_suffix('_kWh'), tc.sum(axis=1, min_count=15).rename('E_farm_kWh_all15'),
                   tc.notna().sum(axis=1).rename('n_turbines_valid'), dws.add_suffix('_daily'),
                   dm.filter(regex=r'_(t_C|rh_pct|p_hPa|rho_kg_m3)$').resample('1D').mean().add_suffix('_daily')], axis=1).loc['2021-01-01':'2023-05-23']
daily.round(3).to_csv(OUT / 'wind_daily_dataset.csv')
ok = daily[['E_farm_kWh_all15', 'm1_h1_ws_mean_daily']].dropna()
qc['daily_corr_farm_energy_vs_m1h1_ws'] = round(ok.corr().iloc[0, 1], 3); qc['daily_n_overlap'] = len(ok)
json.dump(qc, open(OUT / '_qc_summary_wind.json', 'w'), indent=1, default=str)
print(json.dumps(qc, indent=1, default=str)); print(cov.to_string())
