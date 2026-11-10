"""Step 6: flag curtailment (power flat while irradiance varies), add the flag to the forecasting tables,
and compute the monthly peak-power series.
Rule: over a 15-min window, power range < 0.4 % of capacity (p99.9 of daytime power), power > 3 MW,
POA > 400 W/m2 with a range > 25 W/m2, and power/POA below 92 % of its 30-day median."""
import json
import numpy as np, pandas as pd
from common import data_root
P = data_root() / 'processed'
s = pd.read_csv(P / 'solar_plant_1min.csv.gz', index_col=0, parse_dates=True,
                usecols=['timestamp_utc', 'P_site_kW', 'irr_plant_W_m2', 'solar_zenith_deg'])
day_all = s[s.solar_zenith_deg < 80]
cap = float(day_all.P_site_kW.quantile(.999))
x = s.loc['2020-10-01':].asfreq('1min')            # period with plant irradiance
Pw, I = x.P_site_kW, x.irr_plant_W_m2
pr = Pw.rolling(15, min_periods=12).max() - Pw.rolling(15, min_periods=12).min()
ir = I.rolling(15, min_periods=12).max() - I.rolling(15, min_periods=12).min()
ratio = Pw / I
med = ratio.where(I > 600).rolling('30D', min_periods=1000).median()
flag = (pr < 0.004 * cap) & (Pw > 3000) & (I > 400) & (ir > 25) & (ratio < 0.92 * med)
day = (x.solar_zenith_deg < 75) & I.notna() & Pw.notna()
flag = flag & day
f1 = flag[x.P_site_kW.notna()].astype(int).rename('curtailed_flag')
f1.to_frame().to_csv(P / 'solar_curtailment_flag_1min.csv.gz', compression='gzip')
res = {'capacity_reference_kW(p99.9 daytime)': round(cap), 'daytime_minutes': int(day.sum()), 'flagged_minutes': int(flag.sum()),
       'share_pct': round(100 * flag.sum() / day.sum(), 2),
       'days_with_>=60min_flagged': int((flag.groupby(flag.index.date).sum() >= 60).sum()),
       'share_pct_by_year': {str(k): round(100 * v, 2) for k, v in (flag.groupby(flag.index.year).sum() / day.groupby(day.index.year).sum()).items()},
       'most_common_cap_levels_MW': {str(k): int(v) for k, v in (Pw[flag] / 1000).round(1).value_counts().head(10).items()}}
for tag, rule in [('10min', '10min'), ('hourly', '60min')]:
    f = P / f'solar_forecasting_dataset_{tag}.csv'
    d = pd.read_csv(f, index_col=0, parse_dates=True)
    share = flag.astype(float).where(day).resample(rule).mean()
    d['curtailed_share'] = share.reindex(d.index).round(3)
    d.to_csv(f)
    res[f'{tag}_rows_with_curtailed_share>0.5'] = int((d.curtailed_share > 0.5).sum())
h = s[(s.irr_plant_W_m2 > 800) & (s.solar_zenith_deg < 50)].dropna(subset=['P_site_kW', 'irr_plant_W_m2'])
g = h.groupby(h.index.to_period('M'))
cov = s['P_site_kW'].resample('MS').count() / (s['P_site_kW'].resample('MS').count().index.days_in_month * 1440)
m = pd.DataFrame({'P_p99_MW_irr_gt_800': (g.P_site_kW.quantile(.99) / 1000).round(2), 'minutes_irr_gt_800': g.size()})
m.index = m.index.astype(str); m['solar_coverage_pct'] = [round(100 * cov.get(pd.Timestamp(i + '-01'), 0), 1) for i in m.index]
m.to_csv(P / '_monthly_peak_power.csv')
json.dump(res, open(P / '_curtailment_scan.json', 'w'), indent=1)
print(json.dumps(res, indent=1)); print(m.to_string())
