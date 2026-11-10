"""Shared readers for the Nouakchott solar / weather / wind exports.
Raw files: UTF-16 SCADA/PI exports, ';' or TAB separated, decimal comma, one 'Time' column per variable, 10-s samples.
Set the DATA_ROOT environment variable to the folder that holds the raw exports."""
import os, re, unicodedata
from pathlib import Path
import numpy as np, pandas as pd

def data_root():
    if os.environ.get('DATA_ROOT'): return Path(os.environ['DATA_ROOT'])
    return Path(__file__).resolve().parents[2]

N = lambda s: unicodedata.normalize('NFC', str(s)).strip().strip('"').strip()

CANON = {  # raw variable name -> canonical column
 'P Site': 'P_site_kW', 'P Tranche A': 'P_A_kW', 'P Tranche B': 'P_B_kW', 'P Tranche C': 'P_C_kW',
 'Ea Tranche A': 'E_A_counter', 'Ea Tranche B': 'E_B_counter', 'Ea Tranche C': 'E_C_counter',
 'Irradiance': 'irr_plant_W_m2',
 'Temp Modules Station 1': 't_module_C', 'Irradiance Plan Station 1': 'poa_W_m2',
 'Irradiance Horizontale Station 1': 'ghi_W_m2', "Température de L'air": 't_air_C',
 'Humidité relative Station 1': 'rh_pct', 'Précipitations Station 1': 'precip_counter',
 'Vitesse du vent Station 1': 'ws_m_s', 'Direction du vent Station 1': 'wd_deg',
 "Pression d'air Station 1": 'p_hPa', "Température d'air Station 1": 't_air_C', 'temperature modules': 't_module_C',
 'Temp mod': 't_module_C', 'Vitesse du vent': 'ws_m_s', 'Direction du vent': 'wd_deg',
 "Pression de l'air": 'p_hPa', 'Humidité': 'rh_pct', 'Tem amb': 't_air_C',
 'Humidité relative': 'rh_pct', 'Précipitations': 'precip_counter', "Pression d'air": 'p_hPa', "Température d'air": 't_air_C',
}
HOW = {'E_A_counter': 'last', 'E_B_counter': 'last', 'E_C_counter': 'last', 'precip_counter': 'last', 'wd_deg': 'circ'}

def sniff(path):
    with open(path, 'rb') as f: b = f.read(8192)
    enc = 'utf-16' if b[:2] == b'\xff\xfe' else ('utf-8-sig' if b[:3] == b'\xef\xbb\xbf' else 'latin-1')
    txt = b[:len(b)//2*2].decode('utf-16' if enc == 'utf-16' else enc, errors='ignore')
    first = txt.splitlines()[0]
    sep = max([';', '\t', ','], key=first.count)
    return enc, sep

def parse_time(s):
    s = s.astype(str).str.strip()
    t = pd.to_datetime(s, format='%d/%m/%Y %H:%M:%S', errors='coerce')
    m = t.isna() & s.ne('') & s.ne('nan')
    if m.any(): t[m] = pd.to_datetime(s[m], format='%d/%m/%Y %H:%M', errors='coerce')
    return t

def to_num(s):
    return pd.to_numeric(s.astype(str).str.strip().str.replace(',', '.', regex=False), errors='coerce')

def agg(s, key, how):
    if how == 'last': return s.groupby(key).last()
    if how == 'circ':
        r = np.deg2rad(s)
        return (np.rad2deg(np.arctan2(np.sin(r).groupby(key).mean(), np.cos(r).groupby(key).mean())) % 360)
    return s.groupby(key).mean()

def read_export(path, freq='1min', log=print):
    """Return a DataFrame of canonical variables aggregated to `freq`, plus a QC dict."""
    enc, sep = sniff(path)
    df = pd.read_csv(path, encoding=enc, sep=sep, dtype=str, on_bad_lines='skip', engine='python' if sep == '\t' else 'c')
    df.columns = [N(c) for c in df.columns]
    vcols = [c for c in df.columns if c.endswith(' ValueY')]
    if vcols:
        tcol_single = next((c for c in df.columns if c.endswith('Time')), None)
        pairs = [(c[:-7], (c[:-7] + ' Time') if (c[:-7] + ' Time') in df.columns else tcol_single, c) for c in vcols]
    else:  # single 'Time' column + plain variable columns
        tcol = next(c for c in df.columns if c.lower() == 'time' or c.endswith('Time'))
        pairs = [(c, tcol, c) for c in df.columns if c != tcol]
    out, qc = {}, {'file': Path(path).name, 'rows': len(df)}
    tcache = {}
    for name, tcol, vcol in pairs:
        canon = CANON.get(name)
        if canon is None: log(f'  [skip unknown variable] {name}'); continue
        if tcol not in tcache: tcache[tcol] = parse_time(df[tcol])
        t, v = tcache[tcol], to_num(df[vcol])
        ok = t.notna() & v.notna()
        t, v = t[ok], v[ok]
        # drop out-of-order tail (e.g. a foreign block pasted after the real data)
        bad = t < (t.cummax() - pd.Timedelta('1D'))
        if bad.sum() > 0:
            qc[f'{canon}_dropped_out_of_order'] = int(bad.sum()); t, v = t[~bad], v[~bad]
        s = pd.Series(v.values, index=pd.DatetimeIndex(t.values))
        out[canon] = agg(s, s.index.floor(freq), HOW.get(canon, 'mean'))
    res = pd.DataFrame(out).sort_index()
    res.index.name = 'timestamp'
    qc.update({'start': str(res.index.min()), 'end': str(res.index.max()), 'n_' + freq: len(res)})
    return res, qc

def circ_resample(df, rule, min_frac):
    """Resample 1-min frame to `rule`; mean (circular for wd/direction columns, last for counters);
    keep a value only if >= min_frac of the 1-min slots in the window are present."""
    n_slots = pd.Timedelta(rule) / pd.Timedelta('1min')
    out = {}
    for c in df.columns:
        s = df[c]
        cnt = s.resample(rule).count()
        if c.startswith('wd') or c.endswith('wd_deg'):
            r = np.deg2rad(s)
            val = (np.rad2deg(np.arctan2(np.sin(r).resample(rule).mean(), np.cos(r).resample(rule).mean())) % 360)
        elif 'counter' in c:
            val = s.resample(rule).last()
        else:
            val = s.resample(rule).mean()
        out[c] = val.where(cnt >= min_frac * n_slots)
    return pd.DataFrame(out)
