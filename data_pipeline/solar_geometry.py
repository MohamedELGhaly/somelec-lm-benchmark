"""Solar position (NOAA/Spencer approximation) and Haurwitz clear-sky GHI for UTC timestamps."""
import numpy as np, pandas as pd
LAT, LON = 18.093, -15.891   # Toujounine PV plant (Global Energy Monitor coordinates); timestamps are treated as UTC (Mauritania = UTC+0, no DST)
def solar_position(idx, lat=LAT, lon=LON):
    idx = pd.DatetimeIndex(idx)
    doy = idx.dayofyear.values; hr = idx.hour.values + idx.minute.values / 60
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    eot = 229.18 * (0.000075 + 0.001868*np.cos(g) - 0.032077*np.sin(g) - 0.014615*np.cos(2*g) - 0.040849*np.sin(2*g))
    dec = (0.006918 - 0.399912*np.cos(g) + 0.070257*np.sin(g) - 0.006758*np.cos(2*g) + 0.000907*np.sin(2*g)
           - 0.002697*np.cos(3*g) + 0.00148*np.sin(3*g))
    tst = hr * 60 + eot + 4 * lon
    ha = np.deg2rad(tst / 4 - 180)
    la = np.deg2rad(lat)
    cosz = np.clip(np.sin(la)*np.sin(dec) + np.cos(la)*np.cos(dec)*np.cos(ha), -1, 1)
    zen = np.rad2deg(np.arccos(cosz))
    az = np.rad2deg(np.arctan2(np.sin(ha), np.cos(ha)*np.sin(la) - np.tan(dec)*np.cos(la))) % 360  # from north, approx
    az = (az + 180) % 360
    noon_utc_min = 720 - 4 * lon - eot
    return pd.DataFrame({'solar_zenith_deg': zen, 'solar_azimuth_deg': az, 'solar_noon_utc_min': noon_utc_min}, index=idx)
def clearsky_ghi_haurwitz(zen_deg):
    cz = np.cos(np.deg2rad(zen_deg))
    return np.where(cz > 0, 1098 * cz * np.exp(-0.057 / np.where(cz > 0, cz, 1)), 0.0)
