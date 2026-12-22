"""Experiment 11 data: UCI 'Individual household electric power consumption' (CC BY 4.0,
G. Hebrail & A. Berard, doi:10.24432/C58K54), one household near Paris, one reading per minute
2006-12-16 .. 2010-11-26. We average Global_active_power (kW) over each clock hour; an hour with
any missing minute is left missing (NaN), so every window built later is complete.
Usage: python prep_household.py /path/to/household.zip   (sha256 is checked)
Output: data/household_hourly.csv  (columns: hour, kw)
"""
import sys, os, zipfile, hashlib
import numpy as np, pandas as pd
SHA = '9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff'
URL = 'https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'household_hourly.csv')


def main(zpath):
    h = hashlib.sha256(open(zpath, 'rb').read()).hexdigest()
    assert h == SHA, f'unexpected file (sha256 {h}); download it from {URL}'
    with zipfile.ZipFile(zpath) as z, z.open('household_power_consumption.txt') as f:
        df = pd.read_csv(f, sep=';', usecols=['Date', 'Time', 'Global_active_power'],
                         na_values=['?'], dtype={'Global_active_power': float}, low_memory=False)
    ts = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d/%m/%Y %H:%M:%S')
    s = pd.Series(df['Global_active_power'].to_numpy(), index=ts)
    g = s.resample('h'); mean = g.mean(); n = g.count()
    mean[n < 60] = np.nan                       # incomplete hour -> missing
    out = pd.DataFrame({'hour': mean.index.strftime('%Y-%m-%d %H:%M'), 'kw': mean.round(6).to_numpy()})
    out.to_csv(OUT, index=False)
    print(f'{len(out)} hours, {int(out.kw.isna().sum())} missing, {out.hour.iloc[0]} .. {out.hour.iloc[-1]} -> {OUT}')


if __name__ == '__main__':
    main(sys.argv[1])
