import json
import os
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import requests
from pathlib import Path
from scipy.signal import savgol_filter

# ============ НАЛАШТУВАННЯ ============

INPUT_FILE = "SN_m_tot_V2.0.csv"

# ============ 1. ЧИТАЄМО SILSO CSV ============

# Структура рядка:
# year;month;decimal_year;sunspot;sd;observations;flag
df = pd.read_csv(
    INPUT_FILE,
    sep=";",
    header=None,
    names=["year", "month", "decimal_year", "sunspot", "sd", "obs", "flag"],
    engine="python"
)

# Чистимо типи
df["sunspot"] = pd.to_numeric(df["sunspot"], errors="coerce")
df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
df["month"] = pd.to_numeric(df["month"], errors="coerce").astype("Int64")

# Створюємо колонку з датою (1-ше число місяця)
df["date"] = pd.to_datetime(
    df["year"].astype(str) + "-" + df["month"].astype(str) + "-01",
    format="%Y-%m-%d"
)

df = df.sort_values("date").reset_index(drop=True)

print("Перші рядки даних:")
print(df.head())

# ============ 2. ТЯГНЕМО МЕЖІ ЦИКЛІВ ============

print("\nЗавантажую межі циклів з JSON...")

cycle_bounds = []

with open("cycle_bounds.json", "r") as f:
    data = json.load(f)

for item in data:
    cyc = item["cycle"]
    start = pd.to_datetime(item["start"])
    end = pd.to_datetime(item["end"])
    cycle_bounds.append((cyc, start, end))

# ============ 3. РІЖЕМО ТВОЇ ДАНІ НА ЦИКЛИ ============
cycles_data = {}

for cyc, start, end in cycle_bounds:
    mask = (df["date"] >= start) & (df["date"] < end)
    cycle_df = df.loc[mask].copy()

    if cycle_df.empty:
        print(f"⚠️  Цикл {cyc}: немає даних у файлі для {start.date()} – {end.date()}")
        continue

    cycle_df["cycle"] = cyc
    cycles_data[cyc] = cycle_df

def dfa(signal, order=1, min_scale=4, max_scale=None, num_scales=20):
    """
    signal    : 1D-масив даних (список або np.array)
    order     : порядок поліному для тренду (1 = DFA-1)
    min_scale : мінімальний розмір вікна s
    max_scale : максимальний розмір вікна s (якщо None -> N//4)
    num_scales: кількість масштабів (точок) між min_scale і max_scale

    Повертає:
        scales  : масив s
        F       : масив F(s)
        alpha   : нахил на log-log (оцінка α)
    """

    x = np.array(signal, dtype=float)
    N = len(x)

    # 1) Центруємо та інтегруємо (профіль)
    x = x - np.mean(x)
    y = np.cumsum(x)

    if max_scale is None:
        max_scale = N // 4
    if max_scale <= min_scale:
        raise ValueError("max_scale має бути > min_scale")

    # 2) Масштаби: логарифмічно між min_scale і max_scale
    scales = np.unique(
        np.floor(
            np.logspace(np.log10(min_scale), np.log10(max_scale), num_scales)
        ).astype(int)
    )

    F = []

    for s in scales:
        if s < order + 2:
            continue

        Ns = N // s
        if Ns < 2:
            continue

        k = np.arange(s)
        seg_vars = []

        # 2a) Сегменти зліва направо
        for j in range(Ns):
            seg = y[j*s : (j+1)*s]
            coeffs = np.polyfit(k, seg, order)
            trend = np.polyval(coeffs, k)
            eps = seg - trend
            seg_vars.append(np.mean(eps**2))

        # 2b) Сегменти справа наліво (варіант з 2Ns сегментами)
        for j in range(Ns):
            start = N - (j+1)*s
            seg = y[start : start+s]
            coeffs = np.polyfit(k, seg, order)
            trend = np.polyval(coeffs, k)
            eps = seg - trend
            seg_vars.append(np.mean(eps**2))

        F.append(np.sqrt(np.mean(seg_vars)))

    scales = np.array(scales[:len(F)])
    F = np.array(F)

    # 3) Лінетизація log F(s) vs log s
    log_s = np.log(scales)
    log_F = np.log(F)

    alpha, intercept = np.polyfit(log_s, log_F, 1)

    return scales, F, alpha


res = {}
for k in cycles_data.items():
    series = k[1]["sunspot"].values
    print(k[0], len(series))
    scales, F, or_alpha = dfa(series, order=1, min_scale=4, max_scale=None, num_scales=25)

    trend = savgol_filter(series, 25, 1)
    # plt.plot(np.arange(len(series)), series)
    # plt.plot(np.arange(len(trend)), trend)
    # plt.plot(np.arange(len(trend)), series - trend)
    # plt.show()

    scales, F, d_alpha = dfa(series - trend, order=1, min_scale=4, max_scale=None, num_scales=25)
    print(f"cycle: {k[0]}, original alpha: {or_alpha}, detrended alpha: {d_alpha}")
