import json
import os
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import requests
from pathlib import Path
from scipy.signal import savgol_filter
from statsmodels.tsa.stattools import kpss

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

def dfa(signal, order=1, min_scale=4, max_scale=None, num_scales=20, sg_filter=None):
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

    trend = np.zeros_like(x)

    y = None
    if sg_filter:
        trend = sg_filter()
        x = x - trend
    else:
        x = x - np.mean(x)

    y = np.cumsum(x)
    # # 1) Центруємо та інтегруємо (профіль)

    # plt.plot(np.arange(len(signal)), signal, label='original')
    # # plt.plot(np.arange(len(trend)), trend, label='trend')
    # plt.plot(np.arange(len(x)), signal - trend, label='fluctations')
    # plt.plot(np.arange(len(y)), y, label='profile')
    # plt.legend()
    # plt.show()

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

    valid_scales = []
    F_vals = []

    for s in scales:
        if s < order + 2:
            continue

        Ns = N // s
        if Ns < 2:
            continue

        k = np.arange(s)
        seg_vars = []

        for j in range(Ns):
            seg = y[j*s : (j+1)*s]
            coeffs = np.polyfit(k, seg, order)
            trend = np.polyval(coeffs, k)
            eps = seg - trend
            seg_vars.append(np.mean(eps**2))

        for j in range(Ns):
            start = N - (j+1)*s
            seg = y[start : start+s]
            coeffs = np.polyfit(k, seg, order)
            trend = np.polyval(coeffs, k)
            eps = seg - trend
            seg_vars.append(np.mean(eps**2))

        if len(seg_vars) == 0:
            continue

        F_vals.append(np.sqrt(np.mean(seg_vars)))
        valid_scales.append(s)

    scales = np.array(valid_scales)
    F = np.array(F_vals)

    # 3) Лінетизація log F(s) vs log s
    log_s = np.log(scales)
    log_F = np.log(F)

    alpha, intercept = np.polyfit(log_s, log_F, 1)

    return scales, F, alpha


res = {}
# Create a list to store results for each cycle
results = []

for k in cycles_data.items():
    # if k[0] != 2:
    #     continue

    series = k[1]["sunspot"].values

    # print(series)
    scales, F, alpha = dfa(series, order=1, min_scale=4, max_scale=None, num_scales=11)
    # print(alpha)
    # break

    # t1 = savgol_filter(series, 11, 1)
    # t2 = savgol_filter(series, 11, 2)
    # t3 = savgol_filter(series, 11, 3)
    # t4 = savgol_filter(series, 11, 4)
    # t5 = savgol_filter(series, 11, 5)
    # t6 = savgol_filter(series, 11, 6)

    # scales, F, or_alpha = dfa(series - t1, order=1, min_scale=4, max_scale=None, num_scales=11)

    # kpss_stat = kpss(series, regression='ct', nlags='auto', store=False)
    # kpss_stat_detrended = kpss(series - t2, regression='c', nlags='auto', store=False)

    # print(f"cycle: {k[0]}, KPSS p-value: {kpss_stat[1]}, critical values: {kpss_stat[3]}")
    # print(f"cycle: {k[0]} detrended, KPSS p-value: {kpss_stat_detrended[1]}, critical values: {kpss_stat_detrended[3]}")

    scales, F, sg_1_alpha = dfa(series, order=1, min_scale=4, max_scale=None, num_scales=11, sg_filter = lambda s=series: savgol_filter(s, 11, 1))
    scales, F, sg_2_alpha = dfa(series, order=1, min_scale=4, max_scale=None, num_scales=11, sg_filter = lambda s=series: savgol_filter(s, 11, 2))
    scales, F, sg_3_alpha = dfa(series, order=1, min_scale=4, max_scale=None, num_scales=11, sg_filter = lambda s=series: savgol_filter(s, 11, 3))
    scales, F, sg_4_alpha = dfa(series, order=1, min_scale=4, max_scale=None, num_scales=11, sg_filter = lambda s=series: savgol_filter(s, 11, 4))
    scales, F, sg_5_alpha = dfa(series, order=1, min_scale=4, max_scale=None, num_scales=11, sg_filter = lambda s=series: savgol_filter(s, 11, 5))
    scales, F, sg_6_alpha = dfa(series, order=1, min_scale=4, max_scale=None, num_scales=11, sg_filter = lambda s=series: savgol_filter(s, 11, 6))

    # rmse_t0 = np.sqrt(np.mean((series - np.mean(series)) ** 2))
    # rmse_t1 = np.sqrt(np.mean((series - t1) ** 2))
    # rmse_t2 = np.sqrt(np.mean((series - t2) ** 2))
    # rmse_t3 = np.sqrt(np.mean((series - t3) ** 2))
    # rmse_t4 = np.sqrt(np.mean((series - t4) ** 2))
    # rmse_t5 = np.sqrt(np.mean((series - t5) ** 2))
    # rmse_t6 = np.sqrt(np.mean((series - t6) ** 2))
    
    # Inside your loop where you currently have the print(...)
    # (I'm assuming k[0], rmse_t0, ..., rmse_t6 are already computed)
    results.append({
        "Цикл": k[0],
        "Alpha Mean": alpha,
        "Alpha SG-1": sg_1_alpha,
        "Alpha SG-2": sg_2_alpha,
        "Alpha SG-3": sg_3_alpha,
        "Alpha SG-4": sg_4_alpha,
        "Alpha SG-5": sg_5_alpha,
        "Alpha SG-6": sg_6_alpha,
    })

# After the loop finishes, turn it into a DataFrame
df = pd.DataFrame(results)

# --- печать как таблицу ---
columns = [
    "Цикл",
    "Alpha Mean",
    "Alpha SG-1",
    "Alpha SG-2",
    "Alpha SG-3",
    "Alpha SG-4",
    "Alpha SG-5",
    "Alpha SG-6",
]

# считаем ширину колонок
col_widths = {
    col: max(len(col), max(len(str(row[col])) for row in results))
    for col in columns
}

def format_row(row_dict_or_header):
    return " | ".join(
        f"{str(row_dict_or_header[col]):{col_widths[col]}}"
        for col in columns
    )

# заголовок
print(format_row({c: c for c in columns}))

# разделитель
print("-+-".join("-" * col_widths[c] for c in columns))

# строки данных
for row in results:
    print(format_row(row))

# Save to Excel with appropriate headers
# df.to_excel("alpha_results.xlsx", index=False)

