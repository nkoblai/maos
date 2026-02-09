import json
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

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

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

import numpy as np

def dfa_F(x, order=2, two_sided=True, n_scales=11, min_windows=4, tr=None, plot=False):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("x must be 1D")
    if x.size < 8:
        raise ValueError("x is too short for DFA")

    # keep original series for optional plotting
    original_x = x.copy()

    # remove trend (tr) or mean
    if tr is not None:
        x = x - tr
    else:
        x = x - np.mean(x)
    
    Y = np.cumsum(x)
    N = Y.size

    s_min = 4
    s_max = N // 4
    nvals = np.unique(np.logspace(np.log10(s_min), np.log10(s_max), n_scales).astype(int))
    scales = nvals = nvals[nvals >= 4]

    Ss, Fs = [], []

    for s in scales:
        if s <= order + 1:
            continue
        nseg = N // s
        if nseg < 4:          # або <6 для суворішого критерію
            continue

        segments = [Y[v*s:(v+1)*s] for v in range(nseg)]

        if two_sided:
            # еквівалентний і більш явний варіант
            Yr = Y[::-1]
            segments += [Yr[v*s:(v+1)*s] for v in range(nseg)]

        k = np.arange(s, dtype=float)
        f2_list = []

        for seg in segments:
            coeff = np.polyfit(k, seg, deg=order)
            trend = np.polyval(coeff, k)
            r = seg - trend
            f2 = np.mean(r * r)
            if np.isfinite(f2) and f2 > 0:
                f2_list.append(f2)

        if not f2_list:
            continue

        F_s = np.sqrt(np.mean(f2_list))
        if np.isfinite(F_s) and F_s > 0:
            Ss.append(float(s))
            Fs.append(float(F_s))

    Ss = np.asarray(Ss)
    Fs = np.asarray(Fs)

    ok = np.isfinite(Ss) & np.isfinite(Fs) & (Fs > 0)
    Ss, Fs = Ss[ok], Fs[ok]

    log_s = np.log(Ss)
    log_F = np.log(Fs)  
    alpha, intercept = np.polyfit(log_s, log_F, 1)
    yhat = alpha * log_s + intercept
    ss_res = np.sum((log_F - yhat) ** 2)
    ss_tot = np.sum((log_F - np.mean(log_F)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    out = {
        "method": f"DFA(order={order})",
        "scales": Ss.astype(int),      # реально використані масштаби
        "F": Fs,
        "alpha": float(alpha),
        "intercept": float(intercept),
        "r2": float(r2),
        "log_s": log_s,
        "log_F": log_F,
        "order": int(order),
        "two_sided": bool(two_sided),
    }

    # Optional plotting of original x, profile Y and DFA fit
    if plot:
        try:
            import matplotlib.pyplot as plt
        except Exception:
            print("matplotlib not available; skipping plots")
        else:
            try:
                t = np.arange(original_x.size)
                fig, axs = plt.subplots(3, 1, figsize=(8, 9))

                # original series and provided trend (if any)
                axs[0].plot(t, original_x, label="x")
                if tr is not None:
                    try:
                        axs[0].plot(t, tr, label="tr")
                    except Exception:
                        pass
                axs[0].legend()
                axs[0].set_title("Original series (x) and trend (tr)")

                # cumulative profile Y
                axs[1].plot(t, Y, label="Y (cumsum)")
                axs[1].legend()
                axs[1].set_title("Profile Y (cumulative)")

                # F(s) log-log with fit
                s_plot = np.exp(log_s)
                F_fit = np.exp(yhat)
                axs[2].plot(Ss, Fs, "o", label="F(s)")
                axs[2].plot(s_plot, F_fit, "--", label=f"fit alpha={alpha:.3f}")
                axs[2].set_xscale("log")
                axs[2].set_yscale("log")
                axs[2].legend()
                axs[2].set_title("DFA: fluctuation function F(s)")

                plt.tight_layout()
                plt.show()
            except Exception as e:
                print("Error during plotting:", e)

    return out

# trend = savgol_filter(values, 5, 1)
# fluct = values - trend
# print(values)
# print(trend)
# print(fluct)
for k in cycles_data.items():
    if k[0] != 24:
        continue

    values = k[1]["sunspot"].values

    print(f"Alpha for original data: {dfa_F(values, order=1, two_sided=True, plot=True)['alpha']}")

    import nolds

    def alpha_nolds(x, nvals=None, overlap=True, order=1):
        x = np.asarray(x, float)
        if nvals is None:
            # лог-сітка масштабів (приклад)
            nvals = np.unique(np.logspace(np.log10(4), np.log10(len(x)//4), 11).astype(int))
            nvals = nvals[nvals >= 4]
        a = nolds.dfa(x, nvals=nvals, overlap=overlap, order=order, fit_exp="poly")
        return float(a)
    
    print(f"Alpha for original data (nolds): {alpha_nolds(values, order=1)}")

    # print(f"Alpha for SG-cumlative data (7,1): {dfa_F(values, order=1, plot=True, tr=savgol_filter(values, 7, 1))['alpha']}")
    # print(f"Alpha for SG-cumlative data (9,1): {dfa_F(values, order=1, plot=True, tr=savgol_filter(values, 9, 1))['alpha']}")
    # print(f"Alpha for SG-cumlative data (5,2): {dfa_F(values, order=1, plot=True, tr=savgol_filter(values, 5, 2))['alpha']}")
    # print(f"Alpha for SG-cumlative data (7,2): {dfa_F(values, order=1, plot=True, tr=savgol_filter(values, 7, 2))['alpha']}")
    # print(f"Alpha for SG-cumlative data (9,2): {dfa_F(values, order=1, plot=True, tr=savgol_filter(values, 9, 2))['alpha']}")
    # print(f"Alpha for SG-cumlative data (5,3): {dfa_F(values, order=1, plot=True, tr=savgol_filter(values, 5, 3))['alpha']}")
    # print(f"Alpha for SG-cumlative data (7,3): {dfa_F(values, order=1, plot=True, tr=savgol_filter(values, 7, 3))['alpha']}")
    # print(f"Alpha for SG-cumlative data (9,3): {dfa_F(values, order=1, plot=True, tr=savgol_filter(values, 9, 3))['alpha']}")
