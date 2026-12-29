"""
US Treasury yield curve volatility research.

Uses daily Treasury par yields (Constant Maturity Treasury rates) to:
1. measure rolling realised volatility across the curve
2. run PCA on daily yield changes (level, slope, curvature)
3. compare volatility in stress periods with normal conditions
4. bootstrap a zero coupon curve and check the results still hold

Run:
    python yield_curve_research.py            uses data/treasury_par_yields.csv
    python yield_curve_research.py download   downloads the data from Treasury.gov first
"""

import io
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy.interpolate import PchipInterpolator
from sklearn.decomposition import PCA

DATA_FILE = "data/treasury_par_yields.csv"
OUT_DIR = "out"
URL = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
       "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
       "&field_tdr_date_value={year}&page&_format=csv")

TENORS = {"1 Mo": 1 / 12, "3 Mo": 0.25, "6 Mo": 0.5, "1 Yr": 1, "2 Yr": 2, "3 Yr": 3,
          "5 Yr": 5, "7 Yr": 7, "10 Yr": 10, "20 Yr": 20, "30 Yr": 30}
COUPON_TENORS = ["1 Yr", "2 Yr", "3 Yr", "5 Yr", "7 Yr", "10 Yr", "20 Yr", "30 Yr"]

PERIODS = {
    "covid": ("2020-03-01", "2020-06-30"),
    "hiking_cycle": ("2022-03-01", "2023-07-31"),
    "svb": ("2023-03-08", "2023-03-31"),
    "tariff_shock": ("2025-04-01", "2025-04-30"),
}
CALM = ("2018-01-01", "2019-12-31")
WINDOW = 21


def download_data(start_year=2018, end_year=2026):
    frames = []
    for year in range(start_year, end_year + 1):
        r = requests.get(URL.format(year=year), headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        r.raise_for_status()
        frames.append(pd.read_csv(io.StringIO(r.text)))
    df = pd.concat(frames)
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    df = df.set_index("Date").sort_index()[list(TENORS)]
    os.makedirs("data", exist_ok=True)
    df.to_csv(DATA_FILE, float_format="%.2f")


def load_data():
    df = pd.read_csv(DATA_FILE, parse_dates=["Date"], index_col="Date").sort_index()
    df = df[~df.index.duplicated()][list(TENORS)]
    # fill short gaps only, then drop any day that is still incomplete
    df = df.ffill(limit=2).dropna()
    print(f"{len(df)} days from {df.index[0].date()} to {df.index[-1].date()}")
    return df


def daily_changes(yields):
    return yields.diff().dropna() * 100  # basis points


def rolling_vol(changes):
    return changes.rolling(WINDOW).std() * np.sqrt(252)


def run_pca(changes):
    pca = PCA(n_components=3).fit(changes)
    loadings = pd.DataFrame(pca.components_.T, index=changes.columns, columns=["PC1", "PC2", "PC3"])
    # PCA signs are arbitrary, so flip them to the usual level / slope / curvature orientation
    loadings["PC1"] *= np.sign(loadings.loc["10 Yr", "PC1"])
    loadings["PC2"] *= np.sign(loadings.loc["30 Yr", "PC2"])
    loadings["PC3"] *= np.sign(loadings.loc["30 Yr", "PC3"])
    return pca.explained_variance_ratio_, loadings


def pc1_share(changes):
    return PCA(n_components=1).fit(changes).explained_variance_ratio_[0]


def period_table(changes, vol):
    median_vol = vol.median()
    calm_vol = changes.loc[CALM[0]:CALM[1]].std() * np.sqrt(252)
    table = {}
    for name, (start, end) in PERIODS.items():
        period_vol = changes.loc[start:end].std() * np.sqrt(252)
        ratio = period_vol / median_vol
        table[name] = {
            "vol_bp": period_vol.round(1).to_dict(),
            "x_median": round(ratio.mean(), 2),
            "x_median_range": [round(ratio.min(), 2), round(ratio.max(), 2)],
            "x_median_by_tenor": ratio.round(2).to_dict(),
            "x_calm_2018_19": round((period_vol / calm_vol).mean(), 2),
            "pc1_share": round(pc1_share(changes.loc[start:end, COUPON_TENORS]), 4),
        }
    return table


def bootstrap_zero_curve(par, method="linear"):
    """
    Bootstrap semiannual zero rates from par yields.
    A par bond prices at 100, so for each 6 month step n:
        DF_n = (1 - c/2 * sum of earlier DFs) / (1 + c/2)
    Bills (1 and 3 months) are already zero coupon, so their yields are used directly.
    """
    grid = np.arange(0.5, 30.5, 0.5)
    maturities = np.array(list(TENORS.values()))
    par_rates = par[list(TENORS)].values / 100

    if method == "linear":
        coupons = np.array([np.interp(grid, maturities, row) for row in par_rates])
    else:
        coupons = PchipInterpolator(maturities, par_rates, axis=1)(grid)

    dfs = np.zeros_like(coupons)
    for n in range(len(grid)):
        c = coupons[:, n]
        dfs[:, n] = (1 - c / 2 * dfs[:, :n].sum(axis=1)) / (1 + c / 2)
    zero_rates = 2 * (dfs ** (-1 / (2 * grid)) - 1)

    # check: the 30 year par bond should price back to exactly 100
    price = 100 * (coupons[:, -1] / 2 * dfs.sum(axis=1) + dfs[:, -1])
    max_error = np.abs(price - 100).max()
    assert max_error < 1e-8

    zero = pd.DataFrame(index=par.index)
    zero["1 Mo"] = par["1 Mo"]
    zero["3 Mo"] = par["3 Mo"]
    for name, t in TENORS.items():
        if t >= 0.5:
            zero[name] = zero_rates[:, np.searchsorted(grid, t)] * 100
    return zero, max_error


def make_plots(par, vol, zero_vol, var_full, var_coupon, loadings, rolling_pc1):
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))

    for tenor in ["3 Mo", "2 Yr", "10 Yr", "30 Yr"]:
        ax[0, 0].plot(vol.index, vol[tenor], lw=1, label=tenor)
    for start, end in PERIODS.values():
        ax[0, 0].axvspan(pd.Timestamp(start), pd.Timestamp(end), color="grey", alpha=0.2)
    ax[0, 0].set_title("21 day realised volatility of daily yield changes (annualised, bp)")
    ax[0, 0].legend()

    x = np.arange(3)
    ax[0, 1].bar(x - 0.2, var_full * 100, width=0.4, label="1M to 30Y (with bills)")
    ax[0, 1].bar(x + 0.2, var_coupon * 100, width=0.4, label="1Y to 30Y")
    for i in range(3):
        ax[0, 1].text(i + 0.2, var_coupon[i] * 100 + 1, f"{var_coupon[i] * 100:.1f}%", ha="center")
    ax[0, 1].set_xticks(x, ["PC1 level", "PC2 slope", "PC3 curvature"])
    ax[0, 1].set_title("PCA: share of variance explained (%)")
    ax[0, 1].legend()

    for pc in loadings.columns:
        ax[1, 0].plot(loadings.index, loadings[pc], marker="o", label=pc)
    ax[1, 0].axhline(0, color="black", lw=0.5)
    ax[1, 0].set_title("PCA loadings by maturity (1Y to 30Y)")
    ax[1, 0].legend()

    ax[1, 1].plot(vol.index, vol["10 Yr"], lw=1, label="10Y par")
    ax[1, 1].plot(zero_vol.index, zero_vol["10 Yr"], lw=1, ls=":", label="10Y zero")
    ax[1, 1].set_title("Robustness: 10Y volatility on par vs zero curve")
    ax[1, 1].legend()

    fig.suptitle(f"US Treasury yield curve volatility, {par.index[0].date()} to {par.index[-1].date()}")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/yield_curve_vol.png", dpi=150)

    fig2, ax2 = plt.subplots(figsize=(10, 3.5))
    ax2.plot(rolling_pc1.index, rolling_pc1 * 100)
    ax2.set_title("Rolling 1 year share of variance explained by PC1 (1Y to 30Y, %)")
    fig2.tight_layout()
    fig2.savefig(f"{OUT_DIR}/pc1_rolling_share.png", dpi=150)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "download":
        download_data()
    os.makedirs(OUT_DIR, exist_ok=True)

    par = load_data()
    changes = daily_changes(par)
    vol = rolling_vol(changes)

    var_coupon, loadings = run_pca(changes[COUPON_TENORS])
    var_full, _ = run_pca(changes)

    # PC1 share over a rolling 252 day window, stepping forward 5 days at a time
    coupon_changes = changes[COUPON_TENORS]
    rolling_pc1 = pd.Series({coupon_changes.index[i - 1]: pc1_share(coupon_changes.iloc[i - 252:i])
                             for i in range(252, len(coupon_changes) + 1, 5)})

    zero, max_error = bootstrap_zero_curve(par, "linear")
    zero_pchip, _ = bootstrap_zero_curve(par, "pchip")
    zero_changes = daily_changes(zero)
    zero_vol = rolling_vol(zero_changes)
    zero_var, zero_loadings = run_pca(zero_changes[COUPON_TENORS])
    pchip_var, _ = run_pca(daily_changes(zero_pchip)[COUPON_TENORS])

    vol_corr = {t: round(vol[t].corr(zero_vol[t]), 4) for t in COUPON_TENORS}

    results = {
        "sample": [str(par.index[0].date()), str(par.index[-1].date())],
        "n_days": len(par),
        "pca_1y_30y": [round(float(v), 4) for v in var_coupon],
        "pca_1y_30y_total": round(var_coupon.sum(), 4),
        "pca_1m_30y": [round(float(v), 4) for v in var_full],
        "pca_1m_30y_total": round(var_full.sum(), 4),
        "loadings_1y_30y": loadings.round(3).to_dict(),
        "pc1_share_calm_2018_19": round(pc1_share(coupon_changes.loc[CALM[0]:CALM[1]]), 4),
        "rolling_pc1_min": [round(rolling_pc1.min(), 4), str(rolling_pc1.idxmin().date())],
        "rolling_pc1_max": [round(rolling_pc1.max(), 4), str(rolling_pc1.idxmax().date())],
        "rolling_pc1_latest": round(rolling_pc1.iloc[-1], 4),
        "median_vol_bp": vol.median().round(1).to_dict(),
        "peak_vol_bp": {t: [round(vol[t].max(), 1), str(vol[t].idxmax().date())] for t in vol},
        "periods_par": period_table(changes, vol),
        "periods_zero": period_table(zero_changes, zero_vol),
        "zero_pca_1y_30y_linear": [round(float(v), 4) for v in zero_var],
        "zero_pca_1y_30y_pchip": [round(float(v), 4) for v in pchip_var],
        "bootstrap_max_price_error": max_error,
        "par_vs_zero_vol_corr": vol_corr,
        "par_vs_zero_vol_corr_mean": round(np.mean(list(vol_corr.values())), 4),
        "par_vs_zero_pc1_loading_corr": round(np.corrcoef(loadings["PC1"], zero_loadings["PC1"])[0, 1], 4),
        "linear_vs_pchip_max_diff_bp": round((zero[COUPON_TENORS] - zero_pchip[COUPON_TENORS]).abs().max().max() * 100, 2),
    }
    with open(f"{OUT_DIR}/results.json", "w") as f:
        json.dump(results, f, indent=2, default=float)

    zero.to_csv(f"{OUT_DIR}/zero_curve.csv", float_format="%.4f")
    vol.dropna().to_csv(f"{OUT_DIR}/rolling_vol_par_bp.csv", float_format="%.2f")
    rolling_pc1.to_csv(f"{OUT_DIR}/pc1_rolling_share.csv", header=["pc1_share"])
    make_plots(par, vol, zero_vol, var_full, var_coupon, loadings, rolling_pc1)

    print("PCA 1Y to 30Y:", results["pca_1y_30y"], "total", results["pca_1y_30y_total"])
    for name, row in results["periods_par"].items():
        print(f"{name}: {row['x_median']}x median, {row['x_calm_2018_19']}x 2018/19, PC1 {row['pc1_share']}")
    print("par vs zero vol correlation:", results["par_vs_zero_vol_corr_mean"])


if __name__ == "__main__":
    main()
