# US Treasury Yield Curve Volatility

This project looks at how volatile the US Treasury yield curve is, what drives its daily moves, and how stress periods changed that. The stress periods are COVID, the 2022/23 hiking cycle, the SVB collapse and the April 2025 tariff shock. It uses 2,215 trading days of Treasury par yields, from 2 January 2018 to 10 November 2026.

![Main figure](out/yield_curve_vol.png)

## Data
The data is the [U.S. Treasury Daily Par Yield Curve Rates](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve), also called Constant Maturity Treasury (CMT) yields. I use 11 maturities from 1 month to 30 years. These yields are read from Treasury's fitted par curve and quoted on a semiannual bond equivalent basis. The 1.5, 2 and 4 month series only exist for part of the sample, so they are left out. The cleaned data is in `data/`, and running with `download` fetches it again.

## Method
1. **Realised volatility:** the 21 day rolling standard deviation of daily yield changes in basis points, annualised by √252.
2. **PCA:** principal component analysis on daily yield changes with 3 components, following Litterman and Scheinkman (1991).
3. **Stress periods:** volatility of the daily changes inside each period, divided by the median rolling volatility over the whole sample. I also compare against the calm 2018/19 period.
4. **Robustness:** I bootstrap a semiannual zero coupon curve from the par yields, check that the 30 year par bond prices back to 100, and repeat the analysis on zero rates. I run the bootstrap with linear and with monotone cubic (PCHIP) interpolation.

The main PCA uses maturities from 1 to 30 years. If T bills are included, the third component is almost entirely the 1 month bill, which is distorted by debt ceiling episodes (1 month volatility reached 530bp in May 2023).

## Results
**Factor structure (1Y to 30Y).** Level explains 85.1% of daily variance, slope 11.1% and curvature 2.0%, so three factors explain **98.3%**. The loadings have the usual shapes. Including bills, the three factors explain 92.5%.

**Stress periods** (period volatility divided by the full sample median, averaged over the 11 maturities):

| Period | vs median | vs 2018/19 | Where it hit | PC1 share in period |
|---|---|---|---|---|
| COVID (Mar to Jun 2020) | 1.8x | 1.9x | Long end: 10Y 1.7x, 30Y 2.1x, but 2Y only 0.9x | 88.9% |
| Hiking cycle (Mar 2022 to Jul 2023) | 2.4x | 2.5x | Front end: 1Y 2.6x, 2Y 2.0x, 30Y 1.4x | 87.0% |
| SVB (Mar 2023) | 4.4x | 4.6x | Front end, 2Y rolling volatility peaked at 335bp | 94.4% |
| Tariff shock (Apr 2025) | 1.5x | 1.8x | Across the curve | 75.2% |

The level factor also explained 88.3% in the calm 2018/19 period. Its dominance is a constant feature of the curve and is not special to stress periods.

**Robustness.** The bootstrap prices the 30 year par bond back to 100 on every day. Rolling volatility on the par and zero curves has an average correlation of 0.997. PCA on zero rates gives 82.4%, 13.1% and 2.3%, and the stress period results barely change. Linear and PCHIP interpolation differ by at most 3.8bp in zero rates.

All numbers are in [`out/results.json`](out/results.json).

## Limitations
* CMT yields are themselves interpolated by Treasury (monotone convex spline since 6 December 2021, a quasi cubic Hermite spline before that). There is no visible jump in the data at the switch.
* CMT yields are floored at zero, which reduces 1 and 3 month bill volatility on about 50 to 75 days in 2020 and 2021. The main PCA leaves bills out.
* The bootstrap is simplified. It treats CMT yields as par bonds on a regular semiannual grid and bill yields as zero rates, rather than fitting individual bonds.

## How to run
```bash
pip install -r requirements.txt
python yield_curve_research.py            # uses data/treasury_par_yields.csv
python yield_curve_research.py download   # downloads the data from Treasury.gov first
```

## References
* Litterman, R. and Scheinkman, J. (1991), "Common Factors Affecting Bond Returns", *Journal of Fixed Income*.
* U.S. Treasury, [Treasury Yield Curve Methodology](https://home.treasury.gov/policy-issues/financing-the-government/interest-rate-statistics/treasury-yield-curve-methodology).
