# Crypto PCA Residual Statistical Arbitrage

An hourly cross-sectional crypto strategy built on rolling-PCA residuals and an OU (AR(1)) s-score. It trades two long-only legs, each hedged with an equal-weight basket of the trading universe.

On the original FTX hourly data (2021-03 to 2022-09), the strategy earns a net Sharpe of **2.18 when filled at the signal bar's close and 2.06 when filled at the next hourly bar**, after 5 bp per side. A backcast on Binance spot data (2020) gives **1.68**.

![In-sample equity](results/insample_ftx/equity_insample_ftx.png)

The report is organised in this order:
1. The strategy and its performance (sections 1–2).
2. What the trades teach about the signal (section 3).
3. A pre-registered out-of-sample test on Binance perpetuals, 2022-10 to 2026-10 (section 4). The strategy **fails there: Sharpe −1.01 on validation and −2.07 on test**.
4. Why it stopped working (section 5). The diagnosis is regime dependence.

> **Correction to the previous version of this repository.** The old headline ("advanced PCA + optimizer, Sharpe 2.91") came from a backtest bug. When a held coin's row was missing from the signal panel, the engine closed the position at the *last signal price* rather than the real close. After the fix, that configuration has a Sharpe of 0.27; with a one-bar fill delay it is −0.41. The original version (code, reports, README) is preserved under the git tag [`v1-original`](https://github.com/Snow-Ouyang/crypto-pca-stat-arb/tree/v1-original), and the audit is in [`docs/BUG_AUDIT_zh.md`](docs/BUG_AUDIT_zh.md).

---

## 1. Strategy

**Signal (every hour, for each coin in the top-40 universe)**
1. Take the last 360 hourly log returns, standardise them, and keep PCA factors PC1–PC3.
2. Compute the *tradable* residual u\* = r − σ·Σₖ qₖ·F_raw,k, where F_raw,k = Σⱼ qⱼₖ·rⱼ/σⱼ. This is the eigen-portfolio hedge (Avellaneda–Lee). The residual must not be built as σε + μ, which still contains the market drift.
3. Fit an AR(1) to the cumulative u\* over the last 360 hours: s = (level − a/(1−b))/σ_eq. A coin is eligible only if 0 < b < 1 and the half-life is at most 90h.

**Two asymmetric legs (50% of capital each).** A symmetric long/short mean-reversion book does not work here, because the long and short sides behave differently ([research log 04](docs/research_log/04_leg_asymmetry.md)). Each leg buys the selected coins and shorts the equal-weight universe basket for the same notional.

| Leg | Entry | Confirmation | Crowding filter | Market filter | Hold |
|---|---|---|---|---|---|
| **A: extreme-dip rebound** | s < −2 | in the zone ≥ 1h | < 3 coins in the zone | BTC 168h return > 0 | 6h |
| **B: strength continuation** | 1 ≤ s < 2 | in the zone ≥ 12h | < 5 coins in the zone | – | 48h |

Positions are entered in hourly cohorts, each sized at (leg capital ÷ hold). Fees are 5 bp per side on the coins, and the hedge is charged only on net changes in basket notional. Funding and slippage are not modelled.

**Execution assumptions**
- `same_close`: decide and fill at the close of bar t. This is an upper bound and not executable in practice.
- `delay_1h`: decide at the close of bar t and fill at the close of bar t+1. This is the conservative lower bound.
- `close_plus_5m`: fill 5 minutes after the signal close, using 5-minute klines. This was the primary rule on Binance; FTX has no 5-minute data.

The frozen code is [`strategy/frozen/oos_pipeline.py`](strategy/frozen/oos_pipeline.py). Every revision of the spec is in [`strategy/frozen/STRATEGY_SPEC.md`](strategy/frozen/STRATEGY_SPEC.md) (in Chinese), and the hashes are in `FREEZE.sha256`.

## 2. Results, 2021-03 → 2022-09 (FTX hourly, in-sample)

The equity curves are at the top of this page.

| Fill | Series | Sharpe [90% CI] | 2021 | 2022 (Jan–Sep) | Ann. return | Ann. vol | Max DD | Gross / cost / net per trade |
|---|---|---|---:|---:|---:|---:|---:|---|
| same bar | **Portfolio** | **2.18** [1.00, 3.25] | 2.56 | 1.67 | 48.6% | 22.3% | −15.9% | |
| | A: dip rebound | 1.32 [0.10, 2.28] | 1.27 | 1.44 | 32.4% | 24.5% | −16.1% | 38.1 / 15.2 / **+22.9 bp** |
| | B: continuation | 1.69 [0.50, 2.78] | 2.16 | 1.00 | 64.8% | 38.3% | −27.9% | 93.9 / 15.3 / **+78.6 bp** |
| next bar | **Portfolio** | **2.06** [0.87, 3.16] | 2.44 | 1.56 | 45.0% | 21.8% | −16.7% | |
| | A: dip rebound | 1.03 [−0.29, 2.04] | 0.93 | 1.21 | 23.4% | 22.7% | −19.0% | 31.8 / 15.2 / **+16.6 bp** |
| | B: continuation | 1.74 [0.55, 2.83] | 2.20 | 1.06 | 66.6% | 38.3% | −27.3% | 96.1 / 15.3 / **+80.8 bp** |

How to read the table:
- Returns are per unit of capital (not compounded), net of fees. CIs come from a 7-day block bootstrap.
- Leg A is in the market 17% of the time and leg B 99% of the time.
- Moving from the same-bar fill to the next-bar fill costs leg A about 6 bp per trade. Leg B, with its 48h hold, is essentially unaffected.
- The two legs are almost uncorrelated (daily ρ ≈ −0.04). Their daily β to the basket and to BTC is within ±0.03 (R² ≤ 0.002).
- **These numbers are in-sample.** The legs and filters were found and tuned on this data (see the [research log](docs/research_log/)), so they are optimistic by construction.

The same frozen rules on Binance spot (an earlier period not used for any fitting) give:

| | Portfolio | A | B |
|---|---:|---:|---:|
| Sharpe, 2020 (Apr–Dec, ~39 coins) | 1.68 | −1.20 | 2.17 |
| Sharpe, 2021 | 1.03 | 1.05 | 0.59 |

In 2018–2019 Binance listed too few USDT pairs to evaluate ([log 12](docs/research_log/12_backcast.md)).

## 3. Insights from the trades (FTX, in-sample, next-bar fill)

Every figure here is rebuilt from the repo data by `python strategy/make_insight_figures.py`, which writes the figures and their CSVs to [`results/insights/`](results/insights/). The leg design came from these same patterns, so treat them as an explanation of the strategy, not as independent evidence. Section 4 has the independent test.

### 3.1 The asymmetry that defines the two legs

![Event study](results/insights/signal_event_study.png)

The figure tracks the mean cumulative return versus the basket after every eligible coin-hour, with no strategy filters applied.
- **Extreme dips (s < −2) bounce quickly.** They gain +4 bp in the first hour, peak at +13 bp around hour 7, and the bounce has faded by hour 24.
  - This is the motivation for leg A's 6h hold.
  - It also explains why leg A loses about 6 bp per trade when filled one bar late.
- **Moderate strength (1 ≤ s < 2) keeps trending.** It rises steadily to +22 bp by hour 48, which is leg B's basis.
- **Moderate weakness (−2 ≤ s < −1) does nothing.** It ends at −4 bp, so there is no symmetric short leg.
- **Extreme strength (s ≥ 2) first gives back 13 bp, then trends to +31 bp.** Shorting it would lose over any horizon longer than a few hours.

### 3.2 What a winning trade looks like

![Example trades](results/insights/example_trades.png)

Each panel shows the best trade per hour held in its leg. Rows, top to bottom: raw close (with the basket rebased to the entry price), the s-score the strategy can use (0 < b < 1 and half-life ≤ 90h), and the OU half-life fitted at each hour.

- **A, CEL (2021-07-23).**
  - A 10% idiosyncratic drop pushed s to −3.3 while the half-life sat at 6h, meaning the residual was mean-reverting fast.
  - The coin was bought one bar later and recovered within 11h: +12.3% versus the basket.
- **B, DOGE (2021-04-13).**
  - s sat inside [1, 2] for days with a half-life around 50h. This is the confirmation filter at work.
  - The entry came just before the April 2021 rally, and the trade made +42% versus the basket over 48h.
  - As the move started, **the OU fit broke down**. At 04-13 17:00 DOGE outran its factors by about 11% in one hour, and the AR(1) coefficient on its cumulative residual reached b ≥ 1. From then on, the half-life and s-score are undefined or unusable (grey in the figure). The model was saying "this is no longer mean-reverting", which is exactly the regime in which continuation pays.
  - The position is held for a fixed 48h, so the broken s-score does not force an early exit.

### 3.3 Half-life decides which leg a deviation belongs to

![Half-life buckets](results/insights/halflife_buckets.png)

- **Leg B pays only when the residual is slow.**
  - Half-life below 18h: −58 and −78 bp per trade.
  - Half-life 18–60h: +123 and +114 bp.
  - A fast residual that drifts up is about to revert, not to trend.
- **Leg A is noisy**, with the best evidence at 9–36h.
- A half-life rule was later pre-registered and tested out of sample. It did not help (section 5).

The 90% CIs resample whole entry days.

### 3.4 When the signal fails, and what the filters remove

![Failure examples](results/insights/failure_examples.png)

- **Left: a slow residual, CEL in Oct 2021, half-life 45h.** The coin went sideways while the basket rallied. Its relative weakness persisted, and shortly after the exit the half-life climbed past 90h, a sign that the residual had started to trend.
- **Right: a market shock, CVX in the LUNA week of May 2022.** Five coins were in the dip zone at the same hour and BTC's trend was down. The "dip" was the market, not the coin, and it kept falling versus the basket (−7.9% in 6h). The crowding filter and the trend filter both keep the strategy out of hours like this.

![Filters](results/insights/filters_age_crowding.png)

- **Confirmation (leg B).**
  - A coin entering the zone for the first hour earns +11 bp.
  - After 24h or more in the zone it earns +134 bp.
- **Crowding.**
  - Leg A works only when the coin is alone in its zone: +40 bp. With two or more coins it earns nothing or loses.
  - Leg B falls steadily from +170 bp (alone) to −85 bp (nine or more coins).
  - A crowded signal means the PCA factors have missed a market-wide move.

## 4. Out-of-sample: Binance USD-M perpetuals (pre-registered)

![Sharpe by period](results/sharpe_by_period.png)

**Protocol**
- The specification and code were frozen with sha256 before any Binance data was downloaded.
- Universe: top 40 by 90-day quote volume, listed at least 365 days, with stablecoins and TradFi perps excluded.
- Validation set: 2022-10 → 2024-09. Stop rule: if validation Sharpe ≤ 0, stop.
- Test set: 2024-10 → 2026-10. It was opened exactly once, after validation had already failed, as a deliberate decision. It is now spent and cannot validate any future rule.

| Split | Period | Portfolio Sharpe | A gross / net per trade | B gross / net per trade |
|---|---|---:|---|---|
| validation | 2022Q4 | −3.37 | 3.8 / −10.1 bp | −44.9 / −60.1 bp |
| | 2023 | −0.98 | 2.8 / −11.8 bp | 15.3 / −0.2 bp |
| | 2024 Jan–Sep | −0.56 | 9.1 / −5.9 bp | 5.1 / −10.6 bp |
| | **all** | **−1.01** [−2.32, 0.17] | 4.8 / −9.8 bp | 3.4 / −12.1 bp |
| test | 2024Q4 | −3.78 | −33.2 / −46.8 bp | −222.3 / −237.8 bp |
| | 2025 | −3.14 | 3.7 / −10.7 bp | −43.6 / −59.1 bp |
| | 2026 Jan–Oct | −1.02 | −5.6 / −20.0 bp | 12.5 / −3.6 bp |
| | **all** | **−2.07** [−3.17, −1.10] | −4.7 / −18.9 bp | −48.5 / −64.2 bp |

All rows use the 5-minute fill; the same-bar and next-bar fills give nearly identical results ([csv](results/out_of_sample/binance_oos_by_year.csv)).

The official validation verdict, with filters chosen on a validation grid, was −0.65; see [`docs/OOS_RESULT_zh.md`](docs/OOS_RESULT_zh.md).

![Quarterly edge](results/out_of_sample/quarterly_edge.png)

Per trade, the edge disappears after 2022Q3.
- **Leg A** drops from 20–40 bp per quarter on FTX to scattered values around zero.
- **Leg B** turns into large swings, from −227 bp in 2024Q4 to +104 bp in 2024Q1.

2021Q1 covers only Mar 21–31.

## 5. Why it stopped working: what was tested

| Hypothesis | Test | Result |
|---|---|---|
| Bad or misaligned data | FTX vs Binance on the overlapping hours; same rules on Binance 2022-04 → 09 | Prices correlate at 0.997. On Binance the same rules earn Sharpe 2.8 in that window → **ruled out** |
| Execution timing | same-bar vs 5-min vs next-bar fill | Results differ by about 2 bp per trade → **ruled out** |
| Hedge cost | split each trade into coin PnL, hedge PnL, coin cost and hedge cost; also tried BTC hedge and no hedge | Even with zero hedge cost, net is −5 to −7 bp per trade → **ruled out** |
| PCA too coarse or too fine | K = 1…7 | Inverted U with the peak at K = 3 in both periods → **ruled out** ([log 13](docs/research_log/13_pc_count.md)) |
| Advanced (penalised) PCA basis | same rules on the advanced basis | Leg A degrades significantly → **no help** ([log 07](docs/research_log/07_advanced_vs_ordinary.md)) |
| Half-life conditioning | pre-registered amendment 6 | Validation −1.16 → **rejected** ([log 09](docs/research_log/09_halflife_validation.md)) |
| Leg A should trade only after crashes | pre-registered; selected on training data only | Negative on training itself → **rejected** ([log 11](docs/research_log/11_crash_gate.md)) |
| **Regime change** | per-trade gross edge by quarter | Leg A falls from ~30–40 bp to an average of ~5 bp after 2022Q3, with quarters scattered around zero. Leg B swings between −222 and +109 bp per quarter → **consistent** ([log 10](docs/research_log/10_edge_decay.md)) |

**Interpretation**
- **Leg A.** The liquidity-provision premium for idiosyncratic dips in a rising market has shrunk below a 15 bp round-trip cost.
- **Leg B.** It earns in slow, broad sector rotations (DeFi summer 2020, 2021H1) and loses badly in pump-and-dump regimes such as 2024Q4.

## 6. Limitations

- Hourly closes only, with no order-book data. Fees are 5 bp per side; funding, slippage and short-borrow constraints are not modelled. In 2020, spot markets offered no practical way to short the basket.
- The FTX sample is short (19 months) and comes from a single exchange that later failed.
- The two-leg design came from studying the same FTX data, so the in-sample section is optimistic. The out-of-sample sections are what count.

## 7. Reproduce

```bash
pip install numpy pandas matplotlib
python strategy/run_insample_ftx.py          # section 2 tables and the equity figure, from the CSVs in data/ (~30 s)
python strategy/make_insight_figures.py      # section 3 figures and CSVs
python strategy/make_timeline_figure.py      # the Sharpe-by-period figure
python strategy/make_edge_figure.py          # the quarterly edge figure (Binance part read from results/)

# Binance out-of-sample (data not included; large download)
cd strategy/binance
python download_binance.py --out ../../binance_data --start 2022-01 --end 2026-10 --funding
python universe_symbols.py ../../binance_data symbols_5m.txt
python download_binance.py --out ../../binance_data --start 2022-09 --end 2026-10 --interval 5m --symbols-file symbols_5m.txt
python ../frozen/oos_pipeline.py prepare ../../binance_data ../../binance_prepared_v5
python oos_by_year.py ../../binance_prepared_v5          # section 4 table (rebuilds the signal panel; slow)
python quarterly_edge.py ../../binance_prepared_v5       # Binance part of the quarterly edge figure

# Binance spot backcast (2017-09 → 2021-12)
cd ../backcast
python download_binance_backcast.py --market spot --out ../../binance_spot_data --start 2017-09 --end 2021-12
python backcast.py prepare ../../binance_spot_data ../../binance_spot_prepared
python backcast.py run ../../binance_spot_prepared ../../results/out_of_sample/backcast
```

Check the frozen files with `cd strategy/frozen && sha256sum -c FREEZE.sha256`.

## 8. Repository layout

```
strategy/
  frozen/            frozen pipeline, spec (all amendments) and sha256 manifest
  run_insample_ftx.py
  insights.py, make_insight_figures.py
  make_timeline_figure.py, make_edge_figure.py
  binance/           downloader, universe helper, out-of-sample evaluation
  backcast/          Binance spot backcast (2018–2021)
data/                FTX hourly closes and the no-look-ahead top-40 universe
results/
  insample_ftx/      summary.csv, by_year.csv, equity figure
  insights/          section 3 figures and the numbers behind them
  out_of_sample/     Binance validation/test by year, spot backcast, PC-count sensitivity, quarterly edge
docs/
  BUG_AUDIT_zh.md    stale-price exit bug, 2×2 ablation, walk-forward λ
  OOS_RESULT_zh.md   official validation verdicts (amendments 3–5)
  research_log/      one note per study, in order (Chinese)
```
