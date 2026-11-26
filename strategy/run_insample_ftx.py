"""In-sample reproduction on the FTX hourly data shipped in this repo (2021-02 .. 2022-09).

    python strategy/run_insample_ftx.py            # from the repo root

Steps: raw FTX closes + no-look-ahead top-40 universe  ->  rolling PCA (W360, PC1-3) tradable residual u*
-> OU / AR(1) s-score on the 360h cumulative residual  ->  frozen two-leg rules (oos_pipeline.V2_A / V2_B)
under two execution assumptions:
    same_close : fill at the close of the signal bar (position earns from bar t to t+1)
    delay_1h   : fill at the close of the NEXT hourly bar (one-hour delay; the conservative choice)
Writes results/insample_ftx/*.csv and the equity figure. The leg parameters were SELECTED on this data, so these
numbers are in-sample by construction; out-of-sample results are in results/out_of_sample/.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "strategy" / "frozen"))
import oos_pipeline as op  # noqa: E402  (frozen; sha256 in strategy/frozen/FREEZE.sha256)

OUT = ROOT / "results" / "insample_ftx"
CACHE = ROOT / "data" / "cache"


def load_ftx():
    """Close panel P (UTC hourly) and universe membership M exactly as used in the research (verified identical)."""
    df = pd.read_csv(ROOT / "data/raw/coin_all_prices_full.csv")
    df["startTime"] = pd.to_datetime(df["startTime"], utc=True)
    P = df.set_index("startTime").sort_index().drop(columns=["time"], errors="ignore").apply(pd.to_numeric, errors="coerce")
    u = pd.read_csv(ROOT / "data/processed/coin_universe_150K_40_valid_price_filtered_daily_lastbar_nolookahead_expanded_hourly.csv")
    u["startTime"] = pd.to_datetime(u["startTime"], utc=True)
    u = u.set_index("startTime").sort_index().reindex(P.index)
    pos = {c: i for i, c in enumerate(P.columns)}
    Mv = np.zeros(P.shape, bool)
    for i, row in enumerate(u[[c for c in u.columns if str(c).isdigit()]].to_numpy(object)):
        for v in row:
            if isinstance(v, str) and v.strip() in pos:
                Mv[i, pos[v.strip()]] = True
    return P, pd.DataFrame(Mv, index=P.index, columns=P.columns)


def signals(P, M):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / "ftx_signal_panel.pkl"
    if f.exists():
        return pd.read_pickle(f)
    F = op.ou_scores(op.decompose(P, M))
    F.to_pickle(f)
    return F


def per_trade(d, h):
    units = d.long_notional.sum() / h          # notional opened, in units of one sleeve-hour cohort
    return {k: 1e4 * d[k].sum() / units for k in ("gross", "cost", "net")}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    P, M = load_ftx()
    F = signals(P, M)
    start = F.loc[F.s_score.notna(), "timestamp"].min()
    T5 = pd.DataFrame(False, index=P.index, columns=P.columns)       # unused by V2 (BTC filter); kept for the API
    cfg = {"A": dict(op.V2_A), "B": dict(op.V2_B)}
    rows, yearly, curves = [], [], {}
    for ex in ("same_close", "delay_1h"):
        legs, port = op.run_strategy_v2(P, M, F, ex, None, cfg, T5)
        series = {"Portfolio (50/50)": port.loc[start:], "A: extreme-dip rebound": legs["A"].net.loc[start:],
                  "B: strength continuation": legs["B"].net.loc[start:]}
        curves[ex] = {k: v.cumsum() for k, v in series.items()}
        for name, x in series.items():
            s = op.summarize(x)
            r = dict(execution=ex, series=name, sharpe=s["sharpe"], ci05=s["ci05"], ci95=s["ci95"], ann_return=s["ann_ret"],
                     ann_vol=s["ann_vol"], max_drawdown=s["maxdd"])
            leg = {"A: extreme-dip rebound": "A", "B: strength continuation": "B"}.get(name)
            if leg:
                d = legs[leg].loc[start:]
                pt = per_trade(d, cfg[leg]["h"])
                r.update(gross_bp_per_trade=pt["gross"], cost_bp_per_trade=pt["cost"], net_bp_per_trade=pt["net"],
                         time_in_market=float((d.long_notional > 0).mean()))
            rows.append(r)
            for yr, g in x.groupby(x.index.year):
                yearly.append(dict(execution=ex, series=name, year=yr, sharpe=op.summarize(g)["sharpe"], net_return=g.sum()))
    S = pd.DataFrame(rows).round(4)
    Y = pd.DataFrame(yearly).round(4)
    S.to_csv(OUT / "summary.csv", index=False)
    Y.to_csv(OUT / "by_year.csv", index=False)
    pd.DataFrame({f"{ex}|{k}": v for ex, c in curves.items() for k, v in c.items()}).to_csv(OUT / "cumulative_net_pnl.csv")
    plot(curves, OUT / "equity_insample_ftx.png")
    print(f"evaluation window {start} .. {P.index[-1]}")
    print(S.to_string(index=False))


def plot(curves, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    colors = {"Portfolio (50/50)": "#2a78d6", "A: extreme-dip rebound": "#eb6834", "B: strength continuation": "#1baf7a"}
    titles = {"same_close": "Fill at the signal bar's close", "delay_1h": "Fill at the next hourly bar"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True, facecolor="#fcfcfb")
    for ax, (ex, c) in zip(axes, curves.items()):
        ax.set_facecolor("#fcfcfb")
        for name, y in c.items():
            ax.plot(y.index, y.to_numpy(), lw=2 if name.startswith("Portfolio") else 1.4, color=colors[name], label=name)
            ax.annotate(f"{y.iloc[-1]:+.2f}", (y.index[-1], y.iloc[-1]), xytext=(4, 0), textcoords="offset points",
                        fontsize=9, color="#0b0b0b", va="center")
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.set_title(titles[ex], fontsize=11, color="#0b0b0b", loc="left")
        ax.grid(axis="y", color="#e4e3df", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors="#52514e", labelsize=9)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[0].set_ylabel("Cumulative net PnL (per unit capital, 5 bp/side)", fontsize=9, color="#52514e")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=3)
    fig.suptitle("FTX hourly, in-sample (parameters selected on this period)", fontsize=12, x=0.01, ha="left", color="#0b0b0b")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
