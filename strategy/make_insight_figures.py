"""Insight figures (FTX hourly, in-sample; fill at the next hourly bar).   python strategy/make_insight_figures.py
Writes results/insights/*.png and the numbers behind them as CSV."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import insights as I  # noqa: E402

OUT = I.ROOT / "results" / "insights"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"


def style(ax):
    ax.set_facecolor(SURF)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8.5)


def day_cluster_ci(x, days, n=1000, seed=1):
    """90% CI of the mean, resampling whole entry days (trades on the same day are not independent)."""
    g = pd.DataFrame({"x": x.to_numpy(), "d": days.to_numpy()}).groupby("d").x
    s, c = g.sum().to_numpy(), g.size().to_numpy()
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(s), (n, len(s)))
    return np.percentile(s[i].sum(1) / c[i].sum(1), [5, 95])


def bucket_table(T, col, bins, labels):
    T = T.assign(b=pd.cut(T[col], bins, labels=labels), day=T.t.dt.floor("D"))
    rows = []
    for lab, g in T.groupby("b", observed=True):
        lo, hi = day_cluster_ci(g.gross, g.day)
        rows.append(dict(bucket=str(lab), n=len(g), mean_bp=1e4 * g.gross.mean(), ci05_bp=1e4 * lo, ci95_bp=1e4 * hi))
    return pd.DataFrame(rows)


def bars(ax, tab, color, title, xlabel, cost=None):
    x = np.arange(len(tab))
    ax.bar(x, tab.mean_bp, width=0.55, color=color, edgecolor=SURF, lw=2)
    ax.errorbar(x, tab.mean_bp, yerr=[tab.mean_bp - tab.ci05_bp, tab.ci95_bp - tab.mean_bp], fmt="none", ecolor=INK2, lw=1, capsize=3)
    for i, r in tab.iterrows():
        ax.annotate(f"{r.mean_bp:+.0f}", (i + 0.3, r.mean_bp), xytext=(2, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=8, color=INK)
    ax.axhline(0, color=INK2, lw=0.8)
    if cost:
        ax.axhline(cost, color=INK2, lw=0.8, ls="--")
    ax.set_xticks(x, [f"{b}\nn={n:,}" for b, n in zip(tab.bucket, tab.n)])
    lo, hi = tab.ci05_bp.min(), tab.ci95_bp.max()
    pad = 0.08 * (hi - lo)
    ax.set_ylim(min(lo, 0) - pad, max(hi, cost or 0) + pad)
    ax.set_xlim(-0.6, len(tab) - 0.2)
    ax.set_title(title, fontsize=10, loc="left", color=INK)
    ax.set_xlabel(xlabel + ("   (dashed: ≈15 bp round-trip cost)" if cost else ""), fontsize=8.5, color=INK2)
    style(ax)


def runs(mask):
    """contiguous True runs of a boolean Series -> list of (start, end) timestamps (end = start of the next bar)."""
    m = mask.to_numpy()
    out, i = [], 0
    while i < len(m):
        if m[i]:
            j = i
            while j + 1 < len(m) and m[j + 1]:
                j += 1
            out.append((mask.index[i], mask.index[min(j + 1, len(m) - 1)]))
            i = j + 1
        else:
            i += 1
    return out


def trade_panel(Pn, axp, axs, ticker, entry, exit_, zone, title, extra_hl_ax=None, before=96, after=48):
    """Price (+ rebased basket), the s-score the strategy can use (0 < b < 1, half-life <= 90h) and the fitted half-life.
    Hours where the coin is in the universe but the OU fit is not mean-reverting are shaded grey: no signal exists there."""
    i0, i1 = Pn.P.index.get_loc(entry), Pn.P.index.get_loc(exit_)
    w = slice(max(0, i0 - before), min(len(Pn.P) - 1, i1 + after) + 1)
    px, s = Pn.P[ticker].iloc[w], Pn.S[ticker].iloc[w]
    invalid = Pn.M[ticker].iloc[w] & s.isna()
    for ax in [axp, axs] + ([extra_hl_ax] if extra_hl_ax is not None else []):
        ax.axvspan(entry, exit_, color=YELLOW, alpha=0.18, lw=0)
        style(ax)
    for ax in [axs] + ([extra_hl_ax] if extra_hl_ax is not None else []):
        for a, b in runs(invalid):
            ax.axvspan(a, b, color="#b8b7b2", alpha=0.35, lw=0)
    axp.plot(px.index, px.to_numpy(), color=BLUE, lw=1.6, label="coin close")
    bidx = np.exp(np.log1p(Pn.basket.iloc[w]).cumsum())
    bidx = bidx / bidx.at[entry] * Pn.P.at[entry, ticker]
    axp.plot(bidx.index, bidx.to_numpy(), color=INK2, lw=1.0, ls="--", label="EW basket (rebased to entry price)")
    axp.scatter([entry], [Pn.P.at[entry, ticker]], marker="^", s=60, color=AQUA, zorder=3, label="entry fill")
    axp.scatter([exit_], [Pn.P.at[exit_, ticker]], marker="v", s=60, color=ORANGE, zorder=3, label="exit")
    axp.set_ylabel(f"{ticker} price (USD)", fontsize=8.5, color=INK2)
    axp.set_title(title, fontsize=9, loc="left", color=INK)
    axs.plot(s.index, s.to_numpy(), color=INK, lw=1.2)
    for z in zone:
        axs.axhline(z, color=ORANGE, lw=0.9, ls="--")
    axs.axhline(0, color=INK2, lw=0.6)
    axs.set_ylabel("s-score (usable)", fontsize=8.5, color=INK2)
    axs.set_ylim(-4.5, 4.5)
    if extra_hl_ax is not None:
        hl = Pn.HL_raw[ticker].iloc[w].where(lambda x: x <= 400)
        extra_hl_ax.plot(hl.index, hl.to_numpy(), color=AQUA, lw=1.2)
        extra_hl_ax.set_ylabel("OU half-life (h)", fontsize=8.5, color=INK2)
        extra_hl_ax.axhline(90, color=ORANGE, lw=0.9, ls="--")
        extra_hl_ax.set_ylim(0, 400 if hl.max() > 100 else 100)
    last = extra_hl_ax if extra_hl_ax is not None else axs
    last.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    last.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))


def fig_examples(Pn):
    out = []
    fig, ax = plt.subplots(3, 2, figsize=(12, 7.2), sharex="col", gridspec_kw=dict(height_ratios=[1.5, 1, 0.8]), facecolor=SURF)
    for col, leg, zone in [(0, "A", [-2]), (1, "B", [1, 2])]:
        E = Pn.episodes(leg)
        E = E[E.entry >= Pn.start].sort_values("excess_per_hour", ascending=False)
        r = E.iloc[0]
        out.append(pd.concat([r, pd.Series({"leg": leg})]))
        name = "A: extreme-dip rebound" if leg == "A" else "B: strength continuation"
        title = (f"{name}: best trade per hour held\n{r.ticker}  {r.entry:%Y-%m-%d %H:%M} → {r.exit:%m-%d %H:%M} UTC ({r.hours}h)\n"
                 f"coin {np.expm1(r.coin_logret):+.1%}, basket {np.expm1(r.basket_logret):+.1%}, excess {r.excess:+.1%};  "
                 f"s {r.s_entry:.2f}, half-life {r.hl_entry:.0f}h at signal")
        trade_panel(Pn, ax[0, col], ax[1, col], r.ticker, r.entry, r.exit, zone, title, extra_hl_ax=ax[2, col])
    legend_bottom(fig, ax[0, 0])
    ax[1, 0].annotate("entry zone s < −2", (0.01, 0.06), xycoords="axes fraction", fontsize=8, color=ORANGE)
    ax[1, 1].annotate("entry zone 1 ≤ s < 2", (0.01, 0.06), xycoords="axes fraction", fontsize=8, color=ORANGE)
    fig.savefig(OUT / "example_trades.png", dpi=150)
    pd.DataFrame(out).to_csv(OUT / "example_trades.csv", index=False)


def fig_failures(Pn):
    """Left: the worst leg-A trade with a slow residual (half-life > 36h) and a full signal history.
    Right: the worst leg-A-zone hour with >= 3 coins in the zone, which the filters keep the strategy out of."""
    E = Pn.episodes("A")
    hist = Pn.S_raw.notna().rolling(96).sum()
    E["nhist"] = [hist.at[t, c] for t, c in zip(E.first_signal, E.ticker)]
    E = E[(E.entry >= Pn.start) & (E.hl_entry > 36) & (E.nhist >= 90)].sort_values("excess")
    r = E.iloc[0]
    fig, ax = plt.subplots(3, 2, figsize=(12, 7.2), sharex="col", gridspec_kw=dict(height_ratios=[1.4, 1, 0.8]), facecolor=SURF)
    trade_panel(Pn, ax[0, 0], ax[1, 0], r.ticker, r.entry, r.exit, [-2],
                f"Traded and lost: slow residual\n{r.ticker}  {r.entry:%Y-%m-%d %H:%M} UTC, half-life {r.hl_entry:.0f}h at signal\n"
                f"excess {r.excess:+.1%} in {r.hours}h", extra_hl_ax=ax[2, 0])
    T = Pn.cohort_trades("A", use_crowd=False, use_trend=False)
    T = T[(T.t >= Pn.start) & (T.crowd >= 5)].sort_values("gross")
    q = T.iloc[0]
    i = Pn.P.index.get_loc(q.t)
    entry, exit_ = Pn.P.index[i + 1], Pn.P.index[i + 1 + I.LEGS["A"]["h"]]
    trend = "down" if Pn.btc168.at[q.t] <= 0 else "up"
    trade_panel(Pn, ax[0, 1], ax[1, 1], q.ticker, entry, exit_, [-2],
                f"Not traded: a market shock, not an idiosyncratic dip\n{q.ticker}  {q.t:%Y-%m-%d %H:%M} UTC, {int(q.crowd)} coins in the zone, BTC 168h trend {trend}\n"
                f"excess vs basket over the next 6h: {q.gross:+.1%} (s {q.s:.2f}, half-life {q.half_life:.0f}h)", extra_hl_ax=ax[2, 1])
    legend_bottom(fig, ax[0, 0])
    fig.savefig(OUT / "failure_examples.png", dpi=150)
    pd.DataFrame([dict(panel="slow_residual", ticker=r.ticker, entry=r.entry, hours=r.hours, excess=r.excess, hl=r.hl_entry, s=r.s_entry),
                  dict(panel="crowded_shock", ticker=q.ticker, entry=entry, hours=6, excess=q.gross, hl=q.half_life, s=q.s,
                       crowd=q.crowd)]).to_csv(OUT / "failure_examples.csv", index=False)


def legend_bottom(fig, ax):
    h, l = ax.get_legend_handles_labels()
    h.append(plt.Rectangle((0, 0), 1, 1, color=YELLOW, alpha=0.3)); l.append("holding period")
    h.append(plt.Line2D([], [], color=ORANGE, ls="--", lw=0.9)); l.append("entry threshold / half-life cap (90h)")
    h.append(plt.Rectangle((0, 0), 1, 1, color="#b8b7b2", alpha=0.5)); l.append("OU fit not mean-reverting (b ≥ 1 or half-life > 90h): no signal")
    fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.07, 1, 1))


def op_crowd():
    return I.LEGS["A"]["max_crowd"]


def fig_halflife(Pn):
    bins, labels = [0, 9, 18, 36, 60, 90], ["0–9", "9–18", "18–36", "36–60", "60–90"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.9), facecolor=SURF)
    tabs = []
    for a, leg, color, name in [(ax[0], "A", ORANGE, "A: extreme-dip rebound (hold 6h)"),
                                (ax[1], "B", AQUA, "B: strength continuation (hold 48h)")]:
        T = Pn.cohort_trades(leg)
        tab = bucket_table(T[T.t >= Pn.start], "half_life", bins, labels)
        bars(a, tab, color, name, "OU half-life at entry (hours)", cost=15)
        tabs.append(tab.assign(leg=leg))
    ax[0].set_ylabel("Gross excess return per trade (bp)", fontsize=8.5, color=INK2)
    fig.suptitle("Half-life at entry: continuation (B) only pays when the residual is slow (≥ 18h); the dip rebound (A) is noisy, best at 9–36h",
                 fontsize=11, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "halflife_buckets.png", dpi=150)
    pd.concat(tabs).to_csv(OUT / "halflife_buckets.csv", index=False)


def fig_filters(Pn):
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.9), facecolor=SURF)
    TB = Pn.cohort_trades("B", use_age=False)
    age = bucket_table(TB[TB.t >= Pn.start], "age", [-1, 0, 5, 11, 23, 1e9], ["0", "1–5", "6–11", "12–23", "24+"])
    bars(ax[0], age, AQUA, "B: hours already in the zone (no age filter)", "confirmation age at entry (hours)", cost=15)
    tabs = [age.assign(panel="B_age")]
    for a, leg, color in [(ax[1], "A", ORANGE), (ax[2], "B", AQUA)]:
        T = Pn.cohort_trades(leg, use_crowd=False)
        tab = bucket_table(T[T.t >= Pn.start], "crowd", [0, 1, 2, 4, 8, 100], ["1", "2", "3–4", "5–8", "9+"])
        bars(a, tab, color, f"{leg}: coins in the same zone that hour (no crowding filter)", "coins in the zone", cost=15)
        tabs.append(tab.assign(panel=f"{leg}_crowd"))
    ax[0].set_ylabel("Gross excess return per trade (bp)", fontsize=8.5, color=INK2)
    fig.suptitle("Why the two filters: continuation needs time to confirm; a crowded signal is a market shock, not an idiosyncratic deviation",
                 fontsize=11, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "filters_age_crowding.png", dpi=150)
    pd.concat(tabs).to_csv(OUT / "filters_age_crowding.csv", index=False)


def fig_event_study(Pn, K=48):
    """Average cumulative excess return after the signal close, by s bucket, over all eligible coin-hours (no filters)."""
    S = Pn.S.loc[Pn.start:].to_numpy()
    X = Pn.X.to_numpy()
    off = Pn.P.index.get_loc(Pn.start)
    C = np.vstack([np.zeros((1, X.shape[1])), np.cumsum(X, axis=0)])
    T = S.shape[0]
    buckets = [("s < −2  (leg A zone)", S < -2, ORANGE), ("−2 ≤ s < −1", (S >= -2) & (S < -1), "#e87ba4"),
               ("1 ≤ s < 2  (leg B zone)", (S >= 1) & (S < 2), AQUA), ("s ≥ 2", S >= 2, BLUE)]
    fig, ax = plt.subplots(figsize=(10, 4.8), facecolor=SURF)
    rows = []
    for name, mask, color in buckets:
        ti, ci = np.nonzero(mask)
        ti = ti + off
        keep = ti + K + 1 <= X.shape[0]
        ti, ci = ti[keep], ci[keep]
        path = [0.0] + [1e4 * np.mean(C[ti + 1 + k, ci] - C[ti + 1, ci]) for k in range(1, K + 1)]
        ax.plot(range(K + 1), path, color=color, lw=1.8, label=f"{name}  (n={len(ti):,})")
        ax.annotate(f"{path[-1]:+.0f}", (K, path[-1]), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK, va="center")
        rows += [dict(bucket=name, hour=k, cum_excess_bp=v, n=len(ti)) for k, v in enumerate(path)]
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvline(1, color=INK2, lw=0.8, ls=":")
    ax.annotate("1h: lost if you\nfill a bar late", (1.4, ax.get_ylim()[1] * 0.85), fontsize=8, color=INK2)
    ax.set_xlabel("hours after the signal close", fontsize=8.5, color=INK2)
    ax.set_ylabel("Mean cumulative excess return vs basket (bp)", fontsize=8.5, color=INK2)
    ax.set_title("Asymmetry across the s-score: extreme dips bounce within ~7h, moderate strength trends, moderate weakness does nothing",
                 fontsize=10, loc="left", color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "signal_event_study.png", dpi=150)
    pd.DataFrame(rows).to_csv(OUT / "signal_event_study.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    Pn = I.Panel()
    fig_examples(Pn)
    fig_failures(Pn)
    fig_halflife(Pn)
    fig_filters(Pn)
    fig_event_study(Pn)
    print("written ->", OUT)


if __name__ == "__main__":
    main()
