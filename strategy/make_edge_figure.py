"""Per-trade gross edge by quarter: FTX (in-sample, computed from the repo data) then Binance perps (validation, test;
read from results/out_of_sample/binance_quarterly_edge_delay1h.csv). Fill at the next hourly bar everywhere.
    python strategy/make_edge_figure.py"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "strategy" / "frozen"))
sys.path.insert(0, str(ROOT / "strategy"))
sys.path.insert(0, str(ROOT / "strategy" / "binance"))
import oos_pipeline as op  # noqa: E402
from quarterly_edge import quarterly  # noqa: E402
from run_insample_ftx import load_ftx, signals  # noqa: E402

COL = {"FTX (in-sample)": "#2a78d6", "Binance validation": "#1baf7a", "Binance test": "#eda100"}


def main():
    P, M = load_ftx()
    F = signals(P, M)
    start = F.loc[F.s_score.notna(), "timestamp"].min()
    legs, _ = op.run_strategy_v2(P, M, F, "delay_1h", None, {"A": op.V2_A, "B": op.V2_B},
                                 pd.DataFrame(False, index=P.index, columns=P.columns))
    ftx = quarterly(legs, start, P.index[-1], "FTX (in-sample)")
    b = pd.read_csv(ROOT / "results/out_of_sample/binance_quarterly_edge_delay1h.csv")
    b["source"] = np.where(b.quarter < "2024Q4", "Binance validation", "Binance test")
    T = pd.concat([ftx, b], ignore_index=True)
    T.to_csv(ROOT / "results/out_of_sample/quarterly_edge_all.csv", index=False)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.4), sharex=True, facecolor="#fcfcfb")
    qs = list(dict.fromkeys(T.quarter))
    for ax, leg, name in [(axes[0], "A", "A: extreme-dip rebound"), (axes[1], "B", "B: strength continuation")]:
        ax.set_facecolor("#fcfcfb")
        d = T[T.leg == leg].set_index("quarter").reindex(qs)
        for i, (q, r) in enumerate(d.iterrows()):
            ax.bar(i, r.gross_bp, width=0.66, color=COL[r.source], edgecolor="#fcfcfb", lw=1.5)
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.axhline(15, color="#52514e", lw=0.8, ls="--")
        ax.set_title(f"{name}: gross excess return per trade (bp)", fontsize=10, loc="left", color="#0b0b0b")
        ax.grid(axis="y", color="#e4e3df", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors="#52514e", labelsize=8.5)
    axes[1].set_xticks(range(len(qs)), qs, rotation=60, fontsize=8)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COL.values()] + [plt.Line2D([], [], color="#52514e", ls="--", lw=0.8)]
    fig.legend(h, list(COL) + ["≈15 bp round-trip cost"], frameon=False, fontsize=8.5, loc="lower center", ncol=4)
    fig.suptitle("The edge per trade, quarter by quarter (next-bar fill). 2026Q4 = Oct only.", fontsize=11, x=0.01, ha="left",
                 color="#0b0b0b")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(ROOT / "results/out_of_sample/quarterly_edge.png", dpi=150)


if __name__ == "__main__":
    main()
