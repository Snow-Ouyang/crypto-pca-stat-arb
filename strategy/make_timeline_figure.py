"""Portfolio Sharpe of the frozen two-leg strategy, period by period, across every sample (next-bar fill everywhere).
Reads the CSVs in results/ and writes results/sharpe_by_period.png.   python strategy/make_timeline_figure.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

R = Path(__file__).resolve().parents[1] / "results"
COL = {"Backcast (Binance spot)": "#eb6834", "In-sample (FTX)": "#2a78d6", "Validation (Binance perps)": "#1baf7a",
       "Test (Binance perps, opened once)": "#eda100"}


def rows():
    bc = pd.read_csv(R / "out_of_sample/spot_backcast_2020_2021.csv")
    out = [("2020\n(Apr-Dec)", "Backcast (Binance spot)",
            float(bc[(bc.execution == "delay_1h") & (bc.year == 2020)].port_sharpe.iloc[0]))]
    y = pd.read_csv(R / "insample_ftx/by_year.csv")
    y = y[(y.execution == "delay_1h") & (y.series == "Portfolio (50/50)")]
    out += [("2021", "In-sample (FTX)", float(y[y.year == 2021].sharpe.iloc[0])),
            ("2022\n(Jan-Sep)", "In-sample (FTX)", float(y[y.year == 2022].sharpe.iloc[0]))]
    b = pd.read_csv(R / "out_of_sample/binance_oos_by_year.csv")
    b = b[(b.execution == "delay_1h") & (b.period != "ALL")]
    lab = {"2022Q4": "2022Q4", "2023": "2023", "2024 Jan-Sep": "2024\n(Jan-Sep)", "2024Q4": "2024Q4", "2025": "2025",
           "2026 Jan-Oct": "2026\n(Jan-Oct)"}
    for _, r in b.iterrows():
        out.append((lab[r.period], "Validation (Binance perps)" if r.split == "validation" else "Test (Binance perps, opened once)",
                    float(r.port_sharpe)))
    return out


def main():
    data = rows()
    fig, ax = plt.subplots(figsize=(11, 4.4), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    seen = set()
    for i, (lab, kind, v) in enumerate(data):
        ax.bar(i, v, width=0.62, color=COL[kind], label=None if kind in seen else kind, edgecolor="#fcfcfb", linewidth=2)
        seen.add(kind)
        ax.annotate(f"{v:+.2f}", (i, v), xytext=(0, 4 if v >= 0 else -12), textcoords="offset points", ha="center",
                    fontsize=9, color="#0b0b0b")
    ax.axhline(0, color="#52514e", lw=0.8)
    ax.set_ylim(min(d[2] for d in data) - 0.45, max(d[2] for d in data) + 0.4)
    ax.set_xticks(range(len(data)), [d[0] for d in data], fontsize=9, color="#52514e")
    ax.set_ylabel("Annualised Sharpe (portfolio, net of 5 bp/side)", fontsize=9, color="#52514e")
    ax.grid(axis="y", color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", colors="#52514e", labelsize=9)
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=1)
    ax.set_title("Same frozen rules, every period (fill at the next hourly bar). Works 2020 - mid 2022, fails from 2022Q4.",
                 fontsize=11, loc="left", color="#0b0b0b")
    fig.tight_layout()
    fig.savefig(R / "sharpe_by_period.png", dpi=150)


if __name__ == "__main__":
    main()
