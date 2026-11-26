"""Per-trade gross edge of the frozen legs by quarter on Binance perps (fill at the next hourly bar).

    python strategy/binance/quarterly_edge.py <prepared_dir> [signal_panel.pkl]

Writes results/out_of_sample/binance_quarterly_edge_delay1h.csv (used by strategy/make_edge_figure.py)."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "strategy" / "frozen"))
import oos_pipeline as op  # noqa: E402


def quarterly(legs, start, end, source):
    rows = []
    cfg = {"A": op.V2_A, "B": op.V2_B}
    for k in "AB":
        d = legs[k].loc[start:end]
        for q, g in d.groupby(d.index.tz_localize(None).to_period("Q")):
            units = g.long_notional.sum() / cfg[k]["h"]
            rows.append(dict(source=source, quarter=str(q), leg=k, gross_bp=1e4 * g.gross.sum() / units if units else float("nan"),
                             cost_bp=1e4 * g.cost.sum() / units if units else float("nan"), cohorts=int((g.cost > 0).sum())))
    return pd.DataFrame(rows)


def main():
    d = Path(sys.argv[1])
    P, M, T5, P5 = (pd.read_pickle(d / f"{n}.pkl") for n in ("P", "M", "T5", "P5"))
    F = pd.read_pickle(sys.argv[2]) if len(sys.argv) > 2 else op.ou_scores(op.decompose(P, M))
    legs, _ = op.run_strategy_v2(P, M, F, "delay_1h", None, {"A": op.V2_A, "B": op.V2_B}, T5)
    T = quarterly(legs, op.VAL_START, P.index[-1], "Binance perps").round(2)
    T.to_csv(ROOT / "results" / "out_of_sample" / "binance_quarterly_edge_delay1h.csv", index=False)
    print(T.pivot(index="quarter", columns="leg", values="gross_bp").round(1).to_string())


if __name__ == "__main__":
    main()
