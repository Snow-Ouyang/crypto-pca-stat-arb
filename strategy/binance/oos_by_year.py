"""Out-of-sample evaluation of the FROZEN two-leg rules on Binance USD-M perpetuals (no parameter changes).

    python strategy/binance/oos_by_year.py <prepared_dir> [signal_panel.pkl]

<prepared_dir> holds P.pkl / M.pkl / T5.pkl / P5.pkl written by `oos_pipeline.py prepare` (Amendment 5 universe:
top-40 by 90-day quote volume, listed >= 365 days, stablecoins and TradFi perps excluded). If no cached signal
panel is given it is rebuilt (slow: ~40 min). Splits follow the pre-registration:
    validation 2022-10-01 .. 2024-09-30   (failed the stop rule: Sharpe <= 0)
    test       2024-10-01 .. end of data  (opened once, after the user's explicit decision; now spent)
Primary execution: fill 5 minutes after the signal bar's close (close_plus_5m); same_close / delay_1h reported.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "strategy" / "frozen"))
import oos_pipeline as op  # noqa: E402

OUT = ROOT / "results" / "out_of_sample"
Z = lambda s: pd.Timestamp(s, tz="UTC")  # noqa: E731


def segments(end):
    return [("validation", "2022Q4", Z("2022-10-01"), Z("2022-12-31 23:00")),
            ("validation", "2023", Z("2023-01-01"), Z("2023-12-31 23:00")),
            ("validation", "2024 Jan-Sep", Z("2024-01-01"), Z("2024-09-30 23:00")),
            ("test", "2024Q4", Z("2024-10-01"), Z("2024-12-31 23:00")),
            ("test", "2025", Z("2025-01-01"), Z("2025-12-31 23:00")),
            ("test", "2026 Jan-Oct", Z("2026-01-01"), end),
            ("validation", "ALL", op.VAL_START, op.VAL_END),
            ("test", "ALL", op.TEST_START, end)]


def main():
    d = Path(sys.argv[1])
    P, M, T5, P5 = (pd.read_pickle(d / f"{n}.pkl") for n in ("P", "M", "T5", "P5"))
    F = pd.read_pickle(sys.argv[2]) if len(sys.argv) > 2 else op.ou_scores(op.decompose(P, M))
    cfg = {"A": dict(op.V2_A), "B": dict(op.V2_B)}
    rows = []
    for ex in ("close_plus_5m", "same_close", "delay_1h"):
        legs, port = op.run_strategy_v2(P, M, F, ex, P5, cfg, T5)
        for split, period, a, z in segments(P.index[-1]):
            s = op.summarize(port.loc[a:z])
            r = dict(execution=ex, split=split, period=period, port_sharpe=s["sharpe"], port_ci05=s["ci05"], port_ci95=s["ci95"],
                     port_ann_return=s["ann_ret"])
            for k in "AB":
                x = legs[k].loc[a:z]
                units = x.long_notional.sum() / cfg[k]["h"]
                sk = op.summarize(x.net)
                r.update({f"{k}_sharpe": sk["sharpe"], f"{k}_gross_bp": 1e4 * x.gross.sum() / units,
                          f"{k}_cost_bp": 1e4 * x.cost.sum() / units, f"{k}_net_bp": 1e4 * x.net.sum() / units})
            rows.append(r)
    T = pd.DataFrame(rows).round(3)
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / "binance_oos_by_year.csv", index=False)
    print(T[T.execution == "close_plus_5m"].to_string(index=False))


if __name__ == "__main__":
    main()
