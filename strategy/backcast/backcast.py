"""Backcast of the FROZEN v2 legs (FTX-trained, no half-life rule) on Binance SPOT 2018-2020 (never used by any split).
    python backcast.py prepare "<spot_data_dir>" "<prepared_dir>"
    python backcast.py run "<prepared_dir>" "<out_dir>"
"""
import sys, re, json, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "frozen"))
import oos_pipeline as op

FIAT_STABLE = {"EUR", "GBP", "AUD", "USDC", "BUSD", "TUSD", "PAX", "USDP", "USDS", "USDSB", "DAI", "SUSD", "UST", "FDUSD", "USDE", "PAXG",
               "BRL", "TRY", "RUB", "UAH", "NGN", "BIDR", "IDRT", "BKRW", "BVND", "ZAR"}
LEV = re.compile(r"^(.+?)(UP|DOWN|BULL|BEAR)$")

def clean_columns(P):
    names = set(P.columns)
    lev = {c for c in names if (m := LEV.match(c)) and m.group(1) in names}       # BTCUP, ETHBULL ... (JUP is kept: "J" not a symbol)
    drop = sorted((names & FIAT_STABLE) | lev)
    return [c for c in P.columns if c not in drop], drop

def prepare(src, dst):
    P, V = op.load_binance(src); keep, drop = clean_columns(P); P, V = P[keep], V[keep]
    P = P.loc[:"2021-12-31 23:00"]; V = V.loc[P.index]
    M = op.binance_universe(P, V); T5 = op.top5_membership(P, V, M)
    d = Path(dst); d.mkdir(parents=True, exist_ok=True)
    for n, X in [("P", P), ("M", M), ("T5", T5)]: X.to_pickle(d / f"{n}.pkl")
    json.dump(dict(dropped=drop, start=str(P.index[0]), end=str(P.index[-1]), n_cols=P.shape[1],
                   avg_universe={str(k.date()): float(v) for k, v in M.sum(1).resample("QE").mean().round(1).items()}), open(d / "prepare_info.json", "w"), indent=1)
    print("prepared", P.shape, "dropped", drop); print(M.sum(1).resample("QE").mean().round(1).to_string())

def per_trade(d, h):
    u = d.long_notional.sum() / h
    return (round(1e4 * d.gross.sum() / u, 1), round(1e4 * d.cost.sum() / u, 1), round(1e4 * d.net.sum() / u, 1)) if u > 0 else (np.nan,) * 3

def run(prep, out):
    d = Path(prep); P, M, T5 = (pd.read_pickle(d / f"{n}.pkl") for n in ("P", "M", "T5")); o = Path(out); o.mkdir(parents=True, exist_ok=True)
    D = op.decompose(P, M); F = op.ou_scores(D); F.to_pickle(o / "signal_panel.pkl")
    cfg = {"A": dict(op.V2_A), "B": dict(op.V2_B)}; rows = []
    for ex in ["delay_1h", "same_close"]:
        legs, port = op.run_strategy_v2(P, M, F, ex, None, cfg, T5)
        first = F.loc[F.s_score.notna(), "timestamp"].min()
        for yr in [2018, 2019, 2020, 2021]:
            sl = slice(max(first, pd.Timestamp(f"{yr}-01-01", tz="UTC")), pd.Timestamp(f"{yr}-12-31 23:00", tz="UTC"))
            if port.loc[sl].empty: continue
            r = dict(execution=ex, year=yr, port_sharpe=round(op.summarize(port.loc[sl])["sharpe"], 2), port_ann=round(port.loc[sl].mean() * 8760, 4),
                     avg_universe=round(M.loc[sl].sum(1).mean(), 1))
            for k in ["A", "B"]:
                g, c, n = per_trade(legs[k].loc[sl], cfg[k]["h"]); s = op.summarize(legs[k].net.loc[sl])
                r.update({f"{k}_sharpe": round(s["sharpe"], 2), f"{k}_ci": f"[{s['ci05']:.2f},{s['ci95']:.2f}]", f"{k}_gross_bp": g, f"{k}_cost_bp": c, f"{k}_net_bp": n,
                          f"{k}_active": round((legs[k].long_notional.loc[sl] > 0).mean(), 3)})
            rows.append(r); print(r, flush=True)
        sl = slice(first, pd.Timestamp("2020-12-31 23:00", tz="UTC")); s = op.summarize(port.loc[sl])
        print(f"{ex} 2018-2020 portfolio Sharpe {s['sharpe']:.2f} [{s['ci05']:.2f},{s['ci95']:.2f}]", flush=True)
    pd.DataFrame(rows).to_csv(o / "backcast_by_year.csv", index=False); print("saved ->", o)

if __name__ == "__main__":
    {"prepare": prepare, "run": run}[sys.argv[1]](sys.argv[2], sys.argv[3])
