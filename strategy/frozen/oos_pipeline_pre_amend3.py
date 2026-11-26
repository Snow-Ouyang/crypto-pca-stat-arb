"""Frozen end-to-end pipeline: hourly closes (+ quote volume) -> universe -> PCA(W360, PC1-3) -> u* -> OU s-score
-> strategy (STRATEGY_SPEC.md). Same code is used for the FTX dry run and the Binance out-of-sample run.

Amendment 1 (2026-11-10 23:55 ET, before any out-of-sample data was viewed): primary execution = fill 5 minutes
after the signal close using Binance 5m klines; same-close (upper bound) and 1h-delay (lower bound) reported as
sensitivities. Everything else unchanged.

Usage
  dry run on FTX (must reproduce training):  python oos_pipeline.py ftx  <ftx_prices.pkl> <ftx_membership.pkl> <out_dir>
  Binance OOS:                               python oos_pipeline.py binance <binance_data_dir> <out_dir>
"""
import sys, math, glob, zipfile, io
from pathlib import Path
import numpy as np, pandas as pd

W, K, MIN_ASSETS, OU_W = 360, 3, 20, 360
TOP_N, VOL_DAYS, MIN_LISTED_DAYS = 40, 30, 60
OOS_START = pd.Timestamp("2022-10-01", tz="UTC")
STABLE = {"USDC", "BUSD", "TUSD", "USDP", "DAI", "FDUSD", "USDD", "PAXG", "XAUT", "EUR", "GBP", "AEUR", "USDE"}
# frozen strategy parameters (selected on FTX training data, see STRATEGY_SPEC.md)
LEG_A = dict(lo=-np.inf, hi=-2.0, h=6, up_only=True)
LEG_B = dict(lo=1.0, hi=2.0, h=48, up_only=False)
FEE_BPS, SLEEVE = 5.0, 0.5


# ---------------- data ----------------
def load_binance(data_dir, interval="1h"):
    """Reads <data_dir>/klines/<SYMBOL>/*.zip (Binance USD-M futures 1h klines). Returns close and quote-volume panels,
    indexed by bar OPEN time (UTC), close = close of that bar (same convention as the FTX file)."""
    closes, qvols = {}, {}
    for sdir in sorted(Path(data_dir, "klines").iterdir()):
        frames = []
        for z in sorted(sdir.glob(f"*-{interval}-*.zip")):
            with zipfile.ZipFile(z) as zf:
                raw = zf.read(zf.namelist()[0]).decode()
            first = raw.split("\n", 1)[0]
            df = pd.read_csv(io.StringIO(raw), header=0 if first.startswith("open_time") else None)
            df = df.iloc[:, :8]; df.columns = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume"]
            frames.append(df)
        if not frames:
            continue
        d = pd.concat(frames).drop_duplicates("open_time")
        ot = d.open_time.astype("int64"); unit = "us" if ot.max() > 1e14 else "ms"
        d.index = pd.to_datetime(ot, unit=unit, utc=True)
        tk = sdir.name.removesuffix("USDT")
        tk = tk[4:] if tk.startswith("1000") and len(tk) > 4 else tk   # 1000SHIB -> SHIB (scale irrelevant for returns)
        closes[tk] = d.close.astype(float); qvols[tk] = d.quote_volume.astype(float)
    P = pd.DataFrame(closes).sort_index(); V = pd.DataFrame(qvols).reindex(P.index)
    if interval == "1h":
        P = P.asfreq("1h"); V = V.reindex(P.index)
    return P, V


def fill_grid_5m(data_dir, hourly_index, columns):
    """Amendment 1: fill price for a signal at hourly bar t (bar open time t, close at t+1h) is the close of the 5-minute
    bar that opens at t+1h, i.e. the price at t+1h+5min. Returned on the hourly index t."""
    P5, _ = load_binance(data_dir, "5m")
    want = hourly_index + pd.Timedelta(hours=1)
    F = P5.reindex(want); F.index = hourly_index
    return F.reindex(columns=columns)


def binance_universe(P, V):
    """Daily, no look-ahead: membership for day D uses quote volume of the VOL_DAYS days ending at D-1 23:00 UTC.
    Exclusions: stablecoins / gold tokens; fewer than MIN_LISTED_DAYS of prior price history."""
    dv = V.fillna(0).resample("1D").sum()
    listed = P.notna().resample("1D").sum().cumsum() / 24
    roll = dv.rolling(VOL_DAYS, min_periods=VOL_DAYS).sum().shift(1)          # through previous day
    ok = (listed.shift(1) >= MIN_LISTED_DAYS)
    roll = roll.where(ok).drop(columns=[c for c in roll.columns if c in STABLE], errors="ignore")
    M = pd.DataFrame(False, index=P.index, columns=P.columns)
    for day, row in roll.iterrows():
        top = row.dropna().sort_values(ascending=False).head(TOP_N).index
        hrs = M.index[(M.index >= day) & (M.index < day + pd.Timedelta(days=1))]
        if len(top) and len(hrs):
            M.loc[hrs, top] = True
    return M & P.notna() & (P > 0)


# ---------------- residuals ----------------
def decompose(P, M):
    """Same steps as the research pipeline: window [t-W, t-1] complete & positive std, current return/price valid,
    standardise with window mean/std, PCA top-K, u* = r - sd * sum_k q_k F_raw_k, F_raw_k = sum_j q_jk r_j / sd_j."""
    rets = np.log(P.where(P > 0)).diff()
    R = rets.to_numpy(); Mv = M.to_numpy(); cols = np.array(P.columns)
    out = []
    for pos in range(W, len(P)):
        cand = np.where(Mv[pos])[0]
        if len(cand) < MIN_ASSETS:
            continue
        win = R[pos - W:pos][:, cand]; cur = R[pos, cand]
        good = np.isfinite(win).all(0) & np.isfinite(cur)
        sd = np.where(good, np.nanstd(win, axis=0, ddof=1), np.nan); good &= sd > 0
        if good.sum() < MIN_ASSETS:
            continue
        c = cand[good]; w = win[:, good]; cr = cur[good]; mu = w.mean(0); s = w.std(0, ddof=1)
        y = (w - mu) / s
        ev, V_ = np.linalg.eigh(np.cov(y, rowvar=False)); Q = V_[:, np.argsort(ev)[::-1][:K]]
        Fr = Q.T @ (cr / s)
        u = cr - s * (Q @ Fr)
        for j, ci in enumerate(c):
            out.append((P.index[pos], cols[ci], u[j]))
    return pd.DataFrame(out, columns=["timestamp", "ticker", "u"])


def ou_scores(D):
    D = D.sort_values(["ticker", "timestamp"]); res = []
    for k, g in D.groupby("ticker", sort=False):
        u = g.u.to_numpy(float); n = len(u); B = np.full(n, np.nan); HL = B.copy(); S = B.copy()
        for i in range(OU_W - 1, n):
            lv = np.cumsum(u[i - OU_W + 1:i + 1]); x, y = lv[:-1], lv[1:]; xm, ym = x.mean(), y.mean(); vx = ((x - xm) ** 2).sum()
            if vx <= 0:
                continue
            b = ((x - xm) * (y - ym)).sum() / vx; a = ym - b * xm; B[i] = b
            if 0 < b < 1:
                se = (y - (a + b * x)).std(ddof=1) / math.sqrt(max(1e-12, 1 - b * b))
                HL[i] = -math.log(2) / math.log(b); S[i] = (lv[-1] - a / (1 - b)) / se if se > 0 else np.nan
        res.append(g.assign(ou_b=B, ou_half_life_hours=HL, s_score=S))
    return pd.concat(res)


# ---------------- strategy ----------------
def run_strategy(P, M, F, execution="delay_1h", P_fill=None):
    """execution: 'delay_1h' (fill at next hourly close), 'same_close' (fill at the signal close; NOT executable, upper
    bound), 'close_plus_5m' (Amendment 1 primary: fill 5 minutes after the signal close, returns on the :05 price grid)."""
    PX = P_fill if execution == "close_plus_5m" else P
    delay = 1 if execution == "delay_1h" else 0
    R = (PX / PX.shift(1) - 1).where((PX > 0) & (PX.shift(1) > 0)).fillna(0.0)
    basket = R.where(M).mean(axis=1).fillna(0.0)
    m168 = np.log(P.where(P > 0)).diff().where(M).mean(axis=1).rolling(168).sum()
    F = F[(F.ou_b > 0) & (F.ou_b < 1) & (F.ou_half_life_hours <= 90) & F.s_score.notna()]
    S = F.pivot(index="timestamp", columns="ticker", values="s_score").reindex(index=P.index, columns=P.columns).where(M)
    legs = {}
    for name, p in [("A", LEG_A), ("B", LEG_B)]:
        sig = (S >= p["lo"]) & (S < p["hi"])
        if p["up_only"]:
            sig = sig & (m168 > 0).to_numpy()[:, None]
        n = sig.sum(axis=1); h = p["h"]
        N = sig.div(n.replace(0, np.nan), axis=0).fillna(0.0) / h
        Wt = N.shift(1 + delay).rolling(h, min_periods=1).sum().fillna(0.0); L = Wt.sum(axis=1)
        gross = (Wt * R).sum(axis=1) - L * basket
        act = (n > 0).astype(float) / h
        cost = FEE_BPS / 1e4 * (act.shift(delay).fillna(0) + act.shift(delay + h).fillna(0) + (L - L.shift(1)).abs().fillna(0))
        legs[name] = pd.DataFrame({"gross": gross, "cost": cost, "net": gross - cost})
    port = SLEEVE * legs["A"].net + SLEEVE * legs["B"].net
    return legs, port


# ---------------- v2 (Amendment 2): confirmation (age) + crowding filter ----------------
V2_A = dict(lo=-np.inf, hi=-2.0, h=6, up_only=True, min_age=1, max_crowd=3)     # Amendment 2 primary (training grid centre)
V2_B = dict(lo=1.0, hi=2.0, h=48, up_only=False, min_age=12, max_crowd=5)
V2_CORNER = {"A": dict(V2_A, min_age=1, max_crowd=2), "B": dict(V2_B, min_age=24, max_crowd=5)}   # sensitivity
GRID = {"A": dict(min_age=[0, 1, 3], max_crowd=[2, 3, 5, None]), "B": dict(min_age=[0, 6, 12, 24], max_crowd=[5, 9, None])}


def zone_age(Z):
    """hours the coin has been continuously in the zone, counted at each hour (0 = first hour in zone, -1 = not in zone)"""
    z = Z.to_numpy(); age = np.full(z.shape, -1, dtype=np.int32); run = np.full(z.shape[1], -1, dtype=np.int32)
    for i in range(z.shape[0]):
        run = np.where(z[i], run + 1, -1); age[i] = run
    return pd.DataFrame(age, index=Z.index, columns=Z.columns)


def run_strategy_v2(P, M, F, execution="delay_1h", P_fill=None, legs_cfg=None):
    legs_cfg = legs_cfg or {"A": V2_A, "B": V2_B}
    PX = P_fill if execution == "close_plus_5m" else P
    delay = 1 if execution == "delay_1h" else 0
    R = (PX / PX.shift(1) - 1).where((PX > 0) & (PX.shift(1) > 0)).fillna(0.0)
    basket = R.where(M).mean(axis=1).fillna(0.0)
    lrP = np.log(P.where(P > 0)).diff()
    trend = {"ew": lrP.where(M).mean(axis=1).rolling(168).sum(), "btc": lrP["BTC"].rolling(168).sum() if "BTC" in P.columns else None}
    F = F[(F.ou_b > 0) & (F.ou_b < 1) & (F.ou_half_life_hours <= 90) & F.s_score.notna()]
    S = F.pivot(index="timestamp", columns="ticker", values="s_score").reindex(index=P.index, columns=P.columns).where(M)
    legs = {}
    for name, p in legs_cfg.items():
        m168 = trend[p.get("mkt", "ew")]
        zone = (S >= p["lo"]) & (S < p["hi"])
        crowd = zone.sum(axis=1)                                   # names in the zone this hour (before other filters)
        age = zone_age(zone)
        sig = zone & (age >= (p["min_age"] or 0))
        if p["up_only"]:
            sig = sig & (m168 > 0).to_numpy()[:, None]
        if p["max_crowd"] is not None:
            sig = sig & (crowd < p["max_crowd"]).to_numpy()[:, None]
        n = sig.sum(axis=1); h = p["h"]
        N = sig.div(n.replace(0, np.nan), axis=0).fillna(0.0) / h
        Wt = N.shift(1 + delay).rolling(h, min_periods=1).sum().fillna(0.0); L = Wt.sum(axis=1)
        gross = (Wt * R).sum(axis=1) - L * basket
        act = (n > 0).astype(float) / h
        cost = FEE_BPS / 1e4 * (act.shift(delay).fillna(0) + act.shift(delay + h).fillna(0) + (L - L.shift(1)).abs().fillna(0))
        legs[name] = pd.DataFrame({"gross": gross, "cost": cost, "net": gross - cost, "long_notional": L})
    port = SLEEVE * legs["A"].net + SLEEVE * legs["B"].net
    return legs, port


def summarize(x, seed=7):
    d = x.groupby(x.index.floor("D")).sum(); n = len(d); rng = np.random.default_rng(seed)
    st = rng.integers(0, n - 7, size=(2000, n // 7 + 1)); ix = (st[:, :, None] + np.arange(7)).reshape(2000, -1)[:, :n]
    b = d.to_numpy()[ix]; bs = b.mean(1) / b.std(1) * np.sqrt(365); eq = x.cumsum()
    return dict(days=n, sharpe=d.mean() / d.std() * np.sqrt(365), ci05=np.percentile(bs, 5), ci95=np.percentile(bs, 95),
                ann_ret=d.mean() * 365, ann_vol=d.std() * np.sqrt(365), maxdd=(eq - eq.cummax()).min())


def main():
    mode = sys.argv[1]
    if mode == "ftx":
        P = pd.read_pickle(sys.argv[2]); M = pd.read_pickle(sys.argv[3]); out = Path(sys.argv[4]); eval_start = None; P5 = None
    else:
        P, V = load_binance(sys.argv[2]); M = binance_universe(P, V); out = Path(sys.argv[3]); eval_start = OOS_START
        has5 = any(Path(sys.argv[2], "klines").glob("*/*-5m-*.zip"))
        P5 = fill_grid_5m(sys.argv[2], P.index, P.columns) if has5 else None
    out.mkdir(parents=True, exist_ok=True)
    F = ou_scores(decompose(P, M)); F.to_pickle(out / "signal_panel.pkl")
    first = F.loc[F.s_score.notna(), "timestamp"].min(); start = max(first, eval_start) if eval_start is not None else first
    execs = (["close_plus_5m"] if P5 is not None else []) + ["same_close", "delay_1h"]
    rows = []
    variants = {"v2_primary": lambda ex: run_strategy_v2(P, M, F, ex, P5),
                "v2_corner": lambda ex: run_strategy_v2(P, M, F, ex, P5, V2_CORNER),
                "v1": lambda ex: run_strategy(P, M, F, ex, P5)}
    for var, fn in variants.items():
        for ex in execs:
            legs, port = fn(ex)
            pd.concat({k: v for k, v in legs.items()}, axis=1).to_pickle(out / f"legs_hourly_{var}_{ex}.pkl"); port.to_pickle(out / f"portfolio_hourly_{var}_{ex}.pkl")
            for lab, x in [("leg_A", legs["A"].net), ("leg_B", legs["B"].net), ("portfolio", port)]:
                x = x.loc[start:]
                rows.append(dict(variant=var, execution=ex, series=lab, **summarize(x)))
                for yr, g in x.groupby(x.index.year):
                    if len(g) > 24 * 60:
                        rows.append(dict(variant=var, execution=ex, series=f"{lab}_{yr}", **summarize(g)))
    # mechanism surface on the primary execution (registered mechanism tests, see STRATEGY_SPEC.md Amendment 2)
    gs = []
    other_off = {"A": dict(V2_A, min_age=0, max_crowd=None), "B": dict(V2_B, min_age=0, max_crowd=None)}
    for leg, g in GRID.items():
        for a in g["min_age"]:
            for c in g["max_crowd"]:
                cfg = {leg: dict(V2_A if leg == "A" else V2_B, min_age=a, max_crowd=c), ("B" if leg == "A" else "A"): other_off["B" if leg == "A" else "A"]}
                legs, _ = run_strategy_v2(P, M, F, execs[0], P5, cfg)
                gs.append(dict(leg=leg, min_age=a, max_crowd=c if c is not None else "none", **summarize(legs[leg].net.loc[start:])))
    G = pd.DataFrame(gs); G.to_csv(out / "mechanism_surface.csv", index=False)
    mech = []
    for leg in ["A", "B"]:
        g = G[G.leg == leg]
        age_rho = [pd.Series(sub.min_age.astype(float).to_numpy()).corr(pd.Series(sub.sharpe.to_numpy()), method="spearman") for _, sub in g.groupby("max_crowd")]
        crowd_win = [float(sub[sub.max_crowd != "none"].sharpe.max() > sub[sub.max_crowd == "none"].sharpe.iloc[0]) for _, sub in g.groupby("min_age")]
        mech.append(dict(leg=leg, mean_spearman_sharpe_vs_min_age=np.nanmean(age_rho), share_ages_where_crowd_filter_beats_none=np.mean(crowd_win)))
    pd.DataFrame(mech).to_csv(out / "mechanism_tests.csv", index=False); print(pd.DataFrame(mech).round(2).to_string(index=False))
    T = pd.DataFrame(rows); T.to_csv(out / "results.csv", index=False)
    if P5 is not None:
        cov = P5.where(M).notna().sum().sum() / max(1, M.sum().sum())
        print(f"5m fill-price coverage of universe hours: {cov:.4f}")
    pd.set_option("display.width", 200); print(f"evaluation start {start}; primary execution = {execs[0]}"); print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
