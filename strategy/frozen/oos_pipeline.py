"""Frozen end-to-end pipeline: hourly closes (+ quote volume) -> universe -> PCA(W360, PC1-3) -> u* -> OU s-score
-> strategy (STRATEGY_SPEC.md). Same code is used for the FTX dry run and the Binance out-of-sample run.

Amendment 1 (2026-11-10 23:55 ET, before any out-of-sample data was viewed): primary execution = fill 5 minutes
after the signal close using Binance 5m klines; same-close (upper bound) and 1h-delay (lower bound) reported as
sensitivities. Everything else unchanged.

Usage
  dry run on FTX (must reproduce training):  python oos_pipeline.py ftx  <ftx_prices.pkl> <ftx_membership.pkl> <out_dir>
  Binance OOS:                               python oos_pipeline.py binance <binance_data_dir> <out_dir>
  compress zips on the data machine:         python oos_pipeline.py prepare <binance_data_dir> <prepared_dir>
  Binance OOS from the compressed files:     python oos_pipeline.py binance_prepared <prepared_dir> <out_dir>
"""
import sys, math, glob, zipfile, io
from pathlib import Path
import numpy as np, pandas as pd

W, K, MIN_ASSETS, OU_W = 360, 3, 20, 360
TOP_N, VOL_DAYS, MIN_LISTED_DAYS = 40, 90, 365          # Amendment 5 (was 40, 30, 60)
OOS_START = pd.Timestamp("2022-10-01", tz="UTC")
LISTING_CUTOFF = pd.Timestamp("2025-12-01", tz="UTC")   # Amendment 4: Binance TradFi perps (stocks/ETFs/commodities/FX) start 2025-12-11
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
    bar that opens at t+1h, i.e. the price at t+1h+5min. Returned on the hourly index t.
    Memory-light implementation (identical output): while reading each 5m file, only bars opening on the full hour are kept."""
    closes = {}
    for sdir in sorted(Path(data_dir, "klines").iterdir()):
        parts = []
        for z in sorted(sdir.glob("*-5m-*.zip")):
            with zipfile.ZipFile(z) as zf:
                raw = zf.read(zf.namelist()[0]).decode()
            first = raw.split("\n", 1)[0]
            df = pd.read_csv(io.StringIO(raw), header=0 if first.startswith("open_time") else None, usecols=[0, 4])
            df.columns = ["open_time", "close"]
            ot = df.open_time.astype("int64"); unit = "us" if ot.max() > 1e14 else "ms"
            ts = pd.to_datetime(ot, unit=unit, utc=True)
            keep = (ts.dt.minute == 0).to_numpy()
            parts.append(pd.Series(df.close.to_numpy(float)[keep], index=ts[keep]))
        if not parts:
            continue
        s = pd.concat(parts); s = s[~s.index.duplicated()]
        tk = sdir.name.removesuffix("USDT"); tk = tk[4:] if tk.startswith("1000") and len(tk) > 4 else tk
        closes[tk] = s
    P5 = pd.DataFrame(closes).sort_index()
    want = hourly_index + pd.Timedelta(hours=1)
    F = P5.reindex(want); F.index = hourly_index
    return F.reindex(columns=columns)


def binance_universe(P, V):
    """Daily, no look-ahead: membership for day D uses quote volume of the VOL_DAYS days ending at D-1 23:00 UTC.
    Exclusions: stablecoins / gold tokens; fewer than MIN_LISTED_DAYS of prior price history."""
    dv = V.fillna(0).resample("1D").sum()
    roll = dv.rolling(VOL_DAYS, min_periods=VOL_DAYS).sum().shift(1)          # through previous day
    # Amendment 5: listing age from the first price; contracts already trading at the data start (2022-01-01) are treated
    # as listed before 2022 (age requirement met). Age is known at the time (no look-ahead).
    first_px = P.apply(lambda s: s.first_valid_index())
    data_start = P.index[0]
    days = roll.index
    ok = pd.DataFrame({c: ((days - first_px[c]).days >= MIN_LISTED_DAYS) | (first_px[c] == data_start) if first_px[c] is not None
                       else np.zeros(len(days), bool) for c in roll.columns}, index=days)
    roll = roll.where(ok).drop(columns=[c for c in roll.columns if c in STABLE], errors="ignore")
    # Amendment 4: contracts first listed on/after LISTING_CUTOFF never enter (excludes all TradFi perps; listing date is
    # known at the time, so no look-ahead)
    first_seen = P.apply(lambda s: s.first_valid_index())
    late = [c for c in roll.columns if first_seen.get(c) is not None and first_seen[c] >= LISTING_CUTOFF]
    roll = roll.drop(columns=late, errors="ignore")
    M = pd.DataFrame(False, index=P.index, columns=P.columns)
    for day, row in roll.iterrows():
        top = row.dropna().sort_values(ascending=False).head(TOP_N).index
        hrs = M.index[(M.index >= day) & (M.index < day + pd.Timedelta(days=1))]
        if len(top) and len(hrs):
            M.loc[hrs, top] = True
    return M & P.notna() & (P > 0)


def top5_membership(P, V, M):
    """BTC and ETH plus the 3 other largest universe names by the same trailing 30-day quote volume (daily, no look-ahead)."""
    dv = V.fillna(0).resample("1D").sum().rolling(VOL_DAYS, min_periods=VOL_DAYS).sum().shift(1)
    T = pd.DataFrame(False, index=P.index, columns=P.columns)
    for c in ("BTC", "ETH"):
        if c in T.columns:
            T[c] = True
    day_of = P.index.floor("D")
    for day, row in dv.iterrows():
        hrs = T.index[day_of == day]
        if not len(hrs):
            continue
        inside = [c for c in M.columns[M.loc[hrs[0]].to_numpy()] if c not in ("BTC", "ETH")]
        top = row.reindex(inside).dropna().sort_values(ascending=False).head(3).index
        T.loc[hrs, list(top)] = True
    return T & P.notna() & (P > 0)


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
        if Q[:, 0].sum() < 0:
            Q[:, 0] *= -1                                       # PC1 oriented with the market (attribution only)
        Fr = Q.T @ (cr / s)
        u = cr - s * (Q @ Fr)
        for j, ci in enumerate(c):
            out.append((P.index[pos], cols[ci], u[j], s[j] * Q[j, 0], s[j] * Q[j, 1], s[j] * Q[j, 2], Fr[0], Fr[1], Fr[2]))
    return pd.DataFrame(out, columns=["timestamp", "ticker", "u", "beta1", "beta2", "beta3", "Fr1", "Fr2", "Fr3"])


def ou_scores(D):
    D = D.sort_values(["ticker", "timestamp"])[["timestamp", "ticker", "u"]]; res = []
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
V2_A = dict(lo=-np.inf, hi=-2.0, h=6, up_only=True, min_age=1, max_crowd=3, mkt="btc")   # Amendment 2 centre; Amendment 3: BTC 168h filter
V2_B = dict(lo=1.0, hi=2.0, h=48, up_only=False, min_age=12, max_crowd=5)
V2_CORNER = {"A": dict(V2_A, min_age=1, max_crowd=2), "B": dict(V2_B, min_age=24, max_crowd=5)}   # sensitivity
GRID = {"A": dict(min_age=[0, 1, 3], max_crowd=[2, 3, 5, None]), "B": dict(min_age=[0, 6, 12, 24], max_crowd=[5, 9, None])}
MKT_CANDIDATES = ["btc", "ew", "top5"]
VAL_START, VAL_END = pd.Timestamp("2022-10-01", tz="UTC"), pd.Timestamp("2024-09-30 23:00", tz="UTC")
TEST_START = pd.Timestamp("2024-10-01", tz="UTC")


def zone_age(Z):
    """hours the coin has been continuously in the zone, counted at each hour (0 = first hour in zone, -1 = not in zone)"""
    z = Z.to_numpy(); age = np.full(z.shape, -1, dtype=np.int32); run = np.full(z.shape[1], -1, dtype=np.int32)
    for i in range(z.shape[0]):
        run = np.where(z[i], run + 1, -1); age[i] = run
    return pd.DataFrame(age, index=Z.index, columns=Z.columns)


def run_strategy_v2(P, M, F, execution="delay_1h", P_fill=None, legs_cfg=None, T5=None):
    legs_cfg = legs_cfg or {"A": V2_A, "B": V2_B}
    PX = P_fill if execution == "close_plus_5m" else P
    delay = 1 if execution == "delay_1h" else 0
    R = (PX / PX.shift(1) - 1).where((PX > 0) & (PX.shift(1) > 0)).fillna(0.0)
    basket = R.where(M).mean(axis=1).fillna(0.0)
    lrP = np.log(P.where(P > 0)).diff()
    trend = {"ew": lrP.where(M).mean(axis=1).rolling(168).sum(), "btc": lrP["BTC"].rolling(168).sum() if "BTC" in P.columns else None,
             "top5": lrP.where(T5).mean(axis=1).rolling(168).sum() if T5 is not None else None}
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
        legs[name].attrs["W"] = Wt
    port = SLEEVE * legs["A"].net + SLEEVE * legs["B"].net
    return legs, port


def combine(legs, how):
    """'5050': fixed 50/50 sleeves; 'shared': each leg sized on the full capital, total long notional capped at 1
    using the previous hour's notional (rescaling cost ignored)."""
    a, b = legs["A"].net, legs["B"].net
    if how == "5050":
        return 0.5 * a + 0.5 * b
    sc = (1 / (legs["A"].long_notional + legs["B"].long_notional).shift(1)).clip(upper=1).fillna(1)
    return sc * (a + b)


def factor_attribution(W, D, start, end):
    """hedged-leg PnL split into PC1/PC2/PC3 and residual u* (log identity, net of the EW basket)."""
    D = D[(D.timestamp >= start) & (D.timestamp <= end)].copy()
    for c in ["beta1", "beta2", "beta3", "u"]:
        D[c + "_dm"] = D[c] - D.groupby("timestamp")[c].transform("mean")
    W = W.loc[start:end]
    out = {}
    for k in (1, 2, 3):
        b = D.pivot(index="timestamp", columns="ticker", values=f"beta{k}_dm").reindex(index=W.index, columns=W.columns)
        f = D.groupby("timestamp")[f"Fr{k}"].first().reindex(W.index)
        out[f"PC{k}"] = float(((W * b).sum(axis=1) * f).sum())
    uu = D.pivot(index="timestamp", columns="ticker", values="u_dm").reindex(index=W.index, columns=W.columns)
    out["residual"] = float((W * uu).sum(axis=1).sum())
    tot = sum(out.values()); out["residual_share"] = out["residual"] / tot if tot else np.nan
    return out


def summarize(x, seed=7):
    d = x.groupby(x.index.floor("D")).sum(); n = len(d); rng = np.random.default_rng(seed)
    st = rng.integers(0, n - 7, size=(2000, n // 7 + 1)); ix = (st[:, :, None] + np.arange(7)).reshape(2000, -1)[:, :n]
    b = d.to_numpy()[ix]; bs = b.mean(1) / b.std(1) * np.sqrt(365); eq = x.cumsum()
    return dict(days=n, sharpe=d.mean() / d.std() * np.sqrt(365), ci05=np.percentile(bs, 5), ci95=np.percentile(bs, 95),
                ann_ret=d.mean() * 365, ann_vol=d.std() * np.sqrt(365), maxdd=(eq - eq.cummax()).min())


def _sel_run(P, M, F, ex, P5, T5, cfgA, cfgB):
    return run_strategy_v2(P, M, F, ex, P5, {"A": cfgA, "B": cfgB}, T5)


def main():
    """Amendment 3 protocol. binance: validation selection -> stop rule -> single test run. ftx: smoke test of the same
    code path (validation = test = whole FTX period, delay_1h execution; numbers are NOT out-of-sample)."""
    import json
    mode = sys.argv[1]
    if mode == "prepare":
        # run on the machine holding the zips: compress to the universe-relevant columns (results are unchanged because the
        # universe is computed on ALL symbols before the column cut). Usage: prepare <data_dir> <prepared_dir>
        P, V = load_binance(sys.argv[2]); M = binance_universe(P, V)
        cols = sorted(set(M.columns[M.any()]) | {c for c in ("BTC", "ETH") if c in P.columns})
        T5 = top5_membership(P, V, M)
        P5 = fill_grid_5m(sys.argv[2], P.index, P.columns)
        o = Path(sys.argv[3]); o.mkdir(parents=True, exist_ok=True)
        for name, X in [("P", P), ("V", V), ("M", M), ("T5", T5), ("P5", P5)]:
            X[cols].to_pickle(o / f"{name}.pkl")
        print(f"prepared {len(cols)} columns x {len(P)} hours -> {o}; 5m fill coverage of universe hours "
              f"{float(P5[cols].where(M[cols]).notna().sum().sum() / max(1, M[cols].sum().sum())):.4f}")
        return
    if mode == "ftx":
        P = pd.read_pickle(sys.argv[2]); M = pd.read_pickle(sys.argv[3]); out = Path(sys.argv[4]); P5 = None
        T5 = pd.DataFrame(False, index=P.index, columns=P.columns); T5[[c for c in ("BTC", "ETH", "BNB") if c in P.columns]] = True
        primary = "delay_1h"
    elif mode == "binance_prepared":
        d = Path(sys.argv[2]); P, M, T5, P5 = (pd.read_pickle(d / f"{n}.pkl") for n in ("P", "M", "T5", "P5")); out = Path(sys.argv[3])
        if P5.notna().sum().sum() == 0:
            raise SystemExit("5m fill prices missing (Amendment 1)")
        primary = "close_plus_5m"
    else:
        P, V = load_binance(sys.argv[2]); M = binance_universe(P, V); out = Path(sys.argv[3])
        if not any(Path(sys.argv[2], "klines").glob("*/*-5m-*.zip")):
            raise SystemExit("5m klines required for the primary execution (Amendment 1); download them first")
        P5 = fill_grid_5m(sys.argv[2], P.index, P.columns); T5 = top5_membership(P, V, M); primary = "close_plus_5m"
    out.mkdir(parents=True, exist_ok=True)
    D = decompose(P, M); D.to_pickle(out / "decomposition.pkl")
    F = ou_scores(D); F.to_pickle(out / "signal_panel.pkl")
    first = F.loc[F.s_score.notna(), "timestamp"].min()
    if mode == "ftx":
        v0, v1_, t0, t1 = first, P.index[-1], first, P.index[-1]
    elif P.index[-1] < TEST_START + pd.Timedelta(days=180):
        raise SystemExit("test period shorter than 180 days - check the download end month")
    else:
        v0, v1_, t0, t1 = max(VAL_START, first), VAL_END, TEST_START, P.index[-1]
    log = {"validation": [str(v0), str(v1_)], "test": [str(t0), str(t1)], "primary_execution": primary}
    if P5 is not None:
        log["fill_5m_coverage_universe_hours"] = float(P5.where(M).notna().sum().sum() / max(1, M.sum().sum()))

    # ---------- 1. validation selection (automatic, pre-registered) ----------
    rows = []
    offB = dict(V2_B, min_age=0, max_crowd=None); offA = dict(V2_A, min_age=0, max_crowd=None)
    for a in GRID["A"]["min_age"]:
        for c in GRID["A"]["max_crowd"]:
            for mk in MKT_CANDIDATES:
                cfg = dict(V2_A, min_age=a, max_crowd=c, mkt=mk)
                legs, _ = _sel_run(P, M, F, primary, P5, T5, cfg, offB)
                rows.append(dict(leg="A", min_age=a, max_crowd=c, mkt=mk, **summarize(legs["A"].net.loc[v0:v1_])))
    for a in GRID["B"]["min_age"]:
        for c in GRID["B"]["max_crowd"]:
            cfg = dict(V2_B, min_age=a, max_crowd=c)
            legs, _ = _sel_run(P, M, F, primary, P5, T5, offA, cfg)
            rows.append(dict(leg="B", min_age=a, max_crowd=c, mkt="", **summarize(legs["B"].net.loc[v0:v1_])))
    VG = pd.DataFrame(rows); VG.to_csv(out / "validation_grid.csv", index=False)
    bestA = VG[VG.leg == "A"].sort_values("sharpe", ascending=False).iloc[0]
    bestB = VG[VG.leg == "B"].sort_values("sharpe", ascending=False).iloc[0]
    nz = lambda x: None if (x is None or (isinstance(x, float) and np.isnan(x))) else int(x)
    cfgA = dict(V2_A, min_age=int(bestA.min_age), max_crowd=nz(bestA.max_crowd), mkt=bestA.mkt)
    cfgB = dict(V2_B, min_age=int(bestB.min_age), max_crowd=nz(bestB.max_crowd))
    legs, _ = _sel_run(P, M, F, primary, P5, T5, cfgA, cfgB)
    comb = {how: summarize(combine(legs, how).loc[v0:v1_]) for how in ("5050", "shared")}
    how = max(comb, key=lambda k: comb[k]["sharpe"])
    log["selected"] = {"A": {k: cfgA[k] for k in ("min_age", "max_crowd", "mkt")}, "B": {k: cfgB[k] for k in ("min_age", "max_crowd")}, "combination": how}
    log["validation_portfolio"] = comb[how]; log["validation_combination_candidates"] = comb
    # ---------- 2. stop rule ----------
    if comb[how]["sharpe"] <= 0:
        log["verdict"] = "FAIL (validation Sharpe <= 0; test set not evaluated)"
        (out / "selection_and_verdict.json").write_text(json.dumps(log, indent=2, default=str)); print(json.dumps(log, indent=2, default=str)); return
    # ---------- 3. single test run ----------
    rows = []
    variants = {"selected": (cfgA, cfgB, how), "training_choice_v2": (V2_A, V2_B, "5050"),
                "v1": (dict(V2_A, min_age=0, max_crowd=None), dict(V2_B, min_age=0, max_crowd=None), "5050")}
    for var, (ca, cb, hw) in variants.items():
        for ex in [primary] + [e for e in ("same_close", "delay_1h") if e != primary]:
            lg, _ = _sel_run(P, M, F, ex, P5, T5, ca, cb); port = combine(lg, hw)
            if var == "selected" and ex == primary:
                port.to_pickle(out / "test_portfolio_hourly.pkl")
                log["test_attribution_leg_A"] = factor_attribution(lg["A"].attrs["W"], D, t0, t1)
                log["test_attribution_leg_B"] = factor_attribution(lg["B"].attrs["W"], D, t0, t1)
            for lab, x in [("leg_A", lg["A"].net), ("leg_B", lg["B"].net), ("portfolio", port)]:
                x = x.loc[t0:t1]; rows.append(dict(variant=var, execution=ex, series=lab, **summarize(x)))
                for yr, g in x.groupby(x.index.year):
                    if len(g) > 24 * 60:
                        rows.append(dict(variant=var, execution=ex, series=f"{lab}_{yr}", **summarize(g)))
    TR = pd.DataFrame(rows); TR.to_csv(out / "test_results.csv", index=False)
    main_row = TR[(TR.variant == "selected") & (TR.execution == primary) & (TR.series == "portfolio")].iloc[0]
    log["test_portfolio"] = main_row.to_dict()
    log["verdict"] = "PASS" if (main_row.sharpe > 0 and main_row.ci05 > 0) else ("WEAK SUPPORT" if main_row.sharpe > 0 else "FAIL")
    # ---------- 4. mechanism tests on the test window ----------
    gs = []
    for leg, g in GRID.items():
        for a in g["min_age"]:
            for c in g["max_crowd"]:
                ca = dict(cfgA, min_age=a, max_crowd=c) if leg == "A" else dict(cfgA, min_age=0, max_crowd=None)
                cb = dict(cfgB, min_age=a, max_crowd=c) if leg == "B" else dict(cfgB, min_age=0, max_crowd=None)
                lg, _ = _sel_run(P, M, F, primary, P5, T5, ca, cb)
                gs.append(dict(leg=leg, min_age=a, max_crowd=c if c is not None else "none", **summarize(lg[leg].net.loc[t0:t1])))
    G = pd.DataFrame(gs); G.to_csv(out / "test_mechanism_surface.csv", index=False)
    mech = {}
    for leg in ["A", "B"]:
        g = G[G.leg == leg]
        rho = [pd.Series(sub.min_age.astype(float).to_numpy()).corr(pd.Series(sub.sharpe.to_numpy()), method="spearman") for _, sub in g.groupby("max_crowd")]
        win = [float(sub[sub.max_crowd != "none"].sharpe.max() > sub[sub.max_crowd == "none"].sharpe.iloc[0]) for _, sub in g.groupby("min_age")]
        mech[leg] = {"mean_spearman_sharpe_vs_min_age": float(np.nanmean(rho)), "share_ages_crowd_filter_beats_none": float(np.mean(win))}
    mech["confirmation_mechanism_holds_B"] = mech["B"]["mean_spearman_sharpe_vs_min_age"] > 0
    mech["crowding_mechanism_holds_B"] = mech["B"]["share_ages_crowd_filter_beats_none"] >= 0.75
    log["mechanism_tests"] = mech
    (out / "selection_and_verdict.json").write_text(json.dumps(log, indent=2, default=str))
    pd.set_option("display.width", 220)
    print(json.dumps(log, indent=2, default=str))
    print(TR[TR.series.str.startswith("portfolio")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
