"""Asymmetric residual strategy (no neutralisation, no optimiser).
Signal: u* OU s-score (eigenportfolio-hedged residual; PCA W360 PC1-3; OU on last 360 rows; 0<b<1, hl<=90; in universe).
Leg A (dip reversal) : long names with s <= -2, optional filter: trailing 168h universe-EW return > 0.
Leg B (strength)     : long names with 1 <= s < 2.
Each leg is hedged by shorting the universe equal-weight basket for the same notional.
Cohorts: decision at close t, fill at close t+1, hold h hours (exit at close t+1+h); each hourly cohort gets
sleeve_capital / h, split equally across its names (weights re-equalised hourly: approximation).
Costs: fee bps per side on every cohort entry and exit notional; hedge is netted, cost on |change in hedge notional|.
Returns are simple returns; a delisted / zero price contributes 0 return."""
import numpy as np, pandas as pd

def load(signal_path, prices_path, membership_path):
    P = pd.read_pickle(prices_path); M = pd.read_pickle(membership_path)
    R = (P / P.shift(1) - 1).where((P > 0) & (P.shift(1) > 0)).fillna(0.0)
    basket = R.where(M).mean(axis=1).fillna(0.0)
    lr = np.log(P.where(P > 0)).diff().where(M)
    mkt168 = lr.mean(axis=1).rolling(168).sum()
    F = pd.read_pickle(signal_path)
    F = F[(F.ou_b > 0) & (F.ou_b < 1) & (F.ou_half_life_hours <= 90) & F.s_score.notna()]
    S = F.pivot(index="timestamp", columns="ticker", values="s_score").reindex(index=P.index, columns=P.columns).where(M)
    return R, basket, S, mkt168

def leg(R, basket, S, mkt168, lo, hi, h, up_only, fee_bps):
    sig = (S >= lo) & (S < hi)
    if up_only:
        sig = sig & (mkt168 > 0).to_numpy()[:, None]
    n = sig.sum(axis=1)
    N = sig.div(n.replace(0, np.nan), axis=0).fillna(0.0) / h          # per-cohort weights
    W = N.shift(2).rolling(h, min_periods=1).sum().fillna(0.0)          # weights earning return at hour tau
    L = W.sum(axis=1)                                                   # long notional = hedge notional
    gross = (W * R).sum(axis=1) - L * basket
    active = (n > 0).astype(float) / h                                  # cohort notional when a cohort exists
    entries = active.shift(1).fillna(0); exits = active.shift(1 + h).fillna(0)
    cost = fee_bps / 1e4 * (entries + exits + (L - L.shift(1)).abs().fillna(0))
    return pd.DataFrame({"gross": gross, "cost": cost, "net": gross - cost, "long_notional": L, "cohort_names": n})

def stats(x, label=""):
    d = x.groupby(x.index.floor("D")).sum()
    eq = x.cumsum()
    return dict(label=label, sharpe=d.mean() / d.std() * np.sqrt(365) if d.std() > 0 else np.nan,
                ann_ret=d.mean() * 365, ann_vol=d.std() * np.sqrt(365), total=eq.iloc[-1], maxdd=(eq - eq.cummax()).min())
