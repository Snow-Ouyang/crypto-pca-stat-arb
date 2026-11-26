"""Trade-level building blocks for the insight figures (FTX hourly, in-sample).

The leg signals replicate oos_pipeline.run_strategy_v2 exactly (zone, confirmation age, crowding, BTC trend filter).
A "cohort trade" is one coin entered at one signal hour; an "episode" merges consecutive signal hours of the same
coin into one holding period (first fill .. last exit). Returns are coin minus equal-weight universe basket.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "strategy" / "frozen"))
sys.path.insert(0, str(ROOT / "strategy"))
import oos_pipeline as op  # noqa: E402
from run_insample_ftx import load_ftx, signals  # noqa: E402

LEGS = {"A": op.V2_A, "B": op.V2_B}


class Panel:
    def __init__(self):
        self.P, self.M = load_ftx()
        F = signals(self.P, self.M)
        self.start = F.loc[F.s_score.notna(), "timestamp"].min()
        idx, cols = self.P.index, self.P.columns
        piv = lambda frame, v: frame.pivot(index="timestamp", columns="ticker", values=v).reindex(index=idx, columns=cols)  # noqa: E731
        self.S_raw = piv(F, "s_score").where(self.M)            # every fitted s (for plots)
        self.HL_raw = piv(F, "ou_half_life_hours").where(self.M)
        ok = F[(F.ou_b > 0) & (F.ou_b < 1) & (F.ou_half_life_hours <= 90) & F.s_score.notna()]
        self.S = piv(ok, "s_score").where(self.M)                # eligible s (what the strategy sees)
        self.HL = piv(ok, "ou_half_life_hours").where(self.M)
        P = self.P
        self.R = (P / P.shift(1) - 1).where((P > 0) & (P.shift(1) > 0)).fillna(0.0)
        self.basket = self.R.where(self.M).mean(axis=1).fillna(0.0)
        self.X = self.R.sub(self.basket, axis=0)                 # hourly excess return vs the EW basket
        self.btc168 = np.log(P["BTC"].where(P["BTC"] > 0)).diff().rolling(168).sum()

    def leg_masks(self, name, use_age=True, use_crowd=True, use_trend=True):
        p = LEGS[name]
        zone = (self.S >= p["lo"]) & (self.S < p["hi"])
        crowd = zone.sum(axis=1)
        age = op.zone_age(zone)
        sig = zone & (age >= (p["min_age"] or 0)) if use_age else zone.copy()
        if p["up_only"] and use_trend:
            sig = sig & (self.btc168 > 0).to_numpy()[:, None]
        if p["max_crowd"] is not None and use_crowd:
            sig = sig & (crowd < p["max_crowd"]).to_numpy()[:, None]
        return sig, zone, age, crowd

    def cohort_trades(self, name, delay=1, **kw):
        """One row per (signal hour, coin): gross excess return over the hold, entry s / half-life / age / crowd."""
        sig, zone, age, crowd = self.leg_masks(name, **kw)
        h = LEGS[name]["h"]
        C = np.vstack([np.zeros((1, self.X.shape[1])), np.cumsum(self.X.to_numpy(), axis=0)])   # C[i] = sum X[:i]
        ti, ci = np.nonzero(sig.to_numpy())
        a, b = ti + 1 + delay, ti + 1 + delay + h            # returns of bars (t+1+delay .. t+delay+h]
        keep = b <= len(self.X)
        ti, ci, a, b = ti[keep], ci[keep], a[keep], b[keep]
        g = C[b, ci] - C[a, ci]
        idx = self.P.index
        return pd.DataFrame({"t": idx[ti], "ticker": self.P.columns[ci], "gross": g,
                             "s": self.S.to_numpy()[ti, ci], "half_life": self.HL.to_numpy()[ti, ci],
                             "age": age.to_numpy()[ti, ci], "crowd": crowd.to_numpy()[ti]})

    def episodes(self, name, delay=1):
        """Merge consecutive signal hours of a coin: entry fill at first signal + delay, exit at last signal + delay + h."""
        sig, *_ = self.leg_masks(name)
        h = LEGS[name]["h"]
        out = []
        s = sig.to_numpy()
        idx = self.P.index
        lp = np.log(self.P.where(self.P > 0)).to_numpy()
        lb = np.concatenate([[0.0], np.cumsum(np.log1p(self.basket.to_numpy()))])
        for j, tk in enumerate(self.P.columns):
            on = np.flatnonzero(s[:, j])
            if not len(on):
                continue
            breaks = np.flatnonzero(np.diff(on) > 1)
            for first, last in zip(np.r_[on[0], on[breaks + 1]], np.r_[on[breaks], on[-1]]):
                e, x = first + delay, min(last + delay + h, len(idx) - 1)
                coin = lp[x, j] - lp[e, j]
                bask = lb[x + 1] - lb[e + 1]
                if np.isfinite(coin):
                    out.append(dict(ticker=tk, first_signal=idx[first], last_signal=idx[last], entry=idx[e], exit=idx[x],
                                    hours=x - e, coin_logret=coin, basket_logret=bask, excess=coin - bask,
                                    s_entry=self.S.iat[first, j], hl_entry=self.HL.iat[first, j]))
        E = pd.DataFrame(out)
        E["excess_per_hour"] = E.excess / E.hours
        return E
