from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


class StratGenHighAtrRegimeCandleReversalG1:
    """Trade candle reversals only when short-term ATR is elevated relative to its recent history. [flip_exit]"""

    STRATEGY_NAME = 'high_atr_regime_candle_reversal_g1'
    RATIONALE = 'Trade candle reversals only when short-term ATR is elevated relative to its recent history. [flip_exit]'
    MODE = 'high_atr_regime_candle_reversal_g1'
    TAG = 'volatili'
    REQUIRED_COLS = ["open", "high", "low", "close", "volume"]
    PRICE_COL = "close"
    STOP_LOSS_PCT = 0.025
    TAKE_PROFIT_PCT = 0.035
    RISK_PER_TRADE = 0.01
    POSITION_SIZING = "risk_based_contracts"

    @staticmethod
    def domain() -> Dict[str, List[Any]]:
        return {'atr_n': [3, 5, 8], 'rank_n': [18, 30, 45], 'rank': [0.455, 0.65, 0.91], 'exit_n': [2, 4, 6], 'mut_adx': [18, 30, 45]}

    @staticmethod
    def default_params() -> Dict[str, Any]:
        return {'atr_n': 5, 'rank_n': 30, 'rank': 0.65, 'exit_n': 4, 'mut_adx': 30}

    @staticmethod
    def validate(p: Dict[str, Any]) -> bool:
        return True

    @staticmethod
    def signals(df: pd.DataFrame, p: Dict[str, Any]) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
        open_, high, low, close, volume = df["open"], df["high"], df["low"], df["close"], df["volume"]
        def ema(s, n):
            return s.ewm(span=int(n), adjust=False, min_periods=int(n)).mean()
        def atr(n):
            pc = close.shift(1)
            tr = pd.concat([high - low, (high - pc).abs(), (low - pc).abs()], axis=1).max(axis=1)
            return tr.ewm(alpha=1.0 / int(n), adjust=False, min_periods=int(n)).mean()
        def adx(n):
            up = high.diff()
            dn = -low.diff()
            pdm = up.where((up > dn) & (up > 0), 0.0)
            mdm = dn.where((dn > up) & (dn > 0), 0.0)
            a = atr(n)
            pdi = 100.0 * pdm.ewm(alpha=1.0 / int(n), adjust=False, min_periods=int(n)).mean() / a
            mdi = 100.0 * mdm.ewm(alpha=1.0 / int(n), adjust=False, min_periods=int(n)).mean() / a
            dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0.0, np.nan)
            return dx.ewm(alpha=1.0 / int(n), adjust=False, min_periods=int(n)).mean()
        def clv():
            return ((close - low) / (high - low).replace(0.0, np.nan)).fillna(0.5)
        def pct_rank(s, n):
            n = int(n)
            v = s.to_numpy(dtype=float)
            out = np.full(len(v), np.nan)
            if len(v) >= n:
                w = np.lib.stride_tricks.sliding_window_view(v, n)
                out[n - 1:] = (w <= w[:, -1:]).mean(axis=1)
            out[np.isnan(v)] = np.nan
            return pd.Series(out, index=s.index)
        def _body(open_=open_, high=high, low=low, close=close, volume=volume, ema=ema, atr=atr, adx=adx, clv=clv, pct_rank=pct_rank):
            lx = se = sx = pd.Series(False, index=df.index)
            atr_pct = atr(int(p["atr_n"])) / close
            active = pct_rank(atr_pct, int(p["rank_n"])) > p["rank"]
            le = active & (clv() < 0.25) & (close < open_)
            lx = (close > ema(close, int(p["exit_n"])))
            se = active & (clv() > 0.75) & (close > open_)
            sx = (close < ema(close, int(p["exit_n"])))
            lx = lx | pd.Series(se, index=df.index)  # mut:flip_exit
            sx = sx | pd.Series(le, index=df.index)
            _mad = adx(14)  # mut:adx_trend
            le = le & (_mad > p["mut_adx"])
            se = se & (_mad > p["mut_adx"])
            return le, lx, se, sx

        def _b(x):
            return pd.Series(x, index=df.index).fillna(False).astype(bool)

        le, lx, se, sx = _body()
        return (_b(le), _b(lx), _b(se), _b(sx))
