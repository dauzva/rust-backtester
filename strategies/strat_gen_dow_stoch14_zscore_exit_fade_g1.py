from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


class StratGenDowStoch14ZscoreExitFade:
    """Monday/Friday stoch(14) extreme fade, exit at opposite z-score zone instead of stoch midline."""

    STRATEGY_NAME = 'dow_stoch14_zscore_exit_fade'
    RATIONALE = 'Monday/Friday stoch(14) extreme fade, exit at opposite z-score zone instead of stoch midline.'
    MODE = 'dow_stoch14_zscore_exit_fade'
    TAG = 'seasonal'
    REQUIRED_COLS = ["open", "high", "low", "close", "volume"]
    PRICE_COL = "close"
    STOP_LOSS_PCT = 0.03
    TAKE_PROFIT_PCT = 0.035
    RISK_PER_TRADE = 0.01
    POSITION_SIZING = "risk_based_contracts"

    @staticmethod
    def domain() -> Dict[str, List[Any]]:
        return {'d1': [0, 1, 2], 'd2': [2, 4, 6], 'n1': [8, 14, 21], 'k1': [2, 3, 4], 'lo': [12, 20, 30], 'hi': [48, 80, 120], 'adx_n': [8, 14, 21], 'adx_th': [12, 20, 30], 'n2': [6, 10, 15], 'exit_k': [0.35, 0.5, 0.7], 'mut_ts': [2, 3, 4]}

    @staticmethod
    def default_params() -> Dict[str, Any]:
        return {'d1': 0, 'd2': 4, 'n1': 14, 'k1': 3, 'lo': 20, 'hi': 80, 'adx_n': 14, 'adx_th': 20, 'n2': 10, 'exit_k': 0.5, 'mut_ts': 3}

    @staticmethod
    def validate(p: Dict[str, Any]) -> bool:
        return True

    @staticmethod
    def signals(df: pd.DataFrame, p: Dict[str, Any]) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
        open_, high, low, close, volume = df["open"], df["high"], df["low"], df["close"], df["volume"]
        def zscore(s, n):
            m = s.rolling(int(n), min_periods=int(n)).mean()
            sd = s.rolling(int(n), min_periods=int(n)).std(ddof=0)
            return (s - m) / sd.replace(0.0, np.nan)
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
        def stoch(n, k=3):
            ll_ = low.rolling(int(n), min_periods=int(n)).min()
            hh_ = high.rolling(int(n), min_periods=int(n)).max()
            raw = 100.0 * (close - ll_) / (hh_ - ll_).replace(0.0, np.nan)
            return raw.rolling(int(k), min_periods=int(k)).mean()
        def _body(open_=open_, high=high, low=low, close=close, volume=volume, zscore=zscore, atr=atr, adx=adx, stoch=stoch):
            lx = se = sx = pd.Series(False, index=df.index)
            dow = pd.Series(df.index.dayofweek, index=df.index)
            on = (dow == int(p["d1"])) | (dow == int(p["d2"]))
            sk1 = stoch(int(p["n1"]), int(p["k1"]))
            _mad = adx(int(p["adx_n"]))
            le = on & (sk1 < p["lo"]) & (_mad > p["adx_th"])
            se = on & (sk1 > p["hi"]) & (_mad > p["adx_th"])
            z = zscore(close, int(p["n2"]))
            lx = (z > p["exit_k"])
            sx = (z < -p["exit_k"])
            lx = lx | pd.Series(le, index=df.index).shift(int(p["mut_ts"]), fill_value=False)  # mut:time_stop
            sx = sx | pd.Series(se, index=df.index).shift(int(p["mut_ts"]), fill_value=False)
            return le, lx, se, sx

        def _b(x):
            return pd.Series(x, index=df.index).fillna(False).astype(bool)

        le, lx, se, sx = _body()
        return (_b(le), _b(lx), _b(se), _b(sx))
