from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


class StratGenDowRsiExtremeOppositeZExitFade:
    """Monday/Friday RSI(3) extreme fade, exit at opposite z-score zone (+/-0.5)"""

    STRATEGY_NAME = 'dow_rsi_extreme_opposite_z_exit_fade'
    RATIONALE = 'Monday/Friday RSI(3) extreme fade, exit at opposite z-score zone (+/-0.5)'
    MODE = 'dow_rsi_extreme_opposite_z_exit_fade'
    TAG = 'seasonal'
    REQUIRED_COLS = ["open", "high", "low", "close", "volume"]
    PRICE_COL = "close"
    STOP_LOSS_PCT = 0.03
    TAKE_PROFIT_PCT = 0.035
    RISK_PER_TRADE = 0.01
    POSITION_SIZING = "risk_based_contracts"

    @staticmethod
    def domain() -> Dict[str, List[Any]]:
        return {'d1': [0, 1, 2], 'd2': [2, 4, 6], 'rsi_n': [1, 2, 3], 'lo': [23, 38, 57], 'hi': [45, 75, 112], 'n': [6, 10, 15], 'k': [0.84, 1.2, 1.68], 'adx_n': [8, 13, 20], 'adx_th': [11, 19, 28], 'exit_k': [0.48013, 0.6859, 0.96026], 'mut_ts': [1, 2, 3]}

    @staticmethod
    def default_params() -> Dict[str, Any]:
        return {'d1': 0, 'd2': 4, 'rsi_n': 2, 'lo': 38, 'hi': 75, 'n': 10, 'k': 1.2, 'adx_n': 13, 'adx_th': 19, 'exit_k': 0.6859, 'mut_ts': 2}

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
        def rsi(s, n):
            d = s.diff()
            g = d.clip(lower=0.0)
            l = -d.clip(upper=0.0)
            ag = g.ewm(alpha=1.0 / int(n), adjust=False, min_periods=int(n)).mean()
            al = l.ewm(alpha=1.0 / int(n), adjust=False, min_periods=int(n)).mean()
            rs = ag / al.replace(0.0, np.nan)
            return (100.0 - 100.0 / (1.0 + rs)).where(al != 0, 100.0)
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
        def _body(open_=open_, high=high, low=low, close=close, volume=volume, zscore=zscore, rsi=rsi, atr=atr, adx=adx):
            lx = se = sx = pd.Series(False, index=df.index)
            dow = pd.Series(df.index.dayofweek, index=df.index)
            on = (dow == int(p["d1"])) | (dow == int(p["d2"]))
            r = rsi(close, int(p["rsi_n"]))
            z = zscore(close, int(p["n"]))
            _mad = adx(int(p["adx_n"]))
            le = on & (r < p["lo"]) & (_mad > p["adx_th"])
            lx = (z > p["exit_k"])
            se = on & (r > p["hi"]) & (_mad > p["adx_th"])
            sx = (z < -p["exit_k"])
            lx = lx | pd.Series(le, index=df.index).shift(int(p["mut_ts"]), fill_value=False)
            sx = sx | pd.Series(se, index=df.index).shift(int(p["mut_ts"]), fill_value=False)
            return le, lx, se, sx

        def _b(x):
            return pd.Series(x, index=df.index).fillna(False).astype(bool)

        le, lx, se, sx = _body()
        return (_b(le), _b(lx), _b(se), _b(sx))
