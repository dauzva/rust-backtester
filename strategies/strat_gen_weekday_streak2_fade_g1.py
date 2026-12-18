from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


class StratGenWeekdayStreak2Fade:
    """weekday gate after a two-bar down (long) or up (short) close streak; exit on SMA reclaim or after 3 bars"""

    STRATEGY_NAME = 'weekday_streak2_fade'
    RATIONALE = 'weekday gate after a two-bar down (long) or up (short) close streak; exit on SMA reclaim or after 3 bars'
    MODE = 'weekday_streak2_fade'
    TAG = 'seasonal'
    REQUIRED_COLS = ["open", "high", "low", "close", "volume"]
    PRICE_COL = "close"
    STOP_LOSS_PCT = 0.03
    TAKE_PROFIT_PCT = 0.036
    RISK_PER_TRADE = 0.01
    POSITION_SIZING = "risk_based_contracts"

    @staticmethod
    def domain() -> Dict[str, List[Any]]:
        return {'d': [0, 1, 2], 'e': [2, 4, 6], 'n': [1, 2, 3], 'ts': [2, 3, 4], 'mut_adx': [12, 20, 30]}

    @staticmethod
    def default_params() -> Dict[str, Any]:
        return {'d': 0, 'e': 4, 'n': 2, 'ts': 3, 'mut_adx': 20}

    @staticmethod
    def validate(p: Dict[str, Any]) -> bool:
        return True

    @staticmethod
    def signals(df: pd.DataFrame, p: Dict[str, Any]) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
        open_, high, low, close, volume = df["open"], df["high"], df["low"], df["close"], df["volume"]
        def sma(s, n):
            return s.rolling(int(n), min_periods=int(n)).mean()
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
        def up_streak(s):
            x = s.diff() > 0
            return x.groupby((~x).cumsum()).cumsum()
        def down_streak(s):
            x = s.diff() < 0
            return x.groupby((~x).cumsum()).cumsum()
        def _body(open_=open_, high=high, low=low, close=close, volume=volume, sma=sma, atr=atr, adx=adx, up_streak=up_streak, down_streak=down_streak):
            lx = se = sx = pd.Series(False, index=df.index)
            dow = pd.Series(df.index.dayofweek, index=df.index)
            dn = down_streak(close)
            upk = up_streak(close)
            le = (dow == p["d"]) & (dn >= p["n"])
            se = (dow == p["e"]) & (upk >= p["n"])
            m = sma(close, 3)
            lx = (close > m) | pd.Series(le, index=df.index).shift(int(p["ts"]), fill_value=False)
            sx = (close < m) | pd.Series(se, index=df.index).shift(int(p["ts"]), fill_value=False)
            _mad = adx(14)  # mut:adx_trend
            le = le & (_mad > p["mut_adx"])
            se = se & (_mad > p["mut_adx"])
            return le, lx, se, sx

        def _b(x):
            return pd.Series(x, index=df.index).fillna(False).astype(bool)

        le, lx, se, sx = _body()
        return (_b(le), _b(lx), _b(se), _b(sx))
