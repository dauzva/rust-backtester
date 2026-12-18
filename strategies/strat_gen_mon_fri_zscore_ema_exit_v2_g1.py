from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


class StratGenMonFriZscoreEmaExitV2:
    """Fade Mon/Fri z-score stretch, exit at EMA mean or time."""

    STRATEGY_NAME = 'mon_fri_zscore_ema_exit_v2'
    RATIONALE = 'Fade Mon/Fri z-score stretch, exit at EMA mean or time.'
    MODE = 'mon_fri_zscore_ema_exit_v2'
    TAG = 'seasonal'
    REQUIRED_COLS = ["open", "high", "low", "close", "volume"]
    PRICE_COL = "close"
    STOP_LOSS_PCT = 0.03
    TAKE_PROFIT_PCT = 0.035
    RISK_PER_TRADE = 0.01
    POSITION_SIZING = "risk_based_contracts"

    @staticmethod
    def domain() -> Dict[str, List[Any]]:
        return {'n': [6, 10, 15], 'z': [0.84, 1.2, 1.68], 'm': [5, 8, 12], 'ts': [2, 4, 6], 'adx_n': [8, 14, 21], 'adx_th': [12, 20, 30], 'd1': [0, 1, 2], 'd2': [2, 4, 6], 'mut_ts': [2, 3, 4]}

    @staticmethod
    def default_params() -> Dict[str, Any]:
        return {'n': 10, 'z': 1.2, 'm': 8, 'ts': 4, 'adx_n': 14, 'adx_th': 20, 'd1': 0, 'd2': 4, 'mut_ts': 3}

    @staticmethod
    def validate(p: Dict[str, Any]) -> bool:
        return True

    @staticmethod
    def signals(df: pd.DataFrame, p: Dict[str, Any]) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
        open_, high, low, close, volume = df["open"], df["high"], df["low"], df["close"], df["volume"]
        def ema(s, n):
            return s.ewm(span=int(n), adjust=False, min_periods=int(n)).mean()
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
        def _body(open_=open_, high=high, low=low, close=close, volume=volume, ema=ema, zscore=zscore, atr=atr, adx=adx):
            lx = se = sx = pd.Series(False, index=df.index)
            dow = pd.Series(df.index.dayofweek, index=df.index)
            gate = (dow == p["d1"]) | (dow == p["d2"])
            z = zscore(close, int(p["n"]))
            em = ema(close, int(p["m"]))
            mad = adx(int(p["adx_n"]))
            le = gate & (z < -p["z"]) & (mad > p["adx_th"])
            se = gate & (z > p["z"]) & (mad > p["adx_th"])
            lx = (close > em) | pd.Series(le, index=df.index).shift(int(p["ts"]), fill_value=False)
            sx = (close < em) | pd.Series(se, index=df.index).shift(int(p["ts"]), fill_value=False)
            lx = lx | pd.Series(le, index=df.index).shift(int(p["mut_ts"]), fill_value=False)  # mut:time_stop
            sx = sx | pd.Series(se, index=df.index).shift(int(p["mut_ts"]), fill_value=False)
            return le, lx, se, sx

        def _b(x):
            return pd.Series(x, index=df.index).fillna(False).astype(bool)

        le, lx, se, sx = _body()
        return (_b(le), _b(lx), _b(se), _b(sx))
