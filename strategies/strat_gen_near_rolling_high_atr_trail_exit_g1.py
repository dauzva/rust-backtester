from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


class StratGenNearRollingHighAtrTrailExitG1:
    """Replace fixed price exit with ATR-based trailing stop for dynamic risk control"""

    STRATEGY_NAME = 'near_rolling_high_atr_trail_exit_g1'
    RATIONALE = 'Replace fixed price exit with ATR-based trailing stop for dynamic risk control'
    MODE = 'near_rolling_high_atr_trail_exit_g1'
    TAG = 'momentum'
    REQUIRED_COLS = ["open", "high", "low", "close", "volume"]
    PRICE_COL = "close"
    STOP_LOSS_PCT = 0.02
    TAKE_PROFIT_PCT = 0.06
    RISK_PER_TRADE = 0.01
    POSITION_SIZING = "risk_based_contracts"

    @staticmethod
    def domain() -> Dict[str, List[Any]]:
        return {'n': [12, 20, 30], 'd': [0.0217, 0.031, 0.0434], 'atrx': [1.05, 1.5, 2.1], 'trail_mult': [1.4, 2.0, 2.8]}

    @staticmethod
    def default_params() -> Dict[str, Any]:
        return {'n': 20, 'd': 0.031, 'atrx': 1.5, 'trail_mult': 2.0}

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
        def _body(open_=open_, high=high, low=low, close=close, volume=volume, sma=sma, atr=atr):
            lx = se = sx = pd.Series(False, index=df.index)
            top = close.rolling(int(p["n"]), min_periods=int(p["n"])).max()
            atr_val = atr(int(p["n"]))
            le = (close > top * (1 - p["d"])) & (atr_val < sma(atr_val, 50) * p["atrx"])
            trail_stop = close.shift(1) - p["trail_mult"] * atr_val.shift(1)
            lx = (close < trail_stop) | (close < top * (1 - 2 * p["d"]))
            return le, lx, se, sx

        def _b(x):
            return pd.Series(x, index=df.index).fillna(False).astype(bool)

        le, lx, se, sx = _body()
        return (_b(le), _b(lx), _b(se), _b(sx))
