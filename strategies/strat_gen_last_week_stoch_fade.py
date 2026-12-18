from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


class StratGenLastWeekStochFade:
    """Fade stochastic %K extremes in the last week of the month; exit at the 50 midline."""

    STRATEGY_NAME = 'last_week_stoch_fade'
    RATIONALE = 'Fade stochastic %K extremes in the last week of the month; exit at the 50 midline.'
    MODE = 'last_week_stoch_fade'
    TAG = 'seasonal'
    REQUIRED_COLS = ["open", "high", "low", "close", "volume"]
    PRICE_COL = "close"
    STOP_LOSS_PCT = 0.03
    TAKE_PROFIT_PCT = 0.035
    RISK_PER_TRADE = 0.01
    POSITION_SIZING = "risk_based_contracts"

    @staticmethod
    def domain() -> Dict[str, List[Any]]:
        return {'dom_min': [14, 24, 36], 'n': [3, 5, 8], 'lo': [12, 20, 30], 'hi': [48, 80, 120], 'mid': [30, 50, 75]}

    @staticmethod
    def default_params() -> Dict[str, Any]:
        return {'dom_min': 24, 'n': 5, 'lo': 20, 'hi': 80, 'mid': 50}

    @staticmethod
    def validate(p: Dict[str, Any]) -> bool:
        return True

    @staticmethod
    def signals(df: pd.DataFrame, p: Dict[str, Any]) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
        open_, high, low, close, volume = df["open"], df["high"], df["low"], df["close"], df["volume"]
        def stoch(n, k=3):
            ll_ = low.rolling(int(n), min_periods=int(n)).min()
            hh_ = high.rolling(int(n), min_periods=int(n)).max()
            raw = 100.0 * (close - ll_) / (hh_ - ll_).replace(0.0, np.nan)
            return raw.rolling(int(k), min_periods=int(k)).mean()
        def _body(open_=open_, high=high, low=low, close=close, volume=volume, stoch=stoch):
            lx = se = sx = pd.Series(False, index=df.index)
            dom = pd.Series(df.index.day, index=df.index)
            k = stoch(int(p["n"]), 3)
            last = dom >= p["dom_min"]
            le = (last) & (k < p["lo"])
            lx = k > p["mid"]
            se = (last) & (k > p["hi"])
            sx = k < p["mid"]
            return le, lx, se, sx

        def _b(x):
            return pd.Series(x, index=df.index).fillna(False).astype(bool)

        le, lx, se, sx = _body()
        return (_b(le), _b(lx), _b(se), _b(sx))
