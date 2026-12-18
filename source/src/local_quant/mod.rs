//! Strategies in the local_quant_ai format (Python files), run without Python.
//!
//! A strategy file is a Python class whose `signals(df, p)` returns four boolean series (long entry, long exit,
//! short entry, short exit), plus constants: `STOP_LOSS_PCT`, `TAKE_PROFIT_PCT`, `RISK_PER_TRADE`.
//! [`translate`] parses the file and evaluates it with [`pandas`], which reproduces pandas bit for bit.
//! [`Framework`] adds what the class leaves to its backtester: stop and target as a fraction of the fill price,
//! entries only from flat, and the position size.

pub mod pandas;
pub mod translate;

use crate::data::{MarketData, DAY_NS};
use crate::strategy::{BracketKind, EntryMode, Signals};

/// local_quant_ai `config.yaml` backtest settings used by the sizing rule.
pub const BASE_CAPITAL: f64 = 100_000.0;
pub const CAPITAL_PER_NOTIONAL: f64 = 2.0;
pub const MAX_CONTRACTS: f64 = 5.0;
pub const DEFAULT_CONTRACTS: f64 = 1.0;

/// The class constants of a local_quant_ai strategy that its backtester applies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Framework {
    /// `STOP_LOSS_PCT` (0 = none)
    pub stop_pct: f64,
    /// `TAKE_PROFIT_PCT` (0 = none)
    pub target_pct: f64,
    /// `RISK_PER_TRADE`
    pub risk_per_trade: f64,
}

impl Framework {
    /// Contracts per bar (independent of the parameters: computed once per data set).
    pub fn quantities(&self, d: &MarketData) -> Vec<f64> {
        d.daily
            .close
            .iter()
            .map(|&price| {
                if self.stop_pct <= 0.0 {
                    return DEFAULT_CONTRACTS.min(MAX_CONTRACTS);
                }
                let capital = BASE_CAPITAL.max(CAPITAL_PER_NOTIONAL * price * d.bpv);
                let stop_distance = price * self.stop_pct;
                let mut size = if stop_distance > 0.0 { (capital * self.risk_per_trade / stop_distance / d.bpv).floor() } else { DEFAULT_CONTRACTS };
                if size.is_nan() || size < 0.0 {
                    size = 0.0;
                }
                size = size.min(MAX_CONTRACTS);
                if size > 0.0 {
                    size
                } else {
                    DEFAULT_CONTRACTS.min(MAX_CONTRACTS)
                }
            })
            .collect()
    }

    /// Completes signals whose four boolean vectors are already written: quantities, brackets, entry mode.
    pub fn finish(&self, qty: &[f64], out: &mut Signals) {
        let n = qty.len();
        out.qty[..n].copy_from_slice(qty);
        out.stop.kind = if self.stop_pct > 0.0 { BracketKind::Percent } else { BracketKind::None };
        out.target.kind = if self.target_pct > 0.0 { BracketKind::Percent } else { BracketKind::None };
        out.stop.values[..n].fill(self.stop_pct);
        out.target.values[..n].fill(self.target_pct);
        out.entries = EntryMode::FlatOnly;
    }
}

/// Calendar fields of every daily bar, as pandas gives them for the bar's timestamp (`df.index.dayofweek`,
/// `.day`, `.month`).
#[derive(Clone, Debug, Default)]
pub struct Calendar {
    /// Monday = 0 ... Sunday = 6
    pub dayofweek: Vec<f64>,
    pub day: Vec<f64>,
    pub month: Vec<f64>,
}

impl Calendar {
    pub fn new(d: &MarketData) -> Calendar {
        let mut c = Calendar::default();
        for &ts in &d.daily.ts {
            let days = ts.div_euclid(DAY_NS);
            // 1970-01-01 was a Thursday (3)
            c.dayofweek.push((days + 3).rem_euclid(7) as f64);
            let (_, m, day) = crate::time::civil_from_days(days);
            c.day.push(day as f64);
            c.month.push(m as f64);
        }
        c
    }
}
