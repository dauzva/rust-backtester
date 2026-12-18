//! The `Strategy` trait: everything strategy-specific lives behind it.
//!
//! A strategy turns daily bars into per-bar signal vectors. It never sees positions, fills or cash; the
//! engine (`crate::engine`) consumes the signals and does all of the execution.
//!
//! Timing contract (what keeps a strategy free of look-ahead):
//!
//! * `long_entry`, `long_exit`, `short_entry`, `short_exit`, `qty` and `Offset` / `Percent` distances at index
//!   `t` are decided at the **close** of bar `t`; the engine executes the resulting market orders at the **open**
//!   of bar `t + 1`.
//! * `Level` prices at index `t` are **in force during bar `t`**, so they may use bar `t`'s **open** and anything
//!   before bar `t`, but never bar `t`'s high, low, close or volume.

use crate::data::MarketData;

/// How a protective level is given for each bar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BracketKind {
    /// No stop (or no target).
    None,
    /// `values[i]` is an absolute price, in force **during** bar `i` (so it may only use bar `i`'s open and
    /// earlier bars). While a position is open, every bar whose value is a number replaces the active level
    /// (NaN keeps the previous one); on the fill bar of an entry the value of that bar applies. If the engine
    /// ignores an opposite entry signal (`allow_reversal` or `allow_same_bar_reentry` off), the levels that
    /// follow describe a position it did not take, so the open position keeps its levels until it is closed.
    Level,
    /// `values[t]` is a distance in price units, taken at the signal bar `t`: the level is set once at the
    /// fill, `fill_price - distance` for a stop of a long (`+` for a short), `fill_price + distance` for a target.
    /// NaN or a non-positive distance means no level for that trade.
    Offset,
    /// `values[t]` is a fraction of the fill price, taken at the signal bar `t` (0.03 = 3%): the level is set
    /// once at the fill, `fill_price * (1 - value)` for a stop of a long (`1 + value` for a short),
    /// `fill_price * (1 + value)` for a target of a long (`1 - value` for a short). NaN or a non-positive
    /// value means no level for that trade.
    Percent,
}

/// How entry signals are turned into orders (chosen by the strategy, like the bracket kinds).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum EntryMode {
    /// An entry signal opens a position when flat or reverses an opposite one; a same-side entry while a
    /// position is open is ignored. If both entry signals fire, the short one wins.
    #[default]
    Reverse,
    /// An entry signal is taken only if the position is flat at the next open after that open's exit. An exit
    /// signal and an entry signal of the same bar both execute at the next open: the exit, then a new entry
    /// (same side or opposite). While a position stays open, entry signals are ignored. If both entry signals
    /// fire, the long one wins. (The rule of the local_quant_ai backtester, see `crate::local_quant`.)
    FlatOnly,
}

/// Stop-loss or take-profit specification for every bar.
#[derive(Clone, Debug)]
pub struct Bracket {
    pub kind: BracketKind,
    pub values: Vec<f64>,
}

impl Bracket {
    fn new() -> Bracket {
        Bracket { kind: BracketKind::None, values: Vec::new() }
    }
}

/// Per-bar outputs of a strategy. One buffer is reused for every parameter set a thread evaluates, so a
/// sweep does not allocate per run: `generate` overwrites every element.
#[derive(Clone, Debug)]
pub struct Signals {
    /// enter long at the next open (when flat), or reverse a short into a long
    pub long_entry: Vec<bool>,
    /// close a long position at the next open
    pub long_exit: Vec<bool>,
    /// enter short at the next open (when flat), or reverse a long into a short
    pub short_entry: Vec<bool>,
    /// close a short position at the next open
    pub short_exit: Vec<bool>,
    /// contracts for an entry signalled at this bar
    pub qty: Vec<f64>,
    pub stop: Bracket,
    pub target: Bracket,
    /// how the entry signals are executed (`Reverse` unless the strategy sets it)
    pub entries: EntryMode,
}

impl Signals {
    pub fn new() -> Signals {
        Signals {
            long_entry: Vec::new(),
            long_exit: Vec::new(),
            short_entry: Vec::new(),
            short_exit: Vec::new(),
            qty: Vec::new(),
            stop: Bracket::new(),
            target: Bracket::new(),
            entries: EntryMode::Reverse,
        }
    }

    /// Sizes every vector to `n` bars (allocates only when the buffer is too small).
    pub fn resize(&mut self, n: usize) {
        for v in [&mut self.long_entry, &mut self.long_exit, &mut self.short_entry, &mut self.short_exit] {
            v.resize(n, false);
        }
        self.qty.resize(n, 1.0);
        self.stop.values.resize(n, f64::NAN);
        self.target.values.resize(n, f64::NAN);
    }

    pub fn len(&self) -> usize {
        self.qty.len()
    }

    pub fn is_empty(&self) -> bool {
        self.qty.is_empty()
    }
}

impl Default for Signals {
    fn default() -> Self {
        Signals::new()
    }
}

/// One dimension of a parameter grid.
#[derive(Clone, Debug)]
pub struct Axis {
    pub name: &'static str,
    pub values: Vec<f64>,
}

impl Axis {
    /// `start, start + step, ...` up to and including `end`.
    pub fn range(name: &'static str, start: f64, end: f64, step: f64) -> Axis {
        let mut values = Vec::new();
        let mut k = 0usize;
        loop {
            let v = start + step * k as f64;
            if v > end + step * 1e-9 {
                break;
            }
            values.push((v * 1e9).round() / 1e9);
            k += 1;
        }
        Axis { name, values }
    }
    pub fn list(name: &'static str, values: &[f64]) -> Axis {
        Axis { name, values: values.to_vec() }
    }
}

/// A trading strategy: parameter space + signal generation.
///
/// `Params` is the strategy's own typed parameter set; the harness converts it to and from a flat list of
/// numbers (`to_values` / `from_values`, in the order of `param_names`) for grids, tables and the command line.
pub trait Strategy: Send + Sync {
    /// One concrete parameter set.
    type Params: Copy + Send + Sync + std::fmt::Debug;
    /// Data-dependent precomputation shared by every parameter set of a sweep (indicator caches).
    type Prepared: Send + Sync;

    /// Short identifier used on the command line, e.g. `dual_ma`.
    fn name(&self) -> &'static str;
    /// One line for `backtest list`.
    fn description(&self) -> &'static str;
    /// Parameter names, in the order used by `to_values` / `from_values`.
    fn param_names(&self) -> &'static [&'static str];
    /// The default sweep grid: one axis per parameter name.
    fn default_grid(&self) -> Vec<Axis>;
    /// A sensible single parameter set.
    fn default_params(&self) -> Self::Params;
    /// Builds a parameter set; `Err` for an invalid combination (such a grid point is skipped).
    #[allow(clippy::wrong_self_convention)]
    fn from_values(&self, v: &[f64]) -> Result<Self::Params, String>;
    fn to_values(&self, p: &Self::Params) -> Vec<f64>;
    /// Precomputes whatever every parameter set in `grid` will need (called once per sweep).
    fn prepare(&self, data: &MarketData, grid: &[Self::Params]) -> Self::Prepared;
    /// Writes the signals for `params` into `out` (already sized to `data.n()`); must overwrite every bar.
    fn generate(&self, data: &MarketData, prep: &Self::Prepared, params: &Self::Params, out: &mut Signals);
}
