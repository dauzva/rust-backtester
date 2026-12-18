//! Strategy-agnostic execution engine: turns signals into fills, positions and PnL.
//!
//! Per daily bar `i`, in this order :
//!
//! 1. **Pending order at the open.** An entry, exit or reversal decided at the close of bar `i - 1` fills at
//!    `open[i]` (floored to the tick). On an entry the protective levels are armed.
//! 2. **Stop / target inside the bar.** With a position open, `Level` brackets are refreshed from this bar's
//!    values, then the bar's high and low are checked. When **both** the stop and the target lie inside the
//!    bar, the day's 1-minute bars are scanned in order and the first minute that reaches a level decides
//!    (that minute's own open-distance rule applies if it touches both). If the day has no minute data, or
//!    none of its minutes reaches a level (incomplete data), the daily bar decides with the same fallback
//!    rule as the original: the extreme closer to the open is assumed to come first (ADAPTIVE_OPEN_DISTANCE).
//!    Exits fill at the level, or at the open when the bar gaps through it.
//! 3. **Signals of bar `i`** (decided at its close) become the pending order for `open[i + 1]`: an exit
//!    signal for the open side closes it; an entry signal opens a position when flat or reverses an opposite one
//!    (`EntryMode::Reverse`, the default), or, with `EntryMode::FlatOnly`, opens one only if the position is flat
//!    once that open's exit is done (an exit and an entry of the same bar: exit, then enter at the same open).
//! 4. **Accounting** at the close: equity = cash + position x close x point value.
//!
//! The first `ignore_first_bars` bars only warm up indicators: no orders are executed or created there.
//! Nothing is allocated per run; what a run records is decided by the [`Recorder`] (a no-op for sweeps).

pub mod record;

pub use record::{BarState, Fill, FullRecord, NoRecord, Reason, Recorder};

use crate::data::MarketData;
use crate::numeric::{sharpe, KahanGroupSum};
use crate::strategy::{BracketKind, EntryMode, Signals};

/// Order of the high and low inside a bar when it cannot be resolved with minute data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BarPath {
    /// open, high, low, close
    Ohlc,
    /// open, low, high, close
    Olhc,
    /// whichever extreme is closer to the open comes first (ties: the high); the original's default
    Adaptive,
}

/// Execution settings (identical for every parameter set of a sweep).
#[derive(Clone, Copy, Debug)]
pub struct ExecConfig {
    /// commission + slippage per contract per fill, in currency
    pub cost_per_contract: f64,
    pub starting_cash: f64,
    /// warm-up bars: no orders before this bar
    pub ignore_first_bars: usize,
    /// an opposite entry signal reverses an open position
    pub allow_reversal: bool,
    /// an entry signal may follow a stop/target exit on the same bar
    pub allow_same_bar_reentry: bool,
    pub bar_path: BarPath,
    /// a target gapped through at the open fills at the (better) open
    pub limit_price_improvement: bool,
    /// resolve bars that touch both stop and target with the 1-minute data (when present)
    pub look_inside: bool,
}

impl Default for ExecConfig {
    fn default() -> Self {
        ExecConfig {
            cost_per_contract: 0.0,
            starting_cash: 0.0,
            ignore_first_bars: 300,
            allow_reversal: true,
            allow_same_bar_reentry: true,
            bar_path: BarPath::Adaptive,
            limit_price_improvement: true,
            look_inside: true,
        }
    }
}

/// Summary of one run (all a sweep keeps).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RunStats {
    /// ending equity - starting cash
    pub total_pnl: f64,
    /// annualised Sharpe of the daily PnL from the first tradable bar on (0 when flat)
    pub sharpe: f64,
    /// largest peak-to-trough fall of the bar-by-bar equity
    pub max_drawdown: f64,
    /// positions opened (entries and reversals)
    pub trades: u32,
    pub fills: u32,
    pub commission: f64,
    pub final_position: f64,
    /// bars where both stop and target were inside the daily range (with look-inside on)
    pub ambiguous_bars: u32,
    /// ...of which the 1-minute data decided
    pub resolved_by_minute: u32,
    /// ...of which the minute data was missing or never reached a level, so the daily-bar rule decided
    pub minute_fallbacks: u32,
}

impl RunStats {
    /// Bitwise equality of every field (NaN-safe).
    pub fn bit_eq(&self, o: &RunStats) -> bool {
        self.total_pnl.to_bits() == o.total_pnl.to_bits()
            && self.sharpe.to_bits() == o.sharpe.to_bits()
            && self.max_drawdown.to_bits() == o.max_drawdown.to_bits()
            && self.commission.to_bits() == o.commission.to_bits()
            && self.final_position.to_bits() == o.final_position.to_bits()
            && (self.trades, self.fills, self.ambiguous_bars, self.resolved_by_minute, self.minute_fallbacks)
                == (o.trades, o.fills, o.ambiguous_bars, o.resolved_by_minute, o.minute_fallbacks)
    }
}

/// Reusable buffers of one worker (daily PnL and the Sharpe scratch): allocated once, reused for every run.
#[derive(Default)]
pub struct Scratch {
    daily: Vec<f64>,
    sq: Vec<f64>,
}

impl Scratch {
    /// Daily PnL of the last run (one value per calendar day of the data).
    pub fn daily_pnl(&self) -> &[f64] {
        &self.daily
    }
}

/// Floor to the tick: `floor(nextafter(price / tick, +inf)) * tick`.
#[inline(always)]
pub fn round_tick(tick: f64, price: f64) -> f64 {
    if tick <= 0.0 {
        return price;
    }
    (price / tick).next_up().floor() * tick
}

/// Python's `min`/`max` argument order (a unless b is strictly better).
#[inline(always)]
fn py_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}
#[inline(always)]
fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

/// Exit of a position of `side` inside one bar (daily or minute): `None` if neither level is reached,
/// else the fill price (tick-floored) and whether the stop or the target filled.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn resolve_exit(
    cfg: &ExecConfig,
    tick: f64,
    side: i32,
    open_p: f64,
    high_p: f64,
    low_p: f64,
    has_stop: bool,
    stop: f64,
    has_target: bool,
    target: f64,
) -> Option<(f64, Reason)> {
    let stop_hit = has_stop && (if side > 0 { low_p <= stop } else { high_p >= stop });
    let target_hit = has_target && (if side > 0 { high_p >= target } else { low_p <= target });
    if !stop_hit && !target_hit {
        return None;
    }
    let high_first = match cfg.bar_path {
        BarPath::Ohlc => true,
        BarPath::Olhc => false,
        BarPath::Adaptive => (high_p - open_p).abs() <= (open_p - low_p).abs(),
    };
    let favourable_first = if side > 0 { high_first } else { !high_first };
    let pick_target = if favourable_first { target_hit } else { !stop_hit };
    let exit_side = -side;
    let (px, reason) = if pick_target {
        let px = if !cfg.limit_price_improvement {
            target
        } else if exit_side > 0 {
            py_min(open_p, target)
        } else {
            py_max(open_p, target)
        };
        (px, Reason::Target)
    } else {
        let px = if exit_side > 0 { py_max(open_p, stop) } else { py_min(open_p, stop) };
        (px, Reason::Stop)
    };
    Some((round_tick(tick, px), reason))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Action {
    None,
    Enter,
    Exit,
    Reverse,
    /// `EntryMode::FlatOnly`: close the open position (exit signal), then open `side`
    ExitEnter,
}

#[derive(Clone, Copy)]
struct Pending {
    action: Action,
    side: i32,
    qty: f64,
    /// stop / target value taken at the signal bar (a level or an offset, per the bracket kind)
    sv: f64,
    tv: f64,
}

/// Runs one simulation of `sig` on `data`. `sig` must hold `data.n()` bars.
pub fn simulate<R: Recorder>(data: &MarketData, sig: &Signals, cfg: &ExecConfig, scratch: &mut Scratch, rec: &mut R) -> RunStats {
    let n = data.n();
    assert_eq!(sig.len(), n, "signals must cover every daily bar");
    let d = &data.daily;
    let (tick, bpv) = (data.tick, data.bpv);
    let look_inside = cfg.look_inside && data.has_minute();
    let (stop_kind, target_kind) = (sig.stop.kind, sig.target.kind);
    let flat_only = sig.entries == EntryMode::FlatOnly;
    let (stop_vals, target_vals) = (&sig.stop.values[..n], &sig.target.values[..n]);
    let day_of_bar = data.day_of_bar();
    let one_bar_per_day = data.days().len() == n;
    scratch.daily.clear();
    scratch.daily.resize(data.days().len(), 0.0);

    let mut st = RunStats::default();
    let mut cash = cfg.starting_cash;
    let mut position = 0.0f64;
    let mut stop_on = false;
    let mut target_on = false;
    let mut stop_value = f64::NAN;
    let mut target_value = f64::NAN;
    // set when an opposite entry signal is ignored (reversal or same-bar re-entry switched off): from then on the
    // strategy's `Level` values describe a position the engine did not take, so the open position keeps its levels
    let mut levels_frozen = false;
    let mut pend = Pending { action: Action::None, side: 0, qty: 0.0, sv: f64::NAN, tv: f64::NAN };
    let mut prev_equity = cash;
    let mut peak = cash;
    let mut group = KahanGroupSum::default();
    let mut group_day = 0u32;

    macro_rules! fill {
        ($bar:expr, $side:expr, $qty:expr, $px:expr, $reason:expr) => {{
            let side: i32 = $side;
            let px = round_tick(tick, $px);
            let aq = ($qty as f64).abs();
            let signed_q = if side > 0 { aq } else { -aq };
            let comm = aq * cfg.cost_per_contract;
            cash -= signed_q * px * bpv;
            cash -= comm;
            position += signed_q;
            st.fills += 1;
            st.commission += comm;
            let reason: Reason = $reason;
            if matches!(reason, Reason::Entry | Reason::EntryReverse) {
                st.trades += 1;
            }
            rec.fill(&Fill { bar: $bar, side: if side > 0 { 1 } else { -1 }, qty: aq, price: px, commission: comm, position_after: position, reason });
            px
        }};
    }
    // arm the brackets of a position just opened at `px` on `side`
    macro_rules! arm {
        ($px:expr, $side:expr) => {{
            let (px, s) = ($px, $side as f64);
            levels_frozen = false;
            match stop_kind {
                BracketKind::None => {
                    stop_on = false;
                    stop_value = f64::NAN;
                }
                BracketKind::Level => {
                    stop_on = true;
                    stop_value = pend.sv;
                }
                BracketKind::Offset => {
                    stop_on = pend.sv > 0.0;
                    stop_value = if stop_on { px - s * pend.sv } else { f64::NAN };
                }
                BracketKind::Percent => {
                    stop_on = pend.sv > 0.0;
                    stop_value = if stop_on { px * (1.0 - s * pend.sv) } else { f64::NAN };
                }
            }
            match target_kind {
                BracketKind::None => {
                    target_on = false;
                    target_value = f64::NAN;
                }
                BracketKind::Level => {
                    target_on = true;
                    target_value = pend.tv;
                }
                BracketKind::Offset => {
                    target_on = pend.tv > 0.0;
                    target_value = if target_on { px + s * pend.tv } else { f64::NAN };
                }
                BracketKind::Percent => {
                    target_on = pend.tv > 0.0;
                    target_value = if target_on { px * (1.0 + s * pend.tv) } else { f64::NAN };
                }
            }
        }};
    }
    macro_rules! flat {
        () => {{
            position = 0.0;
            stop_on = false;
            stop_value = f64::NAN;
            target_on = false;
            target_value = f64::NAN;
            levels_frozen = false;
        }};
    }

    for i in 0..n {
        let (open_p, high_p, low_p, close_p) = (d.open[i], d.high[i], d.low[i], d.close[i]);
        let active = i >= cfg.ignore_first_bars;
        let mut exited_this_bar = false;

        // 1. the order decided at the previous close fills at this open
        if active && pend.action != Action::None {
            match pend.action {
                Action::Enter => {
                    let px = fill!(i, pend.side, pend.qty, open_p, Reason::Entry);
                    arm!(px, pend.side);
                }
                Action::Exit => {
                    if position > 0.0 {
                        fill!(i, -1, position.abs(), open_p, Reason::ExitSignal);
                    } else if position < 0.0 {
                        fill!(i, 1, position.abs(), open_p, Reason::ExitSignal);
                    }
                    flat!();
                    exited_this_bar = true;
                }
                Action::Reverse => {
                    if position > 0.0 {
                        fill!(i, -1, position.abs(), open_p, Reason::ExitReverse);
                    } else if position < 0.0 {
                        fill!(i, 1, position.abs(), open_p, Reason::ExitReverse);
                    }
                    let px = fill!(i, pend.side, pend.qty, open_p, Reason::EntryReverse);
                    arm!(px, pend.side);
                    exited_this_bar = true;
                }
                Action::ExitEnter => {
                    if position > 0.0 {
                        fill!(i, -1, position.abs(), open_p, Reason::ExitSignal);
                    } else if position < 0.0 {
                        fill!(i, 1, position.abs(), open_p, Reason::ExitSignal);
                    }
                    // the exit fill leaves the position at exactly 0; `arm!` replaces the levels
                    let px = fill!(i, pend.side, pend.qty, open_p, Reason::Entry);
                    arm!(px, pend.side);
                    exited_this_bar = true;
                }
                Action::None => {}
            }
            pend.action = Action::None;
        }

        // 2. protective levels inside the bar
        if active && position != 0.0 {
            match stop_kind {
                BracketKind::None => {
                    stop_on = false;
                    stop_value = f64::NAN;
                }
                BracketKind::Level => {
                    let v = stop_vals[i];
                    if v == v && !levels_frozen {
                        stop_on = true;
                        stop_value = v;
                    }
                }
                BracketKind::Offset | BracketKind::Percent => {}
            }
            match target_kind {
                BracketKind::None => {
                    target_on = false;
                    target_value = f64::NAN;
                }
                BracketKind::Level => {
                    let v = target_vals[i];
                    if v == v && !levels_frozen {
                        target_on = true;
                        target_value = v;
                    }
                }
                BracketKind::Offset | BracketKind::Percent => {}
            }
            let side: i32 = if position > 0.0 { 1 } else { -1 };
            let has_stop = stop_on && stop_value == stop_value;
            let has_target = target_on && target_value == target_value;
            let (fav, adv) = if side > 0 {
                (has_target && high_p >= target_value, has_stop && low_p <= stop_value)
            } else {
                (has_target && low_p <= target_value, has_stop && high_p >= stop_value)
            };
            if fav || adv {
                let mut found = None;
                if look_inside && fav && adv {
                    st.ambiguous_bars += 1;
                    let (s, e) = data.minute_window(i);
                    let m = &data.minute;
                    for j in s..e {
                        if let Some(hit) = resolve_exit(cfg, tick, side, m.open[j], m.high[j], m.low[j], has_stop, stop_value, has_target, target_value) {
                            found = Some(hit);
                            st.resolved_by_minute += 1;
                            break;
                        }
                    }
                    if found.is_none() {
                        st.minute_fallbacks += 1;
                    }
                }
                if found.is_none() {
                    found = resolve_exit(cfg, tick, side, open_p, high_p, low_p, has_stop, stop_value, has_target, target_value);
                }
                if let Some((px, reason)) = found {
                    let q = position.abs();
                    fill!(i, -side, q, px, reason);
                    flat!();
                    exited_this_bar = true;
                }
            }
        }

        // 3. this bar's signals become the order for the next open
        let exit_signal = active && position != 0.0 && ((position > 0.0 && sig.long_exit[i]) || (position < 0.0 && sig.short_exit[i]));
        if exit_signal {
            pend.action = Action::Exit;
        }
        if flat_only {
            // local_quant_ai rule: exit first, then enter only from flat; the long signal wins a tie
            let desired: i32 = if sig.long_entry[i] {
                1
            } else if sig.short_entry[i] {
                -1
            } else {
                0
            };
            let current: i32 = if position > 0.0 {
                1
            } else if position < 0.0 {
                -1
            } else {
                0
            };
            let blocked = exited_this_bar && !cfg.allow_same_bar_reentry;
            if active && desired != 0 && !blocked {
                let action = if current == 0 {
                    Action::Enter
                } else if exit_signal && (desired == current || cfg.allow_reversal) {
                    Action::ExitEnter
                } else {
                    Action::None
                };
                if action != Action::None {
                    pend = Pending { action, side: desired, qty: sig.qty[i], sv: stop_vals[i], tv: target_vals[i] };
                }
            }
        } else {
            let desired: i32 = if sig.short_entry[i] {
                -1
            } else if sig.long_entry[i] {
                1
            } else {
                0
            };
            let current: i32 = if position > 0.0 {
                1
            } else if position < 0.0 {
                -1
            } else {
                0
            };
            let blocked = exited_this_bar && !cfg.allow_same_bar_reentry;
            if active && desired != 0 && current != 0 && desired != current && (blocked || !cfg.allow_reversal) {
                levels_frozen = true; // never happens with the defaults (reversal and same-bar re-entry allowed)
            }
            if active && desired != 0 && !blocked {
                let action = if current == 0 {
                    Action::Enter
                } else if desired != current && cfg.allow_reversal {
                    Action::Reverse
                } else {
                    Action::None
                };
                if action != Action::None {
                    pend = Pending { action, side: desired, qty: sig.qty[i], sv: stop_vals[i], tv: target_vals[i] };
                }
            }
        }

        // 4. accounting at the close
        let equity = cash + position * close_p * bpv;
        let bar_pnl = equity - prev_equity;
        prev_equity = equity;
        if equity > peak {
            peak = equity;
        }
        if peak - equity > st.max_drawdown {
            st.max_drawdown = peak - equity;
        }
        if one_bar_per_day {
            // a Kahan group with a single member sums to 0.0 + value (NaN members are skipped)
            scratch.daily[i] = if bar_pnl == bar_pnl { 0.0 + bar_pnl } else { 0.0 };
        } else {
            let day = day_of_bar[i];
            if day != group_day {
                scratch.daily[group_day as usize] = group.sum;
                group = KahanGroupSum::default();
                group_day = day;
            }
            group.add(bar_pnl);
        }
        rec.bar(i, BarState { position, cash, equity, bar_pnl });
    }
    if !one_bar_per_day {
        scratch.daily[group_day as usize] = group.sum;
    }

    st.total_pnl = prev_equity - cfg.starting_cash;
    st.final_position = position;
    let first_day = day_of_bar[cfg.ignore_first_bars.min(n - 1)] as usize;
    let (daily, sq) = (&scratch.daily, &mut scratch.sq);
    st.sharpe = sharpe(&daily[first_day..], sq);
    st
}
