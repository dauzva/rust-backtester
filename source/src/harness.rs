//! Parameter sweeps and detailed runs, generic over any [`Strategy`].
//!
//! * **Sweep**: the strategy's `prepare` runs once on the loaded data; then every grid point is evaluated on all
//!   cores. Each worker reuses one [`Signals`] buffer and one engine [`Scratch`] and keeps only a score per run.
//! * **Detailed run**: the same path with [`FullRecord`], returning the trade log and the bar-by-bar equity
//!   curve. For the same parameters its stats are identical to the sweep's.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::data::MarketData;
use crate::engine::{simulate, BarState, ExecConfig, Fill, FullRecord, NoRecord, Reason, RunStats, Scratch};
use crate::strategy::{Axis, Signals, Strategy};

/// Cartesian product of the axes, keeping the combinations the strategy accepts.
/// Returns the parameter sets and the number of rejected combinations.
pub fn build_grid<S: Strategy>(s: &S, axes: &[Axis]) -> (Vec<S::Params>, usize) {
    let names = s.param_names();
    let mut ordered: Vec<&Axis> = Vec::with_capacity(names.len());
    for name in names {
        ordered.push(axes.iter().find(|a| a.name == *name).unwrap_or_else(|| panic!("grid has no axis '{}'", name)));
    }
    let mut out = Vec::new();
    let mut rejected = 0usize;
    let mut idx = vec![0usize; ordered.len()];
    let mut v = vec![0.0; ordered.len()];
    if ordered.iter().any(|a| a.values.is_empty()) {
        return (out, 0);
    }
    loop {
        for (k, a) in ordered.iter().enumerate() {
            v[k] = a.values[idx[k]];
        }
        match s.from_values(&v) {
            Ok(p) => out.push(p),
            Err(_) => rejected += 1,
        }
        // odometer
        let mut k = ordered.len();
        loop {
            if k == 0 {
                return (out, rejected);
            }
            k -= 1;
            idx[k] += 1;
            if idx[k] < ordered[k].values.len() {
                break;
            }
            idx[k] = 0;
        }
    }
}

/// Timings of a sweep, in seconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct SweepTiming {
    pub prepare: f64,
    pub run: f64,
    pub threads: usize,
}

/// Evaluates every parameter set. `score` turns the run's stats and its PnL per calendar day (aligned with
/// `MarketData::days`) into what is kept; result `k` belongs to `grid[k]`.
pub fn sweep<S: Strategy, T: Send>(s: &S, data: &MarketData, grid: &[S::Params], cfg: &ExecConfig, threads: usize, score: impl Fn(&RunStats, &[f64]) -> T + Sync) -> (Vec<T>, SweepTiming) {
    let t0 = Instant::now();
    let prep = s.prepare(data, grid);
    let prepare = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let threads = threads.max(1).min(grid.len().max(1));
    let next = AtomicUsize::new(0);
    const CHUNK: usize = 16;
    let n = data.n();
    let parts: Vec<Vec<(usize, T)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let (next, prep, score) = (&next, &prep, &score);
                scope.spawn(move || {
                    let mut sig = Signals::new();
                    sig.resize(n);
                    let mut scratch = Scratch::default();
                    let mut mine = Vec::with_capacity(grid.len() / threads + CHUNK);
                    loop {
                        let start = next.fetch_add(CHUNK, Ordering::Relaxed);
                        if start >= grid.len() {
                            return mine;
                        }
                        for (k, p) in grid.iter().enumerate().skip(start).take(CHUNK) {
                            s.generate(data, prep, p, &mut sig);
                            let stats = simulate(data, &sig, cfg, &mut scratch, &mut NoRecord);
                            mine.push((k, score(&stats, scratch.daily_pnl())));
                        }
                    }
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("sweep worker panicked")).collect()
    });
    let mut all: Vec<(usize, T)> = parts.into_iter().flatten().collect();
    all.sort_unstable_by_key(|x| x.0);
    let out = all.into_iter().map(|x| x.1).collect();
    (out, SweepTiming { prepare, run: t1.elapsed().as_secs_f64(), threads })
}

/// One closed (or still open) position.
#[derive(Clone, Debug)]
pub struct TradeRecord {
    pub entry_bar: usize,
    /// `None` while the position is still open at the end of the data
    pub exit_bar: Option<usize>,
    /// +1 long, -1 short
    pub side: i8,
    pub qty: f64,
    pub entry_price: f64,
    /// exit fill price, or the last close for an open position
    pub exit_price: f64,
    /// price move x quantity x point value - commissions of both fills (open: marked at the last close)
    pub pnl: f64,
    pub commission: f64,
    pub exit_reason: Option<Reason>,
}

/// Everything a detailed run returns.
pub struct DetailedRun {
    pub stats: RunStats,
    pub fills: Vec<Fill>,
    /// account state at the close of every daily bar
    pub bars: Vec<BarState>,
    pub trades: Vec<TradeRecord>,
    /// PnL per calendar day (aligned with `MarketData::days`)
    pub daily_pnl: Vec<f64>,
}

/// Runs one parameter set with full recording.
pub fn detailed<S: Strategy>(s: &S, data: &MarketData, params: &S::Params, cfg: &ExecConfig) -> DetailedRun {
    let prep = s.prepare(data, std::slice::from_ref(params));
    let mut sig = Signals::new();
    sig.resize(data.n());
    s.generate(data, &prep, params, &mut sig);
    let mut rec = FullRecord::default();
    let mut scratch = Scratch::default();
    let stats = simulate(data, &sig, cfg, &mut scratch, &mut rec);
    let trades = round_trips(data, &rec.fills);
    DetailedRun { stats, fills: rec.fills, bars: rec.bars, trades, daily_pnl: scratch.daily_pnl().to_vec() }
}

/// Pairs entry and exit fills into trades.
pub fn round_trips(data: &MarketData, fills: &[Fill]) -> Vec<TradeRecord> {
    let mut out = Vec::new();
    let mut open: Option<&Fill> = None;
    for f in fills {
        if f.reason.is_entry() {
            open = Some(f);
        } else if let Some(e) = open.take() {
            let side = e.side as f64;
            out.push(TradeRecord {
                entry_bar: e.bar,
                exit_bar: Some(f.bar),
                side: e.side,
                qty: e.qty,
                entry_price: e.price,
                exit_price: f.price,
                pnl: side * (f.price - e.price) * e.qty * data.bpv - e.commission - f.commission,
                commission: e.commission + f.commission,
                exit_reason: Some(f.reason),
            });
        }
    }
    if let Some(e) = open {
        let last = data.daily.close[data.n() - 1];
        out.push(TradeRecord {
            entry_bar: e.bar,
            exit_bar: None,
            side: e.side,
            qty: e.qty,
            entry_price: e.price,
            exit_price: last,
            pnl: e.side as f64 * (last - e.price) * e.qty * data.bpv - e.commission,
            commission: e.commission,
            exit_reason: None,
        });
    }
    out
}

/// Parses `name=value,...` into a full value list, starting from `defaults` (in `names` order).
pub fn parse_params(text: &str, names: &[&'static str], defaults: &[f64]) -> Result<Vec<f64>, String> {
    let mut v = defaults.to_vec();
    for part in text.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let (k, val) = part.split_once('=').ok_or_else(|| format!("expected name=value, got '{}'", part))?;
        let pos = names.iter().position(|n| *n == k.trim()).ok_or_else(|| format!("unknown parameter '{}' (parameters: {})", k.trim(), names.join(", ")))?;
        v[pos] = val.trim().parse().map_err(|_| format!("bad number for {}: '{}'", k.trim(), val.trim()))?;
    }
    Ok(v)
}

/// Parses grid overrides: `name=start:end:step` or `name=a|b|c`, separated by `;` (or `,` between axes).
pub fn parse_grid(text: &str, names: &[&'static str]) -> Result<Vec<Axis>, String> {
    let mut out = Vec::new();
    for part in text.split(';').flat_map(|p| p.split(',')).map(str::trim).filter(|s| !s.is_empty()) {
        let (k, spec) = part.split_once('=').ok_or_else(|| format!("expected name=start:end:step or name=a|b|c, got '{}'", part))?;
        let k = k.trim();
        let name = *names.iter().find(|n| **n == k).ok_or_else(|| format!("unknown parameter '{}' (parameters: {})", k, names.join(", ")))?;
        let num = |s: &str| s.trim().parse::<f64>().map_err(|_| format!("bad number in '{}'", part));
        let axis = if spec.contains(':') {
            let f: Vec<&str> = spec.split(':').collect();
            if f.len() != 3 {
                return Err(format!("expected start:end:step in '{}'", part));
            }
            let (a, b, st) = (num(f[0])?, num(f[1])?, num(f[2])?);
            if st.is_nan() || st <= 0.0 || b < a {
                return Err(format!("bad range in '{}'", part));
            }
            Axis::range(name, a, b, st)
        } else {
            Axis { name, values: spec.split('|').map(num).collect::<Result<_, _>>()? }
        };
        out.push(axis);
    }
    Ok(out)
}
