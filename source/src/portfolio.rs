//! Runs every strategy on every market and combines the results.
//!
//! **Daily return of a market** = the day's profit or loss (after costs) / the capital set aside for that market,
//! where the capital is max(100,000, 2 x the value of one contract at the previous close), the amount the position
//! size is based on. It is a ratio, so markets in different currencies can be averaged without exchange rates.
//!
//! **Strategy return** = the average over the markets that have started and not ended by that day (equal capital in
//! each; a market that is closed that day contributes 0). **All strategies** = the average over the strategies.
//! Returns are summed, not compounded.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::data::{MarketData, DAY_NS};
use crate::engine::{ExecConfig, RunStats};
use crate::harness::{detailed, TradeRecord};
use crate::local_quant::translate::PyStrategy;
use crate::local_quant::{BASE_CAPITAL, CAPITAL_PER_NOTIONAL};
use crate::markets::{self, Market, MarketFile};
use crate::numeric::sharpe;
use crate::settings::Settings;
use crate::strategy::Strategy;

/// One strategy on one market.
pub struct Cell {
    /// return per trading day, aligned with `MarketResult::days`
    pub returns: Vec<f64>,
    pub stats: RunStats,
    pub trades: Vec<TradeRecord>,
}

pub struct MarketResult {
    pub symbol: String,
    pub description: String,
    pub cost: f64,
    /// timestamps of all daily bars (for trade dates)
    pub bar_ts: Vec<i64>,
    /// days (midnight, ns) on which trading was allowed
    pub days: Vec<i64>,
    pub has_minute: bool,
    /// in the order of the strategies
    pub cells: Vec<Cell>,
    /// always long one contract, no costs
    pub hold: Vec<f64>,
}

pub struct Results {
    pub markets: Vec<MarketResult>,
    /// (symbol, reason) of the markets that were not traded
    pub skipped: Vec<(String, String)>,
    /// true when a file could not be read (as opposed to a market left out by a rule)
    pub errors: bool,
    pub days: Vec<i64>,
    /// per strategy: portfolio return per day of `days`
    pub strategies: Vec<Vec<f64>>,
    pub combined: Vec<f64>,
    pub hold: Vec<f64>,
}

pub fn exec_config(m: &Market) -> ExecConfig {
    ExecConfig { cost_per_contract: m.cost, ignore_first_bars: m.start, ..ExecConfig::default() }
}

/// Capital set aside for a market on bar `i` (>= 1), from the previous close.
pub fn market_capital(d: &MarketData, i: usize) -> f64 {
    BASE_CAPITAL.max(CAPITAL_PER_NOTIONAL * d.daily.close[i - 1] * d.bpv)
}

pub fn run_market(m: &Market, strategies: &[(PyStrategy, Vec<f64>)]) -> Result<MarketResult, String> {
    let d = &m.data;
    let (n, close) = (d.n(), &d.daily.close);
    let cap: Vec<f64> = (m.start..n).map(|i| market_capital(d, i)).collect();
    let cfg = exec_config(m);
    let mut cells = Vec::with_capacity(strategies.len());
    for (s, values) in strategies {
        let p = s.from_values(values).map_err(|e| format!("{}: {}", Strategy::name(s), e))?;
        let run = detailed(s, d, &p, &cfg);
        let returns = (m.start..n).zip(&cap).map(|(i, c)| run.bars[i].bar_pnl / c).collect();
        cells.push(Cell { returns, stats: run.stats, trades: run.trades });
    }
    Ok(MarketResult {
        symbol: m.symbol.clone(),
        description: m.description.clone(),
        cost: m.cost,
        days: d.daily.ts[m.start..].iter().map(|t| t.div_euclid(DAY_NS) * DAY_NS).collect(),
        has_minute: d.has_minute(),
        hold: (m.start..n).zip(&cap).map(|(i, c)| (close[i] - close[i - 1]) * d.bpv / c).collect(),
        bar_ts: d.daily.ts.clone(),
        cells,
    })
}

/// Runs everything. Markets are processed in parallel, a few at a time (the 1-minute files are large).
pub fn run_all(files: &[MarketFile], strategies: &[(PyStrategy, Vec<f64>)], s: &Settings, progress: impl Fn(&str) + Sync) -> Result<Results, String> {
    let next = AtomicUsize::new(0);
    type Outcome = Result<Result<MarketResult, String>, String>;
    let done: Mutex<Vec<(usize, Outcome)>> = Mutex::new(Vec::new());
    std::thread::scope(|sc| {
        for _ in 0..s.threads.min(4).min(files.len()) {
            sc.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some(f) = files.get(k) else { return };
                let r: Outcome = markets::load(f, s, true).and_then(|m| match m {
                    Ok(m) => run_market(&m, strategies).map(Ok),
                    Err(why) => Ok(Err(why)),
                });
                progress(&f.symbol);
                done.lock().unwrap().push((k, r));
            });
        }
    });
    let mut done = done.into_inner().unwrap();
    done.sort_by_key(|x| x.0);
    let (mut ok, mut skipped, mut errors) = (Vec::new(), Vec::new(), false);
    for (k, r) in done {
        match r {
            Ok(Ok(m)) => ok.push(m),
            Ok(Err(why)) => skipped.push((files[k].symbol.clone(), why)),
            Err(e) => {
                errors = true;
                skipped.push((files[k].symbol.clone(), format!("ERROR: {}", e)));
            }
        }
    }
    if ok.is_empty() {
        let why: Vec<String> = skipped.iter().map(|(m, w)| format!("  {}: {}", m, w)).collect();
        return Err(format!("no market could be traded:\n{}", why.join("\n")));
    }
    let days: Vec<i64> = ok.iter().flat_map(|m| m.days.iter().copied()).collect::<BTreeSet<_>>().into_iter().collect();
    let strat: Vec<Vec<f64>> = (0..strategies.len()).map(|k| average(&days, &ok, |m| &m.cells[k].returns)).collect();
    let combined = (0..days.len()).map(|i| strat.iter().map(|v| v[i]).sum::<f64>() / strat.len() as f64).collect();
    let hold = average(&days, &ok, |m| &m.hold);
    Ok(Results { markets: ok, skipped, errors, days, strategies: strat, combined, hold })
}

/// Average of a per-market series over the markets that are alive (first day <= day <= last day).
fn average<'a>(days: &[i64], ms: &'a [MarketResult], pick: impl Fn(&'a MarketResult) -> &'a Vec<f64>) -> Vec<f64> {
    let (mut sum, mut alive) = (vec![0.0; days.len()], vec![0.0; days.len()]);
    for m in ms {
        let at = |d: i64| days.binary_search(&d).expect("every market day is in the calendar");
        for (d, r) in m.days.iter().zip(pick(m)) {
            sum[at(*d)] += r;
        }
        for a in &mut alive[at(m.days[0])..=at(*m.days.last().unwrap())] {
            *a += 1.0;
        }
    }
    sum.iter().zip(&alive).map(|(s, a)| if *a > 0.0 { s / a } else { 0.0 }).collect()
}

/// Figures of a daily return series.
#[derive(Clone, Copy, Debug)]
pub struct Perf {
    pub sharpe: f64,
    /// average return per year, fraction of capital
    pub annual: f64,
    pub volatility: f64,
    /// largest fall of the summed returns from their peak (fraction of capital)
    pub drawdown: f64,
}

pub fn perf(r: &[f64]) -> Perf {
    if r.is_empty() {
        return Perf { sharpe: 0.0, annual: 0.0, volatility: 0.0, drawdown: 0.0 };
    }
    let mean = r.iter().sum::<f64>() / r.len() as f64;
    let var = r.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / r.len() as f64;
    let (mut eq, mut peak, mut dd) = (0.0f64, 0.0f64, 0.0f64);
    for x in r {
        eq += x;
        peak = peak.max(eq);
        dd = dd.max(peak - eq);
    }
    Perf { sharpe: sharpe(r, &mut Vec::new()), annual: mean * 252.0, volatility: (var * 252.0).sqrt(), drawdown: dd }
}

/// The report's sub-periods as (label, index range into `days`); empty ones are dropped.
pub fn periods(days: &[i64], split: &[i64]) -> Vec<(String, std::ops::Range<usize>)> {
    let iso = crate::time::iso_date;
    let mut cuts = vec![0];
    cuts.extend(split.iter().map(|&t| days.partition_point(|&d| d <= t)));
    cuts.push(days.len());
    cuts.windows(2).filter(|w| w[1] > w[0]).map(|w| (format!("{} to {}", &iso(days[w[0]])[..7], &iso(days[w[1] - 1])[..7]), w[0]..w[1])).collect()
}
