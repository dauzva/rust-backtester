//! CSV files and the HTML report of a run.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use crate::harness::TradeRecord;
use crate::portfolio::{perf, periods, Results};
use crate::time::iso_date;

/// `results/<kind>_001`, `_002`, ... : the first number not taken (never overwrites an earlier run).
pub fn new_folder(results: &Path, kind: &str) -> Result<PathBuf, String> {
    let last = std::fs::read_dir(results)
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok()?.file_name().to_string_lossy().strip_prefix(&format!("{}_", kind))?.parse::<u32>().ok())
        .max()
        .unwrap_or(0);
    let p = results.join(format!("{}_{:03}", kind, last + 1));
    std::fs::create_dir_all(&p).map_err(|e| format!("cannot create {}: {}", p.display(), e))?;
    Ok(p)
}

pub fn write(path: &Path, text: &str) -> Result<(), String> {
    std::fs::write(path, text).map_err(|e| format!("cannot write {}: {}", path.display(), e))
}

/// A CSV field: quoted when it needs to be.
fn field(s: &str) -> String {
    if s.contains([',', '"', '\n']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// A JSON string, safe inside a <script> element.
fn js(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '<' => o.push_str("\\u003c"),
            c if (c as u32) < 32 => {
                let _ = write!(o, "\\u{:04x}", c as u32);
            }
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn nums(v: impl IntoIterator<Item = f64>, digits: usize) -> String {
    let s: Vec<String> = v.into_iter().map(|x| if x.is_finite() { format!("{:.*}", digits, x) } else { "null".into() }).collect();
    format!("[{}]", s.join(","))
}

pub struct Trading {
    pub trades: usize,
    pub win_rate: f64,
    pub avg_bars: f64,
}

/// Counts over closed trades.
pub fn trading<'a>(t: impl Iterator<Item = &'a TradeRecord>) -> Trading {
    let (mut n, mut wins, mut bars) = (0usize, 0usize, 0usize);
    for x in t {
        if let Some(e) = x.exit_bar {
            n += 1;
            wins += (x.pnl > 0.0) as usize;
            bars += e - x.entry_bar;
        }
    }
    let d = n.max(1) as f64;
    Trading { trades: n, win_rate: wins as f64 / d, avg_bars: bars as f64 / d }
}

/// Everything the report shows per line of its summary table.
pub struct Row {
    pub name: String,
    pub all: crate::portfolio::Perf,
    /// Sharpe per sub-period
    pub by_period: Vec<f64>,
    pub trading: Option<Trading>,
    /// share of markets with a positive Sharpe
    pub markets_up: Option<f64>,
}

pub fn summary(r: &Results, names: &[String], split: &[i64]) -> (Vec<String>, Vec<Row>) {
    let ps = periods(&r.days, split);
    let row = |name: &str, v: &[f64], trading, markets_up| Row { name: name.to_string(), all: perf(v), by_period: ps.iter().map(|(_, g)| perf(&v[g.clone()]).sharpe).collect(), trading, markets_up };
    let mut rows = Vec::new();
    for (k, n) in names.iter().enumerate() {
        let up = r.markets.iter().filter(|m| perf(&m.cells[k].returns).sharpe > 0.0).count() as f64 / r.markets.len() as f64;
        rows.push(row(n, &r.strategies[k], Some(trading(r.markets.iter().flat_map(|m| &m.cells[k].trades))), Some(up)));
    }
    rows.push(row("ALL STRATEGIES", &r.combined, None, None));
    rows.push(row("buy and hold", &r.hold, None, None));
    (ps.into_iter().map(|p| p.0).collect(), rows)
}

pub fn console_table(periods: &[String], rows: &[&Row]) -> String {
    let w = rows.iter().map(|r| r.name.len()).max().unwrap_or(10);
    let mut s = format!("{:<w$}  {:>6}", "", "Sharpe");
    for p in periods {
        let _ = write!(s, "  {:>18}", p);
    }
    let _ = writeln!(s, "  {:>8}  {:>8}  {:>7}  {:>5}  {:>10}", "per year", "drawdown", "trades", "wins", "markets up");
    for r in rows {
        let _ = write!(s, "{:<w$}  {:>6.2}", r.name, r.all.sharpe);
        for x in &r.by_period {
            let _ = write!(s, "  {:>18.2}", x);
        }
        let _ = write!(s, "  {:>7.2}%  {:>7.2}%", 100.0 * r.all.annual, 100.0 * r.all.drawdown);
        match (&r.trading, r.markets_up) {
            (Some(t), Some(u)) => {
                let _ = writeln!(s, "  {:>7}  {:>4.0}%  {:>9.0}%", t.trades, 100.0 * t.win_rate, 100.0 * u);
            }
            _ => s.push('\n'),
        }
    }
    s
}

pub fn write_csvs(dir: &Path, r: &Results, names: &[String], periods: &[String], rows: &[Row]) -> Result<(), String> {
    let mut s = String::from("strategy,sharpe");
    for p in periods {
        let _ = write!(s, ",sharpe {}", p);
    }
    s.push_str(",annual_return_pct,annual_volatility_pct,max_drawdown_pct,trades,win_rate_pct,avg_days_held,markets_up_pct\n");
    for x in rows {
        let _ = write!(s, "{},{:.4}", field(&x.name), x.all.sharpe);
        for v in &x.by_period {
            let _ = write!(s, ",{:.4}", v);
        }
        let _ = write!(s, ",{:.4},{:.4},{:.4}", 100.0 * x.all.annual, 100.0 * x.all.volatility, 100.0 * x.all.drawdown);
        match (&x.trading, x.markets_up) {
            (Some(t), Some(u)) => {
                let _ = writeln!(s, ",{},{:.2},{:.2},{:.1}", t.trades, 100.0 * t.win_rate, t.avg_bars, 100.0 * u);
            }
            _ => s.push_str(",,,,\n"),
        }
    }
    write(&dir.join("summary.csv"), &s)?;

    let mut s = String::from("strategy,market,description,first_day,last_day,sharpe,annual_return_pct,max_drawdown_pct,trades,win_rate_pct,total_pnl,max_drawdown,costs_paid,cost_per_fill,both_levels_days,decided_by_minute_bars\n");
    for (k, n) in names.iter().enumerate() {
        for m in &r.markets {
            let c = &m.cells[k];
            let (p, t) = (perf(&c.returns), trading(c.trades.iter()));
            let _ = writeln!(
                s,
                "{},{},{},{},{},{:.4},{:.4},{:.4},{},{:.2},{:.2},{:.2},{:.2},{},{},{}",
                field(n), m.symbol, field(&m.description), iso_date(m.days[0]), iso_date(*m.days.last().unwrap()), p.sharpe, 100.0 * p.annual, 100.0 * p.drawdown,
                t.trades, 100.0 * t.win_rate, c.stats.total_pnl, c.stats.max_drawdown, c.stats.commission, m.cost, c.stats.ambiguous_bars, c.stats.resolved_by_minute
            );
        }
    }
    write(&dir.join("by_market.csv"), &s)?;

    let mut s = String::from("date");
    for n in names {
        let _ = write!(s, ",{}", field(n));
    }
    s.push_str(",ALL STRATEGIES,buy and hold\n");
    for (i, d) in r.days.iter().enumerate() {
        s.push_str(&iso_date(*d));
        for v in r.strategies.iter().chain([&r.combined, &r.hold]) {
            let _ = write!(s, ",{:.8}", v[i]);
        }
        s.push('\n');
    }
    write(&dir.join("daily_returns.csv"), &s)?;

    let mut s = String::from("strategy,market,side,contracts,entry_date,entry_price,exit_date,exit_price,exit_reason,pnl,costs\n");
    for (k, n) in names.iter().enumerate() {
        for m in &r.markets {
            for t in &m.cells[k].trades {
                let _ = writeln!(
                    s,
                    "{},{},{},{},{},{},{},{},{},{:.2},{:.2}",
                    field(n), m.symbol, if t.side > 0 { "long" } else { "short" }, t.qty, iso_date(m.bar_ts[t.entry_bar]), t.entry_price,
                    t.exit_bar.map(|b| iso_date(m.bar_ts[b])).unwrap_or_default(), t.exit_price, t.exit_reason.map(|x| x.name()).unwrap_or("STILL_OPEN"), t.pnl, t.commission
                );
            }
        }
    }
    write(&dir.join("trades.csv"), &s)
}

pub struct Info<'a> {
    pub names: &'a [String],
    pub descriptions: &'a [String],
    pub params: &'a [String],
    pub notes: &'a [String],
}

/// The self-contained HTML report (template: report.html).
pub fn write_report(path: &Path, r: &Results, info: &Info, periods: &[String], rows: &[Row]) -> Result<(), String> {
    // curves at month ends
    let month = |d: i64| iso_date(d)[..7].to_string();
    let ends: Vec<usize> = (0..r.days.len()).filter(|&i| i + 1 == r.days.len() || month(r.days[i]) != month(r.days[i + 1])).collect();
    let curve = |v: &[f64]| {
        let mut c = 0.0;
        let cum: Vec<f64> = v.iter().map(|x| { c += x; 100.0 * c }).collect();
        nums(ends.iter().map(|&i| cum[i]), 3)
    };
    let years: Vec<String> = { let mut y: Vec<String> = r.days.iter().map(|&d| iso_date(d)[..4].to_string()).collect(); y.dedup(); y };
    let yearly = |v: &[f64]| {
        let mut out = vec![0.0; years.len()];
        let mut k = 0;
        for (i, &d) in r.days.iter().enumerate() {
            while iso_date(d)[..4] != years[k] { k += 1; }
            out[k] += 100.0 * v[i];
        }
        nums(out, 6)
    };
    let strs = |v: &[String]| format!("[{}]", v.iter().map(|s| js(s)).collect::<Vec<_>>().join(","));
    let series: Vec<&Vec<f64>> = r.strategies.iter().chain([&r.combined, &r.hold]).collect();
    let mut d = String::from("{");
    let _ = write!(d, "\"names\":{},\"desc\":{},\"params\":{},\"notes\":{},\"periods\":{},", strs(info.names), strs(info.descriptions), strs(info.params), strs(info.notes), strs(periods));
    let _ = write!(d, "\"first\":{},\"last\":{},", js(&iso_date(r.days[0])), js(&iso_date(*r.days.last().unwrap())));
    let _ = write!(d, "\"months\":{},", strs(&ends.iter().map(|&i| month(r.days[i])).collect::<Vec<_>>()));
    let _ = write!(d, "\"curves\":[{}],", series.iter().map(|v| curve(v)).collect::<Vec<_>>().join(","));
    let _ = write!(d, "\"years\":{},\"yearly\":[{}],", strs(&years), series.iter().map(|v| yearly(v)).collect::<Vec<_>>().join(","));
    let row = |x: &Row| {
        let t = x.trading.as_ref();
        format!(
            "{{\"name\":{},\"sharpe\":{},\"v\":{}}}",
            js(&x.name), nums(std::iter::once(x.all.sharpe).chain(x.by_period.iter().copied()), 6),
            nums([100.0 * x.all.annual, 100.0 * x.all.volatility, 100.0 * x.all.drawdown, t.map_or(f64::NAN, |t| t.trades as f64), t.map_or(f64::NAN, |t| 100.0 * t.win_rate), t.map_or(f64::NAN, |t| t.avg_bars), x.markets_up.map_or(f64::NAN, |u| 100.0 * u)], 6)
        )
    };
    let _ = write!(d, "\"rows\":[{}],", rows.iter().map(row).collect::<Vec<_>>().join(","));
    let mk: Vec<String> = r.markets.iter().map(|m| format!("{{\"s\":{},\"d\":{},\"v\":{}}}", js(&m.symbol), js(&m.description), nums(m.cells.iter().map(|c| perf(&c.returns).sharpe).chain([perf(&m.hold).sharpe]), 6))).collect();
    let _ = write!(d, "\"markets\":[{}],", mk.join(","));
    let sk: Vec<String> = r.skipped.iter().map(|(m, w)| format!("[{},{}]", js(m), js(w))).collect();
    let _ = write!(d, "\"skipped\":[{}]}}", sk.join(","));
    write(path, &include_str!("report.html").replace("/*CSS*/", include_str!("report.css")).replace("/*DATA*/null", &d))
}

/// Everything the sweep report shows. Per parameter set `k` (in grid order): `values[k]`, `sharpe[k]` (one per
/// period, empty without split dates), `all[k]`, `up[k]`, `trades[k]`.
pub struct SweepReport<'a> {
    pub strategy: &'a str,
    pub description: &'a str,
    pub names: &'a [&'a str],
    /// the grid as written, for example "n=5|10; z=1|1.5"
    pub grid: String,
    /// index of the default parameters in the grid, if they are in it
    pub default: Option<usize>,
    pub default_text: String,
    /// label of each period ("2003-01 to 2016-12"), and the first month of each test period
    pub periods: Vec<String>,
    pub starts: Vec<String>,
    pub values: Vec<Vec<f64>>,
    pub sharpe: Vec<Vec<f64>>,
    pub all: Vec<f64>,
    pub up: Vec<u32>,
    pub trades: Vec<u64>,
    pub markets: Vec<String>,
    pub skipped: Vec<(String, String)>,
    pub first: String,
    pub last: String,
    /// month labels, cumulative return in % at each month's end per chosen set, and the average of all sets
    pub months: Vec<String>,
    pub curves: Vec<(usize, Vec<f64>)>,
    pub grid_curve: Vec<f64>,
    pub notes: Vec<String>,
}

/// The self-contained HTML report of a sweep (template: sweep.html).
pub fn write_sweep_report(path: &Path, r: &SweepReport) -> Result<(), String> {
    let strs = |v: &[String]| format!("[{}]", v.iter().map(|s| js(s)).collect::<Vec<_>>().join(","));
    // parameter values as written (0.455, 3), not rounded
    let exact = |v: &[f64]| format!("[{}]", v.iter().map(|x| if x.is_finite() { x.to_string() } else { "null".into() }).collect::<Vec<_>>().join(","));
    let rows = |v: &[Vec<f64>], d: usize| format!("[{}]", v.iter().map(|x| nums(x.iter().copied(), d)).collect::<Vec<_>>().join(","));
    let mut d = String::from("{");
    let _ = write!(d, "\"strategy\":{},\"description\":{},\"names\":{},\"grid\":{},", js(r.strategy), js(r.description), strs(&r.names.iter().map(|s| s.to_string()).collect::<Vec<_>>()), js(&r.grid));
    let _ = write!(d, "\"default\":{},\"default_text\":{},", r.default.map_or(-1, |k| k as i64), js(&r.default_text));
    let _ = write!(d, "\"periods\":{},\"starts\":{},", strs(&r.periods), strs(&r.starts));
    let _ = write!(d, "\"values\":[{}],", r.values.iter().map(|v| exact(v)).collect::<Vec<_>>().join(","));
    let _ = write!(d, "\"sharpe\":{},\"all\":{},", rows(&r.sharpe, 5), nums(r.all.iter().copied(), 5));
    let _ = write!(d, "\"up\":[{}],\"trades\":[{}],", r.up.iter().map(u32::to_string).collect::<Vec<_>>().join(","), r.trades.iter().map(u64::to_string).collect::<Vec<_>>().join(","));
    let _ = write!(d, "\"markets\":{},\"first\":{},\"last\":{},", strs(&r.markets), js(&r.first), js(&r.last));
    let sk: Vec<String> = r.skipped.iter().map(|(m, w)| format!("[{},{}]", js(m), js(w))).collect();
    let _ = write!(d, "\"skipped\":[{}],\"notes\":{},", sk.join(","), strs(&r.notes));
    let _ = write!(d, "\"months\":{},", strs(&r.months));
    let cv: Vec<String> = r.curves.iter().map(|(k, v)| format!("{{\"k\":{},\"v\":{}}}", k, nums(v.iter().copied(), 3))).collect();
    let _ = write!(d, "\"curves\":[{}],\"grid_curve\":{}}}", cv.join(","), nums(r.grid_curve.iter().copied(), 3));
    write(path, &include_str!("sweep.html").replace("/*CSS*/", include_str!("report.css")).replace("/*DATA*/null", &d))
}
