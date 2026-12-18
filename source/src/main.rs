//! `backtest`: runs the strategies of the `strategies` folder on the markets of the data folder.

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use backtest::harness::{build_grid, parse_grid, parse_params, sweep};
use backtest::local_quant::translate::{translate_dir, PyStrategy};
use backtest::markets::{self, MarketFile};
use backtest::numeric::sharpe;
use backtest::output;
use backtest::portfolio::{exec_config, market_capital, run_all};
use backtest::settings::{parse_args, Settings};
use backtest::strategy::Strategy;
use backtest::time::iso_date;

const HELP: &str = "\
backtest - runs the strategies in the strategies folder on real daily futures data

  backtest run       every strategy on every market; writes a report to results\\run_NNN
  backtest sweep     one strategy, many parameter values; writes a report to results\\sweep_NNN
  backtest list      the strategies, their parameters and grids
  backtest markets   the markets, their dates and costs, and which are left out and why

Options (they override settings.ini for one run; settings.ini explains each of them)
  --strategy NAME[,NAME]     part of a name is enough if only one strategy matches
  --market SYM[,SYM]         with or without the @
  --from DATE  --to DATE     YYYY-MM-DD, both included
  --minute-bars yes|no       use 1-minute bars on days where stop and target were both hit
  --cost-multiplier X        0 = no costs, 2 = twice the costs
  --warmup-bars N   --split DATE,DATE   --threads N
  --data DIR   --strategies DIR   --costs FILE   --results DIR   --settings FILE

run only
  --params \"n=15,z=1.2\"      change parameters of the one strategy chosen with --strategy
  --open yes                 open the report when done (run and sweep)
sweep only
  --grid \"n=5:20:5;z=1|1.5\"  values to try (start:end:step, or a list with |); the others keep their default
                             without --grid: the whole grid written in the strategy file
                             ranks on the first period of split (train) and shows the later ones (test)

Examples
  backtest run --strategy mon_fri --from 2017-01-01
  backtest sweep --strategy mon_fri --split 2012-12-31,2018-12-31
  backtest sweep --strategy high_atr --market ES,GC --grid \"n=5:20:5\"
";

type Options = BTreeMap<String, String>;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match command(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("\nerror: {}", e);
            ExitCode::FAILURE
        }
    }
}

fn command(args: &[String]) -> Result<(), String> {
    let name = args.first().map(String::as_str).unwrap_or("help");
    if matches!(name, "help" | "-h" | "--help" | "/?") || args.iter().any(|a| a == "--help" || a == "-h") {
        print!("{}", HELP);
        return Ok(());
    }
    let extra: &[&str] = match name {
        "run" => &["settings", "params", "open"],
        "sweep" => &["settings", "grid", "open"],
        "list" | "markets" => &["settings"],
        _ => return Err(format!("unknown command '{}' (run, sweep, list, markets, help)", name)),
    };
    let mut o = parse_args(&args[1..], extra)?;
    let special: Options = extra.iter().filter_map(|k| o.remove_entry(*k)).collect();
    let s = Settings::load(&settings_file(special.get("settings"))?, &o)?;
    match name {
        "run" => run(&s, &special),
        "sweep" => sweep_command(&s, &special),
        "list" => list(&s),
        _ => list_markets(&s),
    }
}

/// `--settings FILE`, else settings.ini next to the program, else in the current folder.
fn settings_file(given: Option<&String>) -> Result<PathBuf, String> {
    if let Some(p) = given {
        return Ok(PathBuf::from(p));
    }
    let near = std::env::current_exe().ok().and_then(|p| Some(p.parent()?.join("settings.ini")));
    [near, Some(PathBuf::from("settings.ini"))].into_iter().flatten().find(|p| p.exists()).ok_or_else(|| "settings.ini not found next to backtest.exe or in the current folder".into())
}

/// The strategies selected in the settings. Files that cannot be used are reported, not ignored silently.
fn strategies(s: &Settings) -> Result<Vec<PyStrategy>, String> {
    let (mut all, mut errors) = translate_dir(&s.strategies)?;
    all.retain(|x| defaults(x).map_err(|e| errors.push(e)).is_ok());
    for e in &errors {
        eprintln!("WARNING, strategy file left out: {}", e);
    }
    if all.is_empty() {
        return Err(format!("no usable strategy file (*.py) in {}", s.strategies.display()));
    }
    if s.run.is_empty() {
        return Ok(all);
    }
    let names: Vec<&str> = all.iter().map(Strategy::name).collect();
    let mut keep: Vec<&str> = Vec::new();
    for want in &s.run {
        let w = want.to_ascii_lowercase();
        let w = w.strip_prefix("strat_gen_").unwrap_or(&w).trim_end_matches(".py");
        // the exact name, else names that start with it, else names that contain it
        let matching = |test: fn(&str, &str) -> bool| names.iter().copied().filter(|n| test(&n.to_ascii_lowercase(), w)).collect::<Vec<_>>();
        let hits = [matching(|n, w| n == w), matching(|n, w| n.starts_with(w)), matching(|n, w| n.contains(w))].into_iter().find(|h| !h.is_empty()).unwrap_or_default();
        match hits[..] {
            [one] => keep.push(one),
            [] => return Err(format!("no strategy matches '{}'. Strategies:\n  {}", want, names.join("\n  "))),
            _ => return Err(format!("'{}' matches more than one strategy:\n  {}", want, hits.join("\n  "))),
        }
    }
    all.retain(|x| keep.contains(&Strategy::name(x)));
    Ok(all)
}

/// `name=value, ...` of a parameter list.
fn show_params(s: &PyStrategy, v: &[f64]) -> String {
    s.param_names().iter().zip(v).map(|(n, x)| format!("{}={}", n, x)).collect::<Vec<_>>().join(", ")
}

/// Default parameters, checked against the file's own `validate`.
fn defaults(s: &PyStrategy) -> Result<Vec<f64>, String> {
    let v = s.to_values(&s.default_params());
    s.from_values(&v).map_err(|e| format!("{}: not usable with its default parameters: {}", Strategy::name(s), e))?;
    Ok(v)
}

/// "1 market", "45 markets"
fn count(n: usize, one: &str, many: &str) -> String {
    format!("{} {}", n, if n == 1 { one } else { many })
}

/// `--open yes|no`
fn open_flag(special: &Options) -> Result<bool, String> {
    match special.get("open").map(String::as_str) {
        None | Some("no") => Ok(false),
        Some("yes") => Ok(true),
        Some(v) => Err(format!("--open: expected yes or no, got '{}'", v)),
    }
}

/// Opens a report with the default browser (`start` with an empty title).
fn open_file(p: &std::path::Path) {
    let _ = std::process::Command::new("cmd").args(["/C", "start", ""]).arg(p).status();
}

fn run(s: &Settings, special: &Options) -> Result<(), String> {
    let t0 = Instant::now();
    let open = open_flag(special)?;
    let list = strategies(s)?;
    let mut chosen: Vec<(PyStrategy, Vec<f64>)> = Vec::new();
    if special.contains_key("params") && list.len() != 1 {
        return Err("--params needs one strategy: add --strategy NAME".into());
    }
    for x in list {
        let mut v = defaults(&x)?;
        if let Some(t) = special.get("params") {
            v = parse_params(t, x.param_names(), &v)?;
            x.from_values(&v).map_err(|e| format!("--params: {}", e))?;
        }
        chosen.push((x, v));
    }
    let files = markets::find(s)?;
    eprintln!("{} on {}", count(chosen.len(), "strategy", "strategies"), count(files.len(), "market", "markets"));
    let finished = AtomicUsize::new(0);
    let r = run_all(&files, &chosen, s, |_| {
        eprint!("\r  {} of {} done", finished.fetch_add(1, Ordering::Relaxed) + 1, files.len());
        let _ = std::io::stderr().flush();
    })?;
    eprintln!("   ({:.1} s)\n", t0.elapsed().as_secs_f64());

    let names: Vec<String> = chosen.iter().map(|(x, _)| Strategy::name(x).to_string()).collect();
    let (periods, rows) = output::summary(&r, &names, &s.split);
    let shown: Vec<&output::Row> = rows.iter().enumerate().filter(|(i, _)| names.len() > 1 || *i != 1).map(|x| x.1).collect();
    print!("{}", output::console_table(&periods, &shown));
    println!("\n{} traded, {} to {}.", count(r.markets.len(), "market", "markets"), iso_date(r.days[0]), iso_date(*r.days.last().unwrap()));
    let without: Vec<&str> = r.markets.iter().filter(|m| !m.has_minute).map(|m| m.symbol.as_str()).collect();
    let mut notes = vec![
        format!("Costs: costs.csv x {}, charged on every entry and exit.", s.cost_multiplier),
        format!("The first {} daily bars of every market are used only to warm up the indicators.", s.warmup_bars),
    ];
    if !without.is_empty() {
        let w = format!("No 1-minute bars used for {}: when stop and target were both hit on the same day, the order is assumed from the daily bar.", if without.len() == r.markets.len() { "any market".to_string() } else { without.join(", ") });
        println!("{}", w);
        notes.push(w);
    }
    if !r.skipped.is_empty() {
        println!("\nLeft out:");
        for (m, why) in &r.skipped {
            println!("  {:<14} {}", m, why);
        }
    }
    let dir = output::new_folder(&s.results, "run")?;
    output::write_csvs(&dir, &r, &names, &periods, &rows)?;
    let descriptions: Vec<String> = chosen.iter().map(|(x, _)| x.description().to_string()).collect();
    let params: Vec<String> = chosen.iter().map(|(x, v)| show_params(x, v)).collect();
    let report = dir.join("report.html");
    output::write_report(&report, &r, &output::Info { names: &names, descriptions: &descriptions, params: &params, notes: &notes }, &periods, &rows)?;
    println!("\nReport: {}", report.display());
    if open {
        open_file(&report);
    }
    if r.errors {
        return Err("some data files could not be read (see 'Left out' above); the results cover the other markets".into());
    }
    Ok(())
}

/// What a sweep keeps of one run on one market.
#[derive(Clone, Default)]
struct Score {
    sharpe: f64,
    trades: u32,
    pnl: f64,
    drawdown: f64,
    /// Sharpe ratio in each period of `split` (NaN where this market has no days)
    periods: Vec<f64>,
    /// sum of the daily returns in each month of this market, for the report's chart
    monthly: Vec<f64>,
}

fn sweep_command(s: &Settings, special: &Options) -> Result<(), String> {
    let open = open_flag(special)?;
    let list = strategies(s)?;
    let [x] = &list[..] else {
        return Err("sweep needs one strategy: add --strategy NAME (backtest list shows them)".into());
    };
    let default = defaults(x)?;
    let mut axes = x.default_grid();
    if let Some(t) = special.get("grid") {
        let given = parse_grid(t, x.param_names())?;
        for (a, v) in axes.iter_mut().zip(&default) {
            a.values = given.iter().find(|g| g.name == a.name).map(|g| g.values.clone()).unwrap_or_else(|| vec![*v]);
        }
    }
    let (grid, rejected) = build_grid(x, &axes);
    if grid.is_empty() {
        return Err("no valid parameter set in the grid".into());
    }
    let files = markets::find(s)?;
    eprintln!("{}: {} on {}", Strategy::name(x), count(grid.len(), "parameter set", "parameter sets"), count(files.len(), "market", "markets"));
    if rejected > 0 {
        eprintln!("  ({} more rejected by the strategy's own validate)", rejected);
    }
    let t0 = Instant::now();
    // (sum of the Sharpe ratios, markets with a positive one, trades) per parameter set, over all dates
    let mut total = vec![(0.0f64, 0u32, 0u64); grid.len()];
    // the periods of `split`: (sum of the Sharpe ratios, markets with days there) per parameter set and period
    let nper = s.split.len() + 1;
    let mut per = vec![vec![(0.0f64, 0u32); nper]; grid.len()];
    // first and last day of each period over all markets, for the labels
    let mut span = vec![(i64::MAX, i64::MIN); nper];
    // for the report's chart: per parameter set the sum of all markets' returns per month (columns in the order
    // first seen, `col_of` gives the month of each), and each market's first and last day
    let mut col_of: BTreeMap<String, usize> = BTreeMap::new();
    let mut msum: Vec<Vec<f64>> = vec![Vec::new(); grid.len()];
    let mut spans: Vec<(i64, i64)> = Vec::new();
    let mut alldays: std::collections::BTreeSet<i64> = Default::default();
    let mut skipped: Vec<(String, String)> = Vec::new();
    let mut last: Vec<Score> = Vec::new();
    let mut used: Vec<String> = Vec::new();
    for (k, f) in files.iter().enumerate() {
        let m = match markets::load(f, s, true)? {
            Ok(m) => m,
            Err(why) => {
                eprintln!("\r  left out: {:<14} {}", f.symbol, why);
                skipped.push((f.symbol.clone(), why));
                continue;
            }
        };
        let d = &m.data;
        // capital of every calendar day, as in `run`: the Sharpe ratio is that of the returns, as in by_market.csv
        let first = d.day_of_bar()[m.start] as usize;
        let mut cap = vec![f64::NAN; d.days().len()];
        for i in (m.start..d.n()).rev() {
            cap[d.day_of_bar()[i] as usize] = market_capital(d, i);
        }
        // where the split dates cut this market's days, as the report's periods do
        let days = &d.days()[first..];
        let mut cuts = vec![0];
        cuts.extend(s.split.iter().map(|&t| days.partition_point(|&x| x <= t)));
        cuts.push(days.len());
        // month of each day, numbered within this market
        let mut mkeys: Vec<String> = Vec::new();
        let mon: Vec<usize> = days
            .iter()
            .map(|&t| {
                let key = &iso_date(t)[..7];
                if mkeys.last().map(String::as_str) != Some(key) {
                    mkeys.push(key.to_string());
                }
                mkeys.len() - 1
            })
            .collect();
        let (scores, _) = sweep(x, d, &grid, &exec_config(&m), s.threads, |st, daily| {
            let r: Vec<f64> = daily[first..].iter().zip(&cap[first..]).map(|(p, c)| p / c).collect();
            let mut tmp = Vec::new();
            let periods = cuts.windows(2).map(|w| if w[1] > w[0] { sharpe(&r[w[0]..w[1]], &mut tmp) } else { f64::NAN }).collect();
            let mut monthly = vec![0.0; mkeys.len()];
            for (v, &j) in r.iter().zip(&mon) {
                monthly[j] += v;
            }
            Score { sharpe: sharpe(&r, &mut tmp), trades: st.trades, pnl: st.total_pnl, drawdown: st.max_drawdown, periods, monthly }
        });
        let gcol: Vec<usize> = mkeys.iter().map(|key| { let c = col_of.len(); *col_of.entry(key.clone()).or_insert(c) }).collect();
        for (q, x) in msum.iter_mut().zip(&scores) {
            q.resize(col_of.len(), 0.0);
            for (v, &c) in x.monthly.iter().zip(&gcol) {
                q[c] += v;
            }
        }
        if let (Some(&a), Some(&b)) = (days.first(), days.last()) {
            spans.push((a, b));
            alldays.extend(days.iter().copied());
        }
        for (t, x) in total.iter_mut().zip(&scores) {
            t.0 += x.sharpe;
            t.1 += (x.sharpe > 0.0) as u32;
            t.2 += x.trades as u64;
        }
        for (p, w) in cuts.windows(2).enumerate().filter(|(_, w)| w[1] > w[0]) {
            span[p] = (span[p].0.min(days[w[0]]), span[p].1.max(days[w[1] - 1]));
            for (q, x) in per.iter_mut().zip(&scores) {
                q[p].0 += x.periods[p];
                q[p].1 += 1;
            }
        }
        last = scores;
        used.push(m.symbol.clone());
        eprint!("\r  {} of {} done ({:.0} s)", k + 1, files.len(), t0.elapsed().as_secs_f64());
        let _ = std::io::stderr().flush();
    }
    eprintln!("\n");
    if used.is_empty() {
        return Err("no market could be traded".into());
    }
    let n = used.len() as f64;
    let all = |k: usize| total[k].0 / n;
    // Periods with data. With two or more, the first is the train period: the ranking uses only its dates, and the
    // others are test periods it never saw. With one (no split, or --from/--to inside one period) the ranking uses all dates.
    let active: Vec<usize> = (0..nper).filter(|&p| per[0][p].1 > 0).collect();
    let split = active.len() > 1;
    let mean = |k: usize, p: usize| per[k][p].0 / per[k][p].1 as f64;
    let key = |k: usize| if split { mean(k, active[0]) } else { all(k) };
    let mut order: Vec<usize> = (0..grid.len()).collect();
    order.sort_by(|&a, &b| key(b).total_cmp(&key(a)).then(a.cmp(&b)));
    let months = |p: usize| format!("{}_to_{}", &iso_date(span[p].0)[..7], &iso_date(span[p].1)[..7]);
    let name = |i: usize| if i == 0 { "train".to_string() } else { format!("test{}", i) };

    let single = used.len() == 1;
    let mut csv = x.param_names().join(",");
    if split {
        for (i, &p) in active.iter().enumerate() {
            csv += &format!(",{}_{}", name(i), months(p));
        }
    }
    csv += &format!(",mean_sharpe,markets_up,trades{}\n", if single { ",total_pnl,max_drawdown" } else { "" });
    for &k in &order {
        let v: Vec<String> = x.to_values(&grid[k]).iter().map(|v| v.to_string()).collect();
        csv += &v.join(",");
        if split {
            for &p in &active {
                csv += &format!(",{:.4}", mean(k, p));
            }
        }
        csv += &format!(",{:.4},{},{}", all(k), total[k].1, total[k].2);
        if single {
            csv += &format!(",{:.2},{:.2}", last[k].pnl, last[k].drawdown);
        }
        csv.push('\n');
    }
    let dir = output::new_folder(&s.results, "sweep")?;
    output::write(&dir.join("sweep.csv"), &csv)?;
    let line = |k: usize| {
        let mut l = String::new();
        if split {
            for &p in &active {
                l += &format!("{:>7.3} ", mean(k, p));
            }
        }
        l + &format!("{:>7.3}  {:>7}  {:>8}   {}", all(k), format!("{}/{}", total[k].1, used.len()), total[k].2, show_params(x, &x.to_values(&grid[k])))
    };
    if single {
        println!("Sharpe ratio on {} (the same figure as in by_market.csv of a run)\n", used[0]);
    } else {
        println!("Sharpe = average of the Sharpe ratios of the {} single markets (those in by_market.csv of a run).\nIt is lower than the Sharpe ratio of the portfolio that 'run' shows, because markets offset each other there.\n", used.len());
    }
    if split {
        println!("Ranked on the train period only. The test periods are later dates the ranking did not use (the split dates):");
        for (i, &p) in active.iter().enumerate() {
            println!("  {:<6} {}", name(i), months(p).replace('_', " "));
        }
        println!("'all' is every date together; 'mkts up' and 'trades' are for every date too.\n");
        let head: String = (0..active.len()).map(|i| format!("{:>7} ", name(i))).collect();
        println!("{}    all  mkts up    trades   parameters", head);
    } else {
        println!(" Sharpe  mkts up    trades   parameters");
    }
    for &k in order.iter().take(10) {
        println!("{}", line(k));
    }
    match order.iter().position(|&k| x.to_values(&grid[k]) == default) {
        Some(rank) => println!("\ndefault parameters: rank {} of {}\n{}", rank + 1, grid.len(), line(order[rank])),
        None => println!("\n(the default parameters are not in this grid)"),
    }
    let median = |f: &dyn Fn(usize) -> f64| {
        let mut v: Vec<f64> = (0..grid.len()).map(f).collect();
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let up = (0..grid.len()).filter(|&k| key(k) > 0.0).count();
    println!("\nWhole grid: median {:.3}, {:.0}% of the parameter sets above 0{}.", median(&key), 100.0 * up as f64 / grid.len() as f64, if split { " (train)" } else { "" });
    if split {
        let top = &order[..order.len().min(10)];
        for (i, &p) in active.iter().enumerate().skip(1) {
            let avg = top.iter().map(|&k| mean(k, p)).sum::<f64>() / top.len() as f64;
            println!("In {}: the {} best in train average {:.3}; the median of the whole grid is {:.3}.", name(i), top.len(), avg, median(&|k| mean(k, p)));
        }
        println!("If the best in train are no better than the median in test, the ranking found luck, not an edge.");
        println!("Test figures come from the same continuous run: a trade open at a split date counts its days on each side.");
    } else {
        println!("The best of {} tries looks better than it is. Judge it on dates that the sweep did not use (--to here, --from in run).", grid.len());
    }

    // the report: monthly portfolio return per set = sum over the markets / markets alive (on average in the month),
    // the way `run` averages the markets alive on each day
    let keys: Vec<&String> = col_of.keys().collect();
    let mut alive = vec![(0.0f64, 0.0f64); col_of.len()];
    for &day in &alldays {
        let a = &mut alive[col_of[&iso_date(day)[..7]]];
        a.0 += spans.iter().filter(|s| s.0 <= day && day <= s.1).count() as f64;
        a.1 += 1.0;
    }
    let curve = |k: usize| -> Vec<f64> {
        let mut c = 0.0;
        keys.iter().map(|key| { let j = col_of[*key]; c += msum[k][j] / (alive[j].0 / alive[j].1); 100.0 * c }).collect()
    };
    let default_k = (0..grid.len()).find(|&k| x.to_values(&grid[k]) == default);
    let mut chosen: Vec<usize> = if grid.len() <= 1000 { (0..grid.len()).collect() } else { order.iter().take(50).copied().chain(default_k).collect() };
    chosen.sort();
    chosen.dedup();
    let mut grid_curve = vec![0.0; keys.len()];
    for k in 0..grid.len() {
        for (g, v) in grid_curve.iter_mut().zip(curve(k)) {
            *g += v / grid.len() as f64;
        }
    }
    let label = |p: usize| format!("{} to {}", &iso_date(span[p].0)[..7], &iso_date(span[p].1)[..7]);
    let mut notes = vec![
        format!("Costs: costs.csv x {}, charged on every entry and exit.", s.cost_multiplier),
        format!("The first {} daily bars of every market are used only to warm up the indicators.", s.warmup_bars),
    ];
    if rejected > 0 {
        notes.push(format!("{} more parameter sets of the grid were rejected by the strategy's own validate.", rejected));
    }
    let names = x.param_names();
    let report = output::SweepReport {
        strategy: Strategy::name(x),
        description: x.description(),
        names,
        grid: axes.iter().map(|a| format!("{}={}", a.name, a.values.iter().map(f64::to_string).collect::<Vec<_>>().join("|"))).collect::<Vec<_>>().join("; "),
        default: default_k,
        default_text: show_params(x, &default),
        periods: if split { active.iter().map(|&p| label(p)).collect() } else { Vec::new() },
        starts: if split { active[1..].iter().map(|&p| iso_date(span[p].0)[..7].to_string()).collect() } else { Vec::new() },
        values: grid.iter().map(|p| x.to_values(p)).collect(),
        sharpe: (0..grid.len()).map(|k| if split { active.iter().map(|&p| mean(k, p)).collect() } else { Vec::new() }).collect(),
        all: (0..grid.len()).map(all).collect(),
        up: total.iter().map(|t| t.1).collect(),
        trades: total.iter().map(|t| t.2).collect(),
        markets: used.clone(),
        skipped,
        first: iso_date(spans.iter().map(|s| s.0).min().unwrap_or(0)),
        last: iso_date(spans.iter().map(|s| s.1).max().unwrap_or(0)),
        months: keys.iter().map(|k| k.to_string()).collect(),
        curves: chosen.into_iter().map(|k| (k, curve(k))).collect(),
        grid_curve,
        notes,
    };
    let html = dir.join("report.html");
    output::write_sweep_report(&html, &report)?;
    println!("\nAll results: {}", dir.join("sweep.csv").display());
    println!("Report: {}", html.display());
    if open {
        open_file(&html);
    }
    Ok(())
}

fn list(s: &Settings) -> Result<(), String> {
    for x in strategies(s)? {
        let f = &x.info.framework;
        let pct = |v: f64| if v > 0.0 { format!("{}%", (v * 1e4).round() / 1e2) } else { "none".into() };
        let (grid, _) = build_grid(&x, &x.default_grid());
        println!("{}\n  {}", Strategy::name(&x), x.description());
        println!("  stop {}, target {}, risk per trade {}", pct(f.stop_pct), pct(f.target_pct), pct(f.risk_per_trade));
        println!("  parameters: {}", show_params(&x, &defaults(&x)?));
        println!("  grid ({} sets): {}", grid.len(), x.default_grid().iter().map(|a| format!("{}={}", a.name, a.values.iter().map(f64::to_string).collect::<Vec<_>>().join("|"))).collect::<Vec<_>>().join("; "));
        if !x.program.unused.is_empty() {
            println!("  note: {} has no effect (the file never uses it for a signal)", x.program.unused.join(", "));
        }
        for w in x.program.warnings(&grid.iter().map(|p| x.to_values(p)).collect::<Vec<_>>()) {
            println!("  note: {}", w);
        }
        println!();
    }
    Ok(())
}

fn list_markets(s: &Settings) -> Result<(), String> {
    let files = markets::find(s)?;
    println!("{:<14} {:<34} {:<24} {:>10}  {:<6}  status", "symbol", "name", "trading period", "cost/fill", "1-min");
    let mut used = 0;
    let has = |f: &MarketFile| if f.minute.is_some() { "yes" } else { "no" };
    for f in &files {
        let cost = f.cost.map_or("-".to_string(), |c| format!("{:.2}", c));
        match markets::load(f, s, false) {
            Ok(Ok(m)) => {
                used += 1;
                let d = &m.data.daily.ts;
                println!("{:<14} {:<34} {} - {}  {:>10}  {:<6}  used", f.symbol, m.description, iso_date(d[m.start]), iso_date(d[d.len() - 1]), cost, has(f));
            }
            Ok(Err(why)) => println!("{:<14} {:<34} {:<24} {:>10}  {:<6}  LEFT OUT: {}", f.symbol, "", "", cost, has(f), why),
            Err(e) => println!("{:<14} {:<34} {:<24} {:>10}  {:<6}  ERROR: {}", f.symbol, "", "", cost, has(f), e),
        }
    }
    println!("\n{} of {} markets are used. Costs are per contract per fill, in the currency of the market.", used, files.len());
    Ok(())
}
