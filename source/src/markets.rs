//! Finds the data files of every market and loads them.
//!
//! Layout of the data folder: `1440min/A_OHLCV_<symbol>_minutes_1440_<session>.dat` (daily bars) and, optionally,
//! `1min/A_OHLCV_<symbol>_minutes_1_<session>.dat` (1-minute bars).

use std::path::PathBuf;

use crate::data::dat::read_dat;
use crate::data::{Bars, MarketData};
use crate::settings::Settings;

#[derive(Clone, Debug)]
pub struct MarketFile {
    pub symbol: String,
    pub daily: PathBuf,
    pub minute: Option<PathBuf>,
    /// cost per contract per fill (costs.csv x cost_multiplier); `None` when the symbol is not in costs.csv
    pub cost: Option<f64>,
}

/// A market ready to run.
pub struct Market {
    pub symbol: String,
    pub description: String,
    pub cost: f64,
    pub data: MarketData,
    /// first bar on which trading is allowed (after the warm-up and not before `from`)
    pub start: usize,
}

fn norm(s: &str) -> String {
    s.trim().trim_start_matches('@').to_ascii_uppercase()
}

/// The markets selected in the settings, in alphabetical order.
pub fn find(s: &Settings) -> Result<Vec<MarketFile>, String> {
    let dir = s.data.join("1440min");
    let rd = std::fs::read_dir(&dir).map_err(|e| {
        format!("cannot open the data folder {}: {}\nSet 'data' in settings.ini to the folder that contains 1440min and 1min.", dir.display(), e)
    })?;
    let costs = s.read_costs()?;
    let mut out: Vec<MarketFile> = Vec::new();
    for p in rd.filter_map(|e| e.ok()).map(|e| e.path()) {
        let name = p.file_name().unwrap_or_default().to_string_lossy().to_string();
        let Some((sym, rest)) = name.strip_prefix("A_OHLCV_").and_then(|r| r.split_once("_minutes_1440")) else { continue };
        if !rest.ends_with(".dat") {
            continue;
        }
        let minute = s.data.join("1min").join(format!("A_OHLCV_{}_minutes_1{}", sym, rest));
        out.push(MarketFile { symbol: sym.to_string(), minute: (s.minute_bars && minute.exists()).then_some(minute), daily: p, cost: costs.get(&sym.to_ascii_uppercase()).map(|c| c * s.cost_multiplier) });
    }
    out.sort_by(|a, b| a.symbol.cmp(&b.symbol));
    if let Some(w) = out.windows(2).find(|w| w[0].symbol == w[1].symbol) {
        return Err(format!("two daily files for {} in {}", w[0].symbol, dir.display()));
    }
    for want in &s.markets {
        if !out.iter().any(|m| norm(&m.symbol) == norm(want)) {
            return Err(format!("no market '{}' in {} (backtest markets lists them)", want, dir.display()));
        }
    }
    if !s.markets.is_empty() {
        out.retain(|m| s.markets.iter().any(|w| norm(w) == norm(&m.symbol)));
    }
    if out.is_empty() {
        return Err(format!("no A_OHLCV_*_minutes_1440*.dat files in {}", dir.display()));
    }
    Ok(out)
}

/// Loads one market. The outer error is a broken file; the inner one is the reason a readable market is not traded.
pub fn load(f: &MarketFile, s: &Settings, with_minutes: bool) -> Result<Result<Market, String>, String> {
    let Some(cost) = f.cost else { return Ok(Err("no cost in costs.csv".into())) };
    let (h, daily) = read_dat(&f.daily)?;
    let n_to = daily.ts.partition_point(|&t| t <= s.to);
    let start = s.warmup_bars.max(1).max(daily.ts.partition_point(|&t| t < s.from));
    if start + 2 > n_to {
        return Ok(Err(format!("no bars left to trade in the chosen period after {} warm-up bars", s.warmup_bars)));
    }
    if let Some(i) = (start..n_to).find(|&i| daily.low[i] <= 0.0 || daily.open[i] <= 0.0 || daily.close[i] <= 0.0) {
        return Ok(Err(format!("back-adjusted prices go to zero or below (first on {}), so percentage stops make no sense", crate::time::iso_date(daily.ts[i]))));
    }
    let minute = match (&f.minute, with_minutes) {
        (Some(p), true) => read_dat(p)?.1,
        _ => Bars::default(),
    };
    let mut data = MarketData::new(&f.symbol, h.tick, h.bpv, daily, minute)?;
    if n_to < data.n() {
        data = data.slice(i64::MIN, s.to)?;
    }
    Ok(Ok(Market { symbol: f.symbol.clone(), description: h.description, cost, data, start }))
}
