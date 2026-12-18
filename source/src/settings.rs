//! settings.ini (`key = value` lines, `#` comments), command-line overrides (`--key value`) and costs.csv.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::time::parse_date;

const KEYS: [&str; 13] =
    ["data", "strategies", "costs", "results", "run", "markets", "from", "to", "split", "minute_bars", "cost_multiplier", "warmup_bars", "threads"];

#[derive(Clone, Debug)]
pub struct Settings {
    pub data: PathBuf,
    pub strategies: PathBuf,
    pub costs: PathBuf,
    pub results: PathBuf,
    /// strategy names (or unique parts of names) to run; empty = all
    pub run: Vec<String>,
    /// market symbols; empty = all
    pub markets: Vec<String>,
    /// first and last day, ns (inclusive)
    pub from: i64,
    pub to: i64,
    /// last days of the report's sub-periods, ns
    pub split: Vec<i64>,
    pub minute_bars: bool,
    pub cost_multiplier: f64,
    pub warmup_bars: usize,
    pub threads: usize,
}

fn list(v: &str) -> Vec<String> {
    v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("all")).collect()
}

impl Settings {
    /// Reads `file`, then applies `overrides`. Relative paths are relative to the folder of the settings file.
    pub fn load(file: &Path, overrides: &BTreeMap<String, String>) -> Result<Settings, String> {
        let text = std::fs::read_to_string(file).map_err(|e| format!("cannot read {}: {}", file.display(), e))?;
        let mut kv: BTreeMap<String, String> = BTreeMap::new();
        for (i, line) in text.trim_start_matches('\u{feff}').lines().enumerate() {
            let l = line.split('#').next().unwrap_or("").trim();
            if l.is_empty() {
                continue;
            }
            let (k, v) = l.split_once('=').ok_or_else(|| format!("{} line {}: expected key = value, got '{}'", file.display(), i + 1, l))?;
            let k = k.trim().to_ascii_lowercase();
            if !KEYS.contains(&k.as_str()) {
                return Err(format!("{} line {}: unknown setting '{}' (settings: {})", file.display(), i + 1, k, KEYS.join(", ")));
            }
            kv.insert(k, v.trim().to_string());
        }
        for (k, v) in overrides {
            kv.insert(k.clone(), v.clone());
        }
        let base = file.parent().map(Path::to_path_buf).unwrap_or_default();
        let get = |k: &str| kv.get(k).map(String::as_str).filter(|v| !v.is_empty());
        // a path given on the command line is relative to the current folder, one in the file to the file's folder
        let path = |k: &str, default: &str| {
            let v = get(k).unwrap_or(default);
            if overrides.contains_key(k) {
                PathBuf::from(v)
            } else {
                base.join(v)
            }
        };
        let num = |k: &str, default: f64| match get(k) {
            None => Ok(default),
            Some(v) => v.parse::<f64>().ok().filter(|x| x.is_finite() && *x >= 0.0).ok_or_else(|| format!("{}: expected a number >= 0, got '{}'", k, v)),
        };
        let date = |k: &str| get(k).map(|v| parse_date(v).map_err(|e| format!("{}: {}", k, e))).transpose();
        let end_of_day = |t: i64| t + crate::data::DAY_NS - 1;
        let minute_bars = match get("minute_bars").unwrap_or("yes").to_ascii_lowercase().as_str() {
            "yes" | "true" | "1" => true,
            "no" | "false" | "0" => false,
            v => return Err(format!("minute_bars: expected yes or no, got '{}'", v)),
        };
        let mut split = list(get("split").unwrap_or("")).iter().map(|d| parse_date(d).map(end_of_day).map_err(|e| format!("split: {}", e))).collect::<Result<Vec<_>, _>>()?;
        split.sort();
        split.dedup();
        let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let s = Settings {
            data: path("data", "data"),
            strategies: path("strategies", "strategies"),
            costs: path("costs", "costs.csv"),
            results: path("results", "results"),
            run: list(get("run").unwrap_or("")),
            markets: list(get("markets").unwrap_or("")),
            from: date("from")?.unwrap_or(i64::MIN),
            to: date("to")?.map(end_of_day).unwrap_or(i64::MAX),
            split,
            minute_bars,
            cost_multiplier: num("cost_multiplier", 1.0)?,
            warmup_bars: num("warmup_bars", 300.0)? as usize,
            threads: match num("threads", 0.0)? as usize {
                0 => cores,
                n => n,
            },
        };
        if s.from > s.to {
            return Err("from is after to".into());
        }
        Ok(s)
    }

    /// costs.csv: `symbol,cost[,note]` with a header line; the cost is per contract per fill.
    pub fn read_costs(&self) -> Result<BTreeMap<String, f64>, String> {
        let text = std::fs::read_to_string(&self.costs).map_err(|e| format!("cannot read {}: {}", self.costs.display(), e))?;
        let mut out = BTreeMap::new();
        for (i, l) in text.trim_start_matches('\u{feff}').lines().enumerate().skip(1) {
            if l.trim().is_empty() {
                continue;
            }
            let mut f = l.split(',').map(str::trim);
            let (sym, cost) = (f.next().unwrap_or(""), f.next().unwrap_or(""));
            let c = cost.parse::<f64>().ok().filter(|c| c.is_finite() && *c >= 0.0).ok_or_else(|| format!("{} line {}: bad cost '{}'", self.costs.display(), i + 1, cost))?;
            if out.insert(sym.to_ascii_uppercase(), c).is_some() {
                return Err(format!("{} line {}: {} appears twice", self.costs.display(), i + 1, sym));
            }
        }
        Ok(out)
    }
}

/// Reads the `--key value` options (`--minute-bars no`, `--market @ES`).
pub fn parse_args(raw: &[String], extra: &[&str]) -> Result<BTreeMap<String, String>, String> {
    let mut out = BTreeMap::new();
    let mut i = 0;
    while i < raw.len() {
        let a = raw[i].strip_prefix("--").ok_or_else(|| format!("unexpected argument '{}' (options look like --name value)", raw[i]))?;
        let (k, v) = match a.split_once('=') {
            // `--params x=1`: the value follows; `--from=2020-01-01`: it is attached
            Some((k, v)) => (k.to_string(), v.to_string()),
            None => {
                i += 1;
                (a.to_string(), raw.get(i).ok_or_else(|| format!("--{} needs a value", a))?.clone())
            }
        };
        let k = match k.to_ascii_lowercase().replace('-', "_").as_str() {
            "strategy" => "run".to_string(),
            "market" => "markets".to_string(),
            other => other.to_string(),
        };
        if !KEYS.contains(&k.as_str()) && !extra.contains(&k.as_str()) {
            return Err(format!("unknown option --{} for this command", k.replace('_', "-")));
        }
        out.insert(k, v);
        i += 1;
    }
    Ok(out)
}
