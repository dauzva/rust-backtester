//! Market data: daily (`1D`) bars plus optional 1-minute (`1m`) bars, validated and aligned once.
//!
//! Alignment: the minute bars that belong to daily bar `i` are those with a timestamp in
//! `(ts[i-1], ts[i]]` (daily timestamps mark the end of the session). The index of the first minute after
//! each daily bar is computed once when the data is loaded; the engine then finds a day's minutes in O(1).

pub mod dat;

/// One series of OHLCV bars, timestamps in nanoseconds since the Unix epoch (UTC).
#[derive(Clone, Debug, Default)]
pub struct Bars {
    pub ts: Vec<i64>,
    pub open: Vec<f64>,
    pub high: Vec<f64>,
    pub low: Vec<f64>,
    pub close: Vec<f64>,
    pub volume: Vec<f64>,
}

impl Bars {
    pub fn len(&self) -> usize {
        self.ts.len()
    }
    pub fn is_empty(&self) -> bool {
        self.ts.is_empty()
    }
}

pub const DAY_NS: i64 = 86_400 * 1_000_000_000;

/// Validated, aligned market data for one instrument.
pub struct MarketData {
    pub symbol: String,
    /// minimum price increment; fill prices are floored to it
    pub tick: f64,
    /// currency value of one point of price per contract
    pub bpv: f64,
    pub daily: Bars,
    pub minute: Bars,
    /// `minute_end[i]`: index of the first minute bar after daily bar `i` (exclusive end of its window)
    minute_end: Vec<u32>,
    /// calendar day (midnight UTC) of every daily bar, and the distinct days in order
    day_of_bar: Vec<u32>,
    days: Vec<i64>,
}

impl MarketData {
    /// Validates both series and aligns the minute bars to the daily bars.
    ///
    /// Daily bars: at least 2, strictly increasing timestamps, finite open/high/low/close.
    /// Minute bars: rows with a non-finite open/high/low/close are dropped (as the original project does),
    /// the rest must have non-decreasing timestamps. An empty minute series switches look-inside-bar off.
    pub fn new(symbol: &str, tick: f64, bpv: f64, daily: Bars, minute: Bars) -> Result<MarketData, String> {
        if !(tick > 0.0 && tick.is_finite()) {
            return Err(format!("{}: tick size must be positive, got {}", symbol, tick));
        }
        if !(bpv > 0.0 && bpv.is_finite()) {
            return Err(format!("{}: big point value must be positive, got {}", symbol, bpv));
        }
        let n = daily.len();
        if n < 2 {
            return Err(format!("{}: need at least 2 daily bars, got {}", symbol, n));
        }
        for (name, col) in [("open", &daily.open), ("high", &daily.high), ("low", &daily.low), ("close", &daily.close)] {
            if col.len() != n {
                return Err(format!("{}: daily {} has {} values for {} bars", symbol, name, col.len(), n));
            }
        }
        for i in 0..n {
            if i > 0 && daily.ts[i] <= daily.ts[i - 1] {
                return Err(format!("{}: daily timestamps are not strictly increasing at bar {}", symbol, i));
            }
            if !(daily.open[i].is_finite() && daily.high[i].is_finite() && daily.low[i].is_finite() && daily.close[i].is_finite()) {
                return Err(format!("{}: non-finite daily OHLC at bar {}", symbol, i));
            }
        }
        let minute = clean_minutes(minute, symbol)?;
        let mut minute_end = Vec::with_capacity(n);
        if !minute.is_empty() {
            if minute.len() >= u32::MAX as usize {
                return Err(format!("{}: too many minute bars", symbol));
            }
            let mut lo = 0usize;
            for &t in &daily.ts {
                lo = upper_bound_from(&minute.ts, lo, t);
                minute_end.push(lo as u32);
            }
        }
        let mut day_of_bar = Vec::with_capacity(n);
        let mut days: Vec<i64> = Vec::new();
        for &t in &daily.ts {
            let d = t.div_euclid(DAY_NS) * DAY_NS;
            if days.last() != Some(&d) {
                days.push(d);
            }
            day_of_bar.push((days.len() - 1) as u32);
        }
        Ok(MarketData { symbol: symbol.to_string(), tick, bpv, daily, minute, minute_end, day_of_bar, days })
    }

    /// Number of daily bars.
    #[inline]
    pub fn n(&self) -> usize {
        self.daily.len()
    }

    /// True when any 1-minute data is present (look-inside-bar is possible).
    #[inline]
    pub fn has_minute(&self) -> bool {
        !self.minute_end.is_empty()
    }

    /// Index range of the minute bars inside daily bar `i` (empty when the day has no minute data).
    #[inline]
    pub fn minute_window(&self, i: usize) -> (usize, usize) {
        let e = self.minute_end[i] as usize;
        let s = if i > 0 { self.minute_end[i - 1] as usize } else { 0 };
        (s, e.max(s))
    }

    /// Calendar days (midnight UTC) covered by the daily bars, in order.
    #[inline]
    pub fn days(&self) -> &[i64] {
        &self.days
    }

    /// Index into [`days`](Self::days) of daily bar `i`.
    #[inline]
    pub fn day_of_bar(&self) -> &[u32] {
        &self.day_of_bar
    }

    /// The daily bars with a timestamp in `[from, to]` (ns; inclusive) and exactly the minute bars that belong to
    /// them, re-validated and re-aligned. Every kept day keeps its own minute window unchanged.
    pub fn slice(self, from: i64, to: i64) -> Result<MarketData, String> {
        let ts = &self.daily.ts;
        let i0 = ts.partition_point(|&t| t < from);
        let i1 = ts.partition_point(|&t| t <= to);
        if i1 < i0 + 2 {
            return Err(format!("{}: fewer than 2 daily bars between the requested dates", self.symbol));
        }
        let pick = |v: &Vec<f64>, a: usize, b: usize| if v.is_empty() { Vec::new() } else { v[a..b].to_vec() };
        let d = &self.daily;
        let daily = Bars { ts: ts[i0..i1].to_vec(), open: pick(&d.open, i0, i1), high: pick(&d.high, i0, i1), low: pick(&d.low, i0, i1), close: pick(&d.close, i0, i1), volume: pick(&d.volume, i0, i1) };
        let minute = if self.has_minute() {
            let m0 = self.minute_window(i0).0;
            let m1 = self.minute_window(i1 - 1).1;
            let m = &self.minute;
            Bars { ts: m.ts[m0..m1].to_vec(), open: pick(&m.open, m0, m1), high: pick(&m.high, m0, m1), low: pick(&m.low, m0, m1), close: pick(&m.close, m0, m1), volume: pick(&m.volume, m0, m1) }
        } else {
            Bars::default()
        };
        MarketData::new(&self.symbol, self.tick, self.bpv, daily, minute)
    }
}

fn clean_minutes(m: Bars, symbol: &str) -> Result<Bars, String> {
    let n = m.len();
    for (name, col) in [("open", &m.open), ("high", &m.high), ("low", &m.low)] {
        if col.len() != n {
            return Err(format!("{}: minute {} has {} values for {} bars", symbol, name, col.len(), n));
        }
    }
    let keep = |i: usize| m.open[i].is_finite() && m.high[i].is_finite() && m.low[i].is_finite() && m.close.get(i).is_none_or(|c| c.is_finite());
    let out = if (0..n).all(keep) {
        m
    } else {
        let idx: Vec<usize> = (0..n).filter(|&i| keep(i)).collect();
        let pick = |v: &Vec<f64>| if v.len() == n { idx.iter().map(|&i| v[i]).collect() } else { Vec::new() };
        Bars { ts: idx.iter().map(|&i| m.ts[i]).collect(), open: pick(&m.open), high: pick(&m.high), low: pick(&m.low), close: pick(&m.close), volume: pick(&m.volume) }
    };
    for i in 1..out.len() {
        if out.ts[i] < out.ts[i - 1] {
            return Err(format!("{}: minute timestamps are not sorted at row {}", symbol, i));
        }
    }
    Ok(out)
}

/// `upper_bound(a, v)` for a sorted `a` when every element before `start` is `<= v`: gallops forward from
/// `start` and finishes with a binary search, so it only touches memory near the answer.
fn upper_bound_from(a: &[i64], start: usize, v: i64) -> usize {
    let n = a.len();
    let mut lo = start;
    let mut step = 1usize;
    while lo < n && a[lo] <= v {
        let probe = (lo + step).min(n) - 1;
        if a[probe] <= v {
            lo = probe + 1;
            step *= 2;
        } else {
            return lo + a[lo..probe].partition_point(|&x| x <= v);
        }
    }
    lo
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bars(ts: &[i64], px: f64) -> Bars {
        let k = ts.len();
        Bars { ts: ts.to_vec(), open: vec![px; k], high: vec![px + 1.0; k], low: vec![px - 1.0; k], close: vec![px; k], volume: vec![0.0; k] }
    }

    #[test]
    fn minute_windows_follow_daily_timestamps() {
        let daily = bars(&[100, 200, 300], 10.0);
        let minute = bars(&[10, 50, 100, 150, 260, 280, 300, 310], 10.0);
        let md = MarketData::new("T", 0.25, 50.0, daily, minute).unwrap();
        assert_eq!(md.minute_window(0), (0, 3)); // (-inf, 100]
        assert_eq!(md.minute_window(1), (3, 4)); // (100, 200]
        assert_eq!(md.minute_window(2), (4, 7)); // (200, 300]
    }

    #[test]
    fn slices_keep_each_days_minute_window() {
        let daily = bars(&[100, 200, 300, 400], 10.0);
        let minute = bars(&[10, 50, 100, 150, 260, 280, 300, 310, 390], 10.0);
        let full = MarketData::new("T", 0.25, 50.0, daily.clone(), minute.clone()).unwrap();
        let w2 = { let (s, e) = full.minute_window(2); full.minute.ts[s..e].to_vec() };
        let part = MarketData::new("T", 0.25, 50.0, daily, minute).unwrap().slice(150, 400).unwrap();
        assert_eq!(part.daily.ts, vec![200, 300, 400]);
        let (s, e) = part.minute_window(1);
        assert_eq!(part.minute.ts[s..e].to_vec(), w2); // the 300 bar keeps (200, 300]
        assert_eq!(part.minute_window(0), (0, 1)); // the 200 bar keeps (100, 200] = [150]
    }

    #[test]
    fn rejects_unsorted_daily_bars() {
        let daily = bars(&[100, 100], 10.0);
        assert!(MarketData::new("T", 0.25, 50.0, daily, Bars::default()).is_err());
    }
}
