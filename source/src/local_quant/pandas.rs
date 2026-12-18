//! pandas-exact series operations: the building blocks of the local_quant_ai helper library.
//!
//! Every function reproduces what pandas (3.0, the cython window kernels) computes, **bit for bit**, so a
//! strategy translated or ported from Python gives exactly the signals of the original: thresholds such as
//! `zscore > 0.5` are only safe to compare when the numbers are identical, not merely close. The algorithms
//! follow pandas' `_libs/window/aggregations.pyx`:
//!
//! * rolling mean / sum: running sum with Kahan compensation (separate compensations for adding and
//!   removing), the "same value repeated" shortcut, and the sign clean-up of the mean;
//! * rolling variance: Welford's online update with Kahan compensation; `std = sqrt(var)` (negative -> 0);
//! * `ewm(...).mean()` with `adjust=False`: the normalised recursion `(old_wt*w + new_wt*x) / (old_wt + new_wt)`
//!   with `alpha = 1 / (1 + com)` recomputed from the centre of mass, as pandas does;
//! * rolling min / max over the non-NaN values of the window.
//!
//! NaN rules: arithmetic propagates NaN; comparisons with NaN are false, except `!=`, which is true.
//! Every function was checked against pandas on real price series.

pub const NAN: f64 = f64::NAN;

#[inline(always)]
fn is_nan(x: f64) -> bool {
    x != x
}

/// `s.diff(k)`
pub fn diff(x: &[f64], k: usize, out: &mut Vec<f64>) {
    out.clear();
    out.extend((0..x.len()).map(|i| if i >= k { x[i] - x[i - k] } else { NAN }));
}

/// `s.shift(k)` (k >= 0) for floats: NaN fill.
pub fn shift(x: &[f64], k: usize, out: &mut Vec<f64>) {
    out.clear();
    out.extend((0..x.len()).map(|i| if i >= k { x[i - k] } else { NAN }));
}

/// `s.shift(k, fill_value=fill)` for booleans.
pub fn shift_bool(x: &[bool], k: usize, fill: bool, out: &mut Vec<bool>) {
    out.clear();
    out.extend((0..x.len()).map(|i| if i >= k { x[i - k] } else { fill }));
}

/// `s.pct_change(k)` (pandas 3: no forward fill) = `s / s.shift(k) - 1`
pub fn pct_change(x: &[f64], k: usize, out: &mut Vec<f64>) {
    out.clear();
    out.extend((0..x.len()).map(|i| if i >= k { x[i] / x[i - k] - 1.0 } else { NAN }));
}

/// `s.clip(lower=lo)`: values below `lo` become `lo`; NaN stays NaN.
#[inline(always)]
pub fn clip_lower(v: f64, lo: f64) -> f64 {
    if is_nan(v) || v >= lo {
        v
    } else {
        lo
    }
}

/// `s.clip(upper=hi)`
#[inline(always)]
pub fn clip_upper(v: f64, hi: f64) -> f64 {
    if is_nan(v) || v <= hi {
        v
    } else {
        hi
    }
}

/// `s.replace(0.0, np.nan)` for one value (`-0.0` is replaced too: it equals 0.0)
#[inline(always)]
pub fn zero_to_nan(v: f64) -> f64 {
    if v == 0.0 {
        NAN
    } else {
        v
    }
}

/// Rolling window over a fixed length `n`: `s.rolling(n, min_periods=minp).mean()`.
pub fn rolling_mean(x: &[f64], n: usize, minp: usize, out: &mut Vec<f64>) {
    rolling_sum_or_mean(x, n, minp, true, out)
}

/// `s.rolling(n, min_periods=minp).sum()`
pub fn rolling_sum(x: &[f64], n: usize, minp: usize, out: &mut Vec<f64>) {
    rolling_sum_or_mean(x, n, minp, false, out)
}

fn rolling_sum_or_mean(x: &[f64], n: usize, minp: usize, mean: bool, out: &mut Vec<f64>) {
    out.clear();
    out.reserve(x.len());
    let n = n.max(1);
    let (mut nobs, mut neg_ct) = (0i64, 0i64);
    let (mut sum_x, mut comp_add, mut comp_remove) = (0.0f64, 0.0f64, 0.0f64);
    let (mut same_ct, mut prev_value) = (0i64, NAN);
    let minp = minp as i64;
    for i in 0..x.len() {
        // window [s, e) with s = max(0, i + 1 - n), e = i + 1; the previous window was [s - 1 or s, i)
        if i >= n {
            let val = x[i - n];
            if !is_nan(val) {
                nobs -= 1;
                let y = -val - comp_remove;
                let t = sum_x + y;
                comp_remove = t - sum_x - y;
                sum_x = t;
                if val.is_sign_negative() {
                    neg_ct -= 1;
                }
            }
        }
        let val = x[i];
        if !is_nan(val) {
            nobs += 1;
            let y = val - comp_add;
            let t = sum_x + y;
            comp_add = t - sum_x - y;
            sum_x = t;
            if val.is_sign_negative() {
                neg_ct += 1;
            }
            if val == prev_value {
                same_ct += 1;
            } else {
                same_ct = 1;
            }
            prev_value = val;
        }
        let r = if mean {
            if nobs >= minp && nobs > 0 {
                let mut r = sum_x / nobs as f64;
                if same_ct >= nobs {
                    r = prev_value;
                } else if (neg_ct == 0 && r < 0.0) || (neg_ct == nobs && r > 0.0) {
                    r = 0.0;
                }
                r
            } else {
                NAN
            }
        } else if nobs == 0 && minp == 0 {
            0.0
        } else if nobs >= minp {
            if same_ct >= nobs {
                prev_value * nobs as f64
            } else {
                sum_x
            }
        } else {
            NAN
        };
        out.push(r);
    }
}

/// `s.rolling(n, min_periods=minp).std(ddof)` (`var` when `std` is false).
pub fn rolling_std(x: &[f64], n: usize, minp: usize, ddof: usize, out: &mut Vec<f64>) {
    rolling_var_impl(x, n, minp, ddof, true, out)
}

pub fn rolling_var(x: &[f64], n: usize, minp: usize, ddof: usize, out: &mut Vec<f64>) {
    rolling_var_impl(x, n, minp, ddof, false, out)
}

fn rolling_var_impl(x: &[f64], n: usize, minp: usize, ddof: usize, std: bool, out: &mut Vec<f64>) {
    out.clear();
    out.reserve(x.len());
    let n = n.max(1);
    let (mut nobs, mut mean_x, mut ssqdm_x) = (0.0f64, 0.0f64, 0.0f64);
    let (mut comp_add, mut comp_remove) = (0.0f64, 0.0f64);
    let (mut same_ct, mut prev_value) = (0i64, NAN);
    let (minp, ddof) = (minp as f64, ddof as f64);
    for i in 0..x.len() {
        if i >= n {
            let val = x[i - n];
            if !is_nan(val) {
                nobs -= 1.0;
                if nobs != 0.0 {
                    let prev_mean = mean_x - comp_remove;
                    let y = val - comp_remove;
                    let t = y - mean_x;
                    comp_remove = t + mean_x - y;
                    let delta = t;
                    mean_x -= delta / nobs;
                    ssqdm_x -= (val - prev_mean) * (val - mean_x);
                } else {
                    mean_x = 0.0;
                    ssqdm_x = 0.0;
                }
            }
        }
        let val = x[i];
        if !is_nan(val) {
            nobs += 1.0;
            if val == prev_value {
                same_ct += 1;
            } else {
                same_ct = 1;
            }
            prev_value = val;
            let prev_mean = mean_x - comp_add;
            let y = val - comp_add;
            let t = y - mean_x;
            comp_add = t + mean_x - y;
            let delta = t;
            if nobs != 0.0 {
                mean_x += delta / nobs;
            } else {
                mean_x = 0.0;
            }
            ssqdm_x += (val - prev_mean) * (val - mean_x);
        }
        let var = if nobs >= minp && nobs > ddof {
            if nobs == 1.0 || same_ct as f64 >= nobs {
                0.0
            } else {
                ssqdm_x / (nobs - ddof)
            }
        } else {
            NAN
        };
        out.push(if std {
            if var < 0.0 {
                0.0
            } else {
                var.sqrt()
            }
        } else {
            var
        });
    }
}

/// `s.rolling(n, min_periods=minp).max()` (`min` when `max` is false): over the non-NaN values of the window.
pub fn rolling_extreme(x: &[f64], n: usize, minp: usize, max: bool, out: &mut Vec<f64>) {
    out.clear();
    out.reserve(x.len());
    let n = n.max(1);
    // monotonic deque of indices of non-NaN values
    let mut dq: std::collections::VecDeque<usize> = std::collections::VecDeque::with_capacity(n + 1);
    let mut nobs = 0usize;
    for i in 0..x.len() {
        if i >= n && !is_nan(x[i - n]) {
            nobs -= 1;
        }
        while dq.front().is_some_and(|&j| j + n <= i) {
            dq.pop_front();
        }
        let v = x[i];
        if !is_nan(v) {
            nobs += 1;
            while let Some(&j) = dq.back() {
                let w = x[j];
                if (max && w <= v) || (!max && w >= v) {
                    dq.pop_back();
                } else {
                    break;
                }
            }
            dq.push_back(i);
        }
        out.push(if nobs >= minp.max(1) { dq.front().map_or(NAN, |&j| x[j]) } else { NAN });
    }
}

/// How an `ewm` is parameterised (pandas turns every form into a centre of mass).
#[derive(Clone, Copy, Debug)]
pub enum Decay {
    Span(f64),
    Alpha(f64),
    Com(f64),
}

impl Decay {
    /// pandas `get_center_of_mass`
    pub fn com(self) -> f64 {
        match self {
            Decay::Span(s) => (s - 1.0) / 2.0,
            Decay::Alpha(a) => (1.0 - a) / a,
            Decay::Com(c) => c,
        }
    }
}

/// `s.ewm(<decay>, adjust=False, min_periods=minp).mean()` (ignore_na=False).
pub fn ewm_mean(x: &[f64], decay: Decay, minp: usize, out: &mut Vec<f64>) {
    out.clear();
    out.reserve(x.len());
    if x.is_empty() {
        return;
    }
    let alpha = 1.0 / (1.0 + decay.com());
    let old_wt_factor = 1.0 - alpha;
    let new_wt = alpha; // adjust=False
    let minp = minp.max(1);
    let mut weighted = x[0];
    let mut nobs = (weighted == weighted) as usize;
    out.push(if nobs >= minp { weighted } else { NAN });
    let mut old_wt = 1.0f64;
    for &cur in &x[1..] {
        let is_obs = cur == cur;
        nobs += is_obs as usize;
        if weighted == weighted {
            // (is_observation or not ignore_na) is always true here
            old_wt *= old_wt_factor;
            if is_obs {
                if weighted != cur {
                    weighted = old_wt * weighted + new_wt * cur;
                    weighted /= old_wt + new_wt;
                }
                old_wt = 1.0;
            }
        } else if is_obs {
            weighted = cur;
        }
        out.push(if nobs >= minp { weighted } else { NAN });
    }
}

/// `pct_rank(s, n)` of the helper library: share of the last `n` values (today included) that are <= today's,
/// NaN where today's value is NaN or fewer than `n` bars exist.
pub fn pct_rank(x: &[f64], n: usize, out: &mut Vec<f64>) {
    out.clear();
    out.resize(x.len(), NAN);
    let n = n.max(1);
    if x.len() < n {
        return;
    }
    for i in n - 1..x.len() {
        let v = x[i];
        if is_nan(v) {
            continue;
        }
        let c = x[i + 1 - n..=i].iter().filter(|&&w| w <= v).count();
        out[i] = c as f64 / n as f64;
    }
}

/// `up_streak` / `down_streak` of the helper library: consecutive bars with `s.diff() > 0` (`< 0`).
pub fn streak(x: &[f64], up: bool, out: &mut Vec<f64>) {
    out.clear();
    let mut run = 0.0f64;
    for i in 0..x.len() {
        let d = if i > 0 { x[i] - x[i - 1] } else { NAN };
        let hit = if up { d > 0.0 } else { d < 0.0 };
        run = if hit { run + 1.0 } else { 0.0 };
        out.push(run);
    }
}

/// True range of the helper library's `atr`: the largest of high-low, |high-prev close|, |low-prev close|
/// over the non-NaN ones (`pd.concat(...).max(axis=1)`).
pub fn true_range(high: &[f64], low: &[f64], close: &[f64], out: &mut Vec<f64>) {
    out.clear();
    for i in 0..high.len() {
        let pc = if i > 0 { close[i - 1] } else { NAN };
        let cands = [high[i] - low[i], (high[i] - pc).abs(), (low[i] - pc).abs()];
        let mut m = NAN;
        for c in cands {
            if !is_nan(c) && (is_nan(m) || c > m) {
                m = c;
            }
        }
        out.push(m);
    }
}

// ------------------------------------------------------------------------------------------------
// the helper library of local_quant_ai (src/strategy_codegen.py, _HELPER_DEFS), on whole series
// ------------------------------------------------------------------------------------------------

/// `sma(s, n)`
pub fn sma(s: &[f64], n: usize) -> Vec<f64> {
    let mut o = Vec::new();
    rolling_mean(s, n, n, &mut o);
    o
}

/// `ema(s, n)` = `s.ewm(span=n, adjust=False, min_periods=n).mean()`
pub fn ema(s: &[f64], n: usize) -> Vec<f64> {
    let mut o = Vec::new();
    ewm_mean(s, Decay::Span(n as f64), n, &mut o);
    o
}

/// `stdev(s, n)` = rolling std, ddof 0
pub fn stdev(s: &[f64], n: usize) -> Vec<f64> {
    let mut o = Vec::new();
    rolling_std(s, n, n, 0, &mut o);
    o
}

/// `zscore(s, n)` = `(s - mean) / std.replace(0, nan)` over `n` bars
pub fn zscore(s: &[f64], n: usize) -> Vec<f64> {
    let (mut m, mut sd) = (Vec::new(), Vec::new());
    rolling_mean(s, n, n, &mut m);
    rolling_std(s, n, n, 0, &mut sd);
    (0..s.len()).map(|i| (s[i] - m[i]) / zero_to_nan(sd[i])).collect()
}

/// `roc(s, n)` = `s.pct_change(n)`
pub fn roc(s: &[f64], n: usize) -> Vec<f64> {
    let mut o = Vec::new();
    pct_change(s, n, &mut o);
    o
}

/// `rsi(s, n)`: Wilder RSI, 100 where the average loss is 0
pub fn rsi(s: &[f64], n: usize) -> Vec<f64> {
    let mut d = Vec::new();
    diff(s, 1, &mut d);
    let g: Vec<f64> = d.iter().map(|&v| clip_lower(v, 0.0)).collect();
    let l: Vec<f64> = d.iter().map(|&v| -clip_upper(v, 0.0)).collect();
    let decay = Decay::Alpha(1.0 / n as f64);
    let (mut ag, mut al) = (Vec::new(), Vec::new());
    ewm_mean(&g, decay, n, &mut ag);
    ewm_mean(&l, decay, n, &mut al);
    (0..s.len())
        .map(|i| {
            let rs = ag[i] / zero_to_nan(al[i]);
            // .where(al != 0, 100.0): NaN != 0 is true, so a NaN average keeps the (NaN) RSI
            if al[i] != 0.0 {
                100.0 - 100.0 / (1.0 + rs)
            } else {
                100.0
            }
        })
        .collect()
}

/// `atr(n)`: Wilder ATR in price units
pub fn atr(high: &[f64], low: &[f64], close: &[f64], n: usize) -> Vec<f64> {
    let (mut tr, mut o) = (Vec::new(), Vec::new());
    true_range(high, low, close, &mut tr);
    ewm_mean(&tr, Decay::Alpha(1.0 / n as f64), n, &mut o);
    o
}

/// `adx(n)`: Wilder ADX
pub fn adx(high: &[f64], low: &[f64], close: &[f64], n: usize) -> Vec<f64> {
    let len = high.len();
    let (mut pdm, mut mdm) = (Vec::with_capacity(len), Vec::with_capacity(len));
    for i in 0..len {
        let up = if i > 0 { high[i] - high[i - 1] } else { NAN };
        let dn = if i > 0 { -(low[i] - low[i - 1]) } else { NAN };
        pdm.push(if up > dn && up > 0.0 { up } else { 0.0 });
        mdm.push(if dn > up && dn > 0.0 { dn } else { 0.0 });
    }
    let a = atr(high, low, close, n);
    let decay = Decay::Alpha(1.0 / n as f64);
    let (mut pe, mut me, mut dx_s) = (Vec::new(), Vec::new(), Vec::new());
    ewm_mean(&pdm, decay, n, &mut pe);
    ewm_mean(&mdm, decay, n, &mut me);
    let dx: Vec<f64> = (0..len)
        .map(|i| {
            let pdi = 100.0 * pe[i] / a[i];
            let mdi = 100.0 * me[i] / a[i];
            100.0 * (pdi - mdi).abs() / zero_to_nan(pdi + mdi)
        })
        .collect();
    ewm_mean(&dx, decay, n, &mut dx_s);
    dx_s
}

/// `macd(s, fast, slow, sig)` -> (line, signal, hist)
pub fn macd(s: &[f64], fast: usize, slow: usize, sig: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (f, sl) = (ema(s, fast), ema(s, slow));
    let line: Vec<f64> = (0..s.len()).map(|i| f[i] - sl[i]).collect();
    let mut signal = Vec::new();
    ewm_mean(&line, Decay::Span(sig as f64), sig, &mut signal);
    let hist = (0..s.len()).map(|i| line[i] - signal[i]).collect();
    (line, signal, hist)
}

/// `stoch(n, k=3)`: smoothed %K
pub fn stoch(high: &[f64], low: &[f64], close: &[f64], n: usize, k: usize) -> Vec<f64> {
    let (mut ll, mut hh, mut o) = (Vec::new(), Vec::new(), Vec::new());
    rolling_extreme(low, n, n, false, &mut ll);
    rolling_extreme(high, n, n, true, &mut hh);
    let raw: Vec<f64> = (0..close.len()).map(|i| 100.0 * (close[i] - ll[i]) / zero_to_nan(hh[i] - ll[i])).collect();
    rolling_mean(&raw, k, k, &mut o);
    o
}

/// `hh(n)`: highest high of the prior `n` bars
pub fn hh(high: &[f64], n: usize) -> Vec<f64> {
    let (mut s, mut o) = (Vec::new(), Vec::new());
    shift(high, 1, &mut s);
    rolling_extreme(&s, n, n, true, &mut o);
    o
}

/// `ll(n)`: lowest low of the prior `n` bars
pub fn ll(low: &[f64], n: usize) -> Vec<f64> {
    let (mut s, mut o) = (Vec::new(), Vec::new());
    shift(low, 1, &mut s);
    rolling_extreme(&s, n, n, false, &mut o);
    o
}

/// `clv()`: close location in the day's range, 0.5 where the range is 0
pub fn clv(high: &[f64], low: &[f64], close: &[f64]) -> Vec<f64> {
    (0..close.len())
        .map(|i| {
            let v = (close[i] - low[i]) / zero_to_nan(high[i] - low[i]);
            if is_nan(v) {
                0.5
            } else {
                v
            }
        })
        .collect()
}

/// `eff_ratio(s, n)`: Kaufman efficiency ratio
pub fn eff_ratio(s: &[f64], n: usize) -> Vec<f64> {
    let (mut dn, mut d1, mut sum) = (Vec::new(), Vec::new(), Vec::new());
    diff(s, n, &mut dn);
    diff(s, 1, &mut d1);
    let a1: Vec<f64> = d1.iter().map(|v| v.abs()).collect();
    rolling_sum(&a1, n, n, &mut sum);
    (0..s.len()).map(|i| dn[i].abs() / zero_to_nan(sum[i])).collect()
}
