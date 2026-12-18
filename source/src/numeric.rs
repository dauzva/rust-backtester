//! Numeric kernels with a fixed, documented operation order.
//!
//! These are the bit-exact re-implementations of the pandas / NumPy routines the original Python project
//! used, so sums and Sharpe ratios match it to the last bit.

/// NumPy pairwise summation (blocks of 128, 8 independent accumulators, recursion split at a multiple of 8).
pub fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = -0.0f64;
        for &x in a {
            res += x;
        }
        return res;
    }
    if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let lim = n - (n % 8);
        let mut i = 8;
        while i < lim {
            let b = &a[i..i + 8];
            r[0] += b[0];
            r[1] += b[1];
            r[2] += b[2];
            r[3] += b[3];
            r[4] += b[4];
            r[5] += b[5];
            r[6] += b[6];
            r[7] += b[7];
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        return res;
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
}

/// `ndarray.sum()` of a contiguous float64 array: the reduction is seeded with +0.0.
#[inline]
pub fn np_sum(a: &[f64]) -> f64 {
    if a.is_empty() {
        return 0.0;
    }
    0.0 + pairwise_sum(a)
}

/// Annualised Sharpe ratio of a daily PnL series: mean / std(ddof = 0) * sqrt(252), two-pass, NumPy summation.
/// 0 for an empty or constant series. `scratch` is reused between calls (no allocation once it has grown).
pub fn sharpe(x: &[f64], scratch: &mut Vec<f64>) -> f64 {
    let n = x.len();
    if n == 0 {
        return 0.0;
    }
    let count = n as f64;
    let avg = np_sum(x) / count;
    scratch.clear();
    scratch.extend(x.iter().map(|&v| {
        let d = avg - v;
        d * d
    }));
    let sd = (np_sum(scratch) / count).sqrt();
    if sd == 0.0 {
        return 0.0;
    }
    (avg / sd) * SQRT252
}

/// `float(252.0 ** 0.5)` as CPython produces it.
pub const SQRT252: f64 = 15.874507866387544;

/// pandas `groupby(...).sum()` accumulation for one group (Kahan; NaN members are skipped).
#[derive(Clone, Copy, Default)]
pub struct KahanGroupSum {
    pub sum: f64,
    comp: f64,
}

impl KahanGroupSum {
    #[inline(always)]
    pub fn add(&mut self, val: f64) {
        if val == val {
            let y = val - self.comp;
            let t = self.sum + y;
            self.comp = t - self.sum - y;
            self.sum = t;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_zero_sum_is_positive() {
        assert!(!np_sum(&[-0.0, -0.0, -0.0]).is_sign_negative());
    }
}
