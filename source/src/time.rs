//! Calendar helpers for reports (proleptic Gregorian, UTC).

const NS_PER_DAY: i64 = 86_400 * 1_000_000_000;

/// days since 1970-01-01 -> (year, month, day)
pub fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = (if z >= 0 { z } else { z - 146_096 }) / 146_097;
    let doe = (z - era * 146_097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let mut y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    y += (m <= 2) as i64;
    (y, m, d)
}

/// (year, month, day) -> days since 1970-01-01
pub fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = y - (m <= 2) as i64;
    let era = (if y >= 0 { y } else { y - 399 }) / 400;
    let yoe = (y - era * 400) as u32;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe as i64 - 719_468
}

/// "YYYY-MM-DD" -> ns since the epoch at midnight UTC.
pub fn parse_date(s: &str) -> Result<i64, String> {
    let f: Vec<&str> = s.trim().split('-').collect();
    let bad = || format!("expected a date as YYYY-MM-DD, got '{}'", s);
    if f.len() != 3 {
        return Err(bad());
    }
    let y: i64 = f[0].parse().map_err(|_| bad())?;
    let m: u32 = f[1].parse().map_err(|_| bad())?;
    let d: u32 = f[2].parse().map_err(|_| bad())?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return Err(bad());
    }
    Ok(days_from_civil(y, m, d) * NS_PER_DAY)
}

/// "YYYY-MM-DD"
pub fn iso_date(ts: i64) -> String {
    let (y, m, d) = civil_from_days(ts.div_euclid(NS_PER_DAY));
    format!("{:04}-{:02}-{:02}", y, m, d)
}
