//! Reads the binary `A_OHLCV_*.dat` bar files.
//!
//! Layout (little endian): int32 1111111111, int32 3, f64 tick size, f64 big point value,
//! 5 x (int32 length + ASCII) country, exchange, symbol, description, interval type, int32 interval span,
//! 2 x (int32 length + ASCII) time zone, session; then records of 6 x f64: excel date, open, high, low, close, volume.
//! Timestamp = round_half_even((excel_date - 25569) * 86400) seconds since the epoch.

use std::fs;
use std::path::Path;

use super::Bars;

/// Header fields of a `.dat` file.
#[derive(Clone, Debug, Default)]
pub struct DatHeader {
    pub tick: f64,
    pub bpv: f64,
    pub country: String,
    pub exchange: String,
    pub symbol: String,
    pub description: String,
    pub interval_type: String,
    pub interval_span: i32,
    pub time_zone: String,
    pub session: String,
}

/// Excel serial date -> nanoseconds since the epoch, as the original computes it.
#[inline]
pub fn excel_date_to_ns(date: f64) -> i64 {
    ((((date - 25569.0) * 24.0) * 60.0) * 60.0).round_ties_even() as i64 * 1_000_000_000
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
    path: &'a Path,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, k: usize) -> Result<&'a [u8], String> {
        if self.pos + k > self.buf.len() {
            return Err(format!("{}: truncated header", self.path.display()));
        }
        self.pos += k;
        Ok(&self.buf[self.pos - k..self.pos])
    }
    fn i32(&mut self) -> Result<i32, String> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String, String> {
        let k = self.i32()?;
        if !(0..=4096).contains(&k) {
            return Err(format!("{}: corrupt string in header", self.path.display()));
        }
        Ok(self.take(k as usize)?.iter().map(|&c| c as char).collect())
    }
}

pub fn read_dat(path: &Path) -> Result<(DatHeader, Bars), String> {
    let buf = fs::read(path).map_err(|e| format!("cannot read {}: {}", path.display(), e))?;
    let mut c = Cursor { buf: &buf, pos: 0, path };
    if c.i32()? != 1_111_111_111 || c.i32()? != 3 {
        return Err(format!("{}: not an A_OHLCV format-3 file", path.display()));
    }
    let mut h = DatHeader { tick: c.f64()?, bpv: c.f64()?, ..DatHeader::default() };
    h.country = c.string()?;
    h.exchange = c.string()?;
    h.symbol = c.string()?;
    h.description = c.string()?;
    h.interval_type = c.string()?;
    h.interval_span = c.i32()?;
    h.time_zone = c.string()?;
    h.session = c.string()?;
    let err = |what: &str| format!("{}: {}", path.display(), what);
    let body = &buf[c.pos..];
    if body.len() % 48 != 0 {
        return Err(err("record area is not a multiple of 48 bytes"));
    }
    let n = body.len() / 48;
    let mut b = Bars::default();
    for v in [&mut b.open, &mut b.high, &mut b.low, &mut b.close, &mut b.volume] {
        v.reserve_exact(n);
    }
    b.ts.reserve_exact(n);
    for r in body.as_chunks::<48>().0 {
        let f = |k: usize| f64::from_le_bytes(r[k * 8..k * 8 + 8].try_into().unwrap());
        b.ts.push(excel_date_to_ns(f(0)));
        b.open.push(f(1));
        b.high.push(f(2));
        b.low.push(f(3));
        b.close.push(f(4));
        b.volume.push(f(5));
    }
    Ok((h, b))
}
