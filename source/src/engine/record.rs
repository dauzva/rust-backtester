//! What a run records. The engine is generic over [`Recorder`]; with [`NoRecord`] every call is an empty
//! inlined function, so a sweep compiles to the same loop without any logging cost.

/// Why a fill happened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Reason {
    Entry = 0,
    ExitSignal = 1,
    ExitReverse = 2,
    EntryReverse = 3,
    Stop = 4,
    Target = 5,
}

impl Reason {
    pub fn name(self) -> &'static str {
        match self {
            Reason::Entry => "ENTRY",
            Reason::ExitSignal => "EXIT_SIGNAL",
            Reason::ExitReverse => "EXIT_REV",
            Reason::EntryReverse => "ENTRY_REV",
            Reason::Stop => "STOP",
            Reason::Target => "TARGET",
        }
    }
    pub fn is_entry(self) -> bool {
        matches!(self, Reason::Entry | Reason::EntryReverse)
    }
}

/// One execution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fill {
    /// daily bar index
    pub bar: usize,
    /// +1 buy, -1 sell
    pub side: i8,
    /// contracts (positive)
    pub qty: f64,
    /// fill price (tick-floored)
    pub price: f64,
    pub commission: f64,
    pub position_after: f64,
    pub reason: Reason,
}

/// Account state at the close of a bar.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BarState {
    pub position: f64,
    pub cash: f64,
    pub equity: f64,
    pub bar_pnl: f64,
}

pub trait Recorder {
    fn fill(&mut self, f: &Fill);
    fn bar(&mut self, bar: usize, s: BarState);
}

/// Records nothing (sweeps).
pub struct NoRecord;

impl Recorder for NoRecord {
    #[inline(always)]
    fn fill(&mut self, _: &Fill) {}
    #[inline(always)]
    fn bar(&mut self, _: usize, _: BarState) {}
}

/// Records every fill and the account state of every bar (detailed runs).
#[derive(Default)]
pub struct FullRecord {
    pub fills: Vec<Fill>,
    pub bars: Vec<BarState>,
}

impl Recorder for FullRecord {
    #[inline]
    fn fill(&mut self, f: &Fill) {
        self.fills.push(*f);
    }
    #[inline]
    fn bar(&mut self, _: usize, s: BarState) {
        self.bars.push(s);
    }
}
