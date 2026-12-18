//! Run-time translator for local_quant_ai strategy files (`strat_gen_*.py`).
//!
//! `translate_file` reads a Python strategy file and returns a [`PyStrategy`], an ordinary
//! [`Strategy`] of this engine. Nothing is compiled and Python is not needed: the file is parsed (a Python
//! subset), checked, compiled into a graph of vectorised series operations and evaluated by a small interpreter.
//!
//! **What is accepted.** Files in the shape `src/strategy_codegen.build_source` of local_quant_ai writes: one
//! class with the constants (`STRATEGY_NAME`, `STOP_LOSS_PCT`, `TAKE_PROFIT_PCT`, `RISK_PER_TRADE`,
//! `POSITION_SIZING`), `domain()` and `default_params()` returning dict literals, and `signals(df, p)` holding
//! helper functions plus the `_body()` snippet. Every helper must be **token for token** the library version
//! (otherwise the file is refused: a changed helper would silently compute something else). The snippet may
//! use: assignments (also `a = b = ...`, tuple targets, `|=` etc.), `return le, lx, se, sx`; arithmetic,
//! comparisons, `& | ^ ~`; `p["name"]`, `int() float() abs() min() max()`; the columns and `df["col"]`,
//! `df.index.dayofweek / .day / .month / .year`; the helpers; `pd.Series(x, index=df.index)`, `np.nan`,
//! `np.where np.maximum np.minimum np.abs np.sqrt np.isnan`; the series methods `shift diff pct_change abs
//! cumsum fillna replace clip where mask astype isna notna between rolling(...).mean/sum/std/var/max/min
//! ewm(...).mean`. Anything else is an error that names the construct and the line.
//!
//! **Exactness.** Every operation is the pandas one from [`super::pandas`], so the signals equal those of the
//! Python original bit for bit. Known gap: pandas 3 computes a rolling
//! standard deviation over windows of 2 or 3 bars in a way not reproduced here (last-bit differences);
//! `backtest list` warns when a grid uses such a window.
//!
//! **Speed.** Identical subexpressions are computed once (the graph is hash-consed: `clv()` written twice is
//! one node, and `adx(14)` reuses `atr(14)` if both appear). For a sweep, every series that depends on few
//! parameter values (at most [`CACHE_LIMIT`] distinct combinations in the grid) is computed once in `prepare`
//! and looked up afterwards; only the rest is evaluated per parameter set.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use super::{pandas as pd, Calendar, Framework};
use crate::data::MarketData;
use crate::strategy::{Axis, Signals, Strategy};

/// A series node is cached for the whole sweep when its parameters take at most this many combinations.
pub const CACHE_LIMIT: usize = 64;
/// Most parameters a translated strategy may have.
pub const MAX_PARAMS: usize = 32;

// =================================================================================================
// lexer
// =================================================================================================

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Name(String),
    /// value, source text
    Num(f64, String),
    Str(String),
    Op(String),
}

impl Tok {
    fn text(&self) -> String {
        match self {
            Tok::Name(s) | Tok::Op(s) => s.clone(),
            Tok::Num(_, s) => s.clone(),
            Tok::Str(s) => format!("{:?}", s),
        }
    }
    fn is_op(&self, o: &str) -> bool {
        matches!(self, Tok::Op(x) if x == o)
    }
    fn is_name(&self, n: &str) -> bool {
        matches!(self, Tok::Name(x) if x == n)
    }
}

/// One logical line: indentation (columns) and tokens; `line` is the 1-based physical line it starts on.
#[derive(Clone, Debug)]
struct Line {
    indent: usize,
    toks: Vec<Tok>,
    line: usize,
}

const OPS3: [&str; 5] = ["**=", "//=", ">>=", "<<=", "..."];
const OPS2: [&str; 19] = ["**", "//", "==", "!=", "<=", ">=", "->", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<", ">>", ":=", "@="];
const OPS1: &str = "()[]{},:.;=+-*/%<>&|^~@";

fn lex(src: &str) -> Result<Vec<Line>, String> {
    let c: Vec<char> = src.chars().collect();
    let mut lines = Vec::new();
    let (mut i, mut lineno, mut depth) = (0usize, 1usize, 0i32);
    let mut cur: Vec<Tok> = Vec::new();
    let mut cur_indent = 0usize;
    let mut cur_line = 1usize;
    let mut at_line_start = true;
    while i < c.len() {
        if at_line_start && depth == 0 {
            // measure indentation of a new logical line
            let mut col = 0usize;
            while i < c.len() && (c[i] == ' ' || c[i] == '\t') {
                col += if c[i] == '\t' { 8 - col % 8 } else { 1 };
                i += 1;
            }
            if i < c.len() && (c[i] == '\n' || c[i] == '\r' || c[i] == '#') {
                // blank or comment-only line
                while i < c.len() && c[i] != '\n' {
                    i += 1;
                }
                if i < c.len() {
                    i += 1;
                    lineno += 1;
                }
                continue;
            }
            cur_indent = col;
            cur_line = lineno;
            at_line_start = false;
            continue;
        }
        let ch = c[i];
        match ch {
            '\n' => {
                lineno += 1;
                i += 1;
                if depth == 0 {
                    if !cur.is_empty() {
                        lines.push(Line { indent: cur_indent, toks: std::mem::take(&mut cur), line: cur_line });
                    }
                    at_line_start = true;
                }
            }
            '\r' | ' ' | '\t' | '\x0c' => i += 1,
            '\\' if i + 1 < c.len() && (c[i + 1] == '\n' || c[i + 1] == '\r') => {
                i += 1;
                while i < c.len() && (c[i] == '\r' || c[i] == '\n') {
                    if c[i] == '\n' {
                        lineno += 1;
                        i += 1;
                        break;
                    }
                    i += 1;
                }
            }
            '#' => {
                while i < c.len() && c[i] != '\n' {
                    i += 1;
                }
            }
            '"' | '\'' => {
                let (s, ni, nl) = lex_string(&c, i, lineno)?;
                cur.push(Tok::Str(s));
                i = ni;
                lineno = nl;
            }
            _ if ch.is_ascii_digit() || (ch == '.' && i + 1 < c.len() && c[i + 1].is_ascii_digit()) => {
                let start = i;
                while i < c.len() && (c[i].is_ascii_alphanumeric() || c[i] == '.' || c[i] == '_' || ((c[i] == '+' || c[i] == '-') && (c[i - 1] == 'e' || c[i - 1] == 'E'))) {
                    i += 1;
                }
                let text: String = c[start..i].iter().collect();
                let clean = text.replace('_', "");
                let v: f64 = clean.parse().map_err(|_| format!("line {}: bad number '{}'", lineno, text))?;
                cur.push(Tok::Num(v, text));
            }
            _ if ch.is_alphabetic() || ch == '_' => {
                let start = i;
                while i < c.len() && (c[i].is_alphanumeric() || c[i] == '_') {
                    i += 1;
                }
                let word: String = c[start..i].iter().collect();
                // string prefixes r"..", b"..", u"..", f"..": strings are only used as keys here
                if i < c.len() && (c[i] == '"' || c[i] == '\'') && matches!(word.to_ascii_lowercase().as_str(), "r" | "u" | "b" | "rb" | "br") {
                    let (s, ni, nl) = lex_string(&c, i, lineno)?;
                    cur.push(Tok::Str(s));
                    i = ni;
                    lineno = nl;
                } else {
                    cur.push(Tok::Name(word));
                }
            }
            _ => {
                let rest: String = c[i..(i + 3).min(c.len())].iter().collect();
                let op = OPS3
                    .iter()
                    .find(|o| rest.starts_with(**o))
                    .map(|o| o.to_string())
                    .or_else(|| OPS2.iter().find(|o| rest.starts_with(**o)).map(|o| o.to_string()))
                    .or_else(|| if OPS1.contains(ch) { Some(ch.to_string()) } else { None })
                    .ok_or_else(|| format!("line {}: unexpected character '{}'", lineno, ch))?;
                match op.as_str() {
                    "(" | "[" | "{" => depth += 1,
                    ")" | "]" | "}" => depth -= 1,
                    _ => {}
                }
                i += op.chars().count();
                cur.push(Tok::Op(op));
            }
        }
    }
    if !cur.is_empty() {
        lines.push(Line { indent: cur_indent, toks: cur, line: cur_line });
    }
    Ok(lines)
}

fn lex_string(c: &[char], start: usize, mut lineno: usize) -> Result<(String, usize, usize), String> {
    let q = c[start];
    let triple = start + 2 < c.len() && c[start + 1] == q && c[start + 2] == q;
    let mut i = start + if triple { 3 } else { 1 };
    let mut s = String::new();
    loop {
        if i >= c.len() {
            return Err(format!("line {}: unterminated string", lineno));
        }
        let ch = c[i];
        if ch == '\\' && i + 1 < c.len() {
            s.push(match c[i + 1] {
                'n' => '\n',
                't' => '\t',
                other => other,
            });
            i += 2;
            continue;
        }
        if ch == '\n' {
            if !triple {
                return Err(format!("line {}: unterminated string", lineno));
            }
            lineno += 1;
        }
        if ch == q && (!triple || (i + 2 < c.len() && c[i + 1] == q && c[i + 2] == q)) {
            i += if triple { 3 } else { 1 };
            return Ok((s, i, lineno));
        }
        s.push(ch);
        i += 1;
    }
}

// =================================================================================================
// expression parser (Python precedence)
// =================================================================================================

#[derive(Clone, Debug)]
enum Ex {
    Name(String),
    Num(f64),
    Str(String),
    Bool(bool),
    NoneLit,
    Tuple(Vec<Ex>),
    List(Vec<Ex>),
    Dict(Vec<(Ex, Ex)>),
    Attr(Box<Ex>, String),
    Call(Box<Ex>, Vec<Ex>, Vec<(String, Ex)>),
    Index(Box<Ex>, Box<Ex>),
    Unary(String, Box<Ex>),
    Bin(String, Box<Ex>, Box<Ex>),
    Cmp(Box<Ex>, Vec<(String, Ex)>),
    BoolOp(String, Vec<Ex>),
    Not(Box<Ex>),
    IfExp(Box<Ex>, Box<Ex>, Box<Ex>),
}

struct Parser<'a> {
    t: &'a [Tok],
    i: usize,
    line: usize,
}

impl<'a> Parser<'a> {
    fn new(t: &'a [Tok], line: usize) -> Parser<'a> {
        Parser { t, i: 0, line }
    }
    fn err<T>(&self, msg: &str) -> Result<T, String> {
        let near = self.t.get(self.i).map(|t| t.text()).unwrap_or_else(|| "end of line".into());
        Err(format!("line {}: {} (near '{}')", self.line, msg, near))
    }
    fn peek(&self) -> Option<&Tok> {
        self.t.get(self.i)
    }
    fn at_op(&self, o: &str) -> bool {
        self.peek().is_some_and(|t| t.is_op(o))
    }
    fn at_name(&self, n: &str) -> bool {
        self.peek().is_some_and(|t| t.is_name(n))
    }
    fn eat_op(&mut self, o: &str) -> bool {
        if self.at_op(o) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn expect_op(&mut self, o: &str) -> Result<(), String> {
        if self.eat_op(o) {
            Ok(())
        } else {
            self.err(&format!("expected '{}'", o))
        }
    }
    fn done(&self) -> bool {
        self.i >= self.t.len()
    }
    fn at_end_of_expr(&self) -> bool {
        self.done() || [")", "]", "}", ",", ":", "="].iter().any(|o| self.at_op(o)) || self.peek().is_some_and(|t| matches!(t, Tok::Op(o) if o.ends_with('=') && o != "==" && o != "<=" && o != ">=" && o != "!="))
    }

    /// `a, b, c` (a tuple when there is a comma)
    fn expr_list(&mut self) -> Result<Ex, String> {
        let first = self.test()?;
        if !self.at_op(",") {
            return Ok(first);
        }
        let mut v = vec![first];
        while self.eat_op(",") {
            if self.at_end_of_expr() {
                break;
            }
            v.push(self.test()?);
        }
        Ok(Ex::Tuple(v))
    }
    fn test(&mut self) -> Result<Ex, String> {
        let a = self.or_test()?;
        if self.at_name("if") {
            self.i += 1;
            let c = self.or_test()?;
            if !self.at_name("else") {
                return self.err("expected 'else'");
            }
            self.i += 1;
            let b = self.test()?;
            return Ok(Ex::IfExp(Box::new(c), Box::new(a), Box::new(b)));
        }
        Ok(a)
    }
    fn or_test(&mut self) -> Result<Ex, String> {
        let mut v = vec![self.and_test()?];
        while self.at_name("or") {
            self.i += 1;
            v.push(self.and_test()?);
        }
        Ok(if v.len() == 1 { v.pop().unwrap() } else { Ex::BoolOp("or".into(), v) })
    }
    fn and_test(&mut self) -> Result<Ex, String> {
        let mut v = vec![self.not_test()?];
        while self.at_name("and") {
            self.i += 1;
            v.push(self.not_test()?);
        }
        Ok(if v.len() == 1 { v.pop().unwrap() } else { Ex::BoolOp("and".into(), v) })
    }
    fn not_test(&mut self) -> Result<Ex, String> {
        if self.at_name("not") {
            self.i += 1;
            return Ok(Ex::Not(Box::new(self.not_test()?)));
        }
        self.comparison()
    }
    fn comparison(&mut self) -> Result<Ex, String> {
        let a = self.bor()?;
        let mut rest = Vec::new();
        loop {
            let op = match self.peek() {
                Some(Tok::Op(o)) if ["<", ">", "==", "!=", "<=", ">="].contains(&o.as_str()) => o.clone(),
                Some(Tok::Name(n)) if n == "in" || n == "is" => return self.err("'in' / 'is' are not supported"),
                _ => break,
            };
            self.i += 1;
            rest.push((op, self.bor()?));
        }
        Ok(if rest.is_empty() { a } else { Ex::Cmp(Box::new(a), rest) })
    }
    fn binary(&mut self, ops: &[&str], next: fn(&mut Self) -> Result<Ex, String>) -> Result<Ex, String> {
        let mut a = next(self)?;
        loop {
            let op = match self.peek() {
                Some(Tok::Op(o)) if ops.contains(&o.as_str()) => o.clone(),
                _ => break,
            };
            self.i += 1;
            let b = next(self)?;
            a = Ex::Bin(op, Box::new(a), Box::new(b));
        }
        Ok(a)
    }
    fn bor(&mut self) -> Result<Ex, String> {
        self.binary(&["|"], Self::bxor)
    }
    fn bxor(&mut self) -> Result<Ex, String> {
        self.binary(&["^"], Self::band)
    }
    fn band(&mut self) -> Result<Ex, String> {
        self.binary(&["&"], Self::shift)
    }
    fn shift(&mut self) -> Result<Ex, String> {
        self.binary(&["<<", ">>"], Self::arith)
    }
    fn arith(&mut self) -> Result<Ex, String> {
        self.binary(&["+", "-"], Self::term)
    }
    fn term(&mut self) -> Result<Ex, String> {
        self.binary(&["*", "/", "//", "%", "@"], Self::factor)
    }
    fn factor(&mut self) -> Result<Ex, String> {
        for o in ["-", "+", "~"] {
            if self.eat_op(o) {
                return Ok(Ex::Unary(o.into(), Box::new(self.factor()?)));
            }
        }
        self.power()
    }
    fn power(&mut self) -> Result<Ex, String> {
        let a = self.atom_expr()?;
        if self.eat_op("**") {
            let b = self.factor()?;
            return Ok(Ex::Bin("**".into(), Box::new(a), Box::new(b)));
        }
        Ok(a)
    }
    fn atom_expr(&mut self) -> Result<Ex, String> {
        let mut a = self.atom()?;
        loop {
            if self.eat_op("(") {
                let (args, kw) = self.call_args()?;
                a = Ex::Call(Box::new(a), args, kw);
            } else if self.eat_op("[") {
                let k = self.expr_list()?;
                if self.at_op(":") {
                    return self.err("slices are not supported");
                }
                self.expect_op("]")?;
                a = Ex::Index(Box::new(a), Box::new(k));
            } else if self.eat_op(".") {
                match self.peek().cloned() {
                    Some(Tok::Name(n)) => {
                        self.i += 1;
                        a = Ex::Attr(Box::new(a), n);
                    }
                    _ => return self.err("expected a name after '.'"),
                }
            } else {
                return Ok(a);
            }
        }
    }
    #[allow(clippy::type_complexity)]
    fn call_args(&mut self) -> Result<(Vec<Ex>, Vec<(String, Ex)>), String> {
        let (mut args, mut kw) = (Vec::new(), Vec::new());
        while !self.eat_op(")") {
            if self.at_op("*") || self.at_op("**") {
                return self.err("*args / **kwargs are not supported");
            }
            if let (Some(Tok::Name(n)), Some(t2)) = (self.peek().cloned(), self.t.get(self.i + 1)) {
                if t2.is_op("=") {
                    self.i += 2;
                    kw.push((n, self.test()?));
                    if !self.eat_op(",") {
                        self.expect_op(")")?;
                        break;
                    }
                    continue;
                }
            }
            if !kw.is_empty() {
                return self.err("positional argument after a keyword argument");
            }
            args.push(self.test()?);
            if !self.eat_op(",") {
                self.expect_op(")")?;
                break;
            }
        }
        Ok((args, kw))
    }
    fn atom(&mut self) -> Result<Ex, String> {
        let t = match self.peek() {
            Some(t) => t.clone(),
            None => return self.err("unexpected end of line"),
        };
        self.i += 1;
        match t {
            Tok::Num(v, _) => Ok(Ex::Num(v)),
            Tok::Str(s) => {
                let mut s = s;
                while let Some(Tok::Str(more)) = self.peek().cloned() {
                    self.i += 1;
                    s.push_str(&more);
                }
                Ok(Ex::Str(s))
            }
            Tok::Name(n) => Ok(match n.as_str() {
                "True" => Ex::Bool(true),
                "False" => Ex::Bool(false),
                "None" => Ex::NoneLit,
                "lambda" | "yield" | "await" => return self.err("not supported"),
                _ => Ex::Name(n),
            }),
            Tok::Op(o) if o == "(" => {
                if self.eat_op(")") {
                    return Ok(Ex::Tuple(vec![]));
                }
                let e = self.expr_list()?;
                self.expect_op(")")?;
                Ok(e)
            }
            Tok::Op(o) if o == "[" => {
                let mut v = Vec::new();
                while !self.eat_op("]") {
                    v.push(self.test()?);
                    if !self.eat_op(",") {
                        self.expect_op("]")?;
                        break;
                    }
                }
                Ok(Ex::List(v))
            }
            Tok::Op(o) if o == "{" => {
                let mut v = Vec::new();
                while !self.eat_op("}") {
                    let k = self.test()?;
                    self.expect_op(":")?;
                    let val = self.test()?;
                    v.push((k, val));
                    if !self.eat_op(",") {
                        self.expect_op("}")?;
                        break;
                    }
                }
                Ok(Ex::Dict(v))
            }
            _ => {
                self.i -= 1;
                self.err("unexpected token")
            }
        }
    }
}

fn parse_expr(toks: &[Tok], line: usize) -> Result<Ex, String> {
    let mut p = Parser::new(toks, line);
    let e = p.expr_list()?;
    if !p.done() {
        return p.err("unexpected text after the expression");
    }
    Ok(e)
}

// =================================================================================================
// the series program: a hash-consed graph of typed nodes
// =================================================================================================

/// Node index.
type Id = u32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ty {
    /// a Python number (per parameter set)
    Num,
    /// float series
    F,
    /// boolean series
    B,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Un {
    Neg,
    Abs,
    Not,
    Trunc,
    Sqrt,
    IsNan,
    NotNan,
    ToBool,
    ToF,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Bin {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Pow,
    Maximum,
    Minimum,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Cmp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Logic {
    And,
    Or,
    Xor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Roll {
    Mean,
    Sum,
    Std,
    Var,
    Max,
    Min,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum DecayKind {
    Span,
    Alpha,
    Com,
}

/// `NONE` in an optional argument slot.
const NONE: Id = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Op {
    Const(u64),
    Param(u16),
    /// 0 open, 1 high, 2 low, 3 close, 4 volume
    Col(u8),
    /// 0 dayofweek, 1 day, 2 month, 3 year
    Cal(u8),
    /// a number repeated over every bar
    Full(Id),
    /// a boolean constant repeated over every bar
    FullB(bool),
    Un(Un, Id),
    Bin(Bin, Id, Id),
    Cmp(Cmp, Id, Id),
    Logic(Logic, Id, Id),
    /// s.where(cond, other)
    Where(Id, Id, Id),
    /// np.where(cond, a, b)
    Select(Id, Id, Id),
    Fillna(Id, Id),
    /// s.replace(from, to)
    Replace(Id, Id, Id),
    /// s.clip(lower, upper) (NONE = no bound)
    Clip(Id, Id, Id),
    /// s.shift(k, fill_value) (fill NONE = NaN)
    Shift(Id, Id, Id),
    Diff(Id, Id),
    PctChange(Id, Id),
    CumSum(Id),
    /// rolling(window=n, min_periods=minp (NONE = n)).kind(ddof)
    Rolling(Roll, Id, Id, Id, u8),
    /// ewm(<kind>=value, adjust, min_periods).mean()
    Ewm(Id, DecayKind, Id, Id, bool),
    TrueRange,
    PctRank(Id, Id),
    Streak(Id, bool),
}

#[derive(Clone, Debug)]
struct Node {
    op: Op,
    ty: Ty,
    /// bit k set: depends on parameter k
    deps: u64,
}

/// A compiled strategy body: the node graph and the four output nodes (`le, lx, se, sx`).
#[derive(Clone, Debug)]
pub struct Program {
    nodes: Vec<Node>,
    outputs: [Id; 4],
    /// nodes the outputs need, in evaluation order
    order: Vec<Id>,
    /// scalar nodes used as windows (>= 1), shifts (>= 0), and the line they come from
    checks: Vec<(Id, Check, usize)>,
    /// parameters that no output depends on
    pub unused: Vec<String>,
    /// rolling std/var windows (scalar nodes) for the small-window warning
    std_windows: Vec<Id>,
}

#[derive(Clone, Copy, Debug)]
enum Check {
    Window,
    Shift,
}

/// Compile-time value.
#[derive(Clone, Debug)]
enum Val {
    Node(Id),
    BoolLit(bool),
    NoneV,
    Str(String),
    Tuple(Vec<Val>),
    List(Vec<Val>),
    /// df, p, np, pd, df.index, np.lib..., a helper function
    Obj(&'static str),
    Helper(&'static str),
    Method(Box<Val>, String),
    Rolling(Id, Id, Id),
    Ewm(Id, DecayKind, Id, Id, bool),
}

struct Builder<'a> {
    nodes: Vec<Node>,
    index: HashMap<Op, Id>,
    params: &'a [String],
    line: usize,
    checks: Vec<(Id, Check, usize)>,
    std_windows: Vec<Id>,
}

const HELPERS: [&str; 19] = [
    "sma", "ema", "stdev", "zscore", "roc", "rsi", "atr", "adx", "macd", "stoch", "hh", "ll", "clv", "crossover", "crossunder", "pct_rank", "eff_ratio", "up_streak", "down_streak",
];

impl<'a> Builder<'a> {
    fn err<T>(&self, msg: impl std::fmt::Display) -> Result<T, String> {
        Err(format!("line {}: {}", self.line, msg))
    }

    fn add(&mut self, op: Op, ty: Ty) -> Id {
        if let Some(&id) = self.index.get(&op) {
            return id;
        }
        let args: Vec<Id> = match op {
            Op::Const(_) | Op::Param(_) | Op::Col(_) | Op::Cal(_) | Op::FullB(_) | Op::TrueRange => vec![],
            Op::Full(a) | Op::Un(_, a) | Op::CumSum(a) | Op::Streak(a, _) => vec![a],
            Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Logic(_, a, b) | Op::Fillna(a, b) | Op::Diff(a, b) | Op::PctChange(a, b) | Op::PctRank(a, b) => vec![a, b],
            Op::Where(a, b, c) | Op::Select(a, b, c) | Op::Replace(a, b, c) | Op::Clip(a, b, c) | Op::Shift(a, b, c) => vec![a, b, c],
            Op::Rolling(_, a, b, c, _) => vec![a, b, c],
            Op::Ewm(a, _, b, c, _) => vec![a, b, c],
        };
        let mut deps = if let Op::Param(k) = op { 1u64 << k } else { 0 };
        for a in args {
            if a != NONE {
                deps |= self.nodes[a as usize].deps;
            }
        }
        let id = self.nodes.len() as Id;
        self.nodes.push(Node { op, ty, deps });
        self.index.insert(op, id);
        id
    }
    fn num(&mut self, v: f64) -> Id {
        self.add(Op::Const(v.to_bits()), Ty::Num)
    }
    fn ty(&self, id: Id) -> Ty {
        self.nodes[id as usize].ty
    }

    /// A value as a node usable in arithmetic (booleans become numbers, as in Python/pandas).
    fn as_node(&mut self, v: &Val) -> Result<Id, String> {
        match v {
            Val::Node(id) => Ok(*id),
            Val::BoolLit(b) => Ok(self.num(if *b { 1.0 } else { 0.0 })),
            Val::Obj("np.nan") => Ok(self.num(f64::NAN)),
            Val::Obj("np.inf") => Ok(self.num(f64::INFINITY)),
            other => self.err(format!("expected a number or a series, got {}", describe(other))),
        }
    }
    fn as_scalar(&mut self, v: &Val, what: &str) -> Result<Id, String> {
        let id = self.as_node(v)?;
        if self.ty(id) != Ty::Num {
            return self.err(format!("{} must be a number, not a series", what));
        }
        Ok(id)
    }
    fn as_series(&mut self, v: &Val, what: &str) -> Result<Id, String> {
        let id = self.as_node(v)?;
        if self.ty(id) == Ty::Num {
            return self.err(format!("{} must be a series", what));
        }
        Ok(id)
    }
    /// float view: a boolean series becomes 0/1
    fn float(&mut self, id: Id) -> Id {
        if self.ty(id) == Ty::B {
            self.add(Op::Un(Un::ToF, id), Ty::F)
        } else {
            id
        }
    }
    fn window(&mut self, v: &Val, what: &str) -> Result<Id, String> {
        let id = self.as_scalar(v, what)?;
        self.checks.push((id, Check::Window, self.line));
        Ok(id)
    }
    fn int_of(&mut self, v: &Val, what: &str) -> Result<Id, String> {
        let id = self.as_scalar(v, what)?;
        Ok(self.add(Op::Un(Un::Trunc, id), Ty::Num))
    }

    fn arith(&mut self, op: Bin, a: &Val, b: &Val) -> Result<Val, String> {
        let (a, b) = (self.as_node(a)?, self.as_node(b)?);
        let (a, b) = (self.float(a), self.float(b));
        let ty = if self.ty(a) == Ty::Num && self.ty(b) == Ty::Num { Ty::Num } else { Ty::F };
        Ok(Val::Node(self.add(Op::Bin(op, a, b), ty)))
    }
    fn compare(&mut self, op: Cmp, a: &Val, b: &Val) -> Result<Val, String> {
        let (a, b) = (self.as_node(a)?, self.as_node(b)?);
        let (a, b) = (self.float(a), self.float(b));
        let ty = if self.ty(a) == Ty::Num && self.ty(b) == Ty::Num { Ty::Num } else { Ty::B };
        Ok(Val::Node(self.add(Op::Cmp(op, a, b), ty)))
    }
    fn logic(&mut self, op: Logic, a: &Val, b: &Val) -> Result<Val, String> {
        let (a, b) = (self.as_node(a)?, self.as_node(b)?);
        for x in [a, b] {
            if self.ty(x) == Ty::F {
                return self.err("'&', '|' and '^' need boolean series (compare first, e.g. (a > b) & (c < d))");
            }
        }
        if self.ty(a) == Ty::Num && self.ty(b) == Ty::Num {
            // Python ints: bitwise on 0/1 truth values only
            let (ta, tb) = (self.truth(a), self.truth(b));
            let one = self.num(1.0);
            let x = match op {
                Logic::And => self.add(Op::Bin(Bin::Mul, ta, tb), Ty::Num),
                Logic::Or => self.add(Op::Bin(Bin::Maximum, ta, tb), Ty::Num),
                Logic::Xor => {
                    let s = self.add(Op::Bin(Bin::Add, ta, tb), Ty::Num);
                    let two = self.num(2.0);
                    let m = self.add(Op::Bin(Bin::Mod, s, two), Ty::Num);
                    return Ok(Val::Node(self.add(Op::Cmp(Cmp::Eq, m, one), Ty::Num)));
                }
            };
            return Ok(Val::Node(x));
        }
        let a = self.bool_series(a);
        let b = self.bool_series(b);
        Ok(Val::Node(self.add(Op::Logic(op, a, b), Ty::B)))
    }
    /// scalar truth (0/1)
    fn truth(&mut self, a: Id) -> Id {
        let z = self.num(0.0);
        self.add(Op::Cmp(Cmp::Ne, a, z), Ty::Num)
    }
    fn bool_series(&mut self, a: Id) -> Id {
        match self.ty(a) {
            Ty::B => a,
            Ty::F => self.add(Op::Un(Un::ToBool, a), Ty::B),
            Ty::Num => {
                let t = self.truth(a);
                let f = self.add(Op::Full(t), Ty::F);
                self.add(Op::Un(Un::ToBool, f), Ty::B)
            }
        }
    }
    fn col(&mut self, k: u8) -> Id {
        self.add(Op::Col(k), Ty::F)
    }

    // ---------------------------------------------------------------- helper library expansions

    fn rolling(&mut self, kind: Roll, s: Id, n: Id, minp: Id, ddof: u8) -> Id {
        if matches!(kind, Roll::Std | Roll::Var) {
            self.std_windows.push(n);
        }
        let s = self.float(s);
        self.add(Op::Rolling(kind, s, n, minp, ddof), Ty::F)
    }
    fn ewm(&mut self, s: Id, kind: DecayKind, v: Id, minp: Id, adjust: bool) -> Id {
        let s = self.float(s);
        self.add(Op::Ewm(s, kind, v, minp, adjust), Ty::F)
    }
    fn bin(&mut self, op: Bin, a: Id, b: Id) -> Id {
        let ty = if self.ty(a) == Ty::Num && self.ty(b) == Ty::Num { Ty::Num } else { Ty::F };
        self.add(Op::Bin(op, a, b), ty)
    }
    fn zero_to_nan(&mut self, s: Id) -> Id {
        let (z, nan) = (self.num(0.0), self.num(f64::NAN));
        self.add(Op::Replace(s, z, nan), Ty::F)
    }
    fn inv_int(&mut self, n: Id) -> Id {
        // 1.0 / int(n)
        let one = self.num(1.0);
        self.add(Op::Bin(Bin::Div, one, n), Ty::Num)
    }
    fn h_atr(&mut self, n: Id) -> Id {
        let tr = self.add(Op::TrueRange, Ty::F);
        let a = self.inv_int(n);
        self.ewm(tr, DecayKind::Alpha, a, n, false)
    }
    fn h_ema(&mut self, s: Id, n: Id) -> Id {
        self.ewm(s, DecayKind::Span, n, n, false)
    }

    /// Calls a library helper (the arguments are evaluated as the Python helper does: windows through `int()`).
    fn helper(&mut self, name: &str, args: &[Val], kw: &[(String, Val)]) -> Result<Val, String> {
        let arg = |i: usize, key: &str| -> Option<Val> { args.get(i).cloned().or_else(|| kw.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())) };
        let need = |b: &Self, i: usize, key: &str| -> Result<Val, String> { arg(i, key).ok_or_else(|| format!("line {}: {}() is missing argument '{}'", b.line, name, key)) };
        let n_of = |b: &mut Self, i: usize, key: &str| -> Result<Id, String> {
            let v = need(b, i, key)?;
            let t = b.int_of(&v, key)?;
            b.checks.push((t, Check::Window, b.line));
            Ok(t)
        };
        let series = |b: &mut Self, i: usize, key: &str| -> Result<Id, String> {
            let v = need(b, i, key)?;
            let id = b.as_series(&v, key)?;
            Ok(b.float(id))
        };
        let (open_, high, low, close) = (self.col(0), self.col(1), self.col(2), self.col(3));
        let _ = open_;
        let out = match name {
            "sma" => {
                let (s, n) = (series(self, 0, "s")?, n_of(self, 1, "n")?);
                Val::Node(self.rolling(Roll::Mean, s, n, n, 0))
            }
            "ema" => {
                let (s, n) = (series(self, 0, "s")?, n_of(self, 1, "n")?);
                Val::Node(self.h_ema(s, n))
            }
            "stdev" => {
                let (s, n) = (series(self, 0, "s")?, n_of(self, 1, "n")?);
                Val::Node(self.rolling(Roll::Std, s, n, n, 0))
            }
            "zscore" => {
                let (s, n) = (series(self, 0, "s")?, n_of(self, 1, "n")?);
                let m = self.rolling(Roll::Mean, s, n, n, 0);
                let sd = self.rolling(Roll::Std, s, n, n, 0);
                let d = self.bin(Bin::Sub, s, m);
                let sd = self.zero_to_nan(sd);
                Val::Node(self.bin(Bin::Div, d, sd))
            }
            "roc" => {
                let (s, n) = (series(self, 0, "s")?, n_of(self, 1, "n")?);
                Val::Node(self.add(Op::PctChange(s, n), Ty::F))
            }
            "rsi" => {
                let (s, n) = (series(self, 0, "s")?, n_of(self, 1, "n")?);
                Val::Node(self.h_rsi(s, n))
            }
            "atr" => {
                let n = n_of(self, 0, "n")?;
                Val::Node(self.h_atr(n))
            }
            "adx" => {
                let n = n_of(self, 0, "n")?;
                Val::Node(self.h_adx(n, high, low))
            }
            "macd" => {
                let s = series(self, 0, "s")?;
                let (f, sl, sg) = (n_of(self, 1, "fast")?, n_of(self, 2, "slow")?, n_of(self, 3, "sig")?);
                let (ef, es) = (self.h_ema(s, f), self.h_ema(s, sl));
                let line = self.bin(Bin::Sub, ef, es);
                let signal = self.ewm(line, DecayKind::Span, sg, sg, false);
                let hist = self.bin(Bin::Sub, line, signal);
                Val::Tuple(vec![Val::Node(line), Val::Node(signal), Val::Node(hist)])
            }
            "stoch" => {
                let n = n_of(self, 0, "n")?;
                let k = match arg(1, "k") {
                    Some(v) => {
                        let t = self.int_of(&v, "k")?;
                        self.checks.push((t, Check::Window, self.line));
                        t
                    }
                    None => self.num(3.0),
                };
                let ll_ = self.rolling(Roll::Min, low, n, n, 0);
                let hh_ = self.rolling(Roll::Max, high, n, n, 0);
                let hund = self.num(100.0);
                let d = self.bin(Bin::Sub, close, ll_);
                let num = self.bin(Bin::Mul, hund, d);
                let rng = self.bin(Bin::Sub, hh_, ll_);
                let rng = self.zero_to_nan(rng);
                let raw = self.bin(Bin::Div, num, rng);
                Val::Node(self.rolling(Roll::Mean, raw, k, k, 0))
            }
            "hh" | "ll" => {
                let n = n_of(self, 0, "n")?;
                let one = self.num(1.0);
                let src = if name == "hh" { high } else { low };
                let s = self.add(Op::Shift(src, one, NONE), Ty::F);
                Val::Node(self.rolling(if name == "hh" { Roll::Max } else { Roll::Min }, s, n, n, 0))
            }
            "clv" => {
                let a = self.bin(Bin::Sub, close, low);
                let r = self.bin(Bin::Sub, high, low);
                let r = self.zero_to_nan(r);
                let v = self.bin(Bin::Div, a, r);
                let half = self.num(0.5);
                Val::Node(self.add(Op::Fillna(v, half), Ty::F))
            }
            "crossover" | "crossunder" => {
                let a = series(self, 0, "a")?;
                let bv = need(self, 1, "b")?;
                let b0 = self.as_node(&bv)?;
                // b = pd.Series(b, index=a.index) if np.isscalar(b) else b
                let b = if self.ty(b0) == Ty::Num { self.add(Op::Full(b0), Ty::F) } else { self.float(b0) };
                let one = self.num(1.0);
                let (a1, b1) = (self.add(Op::Shift(a, one, NONE), Ty::F), self.add(Op::Shift(b, one, NONE), Ty::F));
                let (now, before) = if name == "crossover" { (Cmp::Gt, Cmp::Le) } else { (Cmp::Lt, Cmp::Ge) };
                let x = self.add(Op::Cmp(now, a, b), Ty::B);
                let y = self.add(Op::Cmp(before, a1, b1), Ty::B);
                Val::Node(self.add(Op::Logic(Logic::And, x, y), Ty::B))
            }
            "pct_rank" => {
                let (s, n) = (series(self, 0, "s")?, n_of(self, 1, "n")?);
                Val::Node(self.add(Op::PctRank(s, n), Ty::F))
            }
            "eff_ratio" => {
                let (s, n) = (series(self, 0, "s")?, n_of(self, 1, "n")?);
                let one = self.num(1.0);
                let dn = self.add(Op::Diff(s, n), Ty::F);
                let dn = self.add(Op::Un(Un::Abs, dn), Ty::F);
                let d1 = self.add(Op::Diff(s, one), Ty::F);
                let d1 = self.add(Op::Un(Un::Abs, d1), Ty::F);
                let sum = self.rolling(Roll::Sum, d1, n, n, 0);
                let sum = self.zero_to_nan(sum);
                Val::Node(self.bin(Bin::Div, dn, sum))
            }
            "up_streak" | "down_streak" => {
                let s = series(self, 0, "s")?;
                Val::Node(self.add(Op::Streak(s, name == "up_streak"), Ty::F))
            }
            _ => return self.err(format!("unknown helper {}", name)),
        };
        Ok(out)
    }

    fn h_rsi(&mut self, s: Id, n: Id) -> Id {
        let one = self.num(1.0);
        let d = self.add(Op::Diff(s, one), Ty::F);
        let z = self.num(0.0);
        let g = self.add(Op::Clip(d, z, NONE), Ty::F);
        let lc = self.add(Op::Clip(d, NONE, z), Ty::F);
        let l = self.add(Op::Un(Un::Neg, lc), Ty::F);
        let a = self.inv_int(n);
        let ag = self.ewm(g, DecayKind::Alpha, a, n, false);
        let al = self.ewm(l, DecayKind::Alpha, a, n, false);
        let aln = self.zero_to_nan(al);
        let rs = self.bin(Bin::Div, ag, aln);
        let hund = self.num(100.0);
        let opr = self.bin(Bin::Add, one, rs);
        let q = self.bin(Bin::Div, hund, opr);
        let v = self.bin(Bin::Sub, hund, q);
        let cond = self.add(Op::Cmp(Cmp::Ne, al, z), Ty::B);
        self.add(Op::Where(v, cond, hund), Ty::F)
    }

    fn h_adx(&mut self, n: Id, high: Id, low: Id) -> Id {
        let one = self.num(1.0);
        let z = self.num(0.0);
        let up = self.add(Op::Diff(high, one), Ty::F);
        let ld = self.add(Op::Diff(low, one), Ty::F);
        let dn = self.add(Op::Un(Un::Neg, ld), Ty::F);
        let c1 = self.add(Op::Cmp(Cmp::Gt, up, dn), Ty::B);
        let c2 = self.add(Op::Cmp(Cmp::Gt, up, z), Ty::B);
        let cu = self.add(Op::Logic(Logic::And, c1, c2), Ty::B);
        let pdm = self.add(Op::Where(up, cu, z), Ty::F);
        let c3 = self.add(Op::Cmp(Cmp::Gt, dn, up), Ty::B);
        let c4 = self.add(Op::Cmp(Cmp::Gt, dn, z), Ty::B);
        let cd = self.add(Op::Logic(Logic::And, c3, c4), Ty::B);
        let mdm = self.add(Op::Where(dn, cd, z), Ty::F);
        let a = self.h_atr(n);
        let al = self.inv_int(n);
        let hund = self.num(100.0);
        let pe = self.ewm(pdm, DecayKind::Alpha, al, n, false);
        let me = self.ewm(mdm, DecayKind::Alpha, al, n, false);
        let pdi = self.bin(Bin::Mul, hund, pe);
        let pdi = self.bin(Bin::Div, pdi, a);
        let mdi = self.bin(Bin::Mul, hund, me);
        let mdi = self.bin(Bin::Div, mdi, a);
        let diff = self.bin(Bin::Sub, pdi, mdi);
        let ad = self.add(Op::Un(Un::Abs, diff), Ty::F);
        let num = self.bin(Bin::Mul, hund, ad);
        let sum = self.bin(Bin::Add, pdi, mdi);
        let sum = self.zero_to_nan(sum);
        let dx = self.bin(Bin::Div, num, sum);
        self.ewm(dx, DecayKind::Alpha, al, n, false)
    }

    // ---------------------------------------------------------------- expressions

    fn expr(&mut self, e: &Ex, env: &HashMap<String, Val>) -> Result<Val, String> {
        match e {
            Ex::Num(v) => Ok(Val::Node(self.num(*v))),
            Ex::Str(s) => Ok(Val::Str(s.clone())),
            Ex::Bool(b) => Ok(Val::BoolLit(*b)),
            Ex::NoneLit => Ok(Val::NoneV),
            Ex::Name(n) => env.get(n).cloned().ok_or_else(|| format!("line {}: unknown name '{}'", self.line, n)),
            Ex::Tuple(v) => Ok(Val::Tuple(v.iter().map(|x| self.expr(x, env)).collect::<Result<_, _>>()?)),
            Ex::List(v) => Ok(Val::List(v.iter().map(|x| self.expr(x, env)).collect::<Result<_, _>>()?)),
            Ex::Dict(_) => self.err("dict literals are only allowed in domain() and default_params()"),
            Ex::Index(obj, key) => {
                let o = self.expr(obj, env)?;
                let k = self.expr(key, env)?;
                match (&o, &k) {
                    (Val::Obj("p"), Val::Str(name)) => {
                        let pos = self.params.iter().position(|q| q == name).ok_or_else(|| format!("line {}: p[{:?}] is not in domain()", self.line, name))?;
                        Ok(Val::Node(self.add(Op::Param(pos as u16), Ty::Num)))
                    }
                    (Val::Obj("df"), Val::Str(c)) => match c.as_str() {
                        "open" => Ok(Val::Node(self.col(0))),
                        "high" => Ok(Val::Node(self.col(1))),
                        "low" => Ok(Val::Node(self.col(2))),
                        "close" => Ok(Val::Node(self.col(3))),
                        "volume" => Ok(Val::Node(self.col(4))),
                        _ => self.err(format!("df has no column {:?}", c)),
                    },
                    (Val::Tuple(items), Val::Node(i)) | (Val::List(items), Val::Node(i)) => {
                        let i = *i;
                        match self.nodes[i as usize].op {
                            Op::Const(bits) => {
                                let v = f64::from_bits(bits);
                                let k = if v < 0.0 { items.len() as f64 + v } else { v };
                                items.get(k as usize).cloned().ok_or_else(|| format!("line {}: index out of range", self.line))
                            }
                            _ => self.err("only constant indices into a tuple"),
                        }
                    }
                    _ => self.err(format!("cannot index {} with {}", describe(&o), describe(&k))),
                }
            }
            Ex::Attr(obj, name) => {
                let o = self.expr(obj, env)?;
                self.attr(o, name)
            }
            Ex::Call(f, args, kw) => {
                let fv = self.expr(f, env)?;
                let args: Vec<Val> = args.iter().map(|a| self.expr(a, env)).collect::<Result<_, _>>()?;
                let kw: Vec<(String, Val)> = kw.iter().map(|(k, a)| Ok((k.clone(), self.expr(a, env)?))).collect::<Result<_, String>>()?;
                self.call(fv, &args, &kw)
            }
            Ex::Unary(op, a) => {
                let v = self.expr(a, env)?;
                match op.as_str() {
                    "+" => Ok(v),
                    "-" => {
                        let id = self.as_node(&v)?;
                        let id = self.float(id);
                        let ty = self.ty(id);
                        Ok(Val::Node(self.add(Op::Un(Un::Neg, id), ty)))
                    }
                    _ => {
                        // ~: boolean NOT for boolean series; Python ints: -(x+1)
                        let id = self.as_node(&v)?;
                        match self.ty(id) {
                            Ty::B => Ok(Val::Node(self.add(Op::Un(Un::Not, id), Ty::B))),
                            Ty::F => self.err("'~' of a float series (use it on comparisons)"),
                            Ty::Num => {
                                if let Val::BoolLit(b) = v {
                                    // ~True == -2 in Python; pandas users mean "not" only for series
                                    let x = if b { -2.0 } else { -1.0 };
                                    return Ok(Val::Node(self.num(x)));
                                }
                                let one = self.num(1.0);
                                let s = self.add(Op::Bin(Bin::Add, id, one), Ty::Num);
                                Ok(Val::Node(self.add(Op::Un(Un::Neg, s), Ty::Num)))
                            }
                        }
                    }
                }
            }
            Ex::Bin(op, a, b) => {
                let (va, vb) = (self.expr(a, env)?, self.expr(b, env)?);
                self.binop(op, &va, &vb)
            }
            Ex::Cmp(a, rest) => {
                if rest.len() > 1 {
                    return self.err("chained comparisons (a < b < c) are not supported");
                }
                let va = self.expr(a, env)?;
                let vb = self.expr(&rest[0].1, env)?;
                let op = match rest[0].0.as_str() {
                    "<" => Cmp::Lt,
                    "<=" => Cmp::Le,
                    ">" => Cmp::Gt,
                    ">=" => Cmp::Ge,
                    "==" => Cmp::Eq,
                    _ => Cmp::Ne,
                };
                self.compare(op, &va, &vb)
            }
            Ex::BoolOp(op, items) => {
                // Python and/or: only on numbers (on a series pandas raises "truth value is ambiguous")
                let mut acc: Option<Id> = None;
                for it in items {
                    let v = self.expr(it, env)?;
                    let id = self.as_scalar(&v, "an operand of and/or")?;
                    let t = self.truth(id);
                    acc = Some(match acc {
                        None => t,
                        Some(a) => self.add(Op::Bin(if op == "and" { Bin::Mul } else { Bin::Maximum }, a, t), Ty::Num),
                    });
                }
                Ok(Val::Node(acc.unwrap()))
            }
            Ex::Not(a) => {
                let v = self.expr(a, env)?;
                let id = self.as_scalar(&v, "the operand of not")?;
                let z = self.num(0.0);
                Ok(Val::Node(self.add(Op::Cmp(Cmp::Eq, id, z), Ty::Num)))
            }
            Ex::IfExp(c, a, b) => {
                let cv = self.expr(c, env)?;
                let cid = self.as_scalar(&cv, "the condition of 'x if c else y'")?;
                let (va, vb) = (self.expr(a, env)?, self.expr(b, env)?);
                let (ia, ib) = (self.as_node(&va)?, self.as_node(&vb)?);
                if self.ty(ia) != Ty::Num || self.ty(ib) != Ty::Num {
                    return self.err("'x if c else y' is supported for numbers only");
                }
                // a select on numbers: t * a + (1 - t) * b with t the truth value of the condition
                let t = self.truth(cid);
                let one = self.num(1.0);
                let nt = self.add(Op::Bin(Bin::Sub, one, t), Ty::Num);
                let x = self.add(Op::Bin(Bin::Mul, t, ia), Ty::Num);
                let y = self.add(Op::Bin(Bin::Mul, nt, ib), Ty::Num);
                Ok(Val::Node(self.add(Op::Bin(Bin::Add, x, y), Ty::Num)))
            }
        }
    }

    fn binop(&mut self, op: &str, a: &Val, b: &Val) -> Result<Val, String> {
        match op {
            "+" => self.arith(Bin::Add, a, b),
            "-" => self.arith(Bin::Sub, a, b),
            "*" => self.arith(Bin::Mul, a, b),
            "/" => self.arith(Bin::Div, a, b),
            "//" => self.arith(Bin::FloorDiv, a, b),
            "%" => self.arith(Bin::Mod, a, b),
            "**" => self.arith(Bin::Pow, a, b),
            "&" => self.logic(Logic::And, a, b),
            "|" => self.logic(Logic::Or, a, b),
            "^" => self.logic(Logic::Xor, a, b),
            other => self.err(format!("operator '{}' is not supported", other)),
        }
    }

    fn attr(&mut self, o: Val, name: &str) -> Result<Val, String> {
        Ok(match (&o, name) {
            (Val::Obj("df"), "index") => Val::Obj("df.index"),
            (Val::Obj("df"), c) if ["open", "high", "low", "close", "volume"].contains(&c) => {
                Val::Node(self.col(["open", "high", "low", "close", "volume"].iter().position(|x| *x == c).unwrap() as u8))
            }
            (Val::Obj("df.index"), "dayofweek") | (Val::Obj("df.index"), "weekday") => Val::Node(self.add(Op::Cal(0), Ty::F)),
            (Val::Obj("df.index"), "day") => Val::Node(self.add(Op::Cal(1), Ty::F)),
            (Val::Obj("df.index"), "month") => Val::Node(self.add(Op::Cal(2), Ty::F)),
            (Val::Obj("df.index"), "year") => Val::Node(self.add(Op::Cal(3), Ty::F)),
            (Val::Obj("np"), "nan") | (Val::Obj("np"), "NaN") => Val::Node(self.num(f64::NAN)),
            (Val::Obj("np"), "inf") => Val::Node(self.num(f64::INFINITY)),
            (Val::Obj("np"), f) if ["where", "maximum", "minimum", "abs", "sqrt", "isnan", "isscalar"].contains(&f) => Val::Obj(leak(format!("np.{}", f))),
            (Val::Obj("np"), "float64") | (Val::Obj("np"), "int64") | (Val::Obj("np"), "bool_") => Val::Obj(leak(format!("np.{}", name))),
            (Val::Obj("pd"), "Series") => Val::Obj("pd.Series"),
            (Val::Node(id), "values") => Val::Node(*id),
            (Val::Node(id), "index") if self.ty(*id) != Ty::Num => Val::Obj("df.index"),
            (Val::Node(_), _) | (Val::Rolling(..), _) | (Val::Ewm(..), _) => Val::Method(Box::new(o.clone()), name.to_string()),
            _ => return self.err(format!("{} has no attribute '{}' (or it is not supported)", describe(&o), name)),
        })
    }

    fn call(&mut self, f: Val, args: &[Val], kw: &[(String, Val)]) -> Result<Val, String> {
        let arg = |i: usize, key: &str| -> Option<Val> { args.get(i).cloned().or_else(|| kw.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())) };
        let known = |keys: &[&str]| -> Result<(), String> {
            for (k, _) in kw {
                if !keys.contains(&k.as_str()) {
                    return Err(format!("keyword argument '{}' is not supported here", k));
                }
            }
            Ok(())
        };
        match f {
            Val::Helper(name) => self.helper(name, args, kw),
            Val::Obj("int") => {
                let v = arg(0, "x").ok_or_else(|| format!("line {}: int() needs an argument", self.line))?;
                Ok(Val::Node(self.int_of(&v, "int()")?))
            }
            Val::Obj("float") => {
                let v = arg(0, "x").ok_or_else(|| format!("line {}: float() needs an argument", self.line))?;
                Ok(Val::Node(self.as_scalar(&v, "float()")?))
            }
            Val::Obj("abs") | Val::Obj("np.abs") => {
                let v = arg(0, "x").ok_or_else(|| format!("line {}: abs() needs an argument", self.line))?;
                let id = self.as_node(&v)?;
                let id = self.float(id);
                let ty = self.ty(id);
                Ok(Val::Node(self.add(Op::Un(Un::Abs, id), ty)))
            }
            Val::Obj("np.sqrt") => {
                let v = arg(0, "x").ok_or_else(|| format!("line {}: np.sqrt() needs an argument", self.line))?;
                let id = self.as_node(&v)?;
                let id = self.float(id);
                let ty = self.ty(id);
                Ok(Val::Node(self.add(Op::Un(Un::Sqrt, id), ty)))
            }
            Val::Obj("np.isnan") => {
                let v = arg(0, "x").ok_or_else(|| format!("line {}: np.isnan() needs an argument", self.line))?;
                let id = self.as_series(&v, "np.isnan()")?;
                Ok(Val::Node(self.add(Op::Un(Un::IsNan, id), Ty::B)))
            }
            Val::Obj("min") | Val::Obj("max") | Val::Obj("np.maximum") | Val::Obj("np.minimum") => {
                let name = if let Val::Obj(n) = f { n } else { "" };
                if args.len() != 2 {
                    return self.err(format!("{}() with two arguments only", name));
                }
                let (a, b) = (self.as_node(&args[0])?, self.as_node(&args[1])?);
                let (a, b) = (self.float(a), self.float(b));
                let both_num = self.ty(a) == Ty::Num && self.ty(b) == Ty::Num;
                if (name == "min" || name == "max") && !both_num {
                    return self.err("min()/max() of series: use np.minimum / np.maximum");
                }
                let op = if name.ends_with("max") || name.ends_with("maximum") { Bin::Maximum } else { Bin::Minimum };
                Ok(Val::Node(self.bin(op, a, b)))
            }
            Val::Obj("np.where") => {
                if args.len() != 3 {
                    return self.err("np.where(cond, a, b) needs three arguments");
                }
                let c = self.as_node(&args[0])?;
                let c = self.bool_series(c);
                let (a, b) = (self.as_node(&args[1])?, self.as_node(&args[2])?);
                let (a, b) = (self.float(a), self.float(b));
                Ok(Val::Node(self.add(Op::Select(c, a, b), Ty::F)))
            }
            Val::Obj("pd.Series") => {
                known(&["index", "dtype"]).map_err(|e| format!("line {}: pd.Series: {}", self.line, e))?;
                match kw.iter().find(|(k, _)| k == "index") {
                    Some((_, Val::Obj("df.index"))) => {}
                    _ => return self.err("pd.Series(x, index=df.index) is the only supported form"),
                }
                let v = arg(0, "data").ok_or_else(|| format!("line {}: pd.Series() needs data", self.line))?;
                match v {
                    Val::BoolLit(b) => Ok(Val::Node(self.add(Op::FullB(b), Ty::B))),
                    other => {
                        let id = self.as_node(&other)?;
                        if self.ty(id) == Ty::Num {
                            Ok(Val::Node(self.add(Op::Full(id), Ty::F)))
                        } else {
                            Ok(Val::Node(id))
                        }
                    }
                }
            }
            Val::Method(recv, name) => self.method(*recv, &name, args, kw),
            other => self.err(format!("{} cannot be called (or is not supported)", describe(&other))),
        }
    }

    fn method(&mut self, recv: Val, name: &str, args: &[Val], kw: &[(String, Val)]) -> Result<Val, String> {
        let arg = |i: usize, key: &str| -> Option<Val> { args.get(i).cloned().or_else(|| kw.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())) };
        let line = self.line;
        let check_kw = |keys: &[&str]| -> Result<(), String> {
            for (k, _) in kw {
                if !keys.contains(&k.as_str()) {
                    return Err(format!("line {}: .{}(): keyword '{}' is not supported", line, name, k));
                }
            }
            Ok(())
        };
        match recv {
            Val::Rolling(s, n, minp) => {
                let kind = match name {
                    "mean" => Roll::Mean,
                    "sum" => Roll::Sum,
                    "std" => Roll::Std,
                    "var" => Roll::Var,
                    "max" => Roll::Max,
                    "min" => Roll::Min,
                    _ => return self.err(format!(".rolling(...).{}() is not supported", name)),
                };
                check_kw(&["ddof"])?;
                let ddof = match (kind, arg(0, "ddof")) {
                    (Roll::Std | Roll::Var, Some(v)) => {
                        let id = self.as_scalar(&v, "ddof")?;
                        match self.nodes[id as usize].op {
                            Op::Const(b) if f64::from_bits(b) >= 0.0 && f64::from_bits(b).fract() == 0.0 => f64::from_bits(b) as u8,
                            _ => return self.err("ddof must be a constant whole number"),
                        }
                    }
                    (Roll::Std | Roll::Var, None) => 1,
                    _ => 0,
                };
                Ok(Val::Node(self.rolling(kind, s, n, minp, ddof)))
            }
            Val::Ewm(s, k, v, minp, adjust) => {
                if name != "mean" {
                    return self.err(format!(".ewm(...).{}() is not supported (only mean)", name));
                }
                Ok(Val::Node(self.ewm(s, k, v, minp, adjust)))
            }
            Val::Node(s) => {
                let ty = self.ty(s);
                if ty == Ty::Num {
                    return self.err(format!("a number has no method .{}()", name));
                }
                match name {
                    "shift" => {
                        check_kw(&["periods", "fill_value"])?;
                        let k = match arg(0, "periods") {
                            Some(v) => self.as_scalar(&v, "periods")?,
                            None => self.num(1.0),
                        };
                        self.checks.push((k, Check::Shift, self.line));
                        let fill = match arg(1, "fill_value") {
                            None | Some(Val::NoneV) => {
                                if ty == Ty::B {
                                    return self.err("shift() of a boolean series needs fill_value=False (otherwise pandas makes it an object series)");
                                }
                                NONE
                            }
                            Some(Val::BoolLit(b)) => self.num(if b { 1.0 } else { 0.0 }),
                            Some(v) => self.as_scalar(&v, "fill_value")?,
                        };
                        Ok(Val::Node(self.add(Op::Shift(s, k, fill), ty)))
                    }
                    "diff" | "pct_change" => {
                        check_kw(&["periods"])?;
                        let k = match arg(0, "periods") {
                            Some(v) => self.as_scalar(&v, "periods")?,
                            None => self.num(1.0),
                        };
                        self.checks.push((k, Check::Shift, self.line));
                        let s = self.float(s);
                        Ok(Val::Node(self.add(if name == "diff" { Op::Diff(s, k) } else { Op::PctChange(s, k) }, Ty::F)))
                    }
                    "abs" => {
                        let s = self.float(s);
                        Ok(Val::Node(self.add(Op::Un(Un::Abs, s), Ty::F)))
                    }
                    "cumsum" => {
                        let s = self.float(s);
                        Ok(Val::Node(self.add(Op::CumSum(s), Ty::F)))
                    }
                    "isna" | "isnull" => Ok(Val::Node(if ty == Ty::B { self.add(Op::FullB(false), Ty::B) } else { self.add(Op::Un(Un::IsNan, s), Ty::B) })),
                    "notna" | "notnull" => Ok(Val::Node(if ty == Ty::B { self.add(Op::FullB(true), Ty::B) } else { self.add(Op::Un(Un::NotNan, s), Ty::B) })),
                    "fillna" => {
                        check_kw(&["value"])?;
                        let v = arg(0, "value").ok_or_else(|| format!("line {}: fillna() needs a value", self.line))?;
                        if ty == Ty::B {
                            return Ok(Val::Node(s));
                        }
                        if let Val::BoolLit(b) = v {
                            // float series .fillna(False): object series; only meaningful before astype(bool)
                            let fill = self.num(if b { 1.0 } else { 0.0 });
                            return Ok(Val::Node(self.add(Op::Fillna(s, fill), Ty::F)));
                        }
                        let fill = self.as_scalar(&v, "the fillna value")?;
                        Ok(Val::Node(self.add(Op::Fillna(s, fill), Ty::F)))
                    }
                    "replace" => {
                        if args.len() != 2 || !kw.is_empty() {
                            return self.err("replace(old, new) with two numbers only");
                        }
                        let (a, b) = (self.as_scalar(&args[0], "replace old")?, self.as_scalar(&args[1], "replace new")?);
                        let s = self.float(s);
                        Ok(Val::Node(self.add(Op::Replace(s, a, b), Ty::F)))
                    }
                    "clip" => {
                        check_kw(&["lower", "upper"])?;
                        let lo = match arg(0, "lower") {
                            None | Some(Val::NoneV) => NONE,
                            Some(v) => self.as_scalar(&v, "lower")?,
                        };
                        let hi = match arg(1, "upper") {
                            None | Some(Val::NoneV) => NONE,
                            Some(v) => self.as_scalar(&v, "upper")?,
                        };
                        let s = self.float(s);
                        Ok(Val::Node(self.add(Op::Clip(s, lo, hi), Ty::F)))
                    }
                    "where" | "mask" => {
                        check_kw(&["cond", "other"])?;
                        let c = arg(0, "cond").ok_or_else(|| format!("line {}: {}() needs a condition", self.line, name))?;
                        let c = self.as_node(&c)?;
                        let mut c = self.bool_series(c);
                        if name == "mask" {
                            c = self.add(Op::Un(Un::Not, c), Ty::B);
                        }
                        let other = match arg(1, "other") {
                            None => self.num(f64::NAN),
                            Some(v) => self.as_node(&v)?,
                        };
                        if ty == Ty::B {
                            return self.err("where()/mask() on a boolean series is not supported");
                        }
                        let other = self.float(other);
                        Ok(Val::Node(self.add(Op::Where(s, c, other), Ty::F)))
                    }
                    "astype" => {
                        let t = arg(0, "dtype").ok_or_else(|| format!("line {}: astype() needs a type", self.line))?;
                        let target = match &t {
                            Val::Obj("bool") | Val::Obj("np.bool_") => "bool",
                            Val::Str(s) if s == "bool" => "bool",
                            Val::Obj("float") | Val::Obj("np.float64") => "float",
                            Val::Str(s) if s.starts_with("float") => "float",
                            Val::Obj("int") | Val::Obj("np.int64") => "int",
                            Val::Str(s) if s.starts_with("int") => "int",
                            _ => return self.err("astype(bool / float / int) only"),
                        };
                        Ok(Val::Node(match (target, ty) {
                            ("bool", Ty::B) => s,
                            ("bool", _) => self.add(Op::Un(Un::ToBool, s), Ty::B),
                            (_, Ty::B) => self.add(Op::Un(Un::ToF, s), Ty::F),
                            ("float", _) => s,
                            _ => self.add(Op::Un(Un::Trunc, s), Ty::F),
                        }))
                    }
                    "between" => {
                        check_kw(&["left", "right"])?;
                        let (lo, hi) = (arg(0, "left"), arg(1, "right"));
                        let (lo, hi) = match (lo, hi) {
                            (Some(a), Some(b)) => (a, b),
                            _ => return self.err("between(left, right) needs both bounds"),
                        };
                        let sv = Val::Node(s);
                        let a = self.compare(Cmp::Ge, &sv, &lo)?;
                        let b = self.compare(Cmp::Le, &sv, &hi)?;
                        self.logic(Logic::And, &a, &b)
                    }
                    "rolling" => {
                        check_kw(&["window", "min_periods"])?;
                        let wv = arg(0, "window").ok_or_else(|| format!("line {}: rolling() needs a window", self.line))?;
                        let n = self.window(&wv, "window")?;
                        let minp = match arg(1, "min_periods") {
                            None | Some(Val::NoneV) => NONE,
                            Some(v) => self.as_scalar(&v, "min_periods")?,
                        };
                        Ok(Val::Rolling(s, n, minp))
                    }
                    "ewm" => {
                        check_kw(&["span", "alpha", "com", "adjust", "min_periods", "ignore_na"])?;
                        let mut decay = None;
                        for (k, kind) in [("span", DecayKind::Span), ("alpha", DecayKind::Alpha), ("com", DecayKind::Com)] {
                            if let Some((_, v)) = kw.iter().find(|(x, _)| x == k) {
                                if decay.is_some() {
                                    return self.err("ewm(): give one of span / alpha / com");
                                }
                                decay = Some((kind, self.as_scalar(v, k)?));
                            }
                        }
                        if decay.is_none() {
                            if let Some(v) = args.first() {
                                decay = Some((DecayKind::Com, self.as_scalar(v, "com")?));
                            }
                        }
                        let (kind, v) = decay.ok_or_else(|| format!("line {}: ewm() needs span=, alpha= or com=", self.line))?;
                        let adjust = match kw.iter().find(|(x, _)| x == "adjust") {
                            None => true,
                            Some((_, Val::BoolLit(b))) => *b,
                            _ => return self.err("adjust must be True or False"),
                        };
                        if let Some((_, val)) = kw.iter().find(|(x, _)| x == "ignore_na") {
                            if !matches!(val, Val::BoolLit(false)) {
                                return self.err("ignore_na=True is not supported");
                            }
                        }
                        let minp = match kw.iter().find(|(x, _)| x == "min_periods") {
                            None => self.num(0.0),
                            Some((_, v)) => self.as_scalar(v, "min_periods")?,
                        };
                        Ok(Val::Ewm(self.float(s), kind, v, minp, adjust))
                    }
                    "to_numpy" | "copy" => Ok(Val::Node(s)),
                    _ => self.err(format!("series method .{}() is not supported", name)),
                }
            }
            other => self.err(format!("{} has no method .{}()", describe(&other), name)),
        }
    }

    fn statement(&mut self, toks: &[Tok], env: &mut HashMap<String, Val>) -> Result<Option<Vec<Val>>, String> {
        if toks[0].is_name("return") {
            let e = parse_expr(&toks[1..], self.line)?;
            let v = self.expr(&e, env)?;
            return Ok(Some(match v {
                Val::Tuple(items) => items,
                other => vec![other],
            }));
        }
        if toks.len() == 1 && toks[0].is_name("pass") {
            return Ok(None);
        }
        if ["if", "for", "while", "def", "with", "try", "import", "from", "global", "lambda", "class"].iter().any(|k| toks[0].is_name(k)) {
            return self.err(format!("'{}' statements are not supported in the strategy body", toks[0].text()));
        }
        // augmented assignment
        if toks.len() > 2 {
            if let (Tok::Name(target), Tok::Op(op)) = (&toks[0], &toks[1]) {
                if op.len() >= 2 && op.ends_with('=') && !["==", "<=", ">=", "!="].contains(&op.as_str()) {
                    let e = parse_expr(&toks[2..], self.line)?;
                    let rhs = self.expr(&e, env)?;
                    let cur = env.get(target).cloned().ok_or_else(|| format!("line {}: '{}' is not defined", self.line, target))?;
                    let v = self.binop(&op[..op.len() - 1], &cur, &rhs)?;
                    env.insert(target.clone(), v);
                    return Ok(None);
                }
            }
        }
        // a = b = expr, with tuple targets
        let mut parts: Vec<&[Tok]> = Vec::new();
        let (mut depth, mut start) = (0i32, 0usize);
        for (i, t) in toks.iter().enumerate() {
            match t {
                Tok::Op(o) if o == "(" || o == "[" || o == "{" => depth += 1,
                Tok::Op(o) if o == ")" || o == "]" || o == "}" => depth -= 1,
                Tok::Op(o) if o == "=" && depth == 0 => {
                    parts.push(&toks[start..i]);
                    start = i + 1;
                }
                _ => {}
            }
        }
        parts.push(&toks[start..]);
        if parts.len() < 2 {
            return self.err("expected an assignment or a return");
        }
        let value_toks = parts.pop().unwrap();
        let e = parse_expr(value_toks, self.line)?;
        let value = self.expr(&e, env)?;
        for target in parts {
            let names: Vec<String> = target
                .iter()
                .filter(|t| !t.is_op(",") && !t.is_op("(") && !t.is_op(")"))
                .map(|t| match t {
                    Tok::Name(n) => Ok(n.clone()),
                    other => Err(format!("line {}: cannot assign to '{}'", self.line, other.text())),
                })
                .collect::<Result<_, _>>()?;
            let is_tuple = target.iter().any(|t| t.is_op(","));
            if is_tuple {
                let items = match &value {
                    Val::Tuple(v) | Val::List(v) => v.clone(),
                    _ => return self.err("cannot unpack a single value into several names"),
                };
                if items.len() != names.len() {
                    return self.err(format!("unpacking {} values into {} names", items.len(), names.len()));
                }
                for (n, v) in names.into_iter().zip(items) {
                    env.insert(n, v);
                }
            } else {
                env.insert(names[0].clone(), value.clone());
            }
        }
        Ok(None)
    }
}

fn describe(v: &Val) -> String {
    match v {
        Val::Node(_) => "a number or series".into(),
        Val::BoolLit(b) => (if *b { "True" } else { "False" }).to_string(),
        Val::NoneV => "None".into(),
        Val::Str(s) => format!("the string {:?}", s),
        Val::Tuple(_) => "a tuple".into(),
        Val::List(_) => "a list".into(),
        Val::Obj(o) => o.to_string(),
        Val::Helper(h) => format!("the helper {}()", h),
        Val::Method(_, m) => format!("the method .{}", m),
        Val::Rolling(..) => "a rolling window".into(),
        Val::Ewm(..) => "an ewm".into(),
    }
}

fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

// =================================================================================================
// the file: class constants, domain, default_params, signals()
// =================================================================================================

/// The helper library exactly as local_quant_ai inlines it (src/strategy_codegen.py, `_HELPER_DEFS`).
const LIBRARY: &[(&str, &str)] = &[
    ("sma", "def sma(s, n):\n    return s.rolling(int(n), min_periods=int(n)).mean()"),
    ("ema", "def ema(s, n):\n    return s.ewm(span=int(n), adjust=False, min_periods=int(n)).mean()"),
    ("stdev", "def stdev(s, n):\n    return s.rolling(int(n), min_periods=int(n)).std(ddof=0)"),
    ("zscore", "def zscore(s, n):\n    m = s.rolling(int(n), min_periods=int(n)).mean()\n    sd = s.rolling(int(n), min_periods=int(n)).std(ddof=0)\n    return (s - m) / sd.replace(0.0, np.nan)"),
    ("roc", "def roc(s, n):\n    return s.pct_change(int(n))"),
    ("rsi", "def rsi(s, n):\n    d = s.diff()\n    g = d.clip(lower=0.0)\n    l = -d.clip(upper=0.0)\n    ag = g.ewm(alpha=1.0 / int(n), adjust=False, min_periods=int(n)).mean()\n    al = l.ewm(alpha=1.0 / int(n), adjust=False, min_periods=int(n)).mean()\n    rs = ag / al.replace(0.0, np.nan)\n    return (100.0 - 100.0 / (1.0 + rs)).where(al != 0, 100.0)"),
    ("atr", "def atr(n):\n    pc = close.shift(1)\n    tr = pd.concat([high - low, (high - pc).abs(), (low - pc).abs()], axis=1).max(axis=1)\n    return tr.ewm(alpha=1.0 / int(n), adjust=False, min_periods=int(n)).mean()"),
    ("adx", "def adx(n):\n    up = high.diff()\n    dn = -low.diff()\n    pdm = up.where((up > dn) & (up > 0), 0.0)\n    mdm = dn.where((dn > up) & (dn > 0), 0.0)\n    a = atr(n)\n    pdi = 100.0 * pdm.ewm(alpha=1.0 / int(n), adjust=False, min_periods=int(n)).mean() / a\n    mdi = 100.0 * mdm.ewm(alpha=1.0 / int(n), adjust=False, min_periods=int(n)).mean() / a\n    dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0.0, np.nan)\n    return dx.ewm(alpha=1.0 / int(n), adjust=False, min_periods=int(n)).mean()"),
    ("macd", "def macd(s, fast, slow, sig):\n    line = ema(s, fast) - ema(s, slow)\n    signal = line.ewm(span=int(sig), adjust=False, min_periods=int(sig)).mean()\n    return line, signal, line - signal"),
    ("stoch", "def stoch(n, k=3):\n    ll_ = low.rolling(int(n), min_periods=int(n)).min()\n    hh_ = high.rolling(int(n), min_periods=int(n)).max()\n    raw = 100.0 * (close - ll_) / (hh_ - ll_).replace(0.0, np.nan)\n    return raw.rolling(int(k), min_periods=int(k)).mean()"),
    ("hh", "def hh(n):\n    return high.shift(1).rolling(int(n), min_periods=int(n)).max()"),
    ("ll", "def ll(n):\n    return low.shift(1).rolling(int(n), min_periods=int(n)).min()"),
    ("clv", "def clv():\n    return ((close - low) / (high - low).replace(0.0, np.nan)).fillna(0.5)"),
    ("crossover", "def crossover(a, b):\n    b = pd.Series(b, index=a.index) if np.isscalar(b) else b\n    return (a > b) & (a.shift(1) <= b.shift(1))"),
    ("crossunder", "def crossunder(a, b):\n    b = pd.Series(b, index=a.index) if np.isscalar(b) else b\n    return (a < b) & (a.shift(1) >= b.shift(1))"),
    ("pct_rank", "def pct_rank(s, n):\n    n = int(n)\n    v = s.to_numpy(dtype=float)\n    out = np.full(len(v), np.nan)\n    if len(v) >= n:\n        w = np.lib.stride_tricks.sliding_window_view(v, n)\n        out[n - 1:] = (w <= w[:, -1:]).mean(axis=1)\n    out[np.isnan(v)] = np.nan\n    return pd.Series(out, index=s.index)"),
    ("eff_ratio", "def eff_ratio(s, n):\n    return s.diff(int(n)).abs() / s.diff().abs().rolling(int(n), min_periods=int(n)).sum().replace(0.0, np.nan)"),
    ("up_streak", "def up_streak(s):\n    x = s.diff() > 0\n    return x.groupby((~x).cumsum()).cumsum()"),
    ("down_streak", "def down_streak(s):\n    x = s.diff() < 0\n    return x.groupby((~x).cumsum()).cumsum()"),
];

/// Token texts of lines, relative indentation kept, for exact comparisons.
fn signature(lines: &[Line]) -> Vec<String> {
    let base = lines.first().map_or(0, |l| l.indent);
    lines.iter().map(|l| format!("{}|{}", l.indent.saturating_sub(base), l.toks.iter().map(Tok::text).collect::<Vec<_>>().join(" "))).collect()
}

/// A literal (number, string, bool, list, dict) from domain() / default_params() / class constants.
#[derive(Clone, Debug)]
enum Lit {
    Num(f64),
    Str(String),
    Bool(bool),
    List(Vec<Lit>),
    Dict(Vec<(String, Lit)>),
    NoneL,
}

fn literal(e: &Ex, line: usize) -> Result<Lit, String> {
    Ok(match e {
        Ex::Num(v) => Lit::Num(*v),
        Ex::Unary(o, a) if o == "-" => match literal(a, line)? {
            Lit::Num(v) => Lit::Num(-v),
            _ => return Err(format!("line {}: bad literal", line)),
        },
        Ex::Str(s) => Lit::Str(s.clone()),
        Ex::Bool(b) => Lit::Bool(*b),
        Ex::NoneLit => Lit::NoneL,
        Ex::List(v) | Ex::Tuple(v) => Lit::List(v.iter().map(|x| literal(x, line)).collect::<Result<_, _>>()?),
        Ex::Dict(v) => Lit::Dict(
            v.iter()
                .map(|(k, x)| match k {
                    Ex::Str(s) => Ok((s.clone(), literal(x, line)?)),
                    _ => Err(format!("line {}: dict keys must be strings", line)),
                })
                .collect::<Result<_, String>>()?,
        ),
        _ => return Err(format!("line {}: expected a literal value", line)),
    })
}

fn lit_num(l: &Lit) -> Option<f64> {
    match l {
        Lit::Num(v) => Some(*v),
        Lit::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    }
}

/// What `translate_source` found in a file, besides the program.
#[derive(Clone, Debug)]
pub struct FileInfo {
    pub class_name: String,
    pub strategy_name: String,
    pub rationale: String,
    pub framework: Framework,
    pub sizing: String,
    pub helpers: Vec<String>,
    /// body lines translated
    pub body_lines: usize,
}

/// A local_quant_ai strategy file, translated: a [`Strategy`] of this engine.
pub struct PyStrategy {
    name: &'static str,
    description: &'static str,
    names: &'static [&'static str],
    grid: Vec<Axis>,
    defaults: Vec<f64>,
    pub program: Program,
    pub info: FileInfo,
}

/// Translates a strategy file. `name` becomes the strategy's name on the command line.
pub fn translate_file(path: &Path, name: &str) -> Result<PyStrategy, String> {
    let src = std::fs::read_to_string(path).map_err(|e| format!("cannot read {}: {}", path.display(), e))?;
    translate_source(&src, name).map_err(|e| format!("{}: {}", path.display(), e))
}

pub fn translate_source(src: &str, name: &str) -> Result<PyStrategy, String> {
    let lines = lex(src)?;
    // the class
    let ci = lines.iter().position(|l| l.indent == 0 && l.toks.first().is_some_and(|t| t.is_name("class"))).ok_or("no class found")?;
    if lines[ci + 1..].iter().any(|l| l.indent == 0 && l.toks.first().is_some_and(|t| t.is_name("class"))) {
        return Err("more than one class in the file".into());
    }
    for l in &lines[..ci] {
        let ok = l.toks.first().is_some_and(|t| t.is_name("import") || t.is_name("from"));
        if !ok {
            return Err(format!("line {}: only imports may precede the class", l.line));
        }
    }
    let class_name = match l_tok(&lines[ci], 1) {
        Some(Tok::Name(n)) => n.clone(),
        _ => return Err(format!("line {}: bad class line", lines[ci].line)),
    };
    let body: Vec<Line> = lines[ci + 1..].iter().take_while(|l| l.indent > 0).cloned().collect();
    let cls_indent = body.first().map(|l| l.indent).ok_or("empty class")?;
    let mut consts: HashMap<String, Lit> = HashMap::new();
    let mut methods: HashMap<String, Vec<Line>> = HashMap::new();
    let mut k = 0;
    while k < body.len() {
        let l = &body[k];
        if l.indent != cls_indent {
            return Err(format!("line {}: unexpected indentation", l.line));
        }
        let t0 = &l.toks[0];
        if t0.is_op("@") {
            k += 1;
            continue;
        }
        if t0.is_name("def") {
            let mname = match l_tok(l, 1) {
                Some(Tok::Name(n)) => n.clone(),
                _ => return Err(format!("line {}: bad def", l.line)),
            };
            let mut block = vec![l.clone()];
            k += 1;
            while k < body.len() && body[k].indent > cls_indent {
                block.push(body[k].clone());
                k += 1;
            }
            methods.insert(mname, block);
            continue;
        }
        if let Tok::Str(_) = t0 {
            k += 1; // docstring
            continue;
        }
        if let (Tok::Name(cname), Some(Tok::Op(eq))) = (t0, l.toks.get(1)) {
            if eq == "=" {
                let e = parse_expr(&l.toks[2..], l.line)?;
                consts.insert(cname.clone(), literal(&e, l.line)?);
                k += 1;
                continue;
            }
        }
        return Err(format!("line {}: unexpected statement in the class", l.line));
    }
    let num_const = |key: &str, default: f64| -> Result<f64, String> {
        match consts.get(key) {
            None | Some(Lit::NoneL) => Ok(default),
            Some(l) => lit_num(l).ok_or_else(|| format!("{} must be a number", key)),
        }
    };
    let str_const = |key: &str| -> String {
        match consts.get(key) {
            Some(Lit::Str(s)) => s.clone(),
            _ => String::new(),
        }
    };
    let framework = Framework {
        stop_pct: num_const("STOP_LOSS_PCT", 0.02)?,
        target_pct: num_const("TAKE_PROFIT_PCT", 0.04)?,
        risk_per_trade: num_const("RISK_PER_TRADE", 0.01)?,
    };
    let sizing = str_const("POSITION_SIZING");
    if !(sizing.is_empty() || sizing == "risk_based_contracts") {
        return Err(format!("POSITION_SIZING {:?} is not supported (only risk_based_contracts)", sizing));
    }

    // domain() and default_params(): `return {...}`
    let dict_of = |m: &str| -> Result<Vec<(String, Lit)>, String> {
        let block = methods.get(m).ok_or_else(|| format!("{}() is missing", m))?;
        let ret = block.iter().find(|l| l.toks.first().is_some_and(|t| t.is_name("return"))).ok_or_else(|| format!("{}() has no return", m))?;
        match literal(&parse_expr(&ret.toks[1..], ret.line)?, ret.line)? {
            Lit::Dict(v) => Ok(v),
            _ => Err(format!("{}() must return a dict literal", m)),
        }
    };
    let domain = dict_of("domain")?;
    let defaults_lit = dict_of("default_params")?;
    let mut params: Vec<String> = domain.iter().map(|(k, _)| k.clone()).collect();
    let mut grid_vals: Vec<Vec<f64>> = Vec::new();
    for (k, v) in &domain {
        let vals = match v {
            Lit::List(items) => items.iter().map(lit_num).collect::<Option<Vec<f64>>>().ok_or_else(|| format!("domain value of '{}' must be a list of numbers", k))?,
            other => vec![lit_num(other).ok_or_else(|| format!("domain value of '{}' must be a list of numbers", k))?],
        };
        grid_vals.push(vals);
    }
    let mut defaults = vec![f64::NAN; params.len()];
    for (k, v) in &defaults_lit {
        let x = lit_num(v).ok_or_else(|| format!("default of '{}' must be a number", k))?;
        match params.iter().position(|p| p == k) {
            Some(i) => defaults[i] = x,
            None => {
                params.push(k.clone());
                grid_vals.push(vec![x]);
                defaults.push(x);
            }
        }
    }
    for (i, d) in defaults.iter_mut().enumerate() {
        if d.is_nan() {
            *d = grid_vals[i][grid_vals[i].len() / 2];
        }
    }
    if params.len() > MAX_PARAMS {
        return Err(format!("{} parameters (at most {})", params.len(), MAX_PARAMS));
    }

    // signals(df, p)
    let sig = methods.get("signals").ok_or("signals() is missing")?;
    let sig_indent = sig.get(1).map(|l| l.indent).ok_or("signals() is empty")?;
    let expect = |l: &Line, want: &str| -> Result<(), String> {
        let got = l.toks.iter().map(Tok::text).collect::<Vec<_>>().join(" ");
        if got == want {
            Ok(())
        } else {
            Err(format!("line {}: expected `{}`, found `{}` (not a local_quant_ai strategy file?)", l.line, want, got))
        }
    };
    expect(&sig[1], "open_ , high , low , close , volume = df [ \"open\" ] , df [ \"high\" ] , df [ \"low\" ] , df [ \"close\" ] , df [ \"volume\" ]")?;
    let mut helpers = Vec::new();
    let mut body_block: Option<Vec<Line>> = None;
    let mut j = 2;
    let mut saw_b = false;
    while j < sig.len() {
        let l = &sig[j];
        if l.indent != sig_indent {
            return Err(format!("line {}: unexpected indentation in signals()", l.line));
        }
        let mut block = vec![l.clone()];
        j += 1;
        while j < sig.len() && sig[j].indent > sig_indent {
            block.push(sig[j].clone());
            j += 1;
        }
        if l.toks[0].is_name("def") {
            let fname = match l_tok(l, 1) {
                Some(Tok::Name(n)) => n.clone(),
                _ => return Err(format!("line {}: bad def", l.line)),
            };
            if fname == "_body" {
                body_block = Some(block);
            } else if fname == "_b" {
                let want = lex("def _b(x):\n    return pd.Series(x, index=df.index).fillna(False).astype(bool)\n")?;
                if signature(&block) != signature(&want) {
                    return Err(format!("line {}: _b() differs from the generated version", l.line));
                }
                saw_b = true;
            } else {
                let lib = LIBRARY.iter().find(|(n, _)| *n == fname).ok_or_else(|| format!("line {}: helper '{}' is not in the local_quant_ai library", l.line, fname))?;
                let want = lex(lib.1)?;
                if signature(&block) != signature(&want) {
                    return Err(format!("line {}: helper '{}' differs from the library version; refusing to guess what it computes", l.line, fname));
                }
                helpers.push(fname);
            }
        } else if j == sig.len() {
            expect(l, "return ( _b ( le ) , _b ( lx ) , _b ( se ) , _b ( sx ) )")?;
        } else {
            expect(l, "le , lx , se , sx = _body ( )")?;
        }
    }
    if !saw_b {
        return Err("signals() has no _b() converter (not a local_quant_ai strategy file?)".into());
    }
    let body_block = body_block.ok_or("signals() has no _body()")?;

    // the environment of _body: its default arguments
    let def_line = &body_block[0];
    let mut env: HashMap<String, Val> = HashMap::new();
    env.insert("df".into(), Val::Obj("df"));
    env.insert("p".into(), Val::Obj("p"));
    env.insert("np".into(), Val::Obj("np"));
    env.insert("pd".into(), Val::Obj("pd"));
    for b in ["int", "float", "abs", "min", "max", "bool"] {
        env.insert(b.into(), Val::Obj(leak(b.to_string())));
    }
    let mut builder = Builder { nodes: Vec::new(), index: HashMap::new(), params: &params, line: def_line.line, checks: Vec::new(), std_windows: Vec::new() };
    let colnames = ["open_", "high", "low", "close", "volume"];
    // def _body ( a = a , b = b ... ) :
    let t = &def_line.toks;
    if !(t.len() >= 5 && t[2].is_op("(") && t[t.len() - 1].is_op(":") && t[t.len() - 2].is_op(")")) {
        return Err(format!("line {}: bad _body() definition", def_line.line));
    }
    for arg in t[3..t.len() - 2].split(|x| x.is_op(",")) {
        match arg {
            [Tok::Name(a), Tok::Op(eq), Tok::Name(b)] if eq == "=" && a == b => {
                if let Some(ci) = colnames.iter().position(|c| c == a) {
                    let id = builder.col(ci as u8);
                    env.insert(a.clone(), Val::Node(id));
                } else if helpers.contains(a) {
                    let h = HELPERS.iter().find(|h| *h == a).unwrap();
                    env.insert(a.clone(), Val::Helper(h));
                } else {
                    return Err(format!("line {}: _body() argument '{}' is not a column or a helper", def_line.line, a));
                }
            }
            [] => {}
            _ => return Err(format!("line {}: _body() arguments must be name=name", def_line.line)),
        }
    }
    let stmts = &body_block[1..];
    let body_indent = stmts.first().map(|l| l.indent).ok_or("_body() is empty")?;
    let mut outputs: Option<Vec<Val>> = None;
    for l in stmts {
        if l.indent != body_indent {
            return Err(format!("line {}: nested blocks are not supported in the strategy body", l.line));
        }
        if outputs.is_some() {
            return Err(format!("line {}: code after return", l.line));
        }
        builder.line = l.line;
        outputs = builder.statement(&l.toks, &mut env)?;
    }
    let outputs = outputs.ok_or("_body() has no return")?;
    if outputs.len() != 4 {
        return Err(format!("_body() must return (le, lx, se, sx), returns {} values", outputs.len()));
    }
    // _b(x): pd.Series(x).fillna(False).astype(bool)
    let mut out_ids = [0 as Id; 4];
    for (k, v) in outputs.iter().enumerate() {
        let id = match v {
            Val::BoolLit(b) => builder.add(Op::FullB(*b), Ty::B),
            other => {
                let id = builder.as_node(other)?;
                match builder.ty(id) {
                    Ty::B => id,
                    Ty::F => {
                        let z = builder.num(0.0);
                        let f = builder.add(Op::Fillna(id, z), Ty::F);
                        builder.add(Op::Un(Un::ToBool, f), Ty::B)
                    }
                    Ty::Num => builder.bool_series(id),
                }
            }
        };
        out_ids[k] = id;
    }
    let program = Program::new(builder.nodes, out_ids, builder.checks, builder.std_windows, &params);
    let names: Vec<&'static str> = params.iter().map(|p| leak(p.clone())).collect();
    let names: &'static [&'static str] = Box::leak(names.into_boxed_slice());
    let grid = names.iter().zip(&grid_vals).map(|(n, v)| Axis::list(n, v)).collect();
    let strategy_name = str_const("STRATEGY_NAME");
    let rationale = str_const("RATIONALE");
    let description = leak(if rationale.is_empty() { strategy_name.clone() } else { rationale.clone() });
    Ok(PyStrategy {
        name: leak(name.to_string()),
        description,
        names,
        grid,
        defaults,
        program,
        info: FileInfo { class_name, strategy_name, rationale, framework, sizing, helpers, body_lines: stmts.len() },
    })
}

fn l_tok(l: &Line, i: usize) -> Option<&Tok> {
    l.toks.get(i)
}

// =================================================================================================
// evaluation
// =================================================================================================

impl Program {
    fn new(nodes: Vec<Node>, outputs: [Id; 4], checks: Vec<(Id, Check, usize)>, std_windows: Vec<Id>, params: &[String]) -> Program {
        // nodes the outputs need (node ids are already a topological order: children are created first)
        let mut need = vec![false; nodes.len()];
        for &o in &outputs {
            need[o as usize] = true;
        }
        for i in (0..nodes.len()).rev() {
            if need[i] {
                for a in args_of(&nodes[i].op) {
                    need[a as usize] = true;
                }
            }
        }
        let order: Vec<Id> = (0..nodes.len() as Id).filter(|&i| need[i as usize]).collect();
        let used = outputs.iter().fold(0u64, |m, &o| m | nodes[o as usize].deps);
        let unused = params.iter().enumerate().filter(|(k, _)| used & (1 << k) == 0).map(|(_, p)| p.clone()).collect();
        let checks = checks.into_iter().filter(|(id, _, _)| need[*id as usize] || order.iter().any(|&o| args_of(&nodes[o as usize].op).contains(id))).collect();
        Program { nodes, outputs, order, checks, unused, std_windows }
    }

    /// Node count (all, and the ones the outputs need).
    pub fn size(&self) -> (usize, usize) {
        (self.nodes.len(), self.order.len())
    }

    /// Values of every scalar node for one parameter set.
    fn scalars(&self, params: &[f64], out: &mut Vec<f64>) {
        out.clear();
        out.resize(self.nodes.len(), f64::NAN);
        for &i in &self.order {
            let n = &self.nodes[i as usize];
            if n.ty != Ty::Num {
                continue;
            }
            let g = |a: Id| out[a as usize];
            let v = match n.op {
                Op::Const(b) => f64::from_bits(b),
                Op::Param(k) => params[k as usize],
                Op::Un(u, a) => un_num(u, g(a)),
                Op::Bin(b, x, y) => bin_num(b, g(x), g(y)),
                Op::Cmp(c, x, y) => cmp(c, g(x), g(y)) as u8 as f64,
                _ => f64::NAN,
            };
            out[i as usize] = v;
        }
    }

    /// Checks windows and shifts of one parameter set.
    fn validate(&self, params: &[f64]) -> Result<(), String> {
        let mut s = Vec::new();
        self.scalars(params, &mut s);
        for &(id, check, line) in &self.checks {
            let v = s[id as usize];
            if v.is_nan() {
                continue; // not needed by the outputs
            }
            match check {
                Check::Window if !(v >= 1.0 && v.fract() == 0.0) => return Err(format!("line {}: window must be a whole number >= 1, got {}", line, v)),
                Check::Shift if !(v.fract() == 0.0) => return Err(format!("line {}: shift / diff periods must be whole, got {}", line, v)),
                Check::Shift if v < 0.0 => return Err(format!("line {}: a negative shift ({}) reads future bars", line, v)),
                _ => {}
            }
        }
        Ok(())
    }

    /// Warnings for a parameter grid (windows where pandas' rolling std is not reproduced bit for bit).
    pub fn warnings(&self, grid: &[Vec<f64>]) -> Vec<String> {
        let mut w = HashSet::new();
        let mut s = Vec::new();
        for p in grid {
            self.scalars(p, &mut s);
            for &id in &self.std_windows {
                let v = s[id as usize];
                if v == 2.0 || v == 3.0 {
                    w.insert(format!("rolling std/var over {} bars: pandas 3 uses a different small-window method; results may differ in the last bits", v));
                }
            }
        }
        let mut w: Vec<String> = w.into_iter().collect();
        w.sort();
        w
    }
}

fn args_of(op: &Op) -> Vec<Id> {
    let v = match *op {
        Op::Const(_) | Op::Param(_) | Op::Col(_) | Op::Cal(_) | Op::FullB(_) | Op::TrueRange => vec![],
        Op::Full(a) | Op::Un(_, a) | Op::CumSum(a) | Op::Streak(a, _) => vec![a],
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Logic(_, a, b) | Op::Fillna(a, b) | Op::Diff(a, b) | Op::PctChange(a, b) | Op::PctRank(a, b) => vec![a, b],
        Op::Where(a, b, c) | Op::Select(a, b, c) | Op::Replace(a, b, c) | Op::Clip(a, b, c) | Op::Shift(a, b, c) => vec![a, b, c],
        Op::Rolling(_, a, b, c, _) => vec![a, b, c],
        Op::Ewm(a, _, b, c, _) => vec![a, b, c],
    };
    v.into_iter().filter(|&a| a != NONE).collect()
}

#[inline(always)]
fn un_num(u: Un, x: f64) -> f64 {
    match u {
        Un::Neg => -x,
        Un::Abs => x.abs(),
        Un::Trunc => x.trunc(),
        Un::Sqrt => x.sqrt(),
        Un::Not => (x == 0.0) as u8 as f64,
        Un::IsNan => x.is_nan() as u8 as f64,
        Un::NotNan => (!x.is_nan()) as u8 as f64,
        Un::ToBool => (x != 0.0 && !x.is_nan()) as u8 as f64,
        Un::ToF => x,
    }
}

/// Python / numpy float semantics.
#[inline(always)]
fn bin_num(b: Bin, x: f64, y: f64) -> f64 {
    match b {
        Bin::Add => x + y,
        Bin::Sub => x - y,
        Bin::Mul => x * y,
        Bin::Div => x / y,
        Bin::FloorDiv => (x / y).floor(),
        Bin::Mod => {
            let m = x % y;
            if m != 0.0 && ((y < 0.0) != (m < 0.0)) {
                m + y
            } else {
                m
            }
        }
        Bin::Pow => x.powf(y),
        // np.maximum / np.minimum propagate NaN
        Bin::Maximum => {
            if x.is_nan() || y.is_nan() {
                f64::NAN
            } else if y > x {
                y
            } else {
                x
            }
        }
        Bin::Minimum => {
            if x.is_nan() || y.is_nan() {
                f64::NAN
            } else if y < x {
                y
            } else {
                x
            }
        }
    }
}

#[inline(always)]
fn cmp(c: Cmp, x: f64, y: f64) -> bool {
    match c {
        Cmp::Lt => x < y,
        Cmp::Le => x <= y,
        Cmp::Gt => x > y,
        Cmp::Ge => x >= y,
        Cmp::Eq => x == y,
        Cmp::Ne => x != y,
    }
}

/// A computed series.
#[derive(Clone, Debug)]
enum Buf {
    F(Vec<f64>),
    B(Vec<bool>),
}

impl Default for Buf {
    fn default() -> Buf {
        Buf::F(Vec::new())
    }
}

impl Buf {
    fn f(&mut self) -> &mut Vec<f64> {
        if !matches!(self, Buf::F(_)) {
            *self = Buf::F(Vec::new());
        }
        match self {
            Buf::F(v) => v,
            _ => unreachable!(),
        }
    }
    fn b(&mut self) -> &mut Vec<bool> {
        if !matches!(self, Buf::B(_)) {
            *self = Buf::B(Vec::new());
        }
        match self {
            Buf::B(v) => v,
            _ => unreachable!(),
        }
    }
}

/// An operand: a number or a series.
#[derive(Clone, Copy)]
enum V<'a> {
    N(f64),
    F(&'a [f64]),
    B(&'a [bool]),
}

impl V<'_> {
    #[inline(always)]
    fn f(&self, i: usize) -> f64 {
        match self {
            V::N(x) => *x,
            V::F(v) => v[i],
            V::B(v) => v[i] as u8 as f64,
        }
    }
    #[inline(always)]
    fn b(&self, i: usize) -> bool {
        match self {
            V::N(x) => *x != 0.0,
            V::F(v) => v[i] != 0.0 && !v[i].is_nan(),
            V::B(v) => v[i],
        }
    }
    fn fs(&self) -> &[f64] {
        match self {
            V::F(v) => v,
            _ => &[],
        }
    }
}

/// Where a node's value comes from in one evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Scalar,
    Static,
    Cached,
    Dynamic,
}

type Key = [u64; 8];

pub struct Prepared {
    class: Vec<Class>,
    statics: Vec<Option<Buf>>,
    cache: Vec<HashMap<Key, Buf>>,
    qty: Vec<f64>,
    cal: Calendar,
    /// counts for `backtest list`
    pub cached_nodes: usize,
    pub cached_series: usize,
    pub dynamic_nodes: usize,
}

fn key_of(deps: u64, params: &[f64]) -> Key {
    let mut k = [0u64; 8];
    let mut j = 0;
    let mut d = deps;
    while d != 0 && j < 8 {
        let b = d.trailing_zeros() as usize;
        k[j] = params[b].to_bits();
        j += 1;
        d &= d - 1;
    }
    k
}

thread_local! {
    static SCRATCH: std::cell::RefCell<(Vec<f64>, Vec<Buf>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

impl Program {
    /// Computes node `i` into `out` from the values of its arguments.
    fn compute<'a>(&self, i: Id, d: &MarketData, cal: &Calendar, sc: &[f64], get: &dyn Fn(Id) -> V<'a>, out: &mut Buf) {
        let n = d.n();
        let node = &self.nodes[i as usize];
        let int = |a: Id| sc[a as usize] as usize;
        match node.op {
            Op::Const(_) | Op::Param(_) => unreachable!("scalars are not series"),
            Op::Col(k) => {
                let b = &d.daily;
                let src: &[f64] = match k {
                    0 => &b.open,
                    1 => &b.high,
                    2 => &b.low,
                    3 => &b.close,
                    _ => &b.volume,
                };
                let o = out.f();
                o.clear();
                o.extend_from_slice(src);
                o.resize(n, 0.0);
            }
            Op::Cal(k) => {
                let o = out.f();
                o.clear();
                match k {
                    0 => o.extend_from_slice(&cal.dayofweek),
                    1 => o.extend_from_slice(&cal.day),
                    2 => o.extend_from_slice(&cal.month),
                    _ => o.extend(d.daily.ts.iter().map(|&t| crate::time::civil_from_days(t.div_euclid(crate::data::DAY_NS)).0 as f64)),
                }
            }
            Op::Full(a) => {
                let v = sc[a as usize];
                let o = out.f();
                o.clear();
                o.resize(n, v);
            }
            Op::FullB(v) => {
                let o = out.b();
                o.clear();
                o.resize(n, v);
            }
            Op::Un(u, a) => {
                let x = get(a);
                match node.ty {
                    Ty::B => {
                        let o = out.b();
                        o.clear();
                        match u {
                            Un::Not => o.extend((0..n).map(|k| !x.b(k))),
                            Un::IsNan => o.extend((0..n).map(|k| x.f(k).is_nan())),
                            Un::NotNan => o.extend((0..n).map(|k| !x.f(k).is_nan())),
                            _ => o.extend((0..n).map(|k| x.b(k))), // ToBool
                        }
                    }
                    _ => {
                        let o = out.f();
                        o.clear();
                        o.extend((0..n).map(|k| un_num(u, x.f(k))));
                    }
                }
            }
            Op::Bin(b, x, y) => {
                let (x, y) = (get(x), get(y));
                let o = out.f();
                o.clear();
                match (x, y) {
                    (V::F(a), V::F(c)) => o.extend(a.iter().zip(c).map(|(&p, &q)| bin_num(b, p, q))),
                    (V::F(a), V::N(c)) => o.extend(a.iter().map(|&p| bin_num(b, p, c))),
                    (V::N(a), V::F(c)) => o.extend(c.iter().map(|&q| bin_num(b, a, q))),
                    _ => o.extend((0..n).map(|k| bin_num(b, x.f(k), y.f(k)))),
                }
            }
            Op::Cmp(c, x, y) => {
                let (x, y) = (get(x), get(y));
                let o = out.b();
                o.clear();
                match (x, y) {
                    (V::F(a), V::N(v)) => o.extend(a.iter().map(|&p| cmp(c, p, v))),
                    (V::F(a), V::F(v)) => o.extend(a.iter().zip(v).map(|(&p, &q)| cmp(c, p, q))),
                    _ => o.extend((0..n).map(|k| cmp(c, x.f(k), y.f(k)))),
                }
            }
            Op::Logic(l, x, y) => {
                let (x, y) = (get(x), get(y));
                let o = out.b();
                o.clear();
                match (l, x, y) {
                    (Logic::And, V::B(a), V::B(c)) => o.extend(a.iter().zip(c).map(|(&p, &q)| p & q)),
                    (Logic::Or, V::B(a), V::B(c)) => o.extend(a.iter().zip(c).map(|(&p, &q)| p | q)),
                    _ => o.extend((0..n).map(|k| match l {
                        Logic::And => x.b(k) & y.b(k),
                        Logic::Or => x.b(k) | y.b(k),
                        Logic::Xor => x.b(k) ^ y.b(k),
                    })),
                }
            }
            Op::Where(s, c, other) => {
                let (s, c, other) = (get(s), get(c), get(other));
                let o = out.f();
                o.clear();
                o.extend((0..n).map(|k| if c.b(k) { s.f(k) } else { other.f(k) }));
            }
            Op::Select(c, a, b) => {
                let (c, a, b) = (get(c), get(a), get(b));
                let o = out.f();
                o.clear();
                o.extend((0..n).map(|k| if c.b(k) { a.f(k) } else { b.f(k) }));
            }
            Op::Fillna(s, v) => {
                let (s, v) = (get(s), sc[v as usize]);
                let o = out.f();
                o.clear();
                o.extend((0..n).map(|k| {
                    let x = s.f(k);
                    if x.is_nan() {
                        v
                    } else {
                        x
                    }
                }));
            }
            Op::Replace(s, a, b) => {
                let (s, a, b) = (get(s), sc[a as usize], sc[b as usize]);
                let o = out.f();
                o.clear();
                // pandas replace: equal values (and NaN when replacing NaN)
                o.extend((0..n).map(|k| {
                    let x = s.f(k);
                    if x == a || (a.is_nan() && x.is_nan()) {
                        b
                    } else {
                        x
                    }
                }));
            }
            Op::Clip(s, lo, hi) => {
                let s = get(s);
                let lo = if lo == NONE { f64::NAN } else { sc[lo as usize] };
                let hi = if hi == NONE { f64::NAN } else { sc[hi as usize] };
                let o = out.f();
                o.clear();
                o.extend((0..n).map(|k| {
                    let mut x = s.f(k);
                    if !hi.is_nan() {
                        x = pd::clip_upper(x, hi);
                    }
                    if !lo.is_nan() {
                        x = pd::clip_lower(x, lo);
                    }
                    x
                }));
            }
            Op::Shift(s, k, fill) => {
                let (s, k) = (get(s), int(k));
                match node.ty {
                    Ty::B => {
                        let fill = fill != NONE && sc[fill as usize] != 0.0;
                        let o = out.b();
                        o.clear();
                        o.extend((0..n).map(|i| if i >= k { s.b(i - k) } else { fill }));
                    }
                    _ => {
                        let fill = if fill == NONE { f64::NAN } else { sc[fill as usize] };
                        let o = out.f();
                        o.clear();
                        o.extend((0..n).map(|i| if i >= k { s.f(i - k) } else { fill }));
                    }
                }
            }
            Op::Diff(s, k) => pd::diff(get(s).fs(), int(k), out.f()),
            Op::PctChange(s, k) => pd::pct_change(get(s).fs(), int(k), out.f()),
            Op::CumSum(s) => {
                let s = get(s);
                let o = out.f();
                o.clear();
                let mut acc = 0.0;
                o.extend((0..n).map(|k| {
                    let x = s.f(k);
                    if x.is_nan() {
                        f64::NAN
                    } else {
                        acc += x;
                        acc
                    }
                }));
            }
            Op::Rolling(kind, s, w, minp, ddof) => {
                let (s, w) = (get(s), int(w));
                let minp = if minp == NONE { w } else { sc[minp as usize] as usize };
                let o = out.f();
                match kind {
                    Roll::Mean => pd::rolling_mean(s.fs(), w, minp, o),
                    Roll::Sum => pd::rolling_sum(s.fs(), w, minp, o),
                    Roll::Std => pd::rolling_std(s.fs(), w, minp, ddof as usize, o),
                    Roll::Var => pd::rolling_var(s.fs(), w, minp, ddof as usize, o),
                    Roll::Max => pd::rolling_extreme(s.fs(), w, minp, true, o),
                    Roll::Min => pd::rolling_extreme(s.fs(), w, minp, false, o),
                }
            }
            Op::Ewm(s, kind, v, minp, adjust) => {
                let (s, v, minp) = (get(s), sc[v as usize], sc[minp as usize] as usize);
                let decay = match kind {
                    DecayKind::Span => pd::Decay::Span(v),
                    DecayKind::Alpha => pd::Decay::Alpha(v),
                    DecayKind::Com => pd::Decay::Com(v),
                };
                if adjust {
                    ewm_adjusted(s.fs(), decay, minp, out.f());
                } else {
                    pd::ewm_mean(s.fs(), decay, minp, out.f());
                }
            }
            Op::TrueRange => pd::true_range(&d.daily.high, &d.daily.low, &d.daily.close, out.f()),
            Op::PctRank(s, w) => pd::pct_rank(get(s).fs(), int(w), out.f()),
            Op::Streak(s, up) => pd::streak(get(s).fs(), up, out.f()),
        }
    }
}

/// `ewm(..., adjust=True).mean()` (pandas' default)
fn ewm_adjusted(x: &[f64], decay: pd::Decay, minp: usize, out: &mut Vec<f64>) {
    out.clear();
    if x.is_empty() {
        return;
    }
    let alpha = 1.0 / (1.0 + decay.com());
    let old_wt_factor = 1.0 - alpha;
    let new_wt = 1.0;
    let minp = minp.max(1);
    let mut weighted = x[0];
    let mut nobs = (weighted == weighted) as usize;
    out.push(if nobs >= minp { weighted } else { f64::NAN });
    let mut old_wt = 1.0f64;
    for &cur in &x[1..] {
        let is_obs = cur == cur;
        nobs += is_obs as usize;
        if weighted == weighted {
            old_wt *= old_wt_factor;
            if is_obs {
                if weighted != cur {
                    weighted = old_wt * weighted + new_wt * cur;
                    weighted /= old_wt + new_wt;
                }
                old_wt += new_wt;
            }
        } else if is_obs {
            weighted = cur;
        }
        out.push(if nobs >= minp { weighted } else { f64::NAN });
    }
}

impl Strategy for PyStrategy {
    type Params = [f64; MAX_PARAMS];
    type Prepared = Prepared;

    fn name(&self) -> &'static str {
        self.name
    }
    fn description(&self) -> &'static str {
        self.description
    }
    fn param_names(&self) -> &'static [&'static str] {
        self.names
    }
    fn default_grid(&self) -> Vec<Axis> {
        self.grid.clone()
    }
    fn default_params(&self) -> [f64; MAX_PARAMS] {
        let mut p = [0.0; MAX_PARAMS];
        p[..self.defaults.len()].copy_from_slice(&self.defaults);
        p
    }
    fn from_values(&self, v: &[f64]) -> Result<[f64; MAX_PARAMS], String> {
        let mut p = [0.0; MAX_PARAMS];
        p[..v.len()].copy_from_slice(v);
        self.program.validate(&p[..self.names.len()])?;
        Ok(p)
    }
    fn to_values(&self, p: &[f64; MAX_PARAMS]) -> Vec<f64> {
        p[..self.names.len()].to_vec()
    }

    fn prepare(&self, d: &MarketData, grid: &[[f64; MAX_PARAMS]]) -> Prepared {
        let prog = &self.program;
        let nn = prog.nodes.len();
        let cal = Calendar::new(d);
        let mut class = vec![Class::Dynamic; nn];
        let mut statics: Vec<Option<Buf>> = vec![None; nn];
        let mut cache: Vec<HashMap<Key, Buf>> = (0..nn).map(|_| HashMap::new()).collect();
        // distinct parameter combinations of every node
        let mut reps: Vec<HashMap<Key, usize>> = (0..nn).map(|_| HashMap::new()).collect();
        for &i in &prog.order {
            let node = &prog.nodes[i as usize];
            if node.ty == Ty::Num {
                class[i as usize] = Class::Scalar;
            } else if node.deps == 0 {
                class[i as usize] = Class::Static;
            } else if node.deps.count_ones() <= 8 {
                let m = &mut reps[i as usize];
                for (g, p) in grid.iter().enumerate() {
                    m.entry(key_of(node.deps, p)).or_insert(g);
                    if m.len() > CACHE_LIMIT {
                        break;
                    }
                }
                if m.len() <= CACHE_LIMIT {
                    class[i as usize] = Class::Cached;
                }
            }
        }
        let mut sc = Vec::new();
        let mut scalars_of: HashMap<usize, Vec<f64>> = HashMap::new();
        for &i in &prog.order {
            let iu = i as usize;
            match class[iu] {
                Class::Static => {
                    let p = [0.0; MAX_PARAMS];
                    prog.scalars(&p, &mut sc);
                    let mut out = Buf::default();
                    {
                        let get = |a: Id| view(a, &class, &statics, &cache, &[], &sc, &prog.nodes, &p);
                        prog.compute(i, d, &cal, &sc, &get, &mut out);
                    }
                    statics[iu] = Some(out);
                }
                Class::Cached => {
                    let entries: Vec<(Key, usize)> = reps[iu].iter().map(|(k, g)| (*k, *g)).collect();
                    for (key, g) in entries {
                        let p = &grid[g];
                        let s = scalars_of.entry(g).or_insert_with(|| {
                            let mut v = Vec::new();
                            prog.scalars(p, &mut v);
                            v
                        });
                        let mut out = Buf::default();
                        {
                            let get = |a: Id| view(a, &class, &statics, &cache, &[], s, &prog.nodes, p);
                            prog.compute(i, d, &cal, s, &get, &mut out);
                        }
                        cache[iu].insert(key, out);
                    }
                }
                _ => {}
            }
        }
        let cached_nodes = class.iter().filter(|c| **c == Class::Cached).count();
        let cached_series = cache.iter().map(|m| m.len()).sum();
        let dynamic_nodes = prog.order.iter().filter(|&&i| class[i as usize] == Class::Dynamic).count();
        Prepared { class, statics, cache, qty: self.info.framework.quantities(d), cal, cached_nodes, cached_series, dynamic_nodes }
    }

    fn generate(&self, d: &MarketData, prep: &Prepared, p: &[f64; MAX_PARAMS], out: &mut Signals) {
        let prog = &self.program;
        SCRATCH.with(|cell| {
            let mut guard = cell.borrow_mut();
            let (sc, local) = &mut *guard;
            prog.scalars(p, sc);
            if local.len() < prog.nodes.len() {
                local.resize_with(prog.nodes.len(), Buf::default);
            }
            for &i in &prog.order {
                if prep.class[i as usize] != Class::Dynamic {
                    continue;
                }
                let mut buf = std::mem::take(&mut local[i as usize]);
                {
                    let get = |a: Id| view(a, &prep.class, &prep.statics, &prep.cache, local, sc, &prog.nodes, p);
                    prog.compute(i, d, &prep.cal, sc, &get, &mut buf);
                }
                local[i as usize] = buf;
            }
            let n = d.n();
            for (k, &o) in prog.outputs.iter().enumerate() {
                let v = view(o, &prep.class, &prep.statics, &prep.cache, local, sc, &prog.nodes, p);
                let dst = match k {
                    0 => &mut out.long_entry,
                    1 => &mut out.long_exit,
                    2 => &mut out.short_entry,
                    _ => &mut out.short_exit,
                };
                match v {
                    V::B(b) => dst[..n].copy_from_slice(&b[..n]),
                    other => {
                        for (i, x) in dst[..n].iter_mut().enumerate() {
                            *x = other.b(i);
                        }
                    }
                }
            }
        });
        self.info.framework.finish(&prep.qty, out);
    }
}

#[allow(clippy::too_many_arguments)]
fn view<'a>(a: Id, class: &[Class], statics: &'a [Option<Buf>], cache: &'a [HashMap<Key, Buf>], local: &'a [Buf], sc: &[f64], nodes: &[Node], p: &[f64]) -> V<'a> {
    let buf = match class[a as usize] {
        Class::Scalar => return V::N(sc[a as usize]),
        Class::Static => statics[a as usize].as_ref().expect("static node computed"),
        Class::Cached => cache[a as usize].get(&key_of(nodes[a as usize].deps, p)).expect("cached combination prepared"),
        Class::Dynamic => &local[a as usize],
    };
    match buf {
        Buf::F(v) => V::F(v),
        Buf::B(v) => V::B(v),
    }
}

/// Every `*.py` file of a folder, translated (name: file stem without `strat_gen_`). Files that fail are
/// returned as errors next to the ones that worked.
pub fn translate_dir(dir: &Path) -> Result<(Vec<PyStrategy>, Vec<String>), String> {
    let rd = std::fs::read_dir(dir).map_err(|e| format!("cannot open the strategies folder {}: {}", dir.display(), e))?;
    let mut files: Vec<_> = rd.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "py")).collect();
    files.sort();
    let (mut ok, mut errors) = (Vec::new(), Vec::new());
    for f in files {
        let stem = f.file_stem().unwrap_or_default().to_string_lossy();
        match translate_file(&f, stem.strip_prefix("strat_gen_").unwrap_or(&stem)) {
            Ok(s) => ok.push(s),
            Err(e) => errors.push(e),
        }
    }
    Ok((ok, errors))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precedence_follows_python() {
        // & binds tighter than comparisons: a > b & c  ==  a > (b & c)
        let l = lex("x = a > b & c\n").unwrap();
        let e = parse_expr(&l[0].toks[2..], 1).unwrap();
        match e {
            Ex::Cmp(_, rest) => assert!(matches!(rest[0].1, Ex::Bin(ref o, _, _) if o == "&")),
            other => panic!("{:?}", other),
        }
        // unary minus binds tighter than *, ** tighter than unary minus
        let l = lex("x = -2 ** 2\n").unwrap();
        let e = parse_expr(&l[0].toks[2..], 1).unwrap();
        assert!(matches!(e, Ex::Unary(ref o, _) if o == "-"));
    }

    #[test]
    fn library_helpers_lex_and_compare() {
        for (name, src) in LIBRARY {
            let l = lex(src).unwrap();
            assert!(l[0].toks[1].is_name(name));
        }
    }
}
