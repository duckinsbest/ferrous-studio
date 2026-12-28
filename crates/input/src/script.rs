//! The controller scripting engine.
//!
//! A small language that maps incoming MIDI to engine actions without
//! recompiling. Sources are compiled once with [`compile`]; each compiled
//! [`Script`] keeps its own variables and clock-tick counter and is driven by
//! [`Script::dispatch`].
//!
//! ```text
//! # comments start with a hash
//! on note 36..43 ch 9 {
//!     play 4 note velocity
//! }
//! on cc 7 {
//!     set channel_volume(0) value
//! }
//! on pitchbend {
//!     set bpm 120 + value / 64
//! }
//! every 24 ticks {
//!     print tick
//! }
//! ```
//!
//! Expressions are integer valued. `note`, `velocity`, `value` and `channel`
//! are bound from the message that triggered the block.

use std::collections::HashMap;

use crate::midi::MidiMessage;

/// A compile error with the source line that produced it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptError {
    /// 1-based source line.
    pub line: usize,
    /// Human readable description.
    pub message: String,
}

impl std::fmt::Display for ScriptError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}

impl std::error::Error for ScriptError {}

/// Something a script asks the engine to do.
#[derive(Debug, Clone, PartialEq)]
pub enum ScriptEvent {
    /// Start a note on a channel.
    NoteOn {
        /// Channel id.
        channel: u32,
        /// MIDI note number.
        note: u8,
        /// MIDI velocity.
        velocity: u8,
    },
    /// Release a note on a channel.
    NoteOff {
        /// Channel id.
        channel: u32,
        /// MIDI note number.
        note: u8,
    },
    /// Change the project tempo.
    SetBpm(f32),
    /// Set a channel volume, normalised to `0.0..=1.0`.
    SetChannelVolume(u32, f32),
    /// Set a mixer track gain, normalised to `0.0..=1.0`.
    SetMixerGain(usize, f32),
}

/// Runtime state shared with the host while dispatching.
#[derive(Debug, Clone, PartialEq)]
pub struct ScriptContext {
    /// Current project tempo, updated by `set bpm`.
    pub bpm: f32,
    /// Events produced by the most recent dispatch.
    pub events: Vec<ScriptEvent>,
}

impl ScriptContext {
    /// Creates a context at the given tempo.
    pub fn new(bpm: f32) -> Self {
        Self {
            bpm,
            events: Vec::new(),
        }
    }
}

impl Default for ScriptContext {
    fn default() -> Self {
        Self::new(120.0)
    }
}

/* ─────────────────────────────── lexer ──────────────────────────────── */

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Num(i64),
    Sym(&'static str),
    Eof,
}

#[derive(Debug, Clone)]
struct Token {
    tok: Tok,
    line: usize,
}

fn lex(src: &str) -> Result<Vec<Token>, ScriptError> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut out = Vec::new();

    while i < bytes.len() {
        let b = bytes[i];

        if b == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b.is_ascii_digit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let text = &src[start..i];
            let value: i64 = text.parse().map_err(|_| ScriptError {
                line,
                message: format!("number out of range: {text}"),
            })?;
            out.push(Token {
                tok: Tok::Num(value),
                line,
            });
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(Token {
                tok: Tok::Ident(src[start..i].to_string()),
                line,
            });
            continue;
        }

        if i + 1 < bytes.len() && bytes[i].is_ascii() && bytes[i + 1].is_ascii() {
            match &src[i..i + 2] {
                ".." => {
                    out.push(Token {
                        tok: Tok::Sym(".."),
                        line,
                    });
                    i += 2;
                    continue;
                }
                "==" => {
                    out.push(Token {
                        tok: Tok::Sym("=="),
                        line,
                    });
                    i += 2;
                    continue;
                }
                "!=" => {
                    out.push(Token {
                        tok: Tok::Sym("!="),
                        line,
                    });
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }

        let sym: Option<&'static str> = match b {
            b'{' => Some("{"),
            b'}' => Some("}"),
            b'(' => Some("("),
            b')' => Some(")"),
            b'+' => Some("+"),
            b'-' => Some("-"),
            b'*' => Some("*"),
            b'/' => Some("/"),
            b'<' => Some("<"),
            b'>' => Some(">"),
            b'=' => Some("="),
            b'!' => Some("!"),
            b'.' => Some("."),
            _ => None,
        };

        match sym {
            Some(s) => {
                out.push(Token {
                    tok: Tok::Sym(s),
                    line,
                });
                i += 1;
            }
            None => {
                let ch = src[i..].chars().next().unwrap_or('\u{FFFD}');
                return Err(ScriptError {
                    line,
                    message: format!("unexpected character '{ch}'"),
                });
            }
        }
    }

    out.push(Token {
        tok: Tok::Eof,
        line,
    });
    Ok(out)
}

/* ──────────────────────────────── AST ───────────────────────────────── */

#[derive(Debug, Clone, Copy, PartialEq)]
enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Lt,
    Gt,
    Eq,
    Ne,
}

#[derive(Debug, Clone, PartialEq)]
enum Var {
    Note,
    Velocity,
    Value,
    Channel,
    Named(String),
}

#[derive(Debug, Clone, PartialEq)]
enum Expr {
    Int(i64),
    Var(Var),
    Neg(Box<Expr>),
    Bin(Op, Box<Expr>, Box<Expr>),
}

#[derive(Debug, Clone, PartialEq)]
enum SetTarget {
    Bpm,
    ChannelVolume(Expr),
    MixerGain(Expr),
}

#[derive(Debug, Clone, PartialEq)]
enum Stmt {
    Play(Expr, Expr, Expr),
    Stop(Expr, Expr),
    Set(SetTarget, Expr),
    Print(Expr),
    Let(String, Expr),
    If(Expr, Vec<Stmt>, Vec<Stmt>),
}

#[derive(Debug, Clone, PartialEq)]
enum Trigger {
    Note { lo: u8, hi: u8, ch: Option<u8> },
    Cc { num: u8, ch: Option<u8> },
    PitchBend { ch: Option<u8> },
    Clock,
}

#[derive(Debug, Clone)]
struct Handler {
    trigger: Trigger,
    body: Vec<Stmt>,
}

#[derive(Debug, Clone)]
struct Every {
    period: u64,
    body: Vec<Stmt>,
}

/* ─────────────────────────────── parser ─────────────────────────────── */

struct Parser {
    toks: Vec<Token>,
    pos: usize,
}

const MAX_DEPTH: usize = 64;

impl Parser {
    fn new(toks: Vec<Token>) -> Self {
        Self { toks, pos: 0 }
    }

    fn peek(&self) -> &Token {
        let idx = self.pos.min(self.toks.len().saturating_sub(1));
        &self.toks[idx]
    }

    fn line(&self) -> usize {
        self.peek().line
    }

    fn bump(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos < self.toks.len().saturating_sub(1) {
            self.pos += 1;
        }
        tok
    }

    fn err<T>(&self, message: impl Into<String>) -> Result<T, ScriptError> {
        Err(ScriptError {
            line: self.line(),
            message: message.into(),
        })
    }

    fn at_eof(&self) -> bool {
        matches!(self.peek().tok, Tok::Eof)
    }

    fn is_sym(&self, s: &str) -> bool {
        matches!(&self.peek().tok, Tok::Sym(x) if *x == s)
    }

    fn eat_sym(&mut self, s: &str) -> bool {
        if self.is_sym(s) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect_sym(&mut self, s: &str) -> Result<(), ScriptError> {
        if self.eat_sym(s) {
            Ok(())
        } else {
            self.err(format!("expected '{s}'"))
        }
    }

    fn take_ident(&mut self) -> Option<String> {
        match &self.peek().tok {
            Tok::Ident(s) => {
                let s = s.clone();
                self.bump();
                Some(s)
            }
            _ => None,
        }
    }

    fn peek_ident(&self) -> Option<String> {
        match &self.peek().tok {
            Tok::Ident(s) => Some(s.clone()),
            _ => None,
        }
    }

    fn take_num(&mut self) -> Option<i64> {
        match self.peek().tok {
            Tok::Num(n) => {
                self.bump();
                Some(n)
            }
            _ => None,
        }
    }

    fn require_num(&mut self, what: &str) -> Result<i64, ScriptError> {
        match self.take_num() {
            Some(n) => Ok(n),
            None => self.err(format!("expected {what}")),
        }
    }
}

fn parse_opt_channel(p: &mut Parser) -> Result<Option<u8>, ScriptError> {
    if p.peek_ident().as_deref() == Some("ch") {
        p.bump();
        let n = p.require_num("a channel number")?;
        if !(0..=15).contains(&n) {
            return p.err("channel must be 0..=15");
        }
        Ok(Some(n as u8))
    } else {
        Ok(None)
    }
}

fn parse_trigger(p: &mut Parser) -> Result<Trigger, ScriptError> {
    let kind = match p.take_ident() {
        Some(k) => k,
        None => return p.err("expected trigger kind after 'on'"),
    };

    match kind.as_str() {
        "note" => {
            let lo = p.require_num("a note number")?;
            p.expect_sym("..")?;
            let hi = p.require_num("a note number")?;
            if !(0..=127).contains(&lo) || !(0..=127).contains(&hi) {
                return p.err("note range must be 0..=127");
            }
            if lo > hi {
                return p.err("note range start must not exceed its end");
            }
            let ch = parse_opt_channel(p)?;
            Ok(Trigger::Note {
                lo: lo as u8,
                hi: hi as u8,
                ch,
            })
        }
        "cc" => {
            let num = p.require_num("a controller number")?;
            if !(0..=127).contains(&num) {
                return p.err("controller number must be 0..=127");
            }
            let ch = parse_opt_channel(p)?;
            Ok(Trigger::Cc { num: num as u8, ch })
        }
        "pitchbend" => {
            let ch = parse_opt_channel(p)?;
            Ok(Trigger::PitchBend { ch })
        }
        "clock" => Ok(Trigger::Clock),
        other => p.err(format!("unknown trigger '{other}'")),
    }
}

fn parse_block(p: &mut Parser) -> Result<Vec<Stmt>, ScriptError> {
    p.expect_sym("{")?;
    let mut body = Vec::new();
    while !p.is_sym("}") {
        if p.at_eof() {
            return p.err("unclosed block, expected '}'");
        }
        body.push(parse_stmt(p)?);
    }
    p.bump();
    Ok(body)
}

fn parse_stmt(p: &mut Parser) -> Result<Stmt, ScriptError> {
    let kw = match p.take_ident() {
        Some(k) => k,
        None => return p.err("expected a statement"),
    };

    match kw.as_str() {
        "play" => {
            let channel = parse_expr(p)?;
            let note = parse_expr(p)?;
            let velocity = parse_expr(p)?;
            Ok(Stmt::Play(channel, note, velocity))
        }
        "stop" => {
            let channel = parse_expr(p)?;
            let note = parse_expr(p)?;
            Ok(Stmt::Stop(channel, note))
        }
        "set" => {
            let target = parse_set_target(p)?;
            let value = parse_expr(p)?;
            Ok(Stmt::Set(target, value))
        }
        "print" => Ok(Stmt::Print(parse_expr(p)?)),
        "let" => {
            let name = match p.take_ident() {
                Some(n) => n,
                None => return p.err("expected a variable name after 'let'"),
            };
            p.expect_sym("=")?;
            Ok(Stmt::Let(name, parse_expr(p)?))
        }
        "if" => {
            let cond = parse_expr(p)?;
            let then_body = parse_block(p)?;
            let else_body = if p.peek_ident().as_deref() == Some("else") {
                p.bump();
                parse_block(p)?
            } else {
                Vec::new()
            };
            Ok(Stmt::If(cond, then_body, else_body))
        }
        other => p.err(format!("unknown statement '{other}'")),
    }
}

fn parse_set_target(p: &mut Parser) -> Result<SetTarget, ScriptError> {
    let name = match p.take_ident() {
        Some(n) => n,
        None => return p.err("expected a set target"),
    };

    match name.as_str() {
        "bpm" => Ok(SetTarget::Bpm),
        "channel_volume" => {
            p.expect_sym("(")?;
            let e = parse_expr(p)?;
            p.expect_sym(")")?;
            Ok(SetTarget::ChannelVolume(e))
        }
        "mixer_gain" => {
            p.expect_sym("(")?;
            let e = parse_expr(p)?;
            p.expect_sym(")")?;
            Ok(SetTarget::MixerGain(e))
        }
        other => p.err(format!("unknown set target '{other}'")),
    }
}

fn parse_expr(p: &mut Parser) -> Result<Expr, ScriptError> {
    parse_cmp(p, 0)
}

fn parse_cmp(p: &mut Parser, depth: usize) -> Result<Expr, ScriptError> {
    if depth > MAX_DEPTH {
        return p.err("expression nested too deeply");
    }
    let mut lhs = parse_add(p, depth)?;
    loop {
        let op = if p.is_sym("<") {
            Op::Lt
        } else if p.is_sym(">") {
            Op::Gt
        } else if p.is_sym("==") {
            Op::Eq
        } else if p.is_sym("!=") {
            Op::Ne
        } else {
            break;
        };
        p.bump();
        let rhs = parse_add(p, depth)?;
        lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
    }
    Ok(lhs)
}

fn parse_add(p: &mut Parser, depth: usize) -> Result<Expr, ScriptError> {
    let mut lhs = parse_mul(p, depth)?;
    loop {
        let op = if p.is_sym("+") {
            Op::Add
        } else if p.is_sym("-") {
            Op::Sub
        } else {
            break;
        };
        p.bump();
        let rhs = parse_mul(p, depth)?;
        lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
    }
    Ok(lhs)
}

fn parse_mul(p: &mut Parser, depth: usize) -> Result<Expr, ScriptError> {
    let mut lhs = parse_unary(p, depth)?;
    loop {
        let op = if p.is_sym("*") {
            Op::Mul
        } else if p.is_sym("/") {
            Op::Div
        } else {
            break;
        };
        p.bump();
        let rhs = parse_unary(p, depth)?;
        lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
    }
    Ok(lhs)
}

fn parse_unary(p: &mut Parser, depth: usize) -> Result<Expr, ScriptError> {
    if depth > MAX_DEPTH {
        return p.err("expression nested too deeply");
    }
    if p.eat_sym("-") {
        let inner = parse_unary(p, depth + 1)?;
        return Ok(Expr::Neg(Box::new(inner)));
    }
    parse_primary(p, depth)
}

fn parse_primary(p: &mut Parser, depth: usize) -> Result<Expr, ScriptError> {
    if depth > MAX_DEPTH {
        return p.err("expression nested too deeply");
    }
    if p.eat_sym("(") {
        let inner = parse_cmp(p, depth + 1)?;
        p.expect_sym(")")?;
        return Ok(inner);
    }
    if let Some(n) = p.take_num() {
        return Ok(Expr::Int(n));
    }
    if let Some(name) = p.take_ident() {
        return match name.as_str() {
            "note" => Ok(Expr::Var(Var::Note)),
            "velocity" => Ok(Expr::Var(Var::Velocity)),
            "value" => Ok(Expr::Var(Var::Value)),
            "channel" => Ok(Expr::Var(Var::Channel)),
            other => Ok(Expr::Var(Var::Named(other.to_string()))),
        };
    }
    p.err("expected an expression")
}

/* ───────────────────────────── compiled form ────────────────────────── */

/// A compiled controller script.
#[derive(Debug, Clone)]
pub struct Script {
    handlers: Vec<Handler>,
    everies: Vec<Every>,
    tick: u64,
    vars: HashMap<String, i64>,
    output: Vec<String>,
}

/// Compiles a script source. This is the only stage that allocates the
/// program tree; dispatch reuses it.
pub fn compile(src: &str) -> Result<Script, ScriptError> {
    let tokens = lex(src)?;
    let mut p = Parser::new(tokens);

    let mut handlers = Vec::new();
    let mut everies = Vec::new();

    while !p.at_eof() {
        let kw = match p.take_ident() {
            Some(k) => k,
            None => return p.err("expected 'on' or 'every'"),
        };

        match kw.as_str() {
            "on" => {
                let trigger = parse_trigger(&mut p)?;
                let body = parse_block(&mut p)?;
                handlers.push(Handler { trigger, body });
            }
            "every" => {
                let n = p.require_num("a tick count")?;
                if n <= 0 {
                    return p.err("'every' count must be positive");
                }
                match p.take_ident().as_deref() {
                    Some("ticks") => {}
                    _ => return p.err("expected 'ticks' after the 'every' count"),
                }
                let body = parse_block(&mut p)?;
                everies.push(Every {
                    period: n as u64,
                    body,
                });
            }
            other => return p.err(format!("expected 'on' or 'every', found '{other}'")),
        }
    }

    Ok(Script {
        handlers,
        everies,
        tick: 0,
        vars: HashMap::new(),
        output: Vec::new(),
    })
}

#[derive(Debug, Clone, Copy)]
struct Env {
    note: i64,
    velocity: i64,
    value: i64,
    channel: i64,
}

impl Env {
    fn from_message(msg: &MidiMessage) -> Self {
        match msg {
            MidiMessage::NoteOn {
                channel,
                note,
                velocity,
            } => Self {
                note: *note as i64,
                velocity: *velocity as i64,
                value: *velocity as i64,
                channel: *channel as i64,
            },
            MidiMessage::NoteOff { channel, note } => Self {
                note: *note as i64,
                velocity: 0,
                value: 0,
                channel: *channel as i64,
            },
            MidiMessage::ControlChange {
                channel,
                controller,
                value,
            } => Self {
                note: *controller as i64,
                velocity: 0,
                value: *value as i64,
                channel: *channel as i64,
            },
            MidiMessage::PitchBend { channel, value } => Self {
                note: 0,
                velocity: 0,
                value: *value as i64,
                channel: *channel as i64,
            },
            MidiMessage::ProgramChange { channel, program } => Self {
                note: 0,
                velocity: 0,
                value: *program as i64,
                channel: *channel as i64,
            },
            _ => Self {
                note: 0,
                velocity: 0,
                value: 0,
                channel: 0,
            },
        }
    }
}

impl Trigger {
    fn matches(&self, msg: &MidiMessage) -> bool {
        match (self, msg) {
            (Trigger::Note { lo, hi, ch }, MidiMessage::NoteOn { channel, note, .. }) => {
                note >= lo && note <= hi && ch.map_or(true, |c| c == *channel)
            }
            (
                Trigger::Cc { num, ch },
                MidiMessage::ControlChange {
                    channel,
                    controller,
                    ..
                },
            ) => controller == num && ch.map_or(true, |c| c == *channel),
            (Trigger::PitchBend { ch }, MidiMessage::PitchBend { channel, .. }) => {
                ch.map_or(true, |c| c == *channel)
            }
            (Trigger::Clock, MidiMessage::Clock) => true,
            _ => false,
        }
    }
}

impl Script {
    /// Runs every block that matches `msg`, appending to `ctx.events`.
    ///
    /// Clock messages also advance the tick counter and may fire `every`
    /// blocks. Print output from this dispatch is available through
    /// [`Script::output`].
    pub fn dispatch(&mut self, msg: &MidiMessage, ctx: &mut ScriptContext) {
        self.output.clear();

        let is_clock = matches!(msg, MidiMessage::Clock);
        if is_clock {
            self.tick = self.tick.wrapping_add(1);
        }

        let env = Env::from_message(msg);

        let handlers = std::mem::take(&mut self.handlers);
        for handler in &handlers {
            if handler.trigger.matches(msg) {
                self.exec(&handler.body, &env, ctx);
            }
        }
        self.handlers = handlers;

        if is_clock {
            let everies = std::mem::take(&mut self.everies);
            for every in &everies {
                if every.period > 0 && self.tick % every.period == 0 {
                    self.exec(&every.body, &env, ctx);
                }
            }
            self.everies = everies;
        }
    }

    /// Text emitted by `print` during the most recent dispatch.
    pub fn output(&self) -> &[String] {
        &self.output
    }

    /// Value of a script variable, if it has been assigned.
    pub fn var(&self, name: &str) -> Option<i64> {
        self.vars.get(name).copied()
    }

    /// Number of clock ticks seen so far.
    pub fn tick(&self) -> u64 {
        self.tick
    }

    fn exec(&mut self, stmts: &[Stmt], env: &Env, ctx: &mut ScriptContext) {
        for stmt in stmts {
            self.exec_one(stmt, env, ctx);
        }
    }

    fn exec_one(&mut self, stmt: &Stmt, env: &Env, ctx: &mut ScriptContext) {
        match stmt {
            Stmt::Play(channel, note, velocity) => {
                let channel = self.eval(channel, env).clamp(0, 15) as u32;
                let note = self.eval(note, env).clamp(0, 127) as u8;
                let velocity = self.eval(velocity, env).clamp(0, 127) as u8;
                ctx.events.push(ScriptEvent::NoteOn {
                    channel,
                    note,
                    velocity,
                });
            }
            Stmt::Stop(channel, note) => {
                let channel = self.eval(channel, env).clamp(0, 15) as u32;
                let note = self.eval(note, env).clamp(0, 127) as u8;
                ctx.events.push(ScriptEvent::NoteOff { channel, note });
            }
            Stmt::Set(target, value) => {
                let value = self.eval(value, env);
                match target {
                    SetTarget::Bpm => {
                        let bpm = (value as f32).clamp(1.0, 999.0);
                        ctx.bpm = bpm;
                        ctx.events.push(ScriptEvent::SetBpm(bpm));
                    }
                    SetTarget::ChannelVolume(id) => {
                        let id = self.eval(id, env).clamp(0, 127) as u32;
                        let volume = value.clamp(0, 127) as f32 / 127.0;
                        ctx.events.push(ScriptEvent::SetChannelVolume(id, volume));
                    }
                    SetTarget::MixerGain(index) => {
                        let index = self.eval(index, env).max(0) as usize;
                        let gain = value.clamp(0, 127) as f32 / 127.0;
                        ctx.events.push(ScriptEvent::SetMixerGain(index, gain));
                    }
                }
            }
            Stmt::Print(expr) => {
                let value = self.eval(expr, env);
                self.output.push(value.to_string());
            }
            Stmt::Let(name, expr) => {
                let value = self.eval(expr, env);
                self.vars.insert(name.clone(), value);
            }
            Stmt::If(cond, then_body, else_body) => {
                let cond = self.eval(cond, env);
                let branch = if cond != 0 { then_body } else { else_body };
                self.exec(branch, env, ctx);
            }
        }
    }

    fn eval(&self, expr: &Expr, env: &Env) -> i64 {
        match expr {
            Expr::Int(v) => *v,
            Expr::Var(Var::Note) => env.note,
            Expr::Var(Var::Velocity) => env.velocity,
            Expr::Var(Var::Value) => env.value,
            Expr::Var(Var::Channel) => env.channel,
            Expr::Var(Var::Named(name)) => self.vars.get(name).copied().unwrap_or(0),
            Expr::Neg(inner) => self.eval(inner, env).wrapping_neg(),
            Expr::Bin(op, a, b) => {
                let x = self.eval(a, env);
                let y = self.eval(b, env);
                match op {
                    Op::Add => x.wrapping_add(y),
                    Op::Sub => x.wrapping_sub(y),
                    Op::Mul => x.wrapping_mul(y),
                    Op::Div => {
                        if y == 0 {
                            0
                        } else {
                            x.wrapping_div(y)
                        }
                    }
                    Op::Lt => (x < y) as i64,
                    Op::Gt => (x > y) as i64,
                    Op::Eq => (x == y) as i64,
                    Op::Ne => (x != y) as i64,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    fn note_on(note: u8, velocity: u8) -> MidiMessage {
        MidiMessage::NoteOn {
            channel: 0,
            note,
            velocity,
        }
    }

    fn cc(controller: u8, value: u8) -> MidiMessage {
        MidiMessage::ControlChange {
            channel: 0,
            controller,
            value,
        }
    }

    #[test]
    fn maps_note_range_to_channel_four() {
        let mut script = compile("on note 36..43 {\n  play 4 note velocity\n}\n").expect("compile");
        let mut ctx = ScriptContext::new(120.0);

        for note in 36..=43u8 {
            ctx.events.clear();
            script.dispatch(&note_on(note, 100), &mut ctx);
            assert_eq!(
                ctx.events,
                vec![ScriptEvent::NoteOn {
                    channel: 4,
                    note,
                    velocity: 100
                }],
                "note {note}"
            );
        }

        ctx.events.clear();
        script.dispatch(&note_on(44, 100), &mut ctx);
        assert!(ctx.events.is_empty());
        script.dispatch(&note_on(35, 100), &mut ctx);
        assert!(ctx.events.is_empty());
    }

    #[test]
    fn note_trigger_honours_channel_filter() {
        let mut script = compile("on note 60..60 ch 3 { play 1 note velocity }").unwrap();
        let mut ctx = ScriptContext::default();
        script.dispatch(
            &MidiMessage::NoteOn {
                channel: 3,
                note: 60,
                velocity: 90,
            },
            &mut ctx,
        );
        assert_eq!(ctx.events.len(), 1);
        script.dispatch(
            &MidiMessage::NoteOn {
                channel: 2,
                note: 60,
                velocity: 90,
            },
            &mut ctx,
        );
        assert_eq!(ctx.events.len(), 1);
    }

    #[test]
    fn cc_seven_sets_channel_volume() {
        let mut script = compile("on cc 7 { set channel_volume(0) value }").expect("compile");
        let mut ctx = ScriptContext::default();
        script.dispatch(&cc(7, 100), &mut ctx);
        match &ctx.events[..] {
            [ScriptEvent::SetChannelVolume(0, volume)] => {
                assert!((*volume - 100.0 / 127.0).abs() < 1e-6, "got {volume}");
            }
            other => panic!("unexpected events {other:?}"),
        }

        // other controllers do not fire
        ctx.events.clear();
        script.dispatch(&cc(1, 100), &mut ctx);
        assert!(ctx.events.is_empty());
    }

    #[test]
    fn clock_counts_ticks_and_every_fires() {
        let mut script = compile(
            "on clock {\n  let ticks = ticks + 1\n  print ticks\n}\nevery 4 ticks {\n  play 0 60 100\n}\n",
        )
        .expect("compile");
        let mut ctx = ScriptContext::default();

        for i in 1..=8u64 {
            script.dispatch(&MidiMessage::Clock, &mut ctx);
            let expected = i.to_string();
            assert_eq!(script.output(), [expected.as_str()]);
            assert_eq!(script.var("ticks"), Some(i as i64));
        }
        assert_eq!(script.tick(), 8);
        // every 4 ticks -> fired at tick 4 and 8
        assert_eq!(ctx.events.len(), 2);
        assert_eq!(
            ctx.events[0],
            ScriptEvent::NoteOn {
                channel: 0,
                note: 60,
                velocity: 100
            }
        );
    }

    #[test]
    fn if_else_branches() {
        let mut script = compile(
            "on note 0..127 {\n  if velocity > 64 { play 1 note 100 } else { play 2 note 30 }\n}\n",
        )
        .expect("compile");
        let mut ctx = ScriptContext::default();

        script.dispatch(&note_on(60, 100), &mut ctx);
        assert_eq!(
            ctx.events,
            vec![ScriptEvent::NoteOn {
                channel: 1,
                note: 60,
                velocity: 100
            }]
        );

        ctx.events.clear();
        script.dispatch(&note_on(61, 10), &mut ctx);
        assert_eq!(
            ctx.events,
            vec![ScriptEvent::NoteOn {
                channel: 2,
                note: 61,
                velocity: 30
            }]
        );
    }

    #[test]
    fn arithmetic_and_pitchbend() {
        let mut script = compile("on pitchbend { set bpm 120 + value / 64 }").unwrap();
        let mut ctx = ScriptContext::new(120.0);
        script.dispatch(
            &MidiMessage::PitchBend {
                channel: 0,
                value: 8191,
            },
            &mut ctx,
        );
        let bpm = match ctx.events[0] {
            ScriptEvent::SetBpm(b) => b,
            _ => panic!("expected bpm"),
        };
        assert!((bpm - 247.0).abs() < 0.1, "got {bpm}");
        assert!((ctx.bpm - bpm).abs() < 1e-6);
    }

    #[test]
    fn stop_emits_note_off() {
        let mut script = compile("on cc 64 { stop channel note }").unwrap();
        let mut ctx = ScriptContext::default();
        script.dispatch(&cc(64, 0), &mut ctx);
        assert_eq!(
            ctx.events,
            vec![ScriptEvent::NoteOff {
                channel: 0,
                note: 64
            }]
        );
    }

    #[test]
    fn mixer_gain_normalises() {
        let mut script = compile("on cc 1 { set mixer_gain(2) value }").unwrap();
        let mut ctx = ScriptContext::default();
        script.dispatch(&cc(1, 127), &mut ctx);
        assert_eq!(ctx.events, vec![ScriptEvent::SetMixerGain(2, 1.0)]);
    }

    #[test]
    fn comments_and_blank_lines_are_ignored() {
        let src = "# header\n\non clock {\n  # inside\n  print 1\n}\n";
        let mut script = compile(src).expect("compile");
        let mut ctx = ScriptContext::default();
        script.dispatch(&MidiMessage::Clock, &mut ctx);
        assert_eq!(script.output(), ["1"]);
    }

    #[test]
    fn malformed_scripts_report_lines() {
        let err = compile("on note 36..43 {\n  play 4 note\n}\n").expect_err("missing expr");
        assert_eq!(err.line, 3);
        assert!(!err.message.is_empty());
        assert!(err.to_string().starts_with("line 3:"));

        let err = compile("on note 36.. {\n}\n").expect_err("bad range");
        assert_eq!(err.line, 1);

        let err = compile("on note 36..43 {\n").expect_err("unclosed");
        assert!(err.line >= 1);

        let err = compile("bogus").expect_err("bad top level");
        assert_eq!(err.line, 1);

        let err = compile("on note 200..210 { }").expect_err("range out of bounds");
        assert_eq!(err.line, 1);

        let err = compile("on cc 1 { set nope 3 }").expect_err("bad target");
        assert_eq!(err.line, 1);

        let err = compile("on note 1..2 { print @ }").expect_err("bad char");
        assert_eq!(err.line, 1);

        let err = compile("every 0 ticks { }").expect_err("zero period");
        assert_eq!(err.line, 1);
    }

    #[test]
    fn deep_nesting_is_an_error_not_a_stack_overflow() {
        let src = format!(
            "on clock {{ print {}1{} }}",
            "(".repeat(200),
            ")".repeat(200)
        );
        assert!(compile(&src).is_err());
    }

    #[test]
    fn division_by_zero_is_zero() {
        let mut script = compile("on clock { print 10 / 0 }").unwrap();
        let mut ctx = ScriptContext::default();
        script.dispatch(&MidiMessage::Clock, &mut ctx);
        assert_eq!(script.output(), ["0"]);
    }

    #[test]
    fn fuzz_compile_never_panics() {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let alphabet = b"on note cc ch pitchbend clock every ticks play stop set print let if else bpm channel_volume mixer_gain{}()+-*/<>==!=.,0123456789#\n";
        for _ in 0..2000 {
            let mut src = String::new();
            let len = {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (seed >> 33) as usize % 96
            };
            for _ in 0..len {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let idx = (seed >> 33) as usize % alphabet.len();
                src.push(alphabet[idx] as char);
            }
            let result = catch_unwind(AssertUnwindSafe(|| compile(&src)));
            assert!(result.is_ok(), "compile panicked on {src:?}");
        }
    }

    #[test]
    fn fuzz_dispatch_never_panics() {
        let mut script = compile(
            "on note 0..127 { play channel note velocity }\non cc 7 { set channel_volume(channel) value }\non clock { print tick }\n",
        )
        .unwrap();
        let mut ctx = ScriptContext::default();
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;

        for _ in 0..4000 {
            let mut bytes = Vec::new();
            let len = {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (seed >> 33) as usize % 6
            };
            for _ in 0..len {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                bytes.push((seed >> 40) as u8);
            }
            let msg = crate::midi::parse(&bytes).unwrap_or(MidiMessage::Unknown(bytes));
            let result = catch_unwind(AssertUnwindSafe(|| script.dispatch(&msg, &mut ctx)));
            assert!(result.is_ok(), "dispatch panicked on {msg:?}");
        }
    }

    #[test]
    fn script_is_debug_and_cloneable() {
        let script = compile("on clock { print 1 }").unwrap();
        let cloned = script.clone();
        assert_eq!(cloned.tick(), 0);
        assert!(format!("{script:?}").contains("Script"));
    }
}
