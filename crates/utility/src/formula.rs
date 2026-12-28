//! `studio.ferrous.formula` — a tiny expression language for control signals.
//!
//! The formula is parsed once by [`FormulaProcessor::set_formula`] into a flat
//! bytecode program. [`fs_plugin_api::Processor::process`] only runs that
//! program on a fixed stack, so evaluation is allocation-free.
//!
//! Grammar (lowest to highest precedence):
//!
//! ```text
//! expr    := term (('+' | '-') term)*
//! term    := power (('*' | '/') power)*
//! power   := unary ('^' power)?          // right associative
//! unary   := '-' unary | primary
//! primary := number | ident | ident '(' expr (',' expr)* ')' | '(' expr ')'
//! ```

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_SMOOTH,
};

use crate::util::{finite_or_zero, param, readonly};

/// Parameter id: the user parameter `p`, `0..1`.
pub const P_PARAM: u32 = 0;
/// Parameter id: current formula output, read-only.
pub const P_VALUE: u32 = 1;

/// Control-rate period in samples.
pub const CONTROL_PERIOD: usize = 64;

/// Maximum evaluation stack depth.
const STACK: usize = 64;

/// One bytecode operation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Instr {
    /// Push a literal.
    Push(f32),
    /// Load variable `t`, `b` or `p`.
    Load(Var),
    /// Add.
    Add,
    /// Subtract.
    Sub,
    /// Multiply.
    Mul,
    /// Divide.
    Div,
    /// Raise to a power.
    Pow,
    /// Negate.
    Neg,
    /// Sine.
    Sin,
    /// Cosine.
    Cos,
    /// Tangent.
    Tan,
    /// Absolute value.
    Abs,
    /// Floor.
    Floor,
    /// Square root.
    Sqrt,
    /// Minimum of two values.
    Min,
    /// Maximum of two values.
    Max,
}

/// Variables readable by a formula.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Var {
    /// Seconds since the transport started.
    Seconds,
    /// Position in beats.
    Beats,
    /// The `p` parameter, `0..1`.
    Param,
}

/// Descriptor for the Formula plugin.
pub struct FormulaPlugin {
    info: PluginInfo,
}

impl Default for FormulaPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl FormulaPlugin {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        let params: Vec<ParamInfo> = vec![
            param(P_PARAM, "P", "", 0.0, 1.0, 0.0, PARAM_SMOOTH, 0),
            readonly(P_VALUE, "Value", "", -1.0e6, 1.0e6),
        ];
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.formula"),
                name: String::from("Formula"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Expression evaluator producing a control signal from t, b and p using arithmetic and math functions.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for FormulaPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(FormulaProcessor::new(48_000.0))
    }
}

/// Live Formula instance. Audio is passed through untouched.
pub struct FormulaProcessor {
    program: Vec<Instr>,
    source: String,
    param_p: f32,
    value: f32,
    counter: usize,
    samples: u64,
    sample_rate: f32,
    bpm: f32,
    beats: f64,
}

impl FormulaProcessor {
    /// Builds a processor evaluating the identity `0`.
    pub fn new(sample_rate: f32) -> Self {
        Self {
            program: vec![Instr::Push(0.0)],
            source: String::from("0"),
            param_p: 0.0,
            value: 0.0,
            counter: 0,
            samples: 0,
            sample_rate: if sample_rate > 0.0 {
                sample_rate
            } else {
                48_000.0
            },
            bpm: 120.0,
            beats: 0.0,
        }
    }

    /// Compiles `src` and swaps it in. On error the previous program is kept.
    pub fn set_formula(&mut self, src: &str) -> Result<(), String> {
        let program = compile(src)?;
        self.program = program;
        self.source = String::from(src);
        Ok(())
    }

    /// The source text of the active formula.
    pub fn formula(&self) -> &str {
        &self.source
    }

    /// Current control value.
    pub fn value(&self) -> f32 {
        self.value
    }

    fn eval(&mut self, seconds: f32, beats: f32) -> f32 {
        let mut stack = [0.0f32; STACK];
        let mut sp = 0usize;
        for ins in &self.program {
            let ok = match *ins {
                Instr::Push(v) => {
                    if sp < STACK {
                        stack[sp] = v;
                        sp += 1;
                    }
                    true
                }
                Instr::Load(v) => {
                    let val = match v {
                        Var::Seconds => seconds,
                        Var::Beats => beats,
                        Var::Param => self.param_p,
                    };
                    if sp < STACK {
                        stack[sp] = val;
                        sp += 1;
                    }
                    true
                }
                Instr::Neg => {
                    if sp >= 1 {
                        stack[sp - 1] = -stack[sp - 1];
                    }
                    true
                }
                Instr::Sin => unary(&mut stack, &mut sp, |x| x.sin()),
                Instr::Cos => unary(&mut stack, &mut sp, |x| x.cos()),
                Instr::Tan => unary(&mut stack, &mut sp, |x| x.tan()),
                Instr::Abs => unary(&mut stack, &mut sp, |x| x.abs()),
                Instr::Floor => unary(&mut stack, &mut sp, |x| x.floor()),
                Instr::Sqrt => unary(
                    &mut stack,
                    &mut sp,
                    |x| if x > 0.0 { x.sqrt() } else { 0.0 },
                ),
                Instr::Add => binary(&mut stack, &mut sp, |a, b| a + b),
                Instr::Sub => binary(&mut stack, &mut sp, |a, b| a - b),
                Instr::Mul => binary(&mut stack, &mut sp, |a, b| a * b),
                Instr::Div => binary(&mut stack, &mut sp, |a, b| {
                    if b.abs() < 1e-12 {
                        0.0
                    } else {
                        a / b
                    }
                }),
                Instr::Pow => binary(&mut stack, &mut sp, |a, b| a.powf(b)),
                Instr::Min => binary(&mut stack, &mut sp, |a, b| a.min(b)),
                Instr::Max => binary(&mut stack, &mut sp, |a, b| a.max(b)),
            };
            if !ok {
                return 0.0;
            }
        }
        if sp == 0 {
            0.0
        } else {
            finite_or_zero(stack[sp - 1])
        }
    }
}

fn unary(stack: &mut [f32; STACK], sp: &mut usize, f: impl Fn(f32) -> f32) -> bool {
    if *sp < 1 {
        return false;
    }
    stack[*sp - 1] = finite_or_zero(f(stack[*sp - 1]));
    true
}

fn binary(stack: &mut [f32; STACK], sp: &mut usize, f: impl Fn(f32, f32) -> f32) -> bool {
    if *sp < 2 {
        return false;
    }
    let b = stack[*sp - 1];
    let a = stack[*sp - 2];
    *sp -= 1;
    stack[*sp - 1] = finite_or_zero(f(a, b));
    true
}

impl Processor for FormulaProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.samples = 0;
        self.counter = 0;
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        let frames = buffer.frames();
        for i in 0..frames {
            buffer.left[i] = finite_or_zero(buffer.left[i]);
            buffer.right[i] = finite_or_zero(buffer.right[i]);

            if self.counter == 0 {
                let seconds = self.samples as f32 / self.sample_rate;
                let beats = if ctx.playing && ctx.position_beats >= 0.0 {
                    (ctx.position_beats as f32) + (i as f32 / self.sample_rate) * (ctx.bpm / 60.0)
                } else {
                    seconds * (ctx.bpm / 60.0)
                };
                self.value = self.eval(seconds, beats);
                self.beats = beats as f64;
            }
            self.counter += 1;
            if self.counter >= CONTROL_PERIOD {
                self.counter = 0;
            }
            self.samples = self.samples.wrapping_add(1);
        }
        let _ = self.bpm;
    }

    fn set_param(&mut self, id: u32, value: f32) {
        if id == P_PARAM {
            self.param_p = value.clamp(0.0, 1.0);
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_PARAM => self.param_p,
            P_VALUE => self.value,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.samples = 0;
        self.counter = 0;
        self.value = 0.0;
        self.beats = 0.0;
    }

    fn latency_samples(&self) -> usize {
        0
    }
}

/* ─────────────────────────────── compiler ────────────────────────────── */

/// Compiles a formula source string into bytecode.
pub fn compile(src: &str) -> Result<Vec<Instr>, String> {
    let mut p = Parser {
        src: src.as_bytes(),
        pos: 0,
    };
    p.skip_ws();
    if p.pos >= p.src.len() {
        return Err(String::from("empty formula"));
    }
    let mut out = Vec::new();
    p.expr(&mut out)?;
    p.skip_ws();
    if p.pos != p.src.len() {
        return Err(format!("unexpected character at byte {}", p.pos));
    }
    Ok(out)
}

struct Parser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.src.len() && (self.src[self.pos] as char).is_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<char> {
        self.skip_ws();
        self.src.get(self.pos).map(|b| *b as char)
    }

    fn eat(&mut self, c: char) -> bool {
        if self.peek() == Some(c) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expr(&mut self, out: &mut Vec<Instr>) -> Result<(), String> {
        self.term(out)?;
        loop {
            match self.peek() {
                Some('+') => {
                    self.pos += 1;
                    self.term(out)?;
                    out.push(Instr::Add);
                }
                Some('-') => {
                    self.pos += 1;
                    self.term(out)?;
                    out.push(Instr::Sub);
                }
                _ => return Ok(()),
            }
        }
    }

    fn term(&mut self, out: &mut Vec<Instr>) -> Result<(), String> {
        self.power(out)?;
        loop {
            match self.peek() {
                Some('*') => {
                    self.pos += 1;
                    self.power(out)?;
                    out.push(Instr::Mul);
                }
                Some('/') => {
                    self.pos += 1;
                    self.power(out)?;
                    out.push(Instr::Div);
                }
                _ => return Ok(()),
            }
        }
    }

    fn power(&mut self, out: &mut Vec<Instr>) -> Result<(), String> {
        self.unary(out)?;
        if self.eat('^') {
            self.power(out)?;
            out.push(Instr::Pow);
        }
        Ok(())
    }

    fn unary(&mut self, out: &mut Vec<Instr>) -> Result<(), String> {
        if self.eat('-') {
            self.unary(out)?;
            out.push(Instr::Neg);
            Ok(())
        } else {
            self.primary(out)
        }
    }

    fn primary(&mut self, out: &mut Vec<Instr>) -> Result<(), String> {
        match self.peek() {
            Some('(') => {
                self.pos += 1;
                self.expr(out)?;
                if !self.eat(')') {
                    return Err(String::from("missing ')'"));
                }
                Ok(())
            }
            Some(c) if c.is_ascii_digit() || c == '.' => {
                let start = self.pos;
                while self.pos < self.src.len() {
                    let ch = self.src[self.pos] as char;
                    if ch.is_ascii_digit() || ch == '.' {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                let text = core::str::from_utf8(&self.src[start..self.pos])
                    .map_err(|_| String::from("invalid number"))?;
                let v: f32 = text.parse().map_err(|_| format!("bad number '{text}'"))?;
                out.push(Instr::Push(v));
                Ok(())
            }
            Some(c) if c.is_ascii_alphabetic() || c == '_' => {
                let start = self.pos;
                while self.pos < self.src.len() {
                    let ch = self.src[self.pos] as char;
                    if ch.is_ascii_alphanumeric() || ch == '_' {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                let name = core::str::from_utf8(&self.src[start..self.pos])
                    .map_err(|_| String::from("invalid identifier"))?
                    .to_ascii_lowercase();
                if self.peek() == Some('(') {
                    self.pos += 1;
                    self.call(&name, out)
                } else {
                    self.var(&name, out)
                }
            }
            Some(c) => Err(format!("unexpected character '{c}'")),
            None => Err(String::from("unexpected end of formula")),
        }
    }

    fn var(&mut self, name: &str, out: &mut Vec<Instr>) -> Result<(), String> {
        match name {
            "t" => out.push(Instr::Load(Var::Seconds)),
            "b" => out.push(Instr::Load(Var::Beats)),
            "p" => out.push(Instr::Load(Var::Param)),
            _ => return Err(format!("unknown variable '{name}'")),
        }
        Ok(())
    }

    fn call(&mut self, name: &str, out: &mut Vec<Instr>) -> Result<(), String> {
        let arity = match name {
            "sin" | "cos" | "tan" | "abs" | "floor" | "sqrt" => 1,
            "min" | "max" => 2,
            _ => return Err(format!("unknown function '{name}'")),
        };
        self.expr(out)?;
        let mut args = 1;
        while self.eat(',') {
            self.expr(out)?;
            args += 1;
        }
        if !self.eat(')') {
            return Err(String::from("missing ')' in call"));
        }
        if args != arity {
            return Err(format!("'{name}' takes {arity} argument(s), got {args}"));
        }
        out.push(match name {
            "sin" => Instr::Sin,
            "cos" => Instr::Cos,
            "tan" => Instr::Tan,
            "abs" => Instr::Abs,
            "floor" => Instr::Floor,
            "sqrt" => Instr::Sqrt,
            "min" => Instr::Min,
            _ => Instr::Max,
        });
        Ok(())
    }
}
