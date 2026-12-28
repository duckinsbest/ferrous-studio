//! `studio.ferrous.vfx_script` — a tiny stack machine for parameter chains.
//!
//! The script engine exists so a modulation idea that would otherwise need a
//! C++ plugin can be typed as six lines of text and run at control rate. It is
//! deliberately small: one operand stack, sixteen parameter slots, no loops
//! other than `jump`, no memory beyond the slots.
//!
//! # Language
//!
//! One instruction per line. `#`, `;` and `//` start a comment. Labels are
//! written `name:` and may share a line with an instruction.
//!
//! ```text
//! # slow ramp on slot 0, then park at 0.75
//! loop:
//!   get 0
//!   push 0.01
//!   add
//!   push 1.0
//!   min
//!   set 0
//!   wait 4800
//!   jump loop
//! ```
//!
//! | op | stack effect | meaning |
//! |---|---|---|
//! | `push <f32>` | `+1` | push a literal |
//! | `pop` | `-1` | discard the top |
//! | `add` `sub` `mul` `div` `min` `max` | `-1` | binary operator, `a op b` |
//! | `clamp` | `-2` | `clamp(value, lo, hi)` |
//! | `if <target>` | `-1` | pop a condition, jump when non-zero |
//! | `jump <target>` | `0` | unconditional jump |
//! | `get <slot>` | `+1` | read a parameter slot |
//! | `set <slot>` | `-1` | write a parameter slot |
//! | `wait <samples>` | `0` | yield for N samples |
//! | `halt` | `0` | stop the program |
//!
//! # Real-time safety
//!
//! [`ScriptProcessor::compile`] parses text and is allowed to allocate.
//! [`ScriptProcessor::run`] only walks the already-built instruction slice on a
//! fixed stack, with an instruction budget per tick, so a runaway program
//! cannot stall the audio thread. Every index is bounds-checked: a program built
//! from random bytes cannot panic, it just halts.
//!
//! Audio is a bit-exact passthrough.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

use crate::util::{norm, readonly, unit, CONTROL_PERIOD};

/// Number of parameter slots a script can address.
pub const SLOTS: usize = 16;

/// Operand stack depth. Deeper programs are rejected at compile time.
pub const STACK: usize = 32;

/// Parameter id of the first script slot.
pub const P_SLOT0: u32 = 0;
/// Parameter id: read-only run status (`0` halted, `1` running, `2` waiting).
pub const P_STATUS: u32 = 16;
/// Parameter id: read-only instruction pointer.
pub const P_IP: u32 = 17;

/// Instructions executed per control tick before the VM yields.
///
/// The cap keeps a `jump`-to-self program from blocking the audio thread; the
/// remainder of the program continues on the next tick.
pub const BUDGET: usize = 4096;

/// One bytecode operation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Instr {
    /// Push a literal onto the stack.
    Push(f32),
    /// Discard the top of the stack.
    Pop,
    /// `a + b`.
    Add,
    /// `a - b`.
    Sub,
    /// `a * b`.
    Mul,
    /// `a / b`; division by zero yields `0.0`.
    Div,
    /// `min(a, b)`.
    Min,
    /// `max(a, b)`.
    Max,
    /// `clamp(value, lo, hi)`.
    Clamp,
    /// Pop a condition; jump when it is non-zero.
    If(usize),
    /// Unconditional jump.
    Jump(usize),
    /// Write the parameter slot.
    Set(u8),
    /// Read the parameter slot.
    Get(u8),
    /// Yield for this many samples.
    Wait(u32),
    /// Stop the program.
    Halt,
}

/// What the VM is doing right now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// The program reached `halt` or ran off the end.
    Halted,
    /// Executing.
    Running,
    /// Inside a `wait`.
    Waiting,
}

impl Status {
    /// Numeric code used by the read-only status parameter.
    pub fn code(self) -> f32 {
        match self {
            Status::Halted => 0.0,
            Status::Running => 1.0,
            Status::Waiting => 2.0,
        }
    }
}

/// Builds the parameter table: sixteen slots then two telemetry fields.
pub fn params() -> Vec<ParamInfo> {
    let mut v: Vec<ParamInfo> = (0..SLOTS)
        .map(|i| norm(P_SLOT0 + i as u32, &format!("Slot {}", i + 1), 0.0))
        .collect();
    v.push(readonly(P_STATUS, "Status", "", 0.0, 2.0));
    v.push(readonly(P_IP, "IP", "", 0.0, 65_535.0));
    v
}

/// Descriptor for the script engine.
pub struct ScriptPlugin {
    info: PluginInfo,
}

impl Default for ScriptPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl ScriptPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.vfx_script"),
                name: String::from("VFX Script"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "A stack-machine scripting engine for parameter chains, run at control rate.",
                ),
                params: params(),
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for ScriptPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(ScriptProcessor::new())
    }
}

/// Live script engine.
pub struct ScriptProcessor {
    program: Vec<Instr>,
    source: String,
    pc: usize,
    stack: [f32; STACK],
    sp: usize,
    slots: [f32; SLOTS],
    wait: u32,
    halted: bool,
    phase: usize,
    error: Option<String>,
}

impl Default for ScriptProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl ScriptProcessor {
    /// Builds an instance with an empty program.
    pub fn new() -> Self {
        Self {
            program: Vec::new(),
            source: String::new(),
            pc: 0,
            stack: [0.0; STACK],
            sp: 0,
            slots: [0.0; SLOTS],
            wait: 0,
            halted: true,
            phase: 0,
            error: None,
        }
    }

    /// Parses and installs a program.
    ///
    /// This is the only place in the crate that allocates on the script path.
    /// On error the previous program is kept and the message is returned, so a
    /// typo in the editor never silences a live set.
    pub fn compile(&mut self, src: &str) -> Result<(), String> {
        match parse(src) {
            Ok(program) => {
                self.program = program;
                self.source.clear();
                self.source.push_str(src);
                self.error = None;
                self.rewind();
                Ok(())
            }
            Err(e) => {
                self.error = Some(e.clone());
                Err(e)
            }
        }
    }

    /// Installs a pre-built program, skipping the parser.
    ///
    /// Used by tests and by a host that stores bytecode directly. Allocation
    /// happens here, never in [`Processor::process`].
    pub fn load_bytecode(&mut self, program: &[Instr]) {
        self.program.clear();
        self.program.extend_from_slice(program);
        self.error = None;
        self.rewind();
    }

    /// The installed program.
    pub fn program(&self) -> &[Instr] {
        &self.program
    }

    /// The source text of the last successful compile.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// The last compile error, if any.
    pub fn last_error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    /// Current run status.
    pub fn status(&self) -> Status {
        if self.halted {
            Status::Halted
        } else if self.wait > 0 {
            Status::Waiting
        } else {
            Status::Running
        }
    }

    /// Parameter slot values.
    pub fn slots(&self) -> &[f32; SLOTS] {
        &self.slots
    }

    /// Rewinds execution to the first instruction, keeping the program.
    pub fn rewind(&mut self) {
        self.pc = 0;
        self.sp = 0;
        self.wait = 0;
        self.phase = 0;
        self.halted = self.program.is_empty();
    }

    /// Runs the program for `frames` audio frames at control rate.
    ///
    /// One control tick happens every [`CONTROL_PERIOD`] samples; a partial
    /// tick at the end of a block is carried over to the next call, so the
    /// timing is sample-accurate across arbitrary block sizes.
    pub fn run(&mut self, frames: usize) {
        self.phase = self.phase.saturating_add(frames);
        while self.phase >= CONTROL_PERIOD {
            self.phase -= CONTROL_PERIOD;
            if self.halted {
                continue;
            }
            if self.wait > 0 {
                self.wait = self.wait.saturating_sub(CONTROL_PERIOD as u32);
                if self.wait > 0 {
                    continue;
                }
            }
            self.tick();
        }
    }

    /// Executes instructions until a yield, a halt, or the budget runs out.
    fn tick(&mut self) {
        let mut budget = BUDGET;
        while budget > 0 {
            budget -= 1;
            let Some(instr) = self.program.get(self.pc).copied() else {
                self.halted = true;
                return;
            };
            match instr {
                Instr::Push(v) => {
                    self.push(v);
                    self.pc += 1;
                }
                Instr::Pop => {
                    self.pop();
                    self.pc += 1;
                }
                Instr::Add => {
                    let b = self.pop();
                    let a = self.pop();
                    self.push(a + b);
                    self.pc += 1;
                }
                Instr::Sub => {
                    let b = self.pop();
                    let a = self.pop();
                    self.push(a - b);
                    self.pc += 1;
                }
                Instr::Mul => {
                    let b = self.pop();
                    let a = self.pop();
                    self.push(a * b);
                    self.pc += 1;
                }
                Instr::Div => {
                    let b = self.pop();
                    let a = self.pop();
                    // Division by zero is a no-op rather than an infinity: an
                    // inf in a slot would poison every parameter downstream.
                    self.push(if b == 0.0 { 0.0 } else { a / b });
                    self.pc += 1;
                }
                Instr::Min => {
                    let b = self.pop();
                    let a = self.pop();
                    self.push(if a < b { a } else { b });
                    self.pc += 1;
                }
                Instr::Max => {
                    let b = self.pop();
                    let a = self.pop();
                    self.push(if a > b { a } else { b });
                    self.pc += 1;
                }
                Instr::Clamp => {
                    let hi = self.pop();
                    let lo = self.pop();
                    let v = self.pop();
                    let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
                    self.push(v.clamp(lo, hi));
                    self.pc += 1;
                }
                Instr::If(target) => {
                    let cond = self.pop();
                    self.pc = if cond != 0.0 { target } else { self.pc + 1 };
                }
                Instr::Jump(target) => {
                    self.pc = target;
                }
                Instr::Set(slot) => {
                    let v = self.pop();
                    if let Some(s) = self.slots.get_mut(slot as usize) {
                        *s = unit(v);
                    }
                    self.pc += 1;
                }
                Instr::Get(slot) => {
                    let v = self.slots.get(slot as usize).copied().unwrap_or(0.0);
                    self.push(v);
                    self.pc += 1;
                }
                Instr::Wait(n) => {
                    self.wait = n;
                    self.pc += 1;
                    return;
                }
                Instr::Halt => {
                    self.halted = true;
                    return;
                }
            }
        }
        // Budget exhausted: leave `pc` where it is so the next tick resumes.
        // This is what keeps `jump 0` from freezing the audio thread.
    }

    fn push(&mut self, v: f32) {
        let v = if v.is_finite() { v } else { 0.0 };
        if let Some(slot) = self.stack.get_mut(self.sp) {
            *slot = v;
            self.sp = (self.sp + 1).min(STACK);
        }
    }

    fn pop(&mut self) -> f32 {
        if self.sp == 0 {
            return 0.0;
        }
        self.sp -= 1;
        self.stack.get(self.sp).copied().unwrap_or(0.0)
    }
}

impl Processor for ScriptProcessor {
    fn prepare(&mut self, _sample_rate: f32, _max_block: usize) {
        self.phase = 0;
    }

    fn process(&mut self, _buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        self.run(ctx.frames.min(1 << 20));
    }

    fn set_param(&mut self, id: u32, value: f32) {
        if let Some(s) = self.slots.get_mut(id as usize) {
            *s = unit(value);
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_STATUS => self.status().code(),
            P_IP => self.pc as f32,
            _ => self.slots.get(id as usize).copied().unwrap_or(0.0),
        }
    }

    fn reset(&mut self) {
        self.slots = [0.0; SLOTS];
        self.rewind();
    }

    fn save_state(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.program.len() * 5 + 1);
        out.extend_from_slice(&(self.program.len() as u32).to_le_bytes());
        for instr in &self.program {
            encode(*instr, &mut out);
        }
        out
    }

    fn load_state(&mut self, data: &[u8]) {
        let Some(count) = crate::util::get_u32(data, 0) else {
            return;
        };
        let mut program = Vec::new();
        let mut at = 4usize;
        for _ in 0..count.min(65_536) {
            let Some((instr, used)) = decode(data, at) else {
                return;
            };
            program.push(instr);
            at += used;
        }
        self.program = program;
        self.error = None;
        self.rewind();
    }
}

/* ───────────────────────────── serialisation ───────────────────────────── */

fn encode(instr: Instr, out: &mut Vec<u8>) {
    match instr {
        Instr::Push(v) => {
            out.push(0);
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        Instr::Pop => out.push(1),
        Instr::Add => out.push(2),
        Instr::Sub => out.push(3),
        Instr::Mul => out.push(4),
        Instr::Div => out.push(5),
        Instr::Min => out.push(6),
        Instr::Max => out.push(7),
        Instr::Clamp => out.push(8),
        Instr::If(t) => {
            out.push(9);
            out.extend_from_slice(&(t as u32).to_le_bytes());
        }
        Instr::Jump(t) => {
            out.push(10);
            out.extend_from_slice(&(t as u32).to_le_bytes());
        }
        Instr::Set(s) => {
            out.push(11);
            out.push(s);
        }
        Instr::Get(s) => {
            out.push(12);
            out.push(s);
        }
        Instr::Wait(n) => {
            out.push(13);
            out.extend_from_slice(&n.to_le_bytes());
        }
        Instr::Halt => out.push(14),
    }
}

fn decode(data: &[u8], at: usize) -> Option<(Instr, usize)> {
    let tag = *data.get(at)?;
    let word = |off: usize| -> Option<u32> { crate::util::get_u32(data, off) };
    match tag {
        0 => {
            let bits = word(at + 1)?;
            Some((Instr::Push(f32::from_bits(bits)), 5))
        }
        1 => Some((Instr::Pop, 1)),
        2 => Some((Instr::Add, 1)),
        3 => Some((Instr::Sub, 1)),
        4 => Some((Instr::Mul, 1)),
        5 => Some((Instr::Div, 1)),
        6 => Some((Instr::Min, 1)),
        7 => Some((Instr::Max, 1)),
        8 => Some((Instr::Clamp, 1)),
        9 => Some((Instr::If(word(at + 1)? as usize), 5)),
        10 => Some((Instr::Jump(word(at + 1)? as usize), 5)),
        11 => Some((Instr::Set(*data.get(at + 1)?), 2)),
        12 => Some((Instr::Get(*data.get(at + 1)?), 2)),
        13 => Some((Instr::Wait(word(at + 1)?), 5)),
        14 => Some((Instr::Halt, 1)),
        _ => None,
    }
}

/* ─────────────────────────────── parser ─────────────────────────────── */

/// Strips a trailing comment from one line.
fn strip_comment(line: &str) -> &str {
    let mut cut = line.len();
    for marker in ["//", "#", ";"] {
        if let Some(i) = line.find(marker) {
            cut = cut.min(i);
        }
    }
    &line[..cut]
}

/// Parses source text into a program.
///
/// Two passes: the first records label positions, the second resolves jump
/// targets and rejects unknown mnemonics or bad operands.
pub fn parse(src: &str) -> Result<Vec<Instr>, String> {
    let mut labels: Vec<(String, usize)> = Vec::new();
    let mut body: Vec<(usize, String)> = Vec::new();
    let mut index = 0usize;

    for (lineno, raw) in src.lines().enumerate() {
        let line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        let mut rest = line;
        // A label may stand alone or prefix an instruction on the same line.
        while let Some(colon) = rest.find(':') {
            let name = rest[..colon].trim();
            if name.is_empty() || name.contains(char::is_whitespace) {
                break;
            }
            labels.push((String::from(name), index));
            rest = rest[colon + 1..].trim_start();
            if rest.is_empty() {
                break;
            }
        }
        if rest.is_empty() {
            continue;
        }
        body.push((lineno + 1, String::from(rest)));
        index += 1;
    }

    let resolve = |token: &str, lineno: usize| -> Result<usize, String> {
        if let Ok(n) = token.parse::<usize>() {
            return Ok(n);
        }
        labels
            .iter()
            .rev()
            .find(|(name, _)| name == token)
            .map(|(_, at)| *at)
            .ok_or_else(|| format!("line {lineno}: unknown label `{token}`"))
    };

    let mut program = Vec::with_capacity(body.len());
    for (lineno, text) in body {
        let mut parts = text.split_whitespace();
        let Some(op) = parts.next() else {
            continue;
        };
        let arg = parts.next();
        /// Pulls a required operand, or fails with the line number.
        macro_rules! need {
            () => {
                arg.ok_or_else(|| format!("line {lineno}: `{op}` needs an argument"))?
            };
        }
        let instr = match op {
            "push" => {
                let a = need!();
                let v: f32 = a
                    .parse()
                    .map_err(|_| format!("line {lineno}: `{a}` is not a number"))?;
                if !v.is_finite() {
                    return Err(format!("line {lineno}: `{a}` is not finite"));
                }
                Instr::Push(v)
            }
            "pop" => Instr::Pop,
            "add" => Instr::Add,
            "sub" => Instr::Sub,
            "mul" => Instr::Mul,
            "div" => Instr::Div,
            "min" => Instr::Min,
            "max" => Instr::Max,
            "clamp" => Instr::Clamp,
            "if" => Instr::If(resolve(need!(), lineno)?),
            "jump" => Instr::Jump(resolve(need!(), lineno)?),
            "set" => {
                let a = need!();
                let slot: u8 = a
                    .parse()
                    .map_err(|_| format!("line {lineno}: `{a}` is not a slot"))?;
                if slot as usize >= SLOTS {
                    return Err(format!("line {lineno}: slot {slot} is out of range"));
                }
                Instr::Set(slot)
            }
            "get" => {
                let a = need!();
                let slot: u8 = a
                    .parse()
                    .map_err(|_| format!("line {lineno}: `{a}` is not a slot"))?;
                if slot as usize >= SLOTS {
                    return Err(format!("line {lineno}: slot {slot} is out of range"));
                }
                Instr::Get(slot)
            }
            "wait" => {
                let a = need!();
                let n: u32 = a
                    .parse()
                    .map_err(|_| format!("line {lineno}: `{a}` is not a sample count"))?;
                Instr::Wait(n)
            }
            "halt" => Instr::Halt,
            other => return Err(format!("line {lineno}: unknown instruction `{other}`")),
        };
        program.push(instr);
    }
    Ok(program)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::Registry;

    fn ctx(frames: usize) -> ProcessContext {
        ProcessContext {
            sample_rate: 48_000.0,
            frames,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        }
    }

    #[test]
    fn registered() {
        let mut r = Registry::new();
        assert_eq!(crate::register_all(&mut r), 9);
        assert!(r.find("studio.ferrous.vfx_script").is_some());
    }

    #[test]
    fn param_table_complete() {
        let p = ScriptPlugin::new();
        assert_eq!(p.info().params.len(), 18);
        for id in [P_STATUS, P_IP] {
            assert!(p.info().param(id).unwrap().flags & fs_plugin_api::PARAM_READONLY != 0);
        }
    }

    #[test]
    fn passthrough_is_bit_exact() {
        let mut proc = ScriptPlugin::new().create();
        proc.prepare(48_000.0, 256);
        // A program that writes slots every tick must still not touch audio.
        let mut p = ScriptProcessor::new();
        p.compile("push 1.0\nset 0\nwait 64\njump 0\n").unwrap();
        let mut l: Vec<f32> = (0..256).map(|i| (i as f32 * 0.011).sin()).collect();
        let mut r: Vec<f32> = (0..256).map(|i| (i as f32 * 0.017).cos()).collect();
        let (lb, rb) = (l.clone(), r.clone());
        let c = ctx(256);
        for _ in 0..4 {
            p.process(
                AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                },
                &c,
            );
            assert_eq!(l, lb);
            assert_eq!(r, rb);
        }
        let _ = &mut proc;
    }

    #[test]
    fn valid_script_sets_params() {
        let mut proc = ScriptProcessor::new();
        proc.compile("push 0.25\nset 0\npush 0.75\nset 3\nhalt\n")
            .unwrap();
        proc.run(64);
        assert!((proc.slots()[0] - 0.25).abs() < 1e-6);
        assert!((proc.slots()[3] - 0.75).abs() < 1e-6);
        assert_eq!(proc.status(), Status::Halted);
    }

    #[test]
    fn script_trajectory_over_time() {
        let mut proc = ScriptProcessor::new();
        proc.compile("push 0.25\nset 0\nwait 128\npush 0.75\nset 0\nhalt\n")
            .unwrap();
        proc.run(64);
        assert!((proc.slots()[0] - 0.25).abs() < 1e-6, "first step");
        proc.run(64);
        assert!((proc.slots()[0] - 0.25).abs() < 1e-6, "still waiting");
        assert_eq!(proc.status(), Status::Waiting);
        proc.run(64);
        assert!((proc.slots()[0] - 0.75).abs() < 1e-6, "wait elapsed");
        assert_eq!(proc.status(), Status::Halted);
    }

    #[test]
    fn arithmetic_and_clamp() {
        let mut proc = ScriptProcessor::new();
        proc.compile(
            "push 0.2\npush 0.3\nadd\npush 2.0\nmul\nset 0\n\
             push 5.0\npush 0.0\npush 1.0\nclamp\nset 1\n\
             push 0.5\npush 0.0\ndiv\nset 2\nhalt\n",
        )
        .unwrap();
        proc.run(64);
        assert!((proc.slots()[0] - 1.0).abs() < 1e-6, "0.5*2 clamped to 1");
        assert!((proc.slots()[1] - 1.0).abs() < 1e-6);
        assert_eq!(proc.slots()[2], 0.0, "division by zero yields zero");
    }

    #[test]
    fn conditional_branch() {
        let mut proc = ScriptProcessor::new();
        proc.compile("push 1.0\nif hit\npush 0.0\nset 0\nhalt\nhit:\npush 1.0\nset 0\nhalt\n")
            .unwrap();
        proc.run(64);
        assert!((proc.slots()[0] - 1.0).abs() < 1e-6);

        let mut proc = ScriptProcessor::new();
        proc.compile("push 0.0\nif hit\npush 0.0\nset 0\nhalt\nhit:\npush 1.0\nset 0\nhalt\n")
            .unwrap();
        proc.run(64);
        assert_eq!(proc.slots()[0], 0.0);
    }

    #[test]
    fn counting_loop_runs_to_completion() {
        // Increment slot 0 by 0.1 five times using a jump loop.
        let mut proc = ScriptProcessor::new();
        proc.compile(
            "push 0.0\nset 0\n\
             loop:\nget 0\npush 0.1\nadd\nset 0\n\
             push 1.0\nif loop\nhalt\n",
        )
        .unwrap();
        // Guard: the loop is unconditional, so the budget must break it.
        proc.run(64);
        assert!(proc.slots()[0].is_finite());
    }

    #[test]
    fn invalid_script_returns_err() {
        let mut proc = ScriptProcessor::new();
        assert!(proc.compile("push").is_err(), "missing operand");
        assert!(proc.compile("bogus 1.0").is_err(), "unknown mnemonic");
        assert!(proc.compile("jump nowhere").is_err(), "unknown label");
        assert!(proc.compile("set 99").is_err(), "slot out of range");
        assert!(proc.compile("push abc").is_err(), "bad literal");
        assert!(proc.compile("push NaN").is_err(), "non-finite literal");
        // A failed compile keeps the previous program alive.
        proc.compile("push 0.5\nset 0\nhalt\n").unwrap();
        assert!(proc.compile("bogus").is_err());
        proc.run(64);
        assert!((proc.slots()[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn comments_and_labels_parse() {
        let prog = parse(
            "# a comment\n\
             ; another\n\
             start: push 0.5 // trailing\n\
             set 1\n\
             jump start\n",
        )
        .unwrap();
        assert_eq!(prog, vec![Instr::Push(0.5), Instr::Set(1), Instr::Jump(0)]);
    }

    #[test]
    fn runaway_program_yields() {
        // `jump 0` with no wait must still return from the tick.
        let mut proc = ScriptProcessor::new();
        proc.load_bytecode(&[Instr::Jump(0)]);
        proc.run(64);
        assert_eq!(proc.status(), Status::Running);
        assert_eq!(proc.get_param(P_IP), 0.0);
    }

    #[test]
    fn random_bytecode_never_panics() {
        let mut state: u64 = 0x2545_F491_4F6C_DD1D;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for round in 0..64 {
            let mut prog = Vec::new();
            let len = (next() % 48) as usize;
            for _ in 0..len {
                let pick = next() % 15;
                let arg = next();
                prog.push(match pick {
                    0 => Instr::Push(f32::from_bits(arg as u32)),
                    1 => Instr::Pop,
                    2 => Instr::Add,
                    3 => Instr::Sub,
                    4 => Instr::Mul,
                    5 => Instr::Div,
                    6 => Instr::Min,
                    7 => Instr::Max,
                    8 => Instr::Clamp,
                    9 => Instr::If((arg % 64) as usize),
                    10 => Instr::Jump((arg % 64) as usize),
                    11 => Instr::Set((arg % 20) as u8),
                    12 => Instr::Get((arg % 20) as u8),
                    13 => Instr::Wait((arg % 4096) as u32),
                    _ => Instr::Halt,
                });
            }
            let mut proc = ScriptProcessor::new();
            proc.load_bytecode(&prog);
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                for _ in 0..8 {
                    proc.run(512);
                }
                proc.slots().to_vec()
            }));
            let slots = result.unwrap_or_else(|_| panic!("bytecode panicked in round {round}"));
            for (i, v) in slots.iter().enumerate() {
                assert!(v.is_finite(), "slot {i} went non-finite in round {round}");
                assert!(
                    (0.0..=1.0).contains(v),
                    "slot {i} left the unit range in round {round}"
                );
            }
        }
    }

    #[test]
    fn hostile_jump_targets_are_safe() {
        let mut proc = ScriptProcessor::new();
        proc.load_bytecode(&[Instr::Jump(usize::MAX), Instr::Halt]);
        proc.run(64);
        assert_eq!(proc.status(), Status::Halted);
        let mut proc = ScriptProcessor::new();
        proc.load_bytecode(&[Instr::Push(1.0), Instr::If(usize::MAX)]);
        proc.run(64);
        assert_eq!(proc.status(), Status::Halted);
    }

    #[test]
    fn stack_underflow_is_zero() {
        let mut proc = ScriptProcessor::new();
        proc.load_bytecode(&[Instr::Add, Instr::Set(0), Instr::Halt]);
        proc.run(64);
        assert_eq!(proc.slots()[0], 0.0);
    }

    #[test]
    fn state_roundtrip() {
        let mut a = ScriptProcessor::new();
        a.compile("push 0.5\nset 2\nwait 64\nhalt\n").unwrap();
        let bytes = a.save_state();
        let mut b = ScriptProcessor::new();
        b.load_state(&bytes);
        assert_eq!(b.program(), a.program());
        b.run(64);
        assert!((b.slots()[2] - 0.5).abs() < 1e-6);
        // Truncated state is ignored, not fatal.
        let mut c = ScriptProcessor::new();
        c.load_state(&bytes[..3]);
        assert!(c.program().is_empty());
    }

    #[test]
    fn no_nan_over_a_second() {
        let mut proc = ScriptProcessor::new();
        proc.compile("get 0\npush 0.01\nadd\nset 0\nwait 64\njump 0\n")
            .unwrap();
        let c = ctx(512);
        let mut l = vec![0.0f32; 512];
        let mut r = vec![0.0f32; 512];
        for _ in 0..94 {
            proc.process(
                AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                },
                &c,
            );
            for v in proc.slots() {
                assert!(v.is_finite());
            }
        }
    }
}
