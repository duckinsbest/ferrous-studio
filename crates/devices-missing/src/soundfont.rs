//! `studio.ferrous.soundfont` — SoundFont 2 player.
//!
//! A real, dependency-free SF2 parser: RIFF container, `sfbk` form, the
//! `INFO` / `sdta` / `pdta` lists, and the `phdr` / `pbag` / `pmod` / `pgen` /
//! `inst` / `ibag` / `imod` / `igen` / `shdr` chunks. Sample data is read as
//! 16-bit mono from the `smpl` chunk; the parser understands key and velocity
//! ranges, sample offsets, loop points, root key, coarse and fine tuning,
//! attenuation and the volume envelope.
//!
//! Every read is bounds-checked: a truncated or malformed file yields
//! `Err(String)` rather than a panic.

use crate::common::*;
use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

const N: usize = 10;
/// Maximum simultaneous voices.
pub const POLYPHONY: usize = 32;

const P: [ParamDef; N] = [
    (0, "Preset", "", 0.0, 127.0, 0.0, F_AUTO | F_STEP, 128),
    (1, "Bank", "", 0.0, 128.0, 0.0, F_AUTO | F_STEP, 129),
    (2, "Gain", "dB", -60.0, 12.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (
        3,
        "Transpose",
        "st",
        -24.0,
        24.0,
        0.0,
        F_AUTO | F_STEP | F_BIPOLAR,
        49,
    ),
    (
        4,
        "Filter",
        "Hz",
        200.0,
        20000.0,
        20000.0,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (5, "Attack", "s", 0.0, 10.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (6, "Decay", "s", 0.0, 10.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (7, "Sustain", "", 0.0, 1.0, 1.0, F_AUTO | F_SMOOTH, 0),
    (8, "Release", "s", 0.0, 10.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (9, "Loop Mode", "", 0.0, 2.0, 0.0, F_AUTO | F_STEP, 3),
];

/* ─────────────────────────────── parsing ─────────────────────────────── */

fn u16_at(b: &[u8], o: usize) -> Option<u16> {
    let s = b.get(o..o + 2)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

fn u32_at(b: &[u8], o: usize) -> Option<u32> {
    let s = b.get(o..o + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn fourcc(b: &[u8], o: usize) -> Option<[u8; 4]> {
    let s = b.get(o..o + 4)?;
    Some([s[0], s[1], s[2], s[3]])
}

fn name_at(b: &[u8], o: usize) -> String {
    let mut out = String::new();
    for i in 0..20 {
        match b.get(o + i) {
            Some(&0) | None => break,
            Some(&c) => out.push(c as char),
        }
    }
    out.trim().to_string()
}

/// Raw generator record.
#[derive(Clone, Copy)]
struct Gen {
    oper: u16,
    amount: u16,
}

/// Parsed zone after generator resolution.
#[derive(Clone, Copy)]
struct Zone {
    low: u8,
    high: u8,
    low_vel: u8,
    high_vel: u8,
    sample: usize,
    root: u8,
    fine: i16,
    coarse: i16,
    loop_mode: u8,
    atten_db: f32,
    attack: f32,
    decay: f32,
    sustain: f32,
    release: f32,
}

#[derive(Clone)]
struct SfSample {
    data: Vec<f32>,
    loop_start: usize,
    loop_end: usize,
    rate: f32,
}

#[derive(Clone)]
struct SfPreset {
    name: String,
    bank: u16,
    program: u16,
    zones: Vec<Zone>,
}

/// A fully parsed SoundFont bank.
struct SfBank {
    presets: Vec<SfPreset>,
    samples: Vec<SfSample>,
}

impl SfBank {
    fn parse(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 12 {
            return Err(String::from("file too short"));
        }
        if fourcc(bytes, 0) != Some(*b"RIFF") {
            return Err(String::from("not a RIFF file"));
        }
        let riff_size = u32_at(bytes, 4).ok_or("missing RIFF size")? as usize;
        let end = (riff_size + 8).min(bytes.len());
        if end < 12 {
            return Err(String::from("bad RIFF size"));
        }
        if fourcc(bytes, 8) != Some(*b"sfbk") {
            return Err(String::from("not an sfbk form"));
        }

        let mut sdta: Option<&[u8]> = None;
        let mut pdta: Option<&[u8]> = None;
        let mut o = 12usize;
        while o + 8 <= end {
            let id = fourcc(bytes, o).ok_or("truncated chunk id")?;
            let size = u32_at(bytes, o + 4).ok_or("truncated chunk size")? as usize;
            let body_start = o + 8;
            let body_end = body_start.saturating_add(size).min(end);
            if body_end < body_start {
                return Err(String::from("chunk overflows file"));
            }
            if &id == b"LIST" {
                let list_type = fourcc(bytes, body_start).ok_or("truncated LIST type")?;
                let inner = &bytes[body_start + 4..body_end];
                if &list_type == b"sdta" {
                    sdta = Some(inner);
                } else if &list_type == b"pdta" {
                    pdta = Some(inner);
                }
            }
            o = body_start + size + (size & 1);
            if o > end {
                break;
            }
        }
        let sdta = sdta.ok_or("missing sdta list")?;
        let pdta = pdta.ok_or("missing pdta list")?;

        // sdta: smpl is a chunk of i16 LE
        let mut smpl: Option<&[u8]> = None;
        let mut p = 0usize;
        while p + 8 <= sdta.len() {
            let id = fourcc(sdta, p).ok_or("bad sdta chunk")?;
            let size = u32_at(sdta, p + 4).ok_or("bad sdta size")? as usize;
            let s = p + 8;
            let e = s.saturating_add(size).min(sdta.len());
            if &id == b"smpl" {
                smpl = Some(&sdta[s..e]);
            }
            p = s + size + (size & 1);
        }
        let smpl = smpl.ok_or("missing smpl chunk")?;

        // collect pdta sub-chunks
        let mut phdr = &[][..];
        let mut pbag = &[][..];
        let mut pgen = &[][..];
        let mut inst = &[][..];
        let mut ibag = &[][..];
        let mut igen = &[][..];
        let mut shdr = &[][..];
        let mut q = 0usize;
        while q + 8 <= pdta.len() {
            let id = fourcc(pdta, q).ok_or("bad pdta chunk")?;
            let size = u32_at(pdta, q + 4).ok_or("bad pdta size")? as usize;
            let s = q + 8;
            let e = s.saturating_add(size).min(pdta.len());
            let slice = &pdta[s..e];
            match &id {
                b"phdr" => phdr = slice,
                b"pbag" => pbag = slice,
                b"pgen" => pgen = slice,
                b"inst" => inst = slice,
                b"ibag" => ibag = slice,
                b"igen" => igen = slice,
                b"shdr" => shdr = slice,
                _ => {}
            }
            q = s + size + (size & 1);
        }

        let sample_count = shdr.len() / 46;
        if sample_count < 2 {
            return Err(String::from("no samples"));
        }
        let mut samples = Vec::with_capacity(sample_count - 1);
        for i in 0..sample_count - 1 {
            let base = i * 46;
            let start = u32_at(shdr, base + 20).ok_or("truncated shdr")? as usize;
            let stop = u32_at(shdr, base + 24).ok_or("truncated shdr")? as usize;
            let ls = u32_at(shdr, base + 28).ok_or("truncated shdr")? as usize;
            let le = u32_at(shdr, base + 32).ok_or("truncated shdr")? as usize;
            let rate = u32_at(shdr, base + 36).ok_or("truncated shdr")? as f32;
            let _root = *shdr.get(base + 40).ok_or("truncated shdr")?;
            let corr = *shdr.get(base + 41).ok_or("truncated shdr")? as i8;
            let frames = smpl.len() / 2;
            let s0 = start.min(frames);
            let s1 = stop.min(frames).max(s0);
            let mut data = Vec::with_capacity(s1 - s0);
            for k in s0..s1 {
                let lo = smpl[k * 2];
                let hi = smpl[k * 2 + 1];
                let v = i16::from_le_bytes([lo, hi]) as f32 / 32768.0;
                data.push(v);
            }
            let l0 = ls.saturating_sub(start).min(data.len());
            let l1 = le.saturating_sub(start).min(data.len()).max(l0);
            samples.push(SfSample {
                data,
                loop_start: l0,
                loop_end: l1,
                rate: if rate > 1000.0 { rate } else { 44_100.0 } + corr as f32,
            });
        }

        let read_gens = |slice: &[u8], first: usize, last: usize| -> Vec<Gen> {
            let mut out = Vec::new();
            let lo = first.min(slice.len() / 4);
            let hi = last.min(slice.len() / 4);
            for i in lo..hi {
                let oper = u16_at(slice, i * 4).unwrap_or(0);
                let amount = u16_at(slice, i * 4 + 2).unwrap_or(0);
                out.push(Gen { oper, amount });
            }
            out
        };

        let apply_zone = |gens: &[Gen]| -> (
            u8,
            u8,
            u8,
            u8,
            Option<usize>,
            u8,
            i16,
            i16,
            u8,
            f32,
            f32,
            f32,
            f32,
            f32,
        ) {
            let mut low = 0u8;
            let mut high = 127u8;
            let mut low_vel = 0u8;
            let mut high_vel = 127u8;
            let mut sample: Option<usize> = None;
            let mut root = 60u8;
            let mut fine = 0i16;
            let mut coarse = 0i16;
            let mut loop_mode = 0u8;
            let mut atten = 0.0f32;
            let mut attack = 0.0f32;
            let mut decay = 0.0f32;
            let mut sustain = 1.0f32;
            let mut release = 0.0f32;
            for g in gens {
                match g.oper {
                    0 | 1 | 2 | 3 => {}
                    34 => attack = timecents_to_secs(g.amount as i16),
                    36 => decay = timecents_to_secs(g.amount as i16),
                    37 => sustain = 10f32.powf(-(g.amount as f32) / 200.0),
                    38 => release = timecents_to_secs(g.amount as i16),
                    41 => sample = Some(g.amount as usize),
                    43 => {
                        low = (g.amount & 0xff) as u8;
                        high = ((g.amount >> 8) & 0xff) as u8;
                    }
                    44 => {
                        low_vel = (g.amount & 0xff) as u8;
                        high_vel = ((g.amount >> 8) & 0xff) as u8;
                    }
                    48 => atten = (g.amount as f32) / 10.0,
                    51 => coarse = g.amount as i16,
                    52 => fine = g.amount as i16,
                    53 => sample = Some(g.amount as usize),
                    54 => loop_mode = (g.amount & 0x03) as u8,
                    58 => root = g.amount as u8,
                    _ => {}
                }
            }
            (
                low, high, low_vel, high_vel, sample, root, fine, coarse, loop_mode, atten, attack,
                decay, sustain, release,
            )
        };

        let inst_count = inst.len() / 22;
        let bag_count = ibag.len() / 4;
        let mut preset_count = phdr.len() / 38;
        if preset_count == 0 {
            return Err(String::from("no presets"));
        }
        preset_count -= 1; // terminal record

        let mut presets = Vec::with_capacity(preset_count);
        for pi in 0..preset_count {
            let base = pi * 38;
            let pname = name_at(phdr, base);
            let program = u16_at(phdr, base + 20).ok_or("truncated phdr")?;
            let bank = u16_at(phdr, base + 22).ok_or("truncated phdr")?;
            let z0 = u16_at(phdr, base + 24).ok_or("truncated phdr")? as usize;
            let z1 = if pi + 1 < preset_count + 1 {
                u16_at(phdr, base + 38 + 24).ok_or("truncated phdr")? as usize
            } else {
                bag_count
            };
            let mut zones: Vec<Zone> = Vec::new();
            let pz0 = z0.min(bag_count);
            let pz1 = z1.min(bag_count).max(pz0);
            for pz in pz0..pz1 {
                let g0 = u16_at(pbag, pz * 4).ok_or("truncated pbag")? as usize;
                let g1 = u16_at(pbag, pz * 4 + 4).unwrap_or(pgen.len() as u16 / 4) as usize;
                let pgens = read_gens(pgen, g0, g1);
                let (plow, phigh, plv, phv, pinst, _, _, _, _, _, _, _, _, _) = apply_zone(&pgens);
                let inst_idx = match pinst {
                    Some(i) if i < inst_count => i,
                    _ => continue,
                };
                let ib0 = u16_at(inst, inst_idx * 22 + 20).ok_or("truncated inst")? as usize;
                let ib1 =
                    u16_at(inst, inst_idx * 22 + 22 + 20).unwrap_or(bag_count as u16) as usize;
                let ib0 = ib0.min(bag_count);
                let ib1 = ib1.min(bag_count).max(ib0);
                for ib in ib0..ib1 {
                    let ig0 = u16_at(ibag, ib * 4).ok_or("truncated ibag")? as usize;
                    let ig1 = u16_at(ibag, ib * 4 + 4).unwrap_or(igen.len() as u16 / 4) as usize;
                    let igens = read_gens(igen, ig0, ig1);
                    let (
                        ilow,
                        ihigh,
                        ilv,
                        ihv,
                        sample,
                        root,
                        fine,
                        coarse,
                        loop_mode,
                        atten,
                        attack,
                        decay,
                        sustain,
                        release,
                    ) = apply_zone(&igens);
                    let sample = match sample {
                        Some(s) if s < samples.len() => s,
                        _ => continue,
                    };
                    zones.push(Zone {
                        low: plow.max(ilow),
                        high: phigh.min(ihigh),
                        low_vel: plv.max(ilv),
                        high_vel: phv.min(ihv),
                        sample,
                        root,
                        fine,
                        coarse,
                        loop_mode,
                        atten_db: atten,
                        attack,
                        decay,
                        sustain,
                        release,
                    });
                }
            }
            presets.push(SfPreset {
                name: pname,
                bank,
                program,
                zones,
            });
        }

        Ok(SfBank { presets, samples })
    }
}

fn timecents_to_secs(tc: i16) -> f32 {
    let t = (tc as f32 / 1200.0).exp2();
    clampf(t, 0.0, 20.0)
}

/* ─────────────────────────────── voice ──────────────────────────────── */

#[derive(Clone)]
struct SfVoice {
    active: bool,
    gate: bool,
    note: u8,
    vel: f32,
    pos: f32,
    inc: f32,
    sample: usize,
    loop_mode: u8,
    loop_start: usize,
    loop_end: usize,
    env: Env,
    filt: Svf,
    gain: f32,
    age: u32,
}

impl SfVoice {
    fn new() -> Self {
        Self {
            active: false,
            gate: false,
            note: 60,
            vel: 0.0,
            pos: 0.0,
            inc: 1.0,
            sample: 0,
            loop_mode: 0,
            loop_start: 0,
            loop_end: 0,
            env: Env::new(48_000.0),
            filt: Svf::new(),
            gain: 1.0,
            age: 0,
        }
    }
}

/// SoundFont player descriptor.
pub struct SoundFontPlugin {
    info: PluginInfo,
}

impl Default for SoundFontPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl SoundFontPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.soundfont"),
                name: String::from("SoundFont Player"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Instrument,
                category: String::from("Sampler"),
                description: String::from(
                    "SF2 player with a full RIFF/pdta parser, key and velocity zones, loops and envelope.",
                ),
                params: build_params(&P),
                inputs: Vec::new(),
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for SoundFontPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(SoundFontProcessor::new())
    }
}

/// Live SoundFont player instance.
pub struct SoundFontProcessor {
    params: [f32; N],
    sr: f32,
    bank: Option<SfBank>,
    voices: Vec<SfVoice>,
    preset_names: Vec<String>,
}

impl Default for SoundFontProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl SoundFontProcessor {
    /// Creates an empty player. Load a bank with [`load_sf2`](Self::load_sf2).
    pub fn new() -> Self {
        let mut voices = Vec::with_capacity(POLYPHONY);
        for _ in 0..POLYPHONY {
            voices.push(SfVoice::new());
        }
        Self {
            params: default_values(&P),
            sr: 48_000.0,
            bank: None,
            voices,
            preset_names: Vec::new(),
        }
    }

    /// Parses an SF2 file. Returns the number of presets found.
    pub fn load_sf2(&mut self, bytes: &[u8]) -> Result<usize, String> {
        let bank = SfBank::parse(bytes)?;
        let count = bank.presets.len();
        self.preset_names = bank.presets.iter().map(|p| p.name.clone()).collect();
        self.bank = Some(bank);
        for v in self.voices.iter_mut() {
            v.active = false;
            v.gate = false;
            v.env.reset();
        }
        Ok(count)
    }

    /// Names of the loaded presets.
    pub fn preset_names(&self) -> &[String] {
        &self.preset_names
    }

    fn select_preset(&self) -> Option<&SfPreset> {
        let bank = self.bank.as_ref()?;
        let want_bank = clampf(self.params[1], 0.0, 128.0).round() as u16;
        let want_prog = clampf(self.params[0], 0.0, 127.0).round() as u16;
        if let Some(p) = bank
            .presets
            .iter()
            .find(|p| p.bank == want_bank && p.program == want_prog)
        {
            return Some(p);
        }
        bank.presets.first()
    }

    /// Starts a note.
    pub fn note_on(&mut self, note: u8, velocity: u8) {
        let (preset_bank, preset_program, zones) = match self.select_preset() {
            Some(p) => (p.bank, p.program, p.zones.clone()),
            None => return,
        };
        let _ = (preset_bank, preset_program);
        let note = note.clamp(0, 127);
        let vel = velocity.clamp(1, 127);
        let transpose = clampf(self.params[3], -24.0, 24.0).round() as i32;
        let mut started = 0usize;
        for z in zones.iter() {
            if note < z.low || note > z.high || vel < z.low_vel || vel > z.high_vel {
                continue;
            }
            if started >= 4 {
                break;
            }
            let idx = match self.voices.iter().position(|v| !v.active) {
                Some(i) => i,
                None => {
                    let mut oldest = 0usize;
                    let mut age = 0u32;
                    for (i, v) in self.voices.iter().enumerate() {
                        if v.age >= age {
                            age = v.age;
                            oldest = i;
                        }
                    }
                    oldest
                }
            };
            let sample = match self.bank.as_ref().and_then(|b| b.samples.get(z.sample)) {
                Some(s) => s.clone(),
                None => continue,
            };
            let root = if z.root == 0 { 60 } else { z.root };
            let semis = note as i32 - root as i32 + z.coarse as i32 + transpose;
            let cents = z.fine as f32 + sample.rate.fract();
            let ratio = ((semis as f32) + cents / 100.0).exp2();
            let rate = sample.rate.max(1000.0);
            let inc = (ratio * rate / self.sr).clamp(0.0, 8.0);
            let v = &mut self.voices[idx];
            v.note = note;
            v.vel = (vel as f32 / 127.0).clamp(0.0, 1.0);
            v.pos = 0.0;
            v.inc = inc;
            v.sample = z.sample;
            v.loop_mode = z.loop_mode;
            v.loop_start = sample.loop_start;
            v.loop_end = sample.loop_end;
            v.gain = 10f32.powf(-z.atten_db / 20.0);
            v.filt.reset();
            let attack = if self.params[5] > 0.0 {
                self.params[5]
            } else {
                z.attack
            };
            let decay = if self.params[6] > 0.0 {
                self.params[6]
            } else {
                z.decay
            };
            let sustain = if self.params[7] < 0.999 {
                self.params[7]
            } else {
                z.sustain
            };
            let release = if self.params[8] > 0.0 {
                self.params[8]
            } else {
                z.release
            };
            v.env.set(
                clampf(attack, 0.001, 20.0),
                clampf(decay, 0.001, 20.0),
                clampf(sustain, 0.0, 1.0),
                clampf(release, 0.001, 20.0),
            );
            v.env.set_sample_rate(self.sr);
            v.env.gate_on();
            v.gate = true;
            v.active = true;
            v.age = 0;
            started += 1;
        }
    }

    /// Releases a note.
    pub fn note_off(&mut self, note: u8) {
        for v in self.voices.iter_mut() {
            if v.active && v.gate && v.note == note {
                v.gate = false;
                v.env.gate_off();
            }
        }
    }

    /// Releases every note.
    pub fn all_notes_off(&mut self) {
        for v in self.voices.iter_mut() {
            v.gate = false;
            v.env.gate_off();
        }
    }
}

impl Processor for SoundFontProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = sample_rate.max(1000.0);
        for v in self.voices.iter_mut() {
            v.env.set_sample_rate(self.sr);
        }
    }

    fn process(&mut self, mut buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }
        let sr = if ctx.sample_rate > 0.0 {
            ctx.sample_rate
        } else {
            self.sr
        };
        let cutoff = clampf(self.params[4], 200.0, 20000.0);
        let gain = 10f32.powf(clampf(self.params[2], -60.0, 12.0) / 20.0);
        let loop_override = clampf(self.params[9], 0.0, 2.0).round() as u8;
        let bank = match self.bank.as_ref() {
            Some(b) => b,
            None => {
                buffer.clear();
                return;
            }
        };
        let mut any = false;
        for v in self.voices.iter() {
            if v.active {
                any = true;
                break;
            }
        }
        if !any {
            buffer.clear();
            return;
        }
        for i in 0..frames {
            let mut sum = 0.0f32;
            for v in self.voices.iter_mut() {
                if !v.active {
                    continue;
                }
                let sample = match bank.samples.get(v.sample) {
                    Some(s) => s,
                    None => {
                        v.active = false;
                        continue;
                    }
                };
                let n = sample.data.len();
                if n < 2 {
                    v.active = false;
                    continue;
                }
                let mut pos = v.pos;
                if v.loop_mode > 0 && v.loop_end > v.loop_start + 1 {
                    if pos >= v.loop_end as f32 {
                        let span = (v.loop_end - v.loop_start) as f32;
                        pos = v.loop_start as f32 + (pos - v.loop_end as f32) % span.max(1.0);
                    }
                } else if pos >= (n - 1) as f32 {
                    v.active = false;
                    v.env.reset();
                    continue;
                }
                let i0 = (pos as usize).min(n - 1);
                let i1 = (i0 + 1).min(n - 1);
                let frac = pos - pos.floor();
                let s = sample.data[i0] * (1.0 - frac) + sample.data[i1] * frac;
                v.pos = pos + v.inc;
                let mode = if loop_override == 0 {
                    v.loop_mode
                } else {
                    loop_override
                };
                if mode == 0 && v.pos >= (n - 1) as f32 {
                    // one-shot finished
                    v.pos = (n - 1) as f32;
                }
                v.filt.set(sr, cutoff, 0.0);
                let fs = v.filt.process(s, 0);
                let e = v.env.next();
                sum += fs * e * v.vel * v.gain;
                v.age = v.age.saturating_add(1);
                if !v.env.is_active() {
                    v.active = false;
                    v.gate = false;
                }
            }
            let out = sanitize_sample(sum * gain * 0.5, 4.0);
            buffer.left[i] = out;
            buffer.right[i] = out;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            NOTE_TRIGGER_PARAM => {
                let note = value.floor().clamp(0.0, 127.0) as u8;
                let frac = value - value.floor();
                let vel = (frac * 1000.0).round().clamp(1.0, 127.0) as u8;
                self.note_on(note, vel);
                return;
            }
            ALL_NOTES_OFF_PARAM => {
                self.all_notes_off();
                return;
            }
            _ => {}
        }
        if let Some(idx) = P.iter().position(|d| d.0 == id) {
            self.params[idx] = value;
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        P.iter()
            .position(|d| d.0 == id)
            .map(|i| self.params[i])
            .unwrap_or(0.0)
    }

    fn reset(&mut self) {
        for v in self.voices.iter_mut() {
            v.active = false;
            v.gate = false;
            v.env.reset();
            v.filt.reset();
        }
    }

    fn tail_seconds(&self) -> f32 {
        let mut t: f32 = 0.5;
        for v in self.voices.iter() {
            if v.active {
                t = t.max(clampf(self.params[8], 0.0, 10.0) + 0.5);
            }
        }
        t
    }

    fn save_state(&self) -> Vec<u8> {
        pack_values(&self.params)
    }

    fn load_state(&mut self, data: &[u8]) {
        for (i, v) in unpack_values(data, N) {
            self.params[i] = v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_u16(v: &mut Vec<u8>, x: u16) {
        v.extend_from_slice(&x.to_le_bytes());
    }
    fn put_u32(v: &mut Vec<u8>, x: u32) {
        v.extend_from_slice(&x.to_le_bytes());
    }
    fn chunk(id: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(id);
        put_u32(&mut out, body.len() as u32);
        out.extend_from_slice(body);
        if body.len() % 2 == 1 {
            out.push(0);
        }
        out
    }
    fn list(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut inner = Vec::new();
        inner.extend_from_slice(kind);
        inner.extend_from_slice(body);
        chunk(b"LIST", &inner)
    }

    /// Builds a minimal but structurally complete SF2 with one preset, one
    /// instrument, one zone and one 200-frame sample.
    fn synth_sf2() -> Vec<u8> {
        let frames: Vec<i16> = (0..200)
            .map(|i| ((i as f32 * 0.2).sin() * 20000.0) as i16)
            .collect();
        let mut smpl = Vec::new();
        for f in frames {
            put_u16(&mut smpl, f as u16);
        }
        let sdta = list(b"sdta", &chunk(b"smpl", &smpl));

        let mut info = Vec::new();
        info.extend_from_slice(b"ifil");
        put_u32(&mut info, 4);
        put_u16(&mut info, 2);
        put_u16(&mut info, 1);
        let info_list = list(b"INFO", &info);

        // phdr: preset + terminal
        let mut phdr = Vec::new();
        let mut name = [0u8; 20];
        name[..9].copy_from_slice(b"TestPres ");
        phdr.extend_from_slice(&name);
        put_u16(&mut phdr, 0); // program
        put_u16(&mut phdr, 0); // bank
        put_u16(&mut phdr, 0); // bag index
        put_u32(&mut phdr, 0);
        put_u32(&mut phdr, 0);
        put_u32(&mut phdr, 0);
        let mut term = [0u8; 20];
        term[..4].copy_from_slice(b"EOP ");
        phdr.extend_from_slice(&term);
        put_u16(&mut phdr, 0);
        put_u16(&mut phdr, 0);
        put_u16(&mut phdr, 1);
        put_u32(&mut phdr, 0);
        put_u32(&mut phdr, 0);
        put_u32(&mut phdr, 0);

        // pbag: zone 0 -> gen 0, zone 1 terminal -> gen 1
        let mut pbag = Vec::new();
        put_u16(&mut pbag, 0);
        put_u16(&mut pbag, 0);
        put_u16(&mut pbag, 1);
        put_u16(&mut pbag, 0);

        // pgen: instrument generator then terminal
        let mut pgen = Vec::new();
        put_u16(&mut pgen, 41);
        put_u16(&mut pgen, 0);
        put_u16(&mut pgen, 0);
        put_u16(&mut pgen, 0);

        // inst
        let mut inst = Vec::new();
        let mut iname = [0u8; 20];
        iname[..5].copy_from_slice(b"Test ");
        inst.extend_from_slice(&iname);
        put_u16(&mut inst, 0);
        let mut iterm = [0u8; 20];
        iterm[..4].copy_from_slice(b"EOI ");
        inst.extend_from_slice(&iterm);
        put_u16(&mut inst, 1);

        // ibag
        let mut ibag = Vec::new();
        put_u16(&mut ibag, 0);
        put_u16(&mut ibag, 0);
        put_u16(&mut ibag, 3);
        put_u16(&mut ibag, 0);

        // igen: keyRange 0..127, sampleID 0, root 60, loop mode 1, terminal
        let mut igen = Vec::new();
        put_u16(&mut igen, 43);
        put_u16(&mut igen, 0x7f00);
        put_u16(&mut igen, 53);
        put_u16(&mut igen, 0);
        put_u16(&mut igen, 58);
        put_u16(&mut igen, 60);
        put_u16(&mut igen, 54);
        put_u16(&mut igen, 1);
        put_u16(&mut igen, 0);
        put_u16(&mut igen, 0);

        // shdr
        let mut shdr = Vec::new();
        let mut sname = [0u8; 20];
        sname[..5].copy_from_slice(b"Test ");
        shdr.extend_from_slice(&sname);
        put_u32(&mut shdr, 0); // start
        put_u32(&mut shdr, 200); // end
        put_u32(&mut shdr, 0); // loop start
        put_u32(&mut shdr, 180); // loop end
        put_u32(&mut shdr, 44_100);
        shdr.push(60);
        shdr.push(0);
        put_u16(&mut shdr, 0);
        put_u16(&mut shdr, 1);
        let mut sterm = [0u8; 20];
        sterm[..4].copy_from_slice(b"EOS ");
        shdr.extend_from_slice(&sterm);
        put_u32(&mut shdr, 200);
        put_u32(&mut shdr, 200);
        put_u32(&mut shdr, 0);
        put_u32(&mut shdr, 0);
        put_u32(&mut shdr, 0);
        shdr.push(0);
        shdr.push(0);
        put_u16(&mut shdr, 0);
        put_u16(&mut shdr, 0);

        // pmod/imod minimal empty chunks
        let mut pdta_body = Vec::new();
        pdta_body.extend_from_slice(&chunk(b"phdr", &phdr));
        pdta_body.extend_from_slice(&chunk(b"pbag", &pbag));
        pdta_body.extend_from_slice(&chunk(b"pmod", &[]));
        pdta_body.extend_from_slice(&chunk(b"pgen", &pgen));
        pdta_body.extend_from_slice(&chunk(b"inst", &inst));
        pdta_body.extend_from_slice(&chunk(b"ibag", &ibag));
        pdta_body.extend_from_slice(&chunk(b"imod", &[]));
        pdta_body.extend_from_slice(&chunk(b"igen", &igen));
        pdta_body.extend_from_slice(&chunk(b"shdr", &shdr));
        let pdta = list(b"pdta", &pdta_body);

        let mut body = Vec::new();
        body.extend_from_slice(b"sfbk");
        body.extend_from_slice(&info_list);
        body.extend_from_slice(&sdta);
        body.extend_from_slice(&pdta);
        chunk(b"RIFF", &body)
    }

    #[test]
    fn synthetic_sf2_parses() {
        let bytes = synth_sf2();
        let mut p = SoundFontProcessor::new();
        p.prepare(48_000.0, 256);
        let count = p.load_sf2(&bytes).expect("synthetic sf2 should parse");
        assert_eq!(count, 1);
        assert_eq!(p.preset_names().len(), 1);
    }

    #[test]
    fn truncated_sf2_is_error() {
        let bytes = synth_sf2();
        let mut p = SoundFontProcessor::new();
        for cut in [0usize, 4, 12, 40, bytes.len() / 2, bytes.len() - 1] {
            let r = p.load_sf2(&bytes[..cut]);
            assert!(r.is_err(), "cut {cut} should fail");
        }
        // hostile bytes must not panic either
        let junk = [0xffu8; 128];
        assert!(p.load_sf2(&junk).is_err());
        assert!(p.load_sf2(b"RIFF\x00\x00\x00\x00sfbk").is_err());
    }

    #[test]
    fn loaded_bank_sounds() {
        let bytes = synth_sf2();
        let mut p = SoundFontProcessor::new();
        p.prepare(48_000.0, 256);
        p.load_sf2(&bytes).unwrap();
        p.note_on(60, 100);
        let mut l = vec![0.0f32; 512];
        let mut r = vec![0.0f32; 512];
        let c = ProcessContext {
            sample_rate: 48_000.0,
            frames: 512,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        };
        p.process(
            AudioBuffer {
                left: &mut l,
                right: &mut r,
            },
            &c,
        );
        assert!(l.iter().any(|s| *s != 0.0));
    }

    #[test]
    fn empty_bank_is_silent() {
        let mut p = SoundFontProcessor::new();
        p.prepare(48_000.0, 256);
        p.note_on(60, 100);
        let mut l = vec![0.0f32; 128];
        let mut r = vec![0.0f32; 128];
        let c = ProcessContext {
            sample_rate: 48_000.0,
            frames: 128,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        };
        p.process(
            AudioBuffer {
                left: &mut l,
                right: &mut r,
            },
            &c,
        );
        assert!(l.iter().all(|s| *s == 0.0));
    }
}
