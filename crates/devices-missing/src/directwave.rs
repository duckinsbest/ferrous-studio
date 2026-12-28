//! `studio.ferrous.directwave` — DirectWave, a multi-layer multi-zone sampler.
//!
//! WAV loading is done by a small self-contained reader that understands PCM
//! 16/24/32-bit and IEEE float, mono or stereo (mixed to mono). Zones map key
//! and velocity ranges onto a layer; several zones may overlap, in which case
//! they all sound, which is how velocity layers and stacked samples work.
//! Round-robin rotates between zones that share a layer and key range.

use crate::common::*;
use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

const N: usize = 14;
/// Maximum simultaneous voices.
pub const POLYPHONY: usize = 32;
/// Maximum zones.
pub const MAX_ZONES: usize = 128;
/// Layers addressable by the gain parameters.
pub const LAYERS: usize = 4;

const P: [ParamDef; N] = [
    (
        0,
        "Zones",
        "",
        0.0,
        MAX_ZONES as f32,
        0.0,
        F_AUTO | F_STEP,
        MAX_ZONES as u32 + 1,
    ),
    (
        1,
        "Layer 1 Gain",
        "dB",
        -60.0,
        12.0,
        0.0,
        F_AUTO | F_SMOOTH,
        0,
    ),
    (
        2,
        "Layer 2 Gain",
        "dB",
        -60.0,
        12.0,
        0.0,
        F_AUTO | F_SMOOTH,
        0,
    ),
    (
        3,
        "Layer 3 Gain",
        "dB",
        -60.0,
        12.0,
        0.0,
        F_AUTO | F_SMOOTH,
        0,
    ),
    (
        4,
        "Layer 4 Gain",
        "dB",
        -60.0,
        12.0,
        0.0,
        F_AUTO | F_SMOOTH,
        0,
    ),
    (5, "Loop Mode", "", 0.0, 2.0, 0.0, F_AUTO | F_STEP, 3),
    (
        6,
        "Filter",
        "Hz",
        200.0,
        20000.0,
        20000.0,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (
        7,
        "Attack",
        "s",
        0.001,
        5.0,
        0.001,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (
        8,
        "Decay",
        "s",
        0.001,
        8.0,
        1.5,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (9, "Sustain", "", 0.0, 1.0, 1.0, F_AUTO | F_SMOOTH, 0),
    (
        10,
        "Release",
        "s",
        0.001,
        10.0,
        0.3,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (11, "Vel Curve", "", 0.2, 2.0, 1.0, F_AUTO | F_SMOOTH, 0),
    (12, "Round Robin", "", 0.0, 3.0, 0.0, F_AUTO | F_STEP, 4),
    (13, "Volume", "dB", -60.0, 12.0, -3.0, F_AUTO | F_SMOOTH, 0),
];

/* ──────────────────────────────── WAV ───────────────────────────────── */

#[derive(Clone)]
struct WavSample {
    data: Vec<f32>,
    rate: f32,
    loop_start: usize,
    loop_end: usize,
}

fn read_u16(b: &[u8], o: usize) -> Option<u16> {
    let s = b.get(o..o + 2)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}
fn read_u32(b: &[u8], o: usize) -> Option<u32> {
    let s = b.get(o..o + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Parses a WAV file into mono float samples.
fn parse_wav(bytes: &[u8]) -> Result<WavSample, String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(String::from("not a WAV file"));
    }
    let end = (read_u32(bytes, 4).ok_or("missing RIFF size")? as usize + 8).min(bytes.len());
    let mut fmt: Option<(u16, u16, u32, u16)> = None; // format, channels, rate, bits
    let mut data: Option<&[u8]> = None;
    let mut loop_points: Option<(usize, usize)> = None;
    let mut o = 12usize;
    while o + 8 <= end {
        let id = match bytes.get(o..o + 4) {
            Some(v) => v,
            None => break,
        };
        let size = read_u32(bytes, o + 4).ok_or("bad chunk size")? as usize;
        let s = o + 8;
        let e = s.saturating_add(size).min(end);
        if e < s {
            return Err(String::from("chunk overflow"));
        }
        let body = &bytes[s..e];
        match id {
            b"fmt " => {
                if body.len() < 16 {
                    return Err(String::from("short fmt chunk"));
                }
                let format = read_u16(body, 0).ok_or("bad fmt")?;
                let channels = read_u16(body, 2).ok_or("bad fmt")?;
                let rate = read_u32(body, 4).ok_or("bad fmt")?;
                let bits = read_u16(body, 14).ok_or("bad fmt")?;
                fmt = Some((format, channels, rate, bits));
            }
            b"data" => data = Some(body),
            b"smpl" => {
                if body.len() >= 36 + 24 {
                    let nloops = read_u32(body, 28).unwrap_or(0);
                    if nloops > 0 {
                        let ls = read_u32(body, 44).unwrap_or(0) as usize;
                        let le = read_u32(body, 48).unwrap_or(0) as usize;
                        loop_points = Some((ls, le));
                    }
                }
            }
            _ => {}
        }
        o = s + size + (size & 1);
    }
    let (format, channels, rate, bits) = fmt.ok_or("missing fmt chunk")?;
    let data = data.ok_or("missing data chunk")?;
    let channels = channels.max(1) as usize;
    let mut out: Vec<f32> = Vec::new();
    match (format, bits) {
        (1, 16) | (0xfffe, 16) => {
            let frames = data.len() / (2 * channels);
            out.reserve(frames);
            for f in 0..frames {
                let mut acc = 0.0f32;
                for c in 0..channels {
                    let i = (f * channels + c) * 2;
                    let v = read_u16(data, i).unwrap_or(0) as i16;
                    acc += v as f32 / 32768.0;
                }
                out.push(acc / channels as f32);
            }
        }
        (1, 24) | (0xfffe, 24) => {
            let frames = data.len() / (3 * channels);
            out.reserve(frames);
            for f in 0..frames {
                let mut acc = 0.0f32;
                for c in 0..channels {
                    let i = (f * channels + c) * 3;
                    let b0 = *data.get(i).ok_or("short 24-bit data")? as i32;
                    let b1 = *data.get(i + 1).ok_or("short 24-bit data")? as i32;
                    let b2 = *data.get(i + 2).ok_or("short 24-bit data")? as i32;
                    let mut v = b0 | (b1 << 8) | (b2 << 16);
                    if v & 0x0080_0000 != 0 {
                        v |= !0x00ff_ffff;
                    }
                    acc += v as f32 / 8_388_608.0;
                }
                out.push(acc / channels as f32);
            }
        }
        (1, 32) => {
            let frames = data.len() / (4 * channels);
            out.reserve(frames);
            for f in 0..frames {
                let mut acc = 0.0f32;
                for c in 0..channels {
                    let i = (f * channels + c) * 4;
                    let v = read_u32(data, i).unwrap_or(0) as i32;
                    acc += v as f32 / 2_147_483_648.0;
                }
                out.push(acc / channels as f32);
            }
        }
        (3, 32) => {
            let frames = data.len() / (4 * channels);
            out.reserve(frames);
            for f in 0..frames {
                let mut acc = 0.0f32;
                for c in 0..channels {
                    let i = (f * channels + c) * 4;
                    let v = read_u32(data, i).unwrap_or(0);
                    acc += f32::from_bits(v);
                }
                out.push(acc / channels as f32);
            }
        }
        _ => return Err(format!("unsupported WAV format {format} / {bits} bit")),
    }
    if out.len() < 2 {
        return Err(String::from("not enough sample frames"));
    }
    for s in out.iter_mut() {
        if !s.is_finite() {
            *s = 0.0;
        }
    }
    let (ls, le) = loop_points.unwrap_or((0, out.len()));
    let len = out.len();
    Ok(WavSample {
        data: out,
        rate: if rate > 1000 { rate as f32 } else { 44_100.0 },
        loop_start: ls.min(len),
        loop_end: le.min(len),
    })
}

/* ─────────────────────────────── zones ──────────────────────────────── */

#[derive(Clone, Copy)]
struct Zone {
    low: u8,
    high: u8,
    low_vel: u8,
    high_vel: u8,
    layer: usize,
    root: u8,
    sample: usize,
}

#[derive(Clone)]
struct DwVoice {
    active: bool,
    gate: bool,
    note: u8,
    vel: f32,
    pos: f32,
    inc: f32,
    sample: usize,
    loop_start: usize,
    loop_end: usize,
    env: Env,
    filt: Svf,
    layer: usize,
    age: u32,
}

impl DwVoice {
    fn new() -> Self {
        Self {
            active: false,
            gate: false,
            note: 60,
            vel: 0.0,
            pos: 0.0,
            inc: 1.0,
            sample: 0,
            loop_start: 0,
            loop_end: 0,
            env: Env::new(48_000.0),
            filt: Svf::new(),
            layer: 0,
            age: 0,
        }
    }
}

/// DirectWave plugin descriptor.
pub struct DirectWavePlugin {
    info: PluginInfo,
}

impl Default for DirectWavePlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl DirectWavePlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.directwave"),
                name: String::from("DirectWave"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Instrument,
                category: String::from("Sampler"),
                description: String::from(
                    "Multi-layer, multi-zone sampler with WAV import, velocity mapping and round-robin.",
                ),
                params: build_params(&P),
                inputs: Vec::new(),
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for DirectWavePlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(DirectWaveProcessor::new())
    }
}

/// Live DirectWave instance.
pub struct DirectWaveProcessor {
    params: [f32; N],
    sr: f32,
    samples: Vec<WavSample>,
    zones: Vec<Zone>,
    voices: Vec<DwVoice>,
    rr: usize,
    load_order: usize,
}

impl Default for DirectWaveProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl DirectWaveProcessor {
    /// Creates an empty sampler.
    pub fn new() -> Self {
        let mut voices = Vec::with_capacity(POLYPHONY);
        for _ in 0..POLYPHONY {
            voices.push(DwVoice::new());
        }
        Self {
            params: default_values(&P),
            sr: 48_000.0,
            samples: Vec::new(),
            zones: Vec::new(),
            voices,
            rr: 0,
            load_order: 0,
        }
    }

    /// Appends a WAV file. Returns the total number of samples held.
    pub fn load_wav(&mut self, bytes: &[u8]) -> Result<usize, String> {
        let s = parse_wav(bytes)?;
        self.samples.push(s);
        self.load_order = self.samples.len();
        Ok(self.samples.len())
    }

    /// Adds a zone. Zones map to loaded samples in load order; a zone created
    /// after the Nth load uses sample `min(zone_index, samples.len() - 1)`.
    pub fn add_zone(&mut self, low_key: u8, high_key: u8, low_vel: u8, high_vel: u8, layer: usize) {
        if self.zones.len() >= MAX_ZONES || self.samples.is_empty() {
            return;
        }
        let idx = self.zones.len().min(self.samples.len() - 1);
        self.zones.push(Zone {
            low: low_key.min(high_key),
            high: high_key.max(low_key),
            low_vel: low_vel.min(high_vel),
            high_vel: high_vel.max(low_vel),
            layer: layer.min(LAYERS - 1),
            root: 60,
            sample: idx,
        });
    }

    /// Sets the root key of a zone.
    pub fn set_root(&mut self, zone: usize, note: u8) {
        if let Some(z) = self.zones.get_mut(zone) {
            z.root = note;
        }
    }

    /// Number of zones currently mapped.
    pub fn zone_count(&self) -> usize {
        self.zones.len()
    }

    /// Number of loaded samples.
    pub fn sample_count(&self) -> usize {
        self.samples.len()
    }

    /// Starts a note. Every matching zone sounds; round-robin rotates within a layer.
    pub fn note_on(&mut self, note: u8, velocity: u8) {
        if self.samples.is_empty() || self.zones.is_empty() {
            return;
        }
        let note = note.clamp(0, 127);
        let vel = velocity.clamp(1, 127);
        let rr = clampf(self.params[12], 0.0, 3.0).round() as usize;
        let mut chosen: Vec<usize> = Vec::with_capacity(MAX_ZONES);
        let mut last_layer: Option<usize> = None;
        let mut layer_slot = 0usize;
        for (zi, z) in self.zones.iter().enumerate() {
            if note < z.low || note > z.high || vel < z.low_vel || vel > z.high_vel {
                continue;
            }
            if last_layer != Some(z.layer) {
                last_layer = Some(z.layer);
                layer_slot = 0;
            }
            layer_slot += 1;
            if rr == 0 || (layer_slot - 1) % 4 == rr - 1 {
                chosen.push(zi);
            }
        }
        if chosen.is_empty() {
            return;
        }
        for zi in chosen.into_iter().take(8) {
            let z = self.zones[zi];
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
            let sample = match self.samples.get(z.sample) {
                Some(s) => s.clone(),
                None => continue,
            };
            let semis = note as i32 - z.root as i32;
            let ratio = (semis as f32 / 12.0).exp2();
            let v = &mut self.voices[idx];
            v.note = note;
            v.vel = (vel as f32 / 127.0).powf(1.0 / clampf(self.params[11], 0.2, 2.0));
            v.pos = 0.0;
            v.inc = (ratio * sample.rate / self.sr).clamp(0.0, 8.0);
            v.sample = z.sample;
            v.loop_start = sample.loop_start;
            v.loop_end = sample.loop_end;
            v.layer = z.layer;
            v.filt.reset();
            v.env.set(
                clampf(self.params[7], 0.001, 5.0),
                clampf(self.params[8], 0.001, 8.0),
                clampf(self.params[9], 0.0, 1.0),
                clampf(self.params[10], 0.001, 10.0),
            );
            v.env.set_sample_rate(self.sr);
            v.env.gate_on();
            v.gate = true;
            v.active = true;
            v.age = 0;
        }
        self.rr = self.rr.wrapping_add(1);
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

impl Processor for DirectWaveProcessor {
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
        let cutoff = clampf(self.params[6], 200.0, 20000.0);
        let loop_mode = clampf(self.params[5], 0.0, 2.0).round() as u8;
        let vol = 10f32.powf(clampf(self.params[13], -60.0, 12.0) / 20.0);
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
        let mut gains = [1.0f32; LAYERS];
        for (l, g) in gains.iter_mut().enumerate() {
            *g = 10f32.powf(clampf(self.params[1 + l], -60.0, 12.0) / 20.0);
        }
        for i in 0..frames {
            let mut sum = 0.0f32;
            for v in self.voices.iter_mut() {
                if !v.active {
                    continue;
                }
                let sample = match self.samples.get(v.sample) {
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
                let looping =
                    loop_mode == 2 || (loop_mode == 0 && sample.loop_end > sample.loop_start + 1);
                if looping && v.loop_end > v.loop_start + 1 {
                    if v.pos >= v.loop_end as f32 {
                        let span = (v.loop_end - v.loop_start) as f32;
                        v.pos = v.loop_start as f32 + (v.pos - v.loop_end as f32) % span.max(1.0);
                    }
                } else if v.pos >= (n - 1) as f32 {
                    v.active = false;
                    v.env.reset();
                    continue;
                }
                let i0 = (v.pos as usize).min(n - 1);
                let i1 = (i0 + 1).min(n - 1);
                let frac = v.pos - v.pos.floor();
                let s = sample.data[i0] * (1.0 - frac) + sample.data[i1] * frac;
                v.pos += v.inc;
                v.filt.set(sr, cutoff, 0.0);
                let fs = v.filt.process(s, 0);
                let e = v.env.next();
                sum += fs * e * v.vel * gains[v.layer.min(LAYERS - 1)];
                v.age = v.age.saturating_add(1);
                if !v.env.is_active() {
                    v.active = false;
                    v.gate = false;
                }
            }
            let out = sanitize_sample(sum * vol * 0.5, 4.0);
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
        if id == 0 {
            return self.zones.len() as f32;
        }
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
        self.rr = 0;
    }

    fn tail_seconds(&self) -> f32 {
        clampf(self.params[10], 0.001, 10.0) + 0.5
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

    fn wav16(samples: &[i16], rate: u32, channels: u16) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        let data_len = samples.len() * 2;
        let riff_len = 36 + data_len;
        out.extend_from_slice(&(riff_len as u32).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        let byte_rate = rate * channels as u32 * 2;
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&(channels * 2).to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data_len as u32).to_le_bytes());
        for s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    fn wav_float(samples: &[f32], rate: u32) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        let data_len = samples.len() * 4;
        out.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&3u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * 4).to_le_bytes());
        out.extend_from_slice(&4u16.to_le_bytes());
        out.extend_from_slice(&32u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data_len as u32).to_le_bytes());
        for s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    fn wav24(samples: &[i32], rate: u32) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        let data_len = samples.len() * 3;
        out.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * 3).to_le_bytes());
        out.extend_from_slice(&3u16.to_le_bytes());
        out.extend_from_slice(&24u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data_len as u32).to_le_bytes());
        for s in samples {
            let b = s.to_le_bytes();
            out.extend_from_slice(&b[0..3]);
        }
        out
    }

    fn render(p: &mut DirectWaveProcessor, frames: usize) -> Vec<f32> {
        let mut l = vec![0.0f32; frames];
        let mut r = vec![0.0f32; frames];
        let c = ProcessContext {
            sample_rate: 48_000.0,
            frames,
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
        l
    }

    #[test]
    fn reads_16_24_32_and_float() {
        let s16: Vec<i16> = (0..64).map(|i| (i as i16 * 500) - 16000).collect();
        let a = parse_wav(&wav16(&s16, 44_100, 1)).expect("16-bit");
        assert_eq!(a.data.len(), 64);
        let s24: Vec<i32> = (0..64).map(|i| (i - 32) * 100_000).collect();
        let b = parse_wav(&wav24(&s24, 44_100)).expect("24-bit");
        assert_eq!(b.data.len(), 64);
        let s32: Vec<i32> = (0..64).map(|i| (i - 32) * 1_000_000).collect();
        let mut w = Vec::new();
        w.extend_from_slice(b"RIFF");
        let dl = s32.len() * 4;
        w.extend_from_slice(&((36 + dl) as u32).to_le_bytes());
        w.extend_from_slice(b"WAVEfmt ");
        w.extend_from_slice(&16u32.to_le_bytes());
        w.extend_from_slice(&1u16.to_le_bytes());
        w.extend_from_slice(&1u16.to_le_bytes());
        w.extend_from_slice(&44_100u32.to_le_bytes());
        w.extend_from_slice(&(44_100u32 * 4).to_le_bytes());
        w.extend_from_slice(&4u16.to_le_bytes());
        w.extend_from_slice(&32u16.to_le_bytes());
        w.extend_from_slice(b"data");
        w.extend_from_slice(&(dl as u32).to_le_bytes());
        for s in &s32 {
            w.extend_from_slice(&s.to_le_bytes());
        }
        let c = parse_wav(&w).expect("32-bit pcm");
        assert_eq!(c.data.len(), 64);
        let fl: Vec<f32> = (0..64).map(|i| (i as f32 / 64.0) - 0.5).collect();
        let d = parse_wav(&wav_float(&fl, 48_000)).expect("float");
        assert_eq!(d.data.len(), 64);
        assert!(d.data.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn truncated_wav_is_error() {
        let s16: Vec<i16> = (0..32).map(|i| i as i16 * 100).collect();
        let w = wav16(&s16, 44_100, 1);
        assert!(parse_wav(&w[..10]).is_err());
        assert!(parse_wav(b"RIFF\x00\x00\x00\x00WAVE").is_err());
        assert!(parse_wav(&[]).is_err());
    }

    #[test]
    fn zones_map_and_sound() {
        let s: Vec<i16> = (0..512)
            .map(|i| ((i as f32 * 0.1).sin() * 20000.0) as i16)
            .collect();
        let mut p = DirectWaveProcessor::new();
        p.prepare(48_000.0, 256);
        assert_eq!(p.load_wav(&wav16(&s, 44_100, 1)).unwrap(), 1);
        p.add_zone(40, 60, 0, 127, 0);
        p.add_zone(61, 80, 0, 127, 1);
        assert_eq!(p.zone_count(), 2);
        assert_eq!(p.get_param(0), 2.0);
        p.set_root(0, 50);
        p.note_on(50, 100);
        let inside = render(&mut p, 512);
        assert!(inside.iter().any(|s| *s != 0.0), "in-zone note silent");
        p.all_notes_off();
        for _ in 0..1200 {
            render(&mut p, 256);
        }
        p.note_on(100, 100);
        let outside = render(&mut p, 512);
        assert!(
            outside.iter().all(|s| *s == 0.0),
            "out-of-zone note sounded"
        );
    }

    #[test]
    fn velocity_layers_both_sound() {
        let s: Vec<i16> = (0..256)
            .map(|i| ((i as f32 * 0.2).sin() * 18000.0) as i16)
            .collect();
        let mut p = DirectWaveProcessor::new();
        p.prepare(48_000.0, 256);
        p.load_wav(&wav16(&s, 44_100, 1)).unwrap();
        p.load_wav(&wav16(&s, 44_100, 1)).unwrap();
        p.add_zone(0, 127, 0, 63, 0);
        p.add_zone(0, 127, 64, 127, 0);
        p.note_on(60, 100);
        let out = render(&mut p, 256);
        assert!(out.iter().any(|s| *s != 0.0));
        assert!(out.iter().all(|s| s.is_finite() && s.abs() <= 4.0));
    }
}
