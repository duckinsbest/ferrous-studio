<div align="center">

<img src="docs/banner.jpg" alt="Ferrous Studio" width="100%">

<br>

**A digital audio workstation written entirely in Rust.**

No C++. No Electron. No license server. No subscription.

[![CI](https://github.com/duckinsbest/ferrous-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/duckinsbest/ferrous-studio/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-2b1d3d.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.80%2B-b7410e.svg)](https://www.rust-lang.org)
[![Tests](https://img.shields.io/badge/tests-890%20passing-4a6fa5.svg)](#testing)
[![Devices](https://img.shields.io/badge/native%20devices-87-5b8fd6.svg)](#the-device-catalogue)
[![Binary](https://img.shields.io/badge/binary-19%20MB-c8862f.svg)](#size)

</div>

---

## The interface

<table>
<tr>
<td width="50%"><img src="docs/studio-piano.png" alt="Piano roll"><br><sub><b>Piano roll</b> — draw, drag, resize, zoom, velocity as opacity</sub></td>
<td width="50%"><img src="docs/studio-mixer.png" alt="Mixer"><br><sub><b>Mixer</b> — 16 inserts, two aux buses, live meters, effect chains</sub></td>
</tr>
<tr>
<td><img src="docs/studio-steps.png" alt="Step sequencer"><br><sub><b>Step sequencer</b> — 64 cells, vertical drag sets velocity</sub></td>
<td><img src="docs/studio-playlist.png" alt="Playlist"><br><sub><b>Playlist</b> — clip arrangement, loop region, playhead</sub></td>
</tr>
</table>

---

## Why this exists

Most DAWs treat the audio thread as a place where it is acceptable to wait.
A mutex held a millisecond too long, a `malloc` in a callback, and the buffer
underruns. Ferrous Studio is built around three rules that make that impossible.

<table>
<tr><th align="left">Rule</th><th align="left">What it means</th></tr>
<tr><td><b>The callback never blocks</b></td><td>The UI mutates a <code>Song</code> behind a mutex; the audio thread does <code>try_lock()</code> and renders from its own <code>Arc&lt;Song&gt;</code> snapshot. If the lock is contended it keeps playing the previous snapshot instead of glitching.</td></tr>
<tr><td><b>No allocation in the audio path</b></td><td>Every voice, buffer and effect state is preallocated at construction. <code>process()</code> touches no allocator, no lock, and cannot panic.</td></tr>
<tr><td><b>Beats, not samples</b></td><td>Notes live in beats. Tempo and swing change for free, with no resampling of the project.</td></tr>
</table>

---

## Quick start

```bash
git clone https://github.com/duckinsbest/ferrous-studio
cd ferrous-studio
cargo build --release -p fs-app
./target/release/ferrous-studio
```

Linux needs the ALSA and X11 headers:

```bash
sudo apt install libasound2-dev libxkbcommon-dev libgl1-mesa-dev
```

Render the demo song to a file, no GUI required:

```bash
cargo run --release -p fs-engine --example render_demo -- out.wav 8
```

---

## The device catalogue

**87 native devices**, every one written in this repository. No samples are
bundled, no binaries are wrapped, no code is borrowed.

<details open>
<summary><b>Instruments — 22</b></summary>

| Device | Technique |
|---|---|
| Triple Osc | three oscillators, unison, polyBLEP anti-aliasing |
| Ferrous FM | four-operator FM with a 4×4 modulation matrix |
| Additive | 64-partial additive with spectral morphing |
| String | Karplus-Strong with fractional delay |
| Analog | two-oscillator subtractive, ladder filter, sub, LFO |
| Kepler / Kepler Exo | vintage analog emulation, drift, ring mod, mod matrix |
| Physical Drums | modal membrane and plate synthesis |
| Autogun | procedural generator, 2³² deterministic presets |
| BeepMap | image column → spectrum additive synth |
| Wave Traveller | eight-table morphing wavetable |
| Groove Box | 16-step × 8-track sequencer instrument |
| DrumSynth | eight fully synthesised pads |
| Sampler | 32-voice, forward and ping-pong loops |
| Slicer | transient detection, slice mapping |
| Granular | 128-grain granular playback |
| DirectWave | multi-layer, multi-zone mapping |
| SoundFont Player | real `.sf2` parser, RIFF and generator chunks |
| BooBass | plucked bass with body resonance |
| FL Keys | three-partial piano with hammer transient |
| FLEX | 32 procedural presets, no external files |
| Speech | formant synthesis from typed text |
| Wave Traveller | scratch-spline sample manipulation |

</details>

<details>
<summary><b>Effects — 52</b></summary>

| Category | Devices |
|---|---|
| **Dynamics** | Compressor · Limiter · Multiband · OTT · Gate · Pressure · Emphasis · Soft Clipper · Transient Processor · Transmitter |
| **Time** | Delay · Glitch · Pitch · Grain FX · Transporter · Delay Bank · Multiband Delay · Frequency Shifter |
| **Modulation** | Chorus · Flanger · Phaser · Tremolo · Auto Pan · Vintage Chorus · Vintage Phaser · Hyper Chorus · Flangus |
| **Space** | Reverb · Convolver · Stereo · Widener · Room · Spreader |
| **Distortion** | Overdrive · Distortion · WaveShaper · Cabinet · Bitcrush · Saturate |
| **EQ / Filter** | Parametric EQ · Filter · Love Philter · 3-Band EQ · EQUO · Emphasizer · Low Lifter |
| **Vocal** | Vocoder · Pitch Shift · Auto Tune · Formant · De-esser · PitchHiker |
| **Performance** | Effector · Scratcher · Trance Gate |
| **Rack** | Rack · Send · Splitter · Matrix |

</details>

<details>
<summary><b>Utilities and analysis — 13</b></summary>

| Device | Role |
|---|---|
| Gain · Meter · Scope | trim, LUFS and correlation, triggered capture |
| Peak Controller · Envelope Controller · Formula | modulation sources, expression evaluator |
| Rack · Send · Splitter · Matrix | modular routing, LR4 band split, 8×8 matrix |
| X-Y-Z Controller · Control Surface | performance modulation |
| Notebook · HTML NoteBook · Automation Clip | song metadata, reusable automation |
| Recorder · Looper | capture and live looping |
| Stem Separator · Stem Player | DSP source separation |
| Spectrum · Loudness Meter · Spectroman · Wave Candy | analysis |
| Big Clock · Video Player · ZGE Visualizer | timecode, video sync, scene generation |
| VFX suite | colour map, key map, keyboard split, level scale, script VM, sequencer |

</details>

---

## Benchmarks

Measured on this machine, not estimated. Reproduce with the commands shown.

**Offline render** — 60 seconds of audio in 1.93 s:

```
$ cargo run --release -p fs-engine --example render_demo -- out.wav 60
frames  5760000 (2 ch, 48000 Hz)
wall    1.93s          →  31× realtime
rss     49 MB
```

**SIMD kernels** — `cargo run --release -p fs-simd --bin fs-simd-bench`:

```
geomean 1.89× over the scalar reference
peak    14.25×  (peak@256)
worst    0.78×  (scale_into@256 — already at L1 bandwidth)
```

The harness prints the slow rows too. `peak` and `rms` win biggest because the
scalar form carries a data-dependent branch and a serial accumulator.

**Tensor matmul** — `cargo run --release -p fs-tensor --example bench`:

```
512³   47 GFLOPS single-threaded   (AVX2+FMA, 3–4× the portable kernel)
256³  104 GFLOPS                    (L2-resident)
```

<a id="size"></a>
**Size** — the whole studio:

```
19 MB    release binary
15 MB    stripped
 6       shared libraries
```

For comparison, an Electron application of this scope starts around 150 MB.

---

## Architecture

```
crates/
├── model          song, patterns, notes, mixer, automation
├── plugin-api     the extension contract — stable, versioned, no unsafe
├── plugin-host    bridges the registry into the engine
├── catalog        registers all 87 devices into one registry
├── dsp            oscillators, envelopes, filters, drums
├── simd           AVX2 / SSE4.1 / NEON kernels, runtime dispatched
├── engine         cpal output, voice pools, sequencer, mixer, WAV export
├── format         WAV / MIDI / FLP readers and writers
├── tensor         N-dimensional tensors, convolution, attention
├── demucs         HTDemucs architecture and safetensors loader
├── stems          classical DSP source separation
├── vst3           pure-Rust VST3 host, COM ABI implemented by hand
├── editor         audio editor, WSOLA time-stretch, pitch detection
├── visual         FFT, spectrum, LUFS loudness, scope
├── rack           modular patch container
├── devices-*      instruments
├── effects-*      effects by category
├── utility        meters, controllers, formula evaluator
├── vfx            MIDI routing and scripting utilities
└── app            egui interface
```

---

## Writing a plugin

A plugin is a struct implementing `fs_plugin_api::Plugin`. The ABI is pure Rust
with no `unsafe` in the contract crate, so an extension cannot corrupt the host.

```rust
use fs_plugin_api::*;

struct MyGain { info: PluginInfo }

impl Plugin for MyGain {
    fn info(&self) -> &PluginInfo { &self.info }
    fn create(&self) -> Box<dyn Processor> { Box::new(MyGainProc { g: 1.0 }) }
}

struct MyGainProc { g: f32 }

impl Processor for MyGainProc {
    fn prepare(&mut self, _sr: f32, _max: usize) {}

    fn process(&mut self, mut buf: AudioBuffer<'_>, _ctx: &ProcessContext) {
        for s in buf.left.iter_mut() { *s *= self.g; }
    }

    fn set_param(&mut self, id: u32, v: f32) { if id == 0 { self.g = v; } }
    fn get_param(&self, _id: u32) -> f32 { self.g }
}
```

Register it from your crate's `register_all(&mut Registry)`. The full contract
is documented in [`crates/plugin-api`](crates/plugin-api/src/lib.rs); real
examples live in [`crates/devices-synth`](crates/devices-synth/src).

---

## Testing

```bash
cargo test --workspace
```

**890 tests**, all passing. Every device carries the same non-negotiable set:

- finite output across 48 000 samples
- bounded amplitude at maximum drive
- every parameter, at both its minimum and maximum, produces finite output
- silence when idle, no panic on any path
- one behavioural assertion specific to the algorithm — impulse timing, harmonic
  content, filter rejection, pitch accuracy, slice count, loudness calibration

Parsers are fuzzed with corrupted input and must return `Err`, never panic.
The VST3 host asserts `size_of` and field offsets against the published ABI.

---

## Comparison

Being straight about where this stands against a mature commercial DAW.

| | FL Studio 2026.2.3 | Ferrous Studio |
|---|---|---|
| Language | Delphi + C++ | 100% Rust |
| Platforms | Windows, macOS | Linux, Windows, macOS |
| Price | $99 – $499 | free |
| Native devices | 121 | 87 |
| VST3 hosting | full | ABI implemented, no live plugin verified yet |
| Stem separation | neural, 4/6 stems | classical DSP, 4 stems |
| Maturity | 20+ years, millions of hours | 890 tests, months |
| Audio thread | can block on a lock | never blocks |
| Undo | limited | full snapshot history |
| Automation | clip-bound | lanes with bezier tension |
| Plugin ABI | proprietary | documented, versioned |

**Where FL wins, clearly:** device count, two decades of ear-tuned presets, a
polished interface, VST ecosystem, and battle-tested stability.

**Where this wins:** the audio architecture, Linux support, price, and the fact
that you can read and change every line of the DSP.

---

## Roadmap

- [x] project model, sequencer, mixer, WAV export
- [x] plugin ABI, 87 native devices
- [x] WAV / MIDI / FLP parsing
- [x] egui interface
- [x] SIMD kernels, tensor library
- [x] VST3 COM ABI
- [ ] live VST3 plugin verification
- [ ] plugin process isolation
- [ ] HTDemucs weight loading and numerical parity
- [ ] MIDI controller scripting, gamepad input
- [ ] recording, stem export

---

## Contributing

Issues and pull requests welcome. Before opening a PR:

```bash
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the audio-thread rules and the tests
every device must carry.

## License

MIT. See [LICENSE](LICENSE).
