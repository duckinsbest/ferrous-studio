<div align="center">

# Ferrous Studio

**A digital audio workstation written entirely in Rust.**

No C++. No Electron. No license server. No subscription.

[![ci](https://github.com/duckinsbest/ferrous-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/duckinsbest/ferrous-studio/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![rust](https://img.shields.io/badge/rust-1.80%2B-orange.svg)](https://www.rust-lang.org)

</div>

---

## What this is

A from-scratch DAW: channel rack, piano roll, step sequencer, mixer with insert
effects, arrangement playlist, automation lanes, and a plugin system that anyone
can extend.

Every DSP algorithm is implemented in this repository. Nothing is wrapped, nothing
is borrowed from a commercial binary.

## Why another DAW

| | typical DAW | Ferrous Studio |
|---|---|---|
| audio thread | one thread renders every track | lock-free hand-off, render banks never block the UI |
| plugin crash | takes the session with it | host isolation (roadmap) |
| undo | shallow, sometimes global | snapshot history per edit, full redo |
| platform | Windows + macOS | Linux first, cross-platform |
| license | dongle / subscription | MIT |
| plugin ABI | proprietary | documented, versioned, `extern "C"` |
| automation | clip-bound | lanes with bezier tension, any parameter |

## The plugin catalogue

64 native devices, all written here, all tested.

<details>
<summary><b>Instruments</b></summary>

| device | technique |
|---|---|
| Triple Osc | 3 oscillators, unison, polyBLEP |
| Ferrous FM | 4-operator FM with a 4×4 modulation matrix |
| Additive | 64-partial additive with spectral morphing |
| String | Karplus-Strong with fractional delay |
| Analog | 2-osc subtractive, ladder filter, sub, LFO |
| Physical Drums | modal membrane + plate synthesis |
| Autogun | procedural generator, 2³² deterministic presets |
| BeepMap | image → spectrum additive synth |
| Wave Traveller | 8-table morphing wavetable |
| Groove Box | 16-step × 8-track sequencer instrument |
| DrumSynth | 8 fully synthesized pads |
| Sampler | 32-voice, loops, ping-pong |
| Slicer | transient detection, slice mapping |
| Granular | 128-grain granular playback |

</details>

<details>
<summary><b>Effects</b></summary>

| category | devices |
|---|---|
| Dynamics | Compressor, Limiter, Multiband, OTT, Gate |
| Time | Delay, Glitch, Pitch, Grain FX |
| Modulation | Chorus, Flanger, Phaser, Tremolo, Auto Pan |
| Space | Reverb, Convolver, Stereo, Widener, Room |
| Distortion | Overdrive, Distortion, WaveShaper, Cabinet, Bitcrush, Saturate |
| EQ / Filter | Parametric EQ, Filter, Love Philter, 3-Band EQ |
| Vocal | Vocoder, Pitch Shift, Auto Tune, Formant, De-esser |
| Performance | Effector, Scratcher, Trance Gate |
| Utility | Gain, Meter, Scope, Peak Controller, Envelope Controller, Formula, Rack, Send, Splitter, Matrix, X-Y Controller, Notebook, Automation Clip, Recorder, Looper |
| Analysis | Spectrum, Loudness Meter, Scope |

</details>

## Architecture

```
crates/
├── model         project data: song, patterns, notes, mixer, automation
├── plugin-api    the extension contract — stable, versioned, no unsafe
├── plugin-host   bridges the registry into the engine
├── dsp           oscillators, envelopes, filters, drums, effects
├── engine        cpal output, voice pools, sequencer, mixer, WAV export
├── format        WAV / MIDI / FLP readers and writers
├── rack          modular patch container
├── editor        audio editor, WSOLA time-stretch, pitch detection
├── visual        FFT, spectrum, LUFS loudness, scope
├── perform       live performance effects
├── utility       meters, controllers, formula evaluator
├── vocal         vocoder, pitch, formant
├── devices-*     instruments
├── effects-*     effects by category
└── app           egui interface
```

### The three rules

1. **The audio callback never blocks.** The UI mutates a `Song` behind a mutex;
   the callback does `try_lock()` and renders from its own `Arc<Song>` snapshot.
   If the lock is contended it keeps playing the previous snapshot instead of
   glitching.
2. **No allocation in the audio path.** Every voice, buffer and effect state is
   preallocated at construction.
3. **Beats, not samples.** Notes live in beats, so tempo and swing change for
   free without resampling the project.

## Build

```bash
git clone https://github.com/duckinsbest/ferrous-studio
cd ferrous-studio
cargo build --release -p fs-app
./target/release/ferrous-studio
```

Linux dependencies:

```bash
sudo apt install libasound2-dev libxkbcommon-dev libgl1-mesa-dev
```

Render the demo song to a file without a GUI:

```bash
cargo run --release -p fs-engine --example render_demo -- out.wav 8
```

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

Register it in your crate's `register_all(&mut Registry)`. See
`crates/plugin-api/src/lib.rs` for the full contract and
`crates/devices-synth/` for real examples.

## Testing

```bash
cargo test --workspace
```

Every device carries tests for: finite output over 48 000 samples, bounded
amplitude, every parameter at both extremes, no panic, and a device-specific
behavioural assertion (impulse timing, harmonic content, filter rejection,
pitch accuracy, slice count, loudness calibration).

## Roadmap

- [x] project model, sequencer, mixer, WAV export
- [x] plugin ABI + 64 native devices
- [x] WAV / MIDI / FLP parsing
- [ ] egui interface
- [ ] VST3 hosting implemented directly against the COM ABI (no C++ SDK)
- [ ] plugin process isolation
- [ ] MIDI controller scripting
- [ ] recording, stem export
- [ ] SIMD mixer batching

## Contributing

Issues and pull requests welcome. Run `cargo fmt` and `cargo clippy -- -D warnings`
before opening a PR; CI enforces both.

## License

MIT. See [LICENSE](LICENSE).
