//! Ferrous Studio — controller and MIDI input.
//!
//! Four layers, each usable on its own:
//!
//! * [`midi`] — port enumeration, a connection wrapper around `midir`, and a
//!   parser for the MIDI wire format (running status, real-time bytes,
//!   malformed packets).
//! * [`script`] — a tiny compiled language that maps incoming MIDI to engine
//!   events without recompiling the host.
//! * [`gamepad`] — Linux joystick/evdev reading with no external crate.
//! * [`bindings`] — the saved mapping file tying script names and gamepad
//!   controls to actions.
//!
//! Nothing here panics on malformed input or missing hardware: enumeration
//! returns empty, opening returns an error, and parsing returns `None`.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod bindings;
pub mod gamepad;
pub mod midi;
pub mod script;

pub use bindings::Bindings;
pub use gamepad::{Gamepad, GamepadAction, GamepadBinding, GamepadState};
pub use midi::{MidiInput, MidiMessage, MidiOutput, MidiPort};
pub use script::{compile, Script, ScriptContext, ScriptError, ScriptEvent};

/// Re-export of the model crate so callers can build engine events without a
/// second dependency.
pub use fs_model as model;

#[cfg(test)]
mod tests {
    #[test]
    fn modules_link_together() {
        let script = super::compile("on note 0..127 { play 0 note velocity }").expect("compile");
        assert!(format!("{script:?}").contains("Script"));
        let _ = super::midi::list_ports();
        let _ = super::gamepad::list_gamepads();
        let _ = super::Bindings::default();
    }
}
