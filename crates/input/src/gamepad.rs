//! Controller input read straight from the kernel, no external crate.
//!
//! On Linux the module understands both the legacy joystick API
//! (`/dev/input/js*`) and evdev (`/dev/input/event*`). Elsewhere every entry
//! point compiles and reports "nothing attached" so callers need no `cfg`.

/// Snapshot of a gamepad's analogue axes and digital buttons.
#[derive(Debug, Clone, PartialEq)]
pub struct GamepadState {
    /// Eight axes normalised to `-1.0..=1.0`.
    pub axes: [f32; 8],
    /// Sixteen buttons, `true` while held.
    pub buttons: [bool; 16],
}

impl Default for GamepadState {
    fn default() -> Self {
        Self {
            axes: [0.0; 8],
            buttons: [false; 16],
        }
    }
}

impl GamepadState {
    /// A neutral state: all axes centred, all buttons released.
    pub fn new() -> Self {
        Self::default()
    }
}

/// Maps one physical control to an engine action.
///
/// Either an axis (with a dead zone) or a button may be set; the button wins
/// when both are present.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GamepadBinding {
    /// Axis index and dead zone in `0.0..=1.0`.
    pub axis: Option<(usize, f32)>,
    /// Button index.
    pub button: Option<usize>,
}

impl Default for GamepadBinding {
    fn default() -> Self {
        Self {
            axis: None,
            button: None,
        }
    }
}

/// An action a gamepad control can trigger.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GamepadAction {
    /// Transport play/stop toggle.
    PlayStop,
    /// Arm recording.
    Record,
    /// Move to the next pattern.
    NextPattern,
    /// Move to the previous pattern.
    PrevPattern,
    /// Tap tempo.
    TapTempo,
    /// Sweep a parameter with an analogue value.
    ParamSweep {
        /// Parameter index.
        index: usize,
        /// Normalised value.
        value: f32,
    },
}

/// Default action for a button index, used when a binding carries no name.
pub fn action_for_button(index: usize) -> GamepadAction {
    match index {
        0 => GamepadAction::PlayStop,
        1 => GamepadAction::Record,
        2 => GamepadAction::NextPattern,
        3 => GamepadAction::PrevPattern,
        4 => GamepadAction::TapTempo,
        other => GamepadAction::ParamSweep {
            index: other,
            value: 1.0,
        },
    }
}

/// Resolves a binding against a state snapshot.
///
/// Returns `None` when the button is released and every bound axis sits inside
/// its dead zone.
pub fn map_to_action(state: &GamepadState, binding: &GamepadBinding) -> Option<GamepadAction> {
    if let Some(button) = binding.button {
        if state.buttons.get(button).copied().unwrap_or(false) {
            return Some(action_for_button(button));
        }
    }

    if let Some((axis, deadzone)) = binding.axis {
        let value = state.axes.get(axis).copied().unwrap_or(0.0);
        if value.abs() > deadzone {
            return Some(GamepadAction::ParamSweep { index: axis, value });
        }
    }

    None
}

/// Every gamepad device path present on this machine.
///
/// Returns an empty vector when nothing is attached or the platform has no
/// joystick API.
pub fn list_gamepads() -> Vec<String> {
    imp::list_gamepads()
}

/// A live gamepad file handle.
pub use imp::Gamepad;

#[cfg(target_os = "linux")]
mod imp {
    use super::GamepadState;
    use std::fs::{File, OpenOptions};
    use std::io::Read;
    use std::os::unix::fs::{FileExt, OpenOptionsExt};
    use std::path::Path;

    // Linux <fcntl.h> O_NONBLOCK; std exposes no constant for it.
    const O_NONBLOCK: i32 = 0o4000;

    const JS_EVENT_SIZE: usize = 8;
    const EVDEV_EVENT_SIZE: usize = 24;

    /// Lists `/dev/input/js*` and `/dev/input/event*` nodes that exist.
    pub fn list_gamepads() -> Vec<String> {
        let mut found = Vec::new();
        for prefix in ["js", "event"] {
            for index in 0..64 {
                let path = format!("/dev/input/{prefix}{index}");
                if Path::new(&path).exists() {
                    found.push(path);
                }
            }
        }
        found
    }

    /// A gamepad read through a non-blocking file descriptor.
    pub struct Gamepad {
        file: File,
        state: GamepadState,
        evdev: bool,
        path: String,
    }

    impl Gamepad {
        /// Opens a joystick or evdev node.
        pub fn open(path: impl AsRef<Path>) -> anyhow::Result<Self> {
            let path_ref = path.as_ref();
            let file = OpenOptions::new()
                .read(true)
                .custom_flags(O_NONBLOCK)
                .open(path_ref)?;
            let name = path_ref
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_string();
            let evdev = !name.starts_with("js");
            Ok(Self {
                file,
                state: GamepadState::default(),
                evdev,
                path: path_ref.display().to_string(),
            })
        }

        /// Path this handle was opened from.
        pub fn path(&self) -> &str {
            &self.path
        }

        /// Current state without reading new events.
        pub fn state(&self) -> &GamepadState {
            &self.state
        }

        /// Drains every queued event and returns the resulting state.
        ///
        /// Returns `None` when no events were waiting. Never blocks.
        pub fn poll(&mut self) -> Option<GamepadState> {
            let mut buf = [0u8; 24 * 32];
            let mut received = false;

            loop {
                let n = match self.read_some(&mut buf) {
                    Some(n) if n > 0 => n,
                    _ => break,
                };
                if self.evdev {
                    self.ingest_evdev(&buf[..n]);
                } else {
                    self.ingest_js(&buf[..n]);
                }
                received = true;
                if n < buf.len() {
                    break;
                }
            }

            if received {
                Some(self.state.clone())
            } else {
                None
            }
        }

        fn read_some(&self, buf: &mut [u8]) -> Option<usize> {
            if let Ok(n) = self.file.read_at(buf, 0) {
                return Some(n);
            }
            let mut file = &self.file;
            file.read(buf).ok()
        }

        fn ingest_js(&mut self, bytes: &[u8]) {
            for chunk in bytes.chunks_exact(JS_EVENT_SIZE) {
                let value = i16::from_le_bytes([chunk[4], chunk[5]]);
                let kind = chunk[6] & 0x7F;
                let number = chunk[7] as usize;

                match kind {
                    0x01 => {
                        if let Some(button) = self.state.buttons.get_mut(number) {
                            *button = value != 0;
                        }
                    }
                    0x02 => {
                        if let Some(axis) = self.state.axes.get_mut(number) {
                            *axis = (value as f32 / 32767.0).clamp(-1.0, 1.0);
                        }
                    }
                    _ => {}
                }
            }
        }

        fn ingest_evdev(&mut self, bytes: &[u8]) {
            for chunk in bytes.chunks_exact(EVDEV_EVENT_SIZE) {
                let kind = u16::from_le_bytes([chunk[16], chunk[17]]);
                let code = u16::from_le_bytes([chunk[18], chunk[19]]);
                let value = i32::from_le_bytes([chunk[20], chunk[21], chunk[22], chunk[23]]);

                match kind {
                    0x01 => {
                        if let Some(index) = evdev_button(code) {
                            if let Some(button) = self.state.buttons.get_mut(index) {
                                *button = value != 0;
                            }
                        }
                    }
                    0x03 => {
                        if let Some((index, is_hat)) = evdev_axis(code) {
                            if let Some(axis) = self.state.axes.get_mut(index) {
                                *axis = if is_hat {
                                    (value as f32).clamp(-1.0, 1.0)
                                } else {
                                    (value as f32 / 32767.0).clamp(-1.0, 1.0)
                                };
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    fn evdev_button(code: u16) -> Option<usize> {
        Some(match code {
            0x130 => 0,  // south
            0x131 => 1,  // east
            0x133 => 2,  // north
            0x134 => 3,  // west
            0x136 => 4,  // left shoulder
            0x137 => 5,  // right shoulder
            0x13A => 6,  // select
            0x13B => 7,  // start
            0x13D => 8,  // left stick
            0x13E => 9,  // right stick
            0x13C => 10, // guide
            0x132 => 11, // c
            0x135 => 12, // z
            0x138 => 13, // left trigger
            0x139 => 14, // right trigger
            _ => return None,
        })
    }

    fn evdev_axis(code: u16) -> Option<(usize, bool)> {
        Some(match code {
            0x00 => (0, false), // ABS_X
            0x01 => (1, false), // ABS_Y
            0x02 => (2, false), // ABS_Z
            0x03 => (3, false), // ABS_RX
            0x04 => (4, false), // ABS_RY
            0x05 => (5, false), // ABS_RZ
            0x10 => (6, true),  // ABS_HAT0X
            0x11 => (7, true),  // ABS_HAT0Y
            _ => return None,
        })
    }
}

#[cfg(not(target_os = "linux"))]
mod imp {
    use super::GamepadState;
    use std::path::Path;

    /// Stub gamepad for platforms without the Linux input API.
    pub struct Gamepad {
        path: String,
    }

    impl Gamepad {
        /// Always fails off Linux.
        pub fn open(path: impl AsRef<Path>) -> anyhow::Result<Self> {
            let _ = path.as_ref();
            Err(anyhow::anyhow!(
                "gamepad input is only implemented on Linux"
            ))
        }

        /// Path this handle was opened from.
        pub fn path(&self) -> &str {
            &self.path
        }

        /// Current state, always neutral off Linux.
        pub fn state(&self) -> &GamepadState {
            static EMPTY: GamepadState = GamepadState {
                axes: [0.0; 8],
                buttons: [false; 16],
            };
            &EMPTY
        }

        /// Always `None` off Linux.
        pub fn poll(&mut self) -> Option<GamepadState> {
            None
        }
    }

    /// Always empty off Linux.
    pub fn list_gamepads() -> Vec<String> {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_state() {
        let s = GamepadState::new();
        assert_eq!(s.axes, [0.0; 8]);
        assert_eq!(s.buttons, [false; 16]);
        assert_eq!(s, GamepadState::default());
    }

    #[test]
    fn listing_never_panics() {
        let pads = list_gamepads();
        for path in pads {
            assert!(path.starts_with("/dev/input/"));
        }
    }

    #[test]
    fn missing_device_is_an_error() {
        assert!(Gamepad::open("/dev/input/definitely-not-here").is_err());
    }

    #[test]
    fn button_binding_fires() {
        let mut state = GamepadState::new();
        let binding = GamepadBinding {
            axis: None,
            button: Some(0),
        };
        assert_eq!(map_to_action(&state, &binding), None);
        state.buttons[0] = true;
        assert_eq!(
            map_to_action(&state, &binding),
            Some(GamepadAction::PlayStop)
        );

        state.buttons[0] = false;
        state.buttons[2] = true;
        assert_eq!(
            map_to_action(
                &state,
                &GamepadBinding {
                    axis: None,
                    button: Some(2)
                }
            ),
            Some(GamepadAction::NextPattern)
        );
    }

    #[test]
    fn axis_binding_respects_deadzone() {
        let mut state = GamepadState::new();
        let binding = GamepadBinding {
            axis: Some((1, 0.25)),
            button: None,
        };
        assert_eq!(map_to_action(&state, &binding), None);

        state.axes[1] = 0.1;
        assert_eq!(map_to_action(&state, &binding), None);

        state.axes[1] = -0.9;
        assert_eq!(
            map_to_action(&state, &binding),
            Some(GamepadAction::ParamSweep {
                index: 1,
                value: -0.9
            })
        );
    }

    #[test]
    fn out_of_range_indices_are_safe() {
        let state = GamepadState::new();
        let binding = GamepadBinding {
            axis: Some((99, 0.1)),
            button: Some(99),
        };
        assert_eq!(map_to_action(&state, &binding), None);
    }

    #[test]
    fn button_wins_over_axis() {
        let mut state = GamepadState::new();
        state.axes[0] = 1.0;
        state.buttons[4] = true;
        let binding = GamepadBinding {
            axis: Some((0, 0.1)),
            button: Some(4),
        };
        assert_eq!(
            map_to_action(&state, &binding),
            Some(GamepadAction::TapTempo)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn null_device_reads_as_no_events() {
        let mut pad = Gamepad::open("/dev/null").expect("open /dev/null");
        assert_eq!(pad.poll(), None);
        assert_eq!(pad.path(), "/dev/null");
        assert_eq!(*pad.state(), GamepadState::new());
    }
}
