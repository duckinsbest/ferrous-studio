//! A saved mapping of MIDI scripts and gamepad controls to actions.
//!
//! The on-disk format is deliberately plain text so it survives hand editing:
//!
//! ```text
//! script pads pads.fs
//! gamepad PlayStop button 0
//! gamepad ParamSweep axis 1 0.25
//! ```
//!
//! Script bodies are stored in a `<stem>_scripts/` directory next to the
//! bindings file; the entry itself records only the file name.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::gamepad::GamepadBinding;

/// A full controller mapping.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Bindings {
    /// `(name, script source)` pairs.
    pub scripts: Vec<(String, String)>,
    /// `(action name, binding)` pairs.
    pub gamepad: Vec<(String, GamepadBinding)>,
}

fn script_dir(path: &Path) -> PathBuf {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("bindings");
    parent.join(format!("{stem}_scripts"))
}

fn sanitize(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        out.push_str("script");
    }
    out
}

/// Loads a bindings file.
///
/// Missing or unreadable files yield an empty mapping; malformed lines are
/// skipped rather than failing the whole load.
pub fn load(path: &Path) -> Bindings {
    let mut bindings = Bindings::default();
    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(_) => return bindings,
    };
    let dir = script_dir(path);

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("script") => {
                let name = match parts.next() {
                    Some(n) => n.to_string(),
                    None => continue,
                };
                let file = match parts.next() {
                    Some(f) => f,
                    None => continue,
                };
                let source = fs::read_to_string(dir.join(file))
                    .or_else(|_| fs::read_to_string(file))
                    .unwrap_or_else(|_| String::new());
                bindings.scripts.push((name, source));
            }
            Some("gamepad") => {
                let action = match parts.next() {
                    Some(a) => a.to_string(),
                    None => continue,
                };
                let kind = match parts.next() {
                    Some(k) => k,
                    None => continue,
                };
                match kind {
                    "axis" => {
                        let index = parts.next().and_then(|s| s.parse::<usize>().ok());
                        let deadzone = parts.next().and_then(|s| s.parse::<f32>().ok());
                        if let (Some(index), Some(deadzone)) = (index, deadzone) {
                            bindings.gamepad.push((
                                action,
                                GamepadBinding {
                                    axis: Some((index, deadzone)),
                                    button: None,
                                },
                            ));
                        }
                    }
                    "button" => {
                        let index = parts.next().and_then(|s| s.parse::<usize>().ok());
                        if let Some(index) = index {
                            bindings.gamepad.push((
                                action,
                                GamepadBinding {
                                    axis: None,
                                    button: Some(index),
                                },
                            ));
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    bindings
}

impl Bindings {
    /// Writes the mapping, spilling each script body into `<stem>_scripts/`.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let dir = script_dir(path);
        if !self.scripts.is_empty() {
            fs::create_dir_all(&dir)?;
        }

        let mut out = String::new();
        for (index, (name, source)) in self.scripts.iter().enumerate() {
            let file = format!("{}-{}.fs", sanitize(name), index);
            fs::write(dir.join(&file), source)?;
            out.push_str(&format!("script {name} {file}\n"));
        }

        for (action, binding) in &self.gamepad {
            if let Some((index, deadzone)) = binding.axis {
                out.push_str(&format!("gamepad {action} axis {index} {deadzone}\n"));
            } else if let Some(index) = binding.button {
                out.push_str(&format!("gamepad {action} button {index}\n"));
            }
        }

        fs::write(path, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "fs-input-bindings-{}-{}-{}.txt",
            tag,
            std::process::id(),
            nanos
        ))
    }

    fn sample() -> Bindings {
        Bindings {
            scripts: vec![
                (
                    String::from("pads"),
                    String::from("on note 36..43 {\n  play 4 note velocity\n}\n"),
                ),
                (String::from("clocky"), String::from("on clock { print 1 }")),
            ],
            gamepad: vec![
                (
                    String::from("PlayStop"),
                    GamepadBinding {
                        axis: None,
                        button: Some(0),
                    },
                ),
                (
                    String::from("ParamSweep"),
                    GamepadBinding {
                        axis: Some((1, 0.25)),
                        button: None,
                    },
                ),
            ],
        }
    }

    #[test]
    fn roundtrip() {
        let path = temp_path("roundtrip");
        let original = sample();
        original.save(&path).expect("save");
        let loaded = load(&path);
        assert_eq!(loaded, original);

        let text = fs::read_to_string(&path).expect("read");
        assert!(text.contains("script pads pads-0.fs"));
        assert!(text.contains("gamepad PlayStop button 0"));
        assert!(text.contains("gamepad ParamSweep axis 1 0.25"));

        let _ = fs::remove_file(&path);
        let _ = fs::remove_dir_all(script_dir(&path));
    }

    #[test]
    fn missing_file_loads_empty() {
        let path = temp_path("missing");
        assert_eq!(load(&path), Bindings::default());
    }

    #[test]
    fn malformed_lines_are_skipped() {
        let path = temp_path("malformed");
        fs::write(
            &path,
            "# comment\nscript\nscript onlyname\nscript missing file.fs\ngamepad\ngamepad X\n\
             gamepad X axis\ngamepad Y button nope\ngamepad Z button 3\nrandom junk\n",
        )
        .expect("write");
        let loaded = load(&path);
        assert_eq!(
            loaded.gamepad,
            vec![(
                String::from("Z"),
                GamepadBinding {
                    axis: None,
                    button: Some(3)
                }
            )]
        );
        // the script entry is preserved even when its body is missing
        assert_eq!(loaded.scripts.len(), 1);
        assert_eq!(loaded.scripts[0].0, "missing");
        assert!(loaded.scripts[0].1.is_empty());
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn empty_bindings_save_and_load() {
        let path = temp_path("empty");
        Bindings::default().save(&path).expect("save");
        assert_eq!(load(&path), Bindings::default());
        let _ = fs::remove_file(&path);
    }
}
