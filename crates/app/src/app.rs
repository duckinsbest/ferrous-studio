//! Application shell: state, layout, global shortcuts and file I/O.

use std::path::PathBuf;

use egui::{Key, Response};
use fs_engine::Engine;
use fs_model::Song;

use crate::history::History;
use crate::{
    arrangement, channel_rack, inspector, mixer, piano_roll, step_seq, theme, transport, widgets,
};

/// Maximum number of undo snapshots kept in memory.
pub const HISTORY_DEPTH: usize = 64;

/// Project file extension used by the save dialog.
pub const PROJECT_EXT: &str = "fstudio";

/// Which editor fills the centre pane.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tab {
    /// Piano roll editor.
    Piano,
    /// 64-cell step sequencer.
    Steps,
    /// Mixer console.
    Mixer,
    /// Arrangement / playlist timeline.
    Arrangement,
}

impl Tab {
    /// Every tab, in display order.
    pub const ALL: [Tab; 4] = [Tab::Piano, Tab::Steps, Tab::Mixer, Tab::Arrangement];

    /// Short lowercase label used in the tab strip.
    pub fn label(self) -> &'static str {
        match self {
            Tab::Piano => "piano roll",
            Tab::Steps => "steps",
            Tab::Mixer => "mixer",
            Tab::Arrangement => "playlist",
        }
    }
}

/// Computer-keyboard → semitone offsets for auditioning, one octave from C.
pub const PREVIEW_KEYS: [(Key, i32); 13] = [
    (Key::A, 0),
    (Key::W, 1),
    (Key::S, 2),
    (Key::E, 3),
    (Key::D, 4),
    (Key::F, 5),
    (Key::T, 6),
    (Key::G, 7),
    (Key::Y, 8),
    (Key::H, 9),
    (Key::U, 10),
    (Key::J, 11),
    (Key::K, 12),
];

/// The whole application.
pub struct App {
    /// Audio engine owning the authoritative [`Song`].
    pub engine: Engine,
    /// Undo / redo snapshots.
    pub history: History,
    /// Active centre tab.
    pub tab: Tab,
    /// Channel selected in the rack (drives piano roll + inspector).
    pub selected_channel: Option<u32>,
    /// Pattern open in the editors.
    pub selected_pattern: Option<u32>,
    /// Selected note indices into the active pattern's `notes`.
    pub selection: Vec<usize>,
    /// Piano roll view + drag state.
    pub piano: piano_roll::PianoRollState,
    /// Step sequencer drag state.
    pub steps: step_seq::StepSeqState,
    /// Mixer strip state.
    pub mixer: mixer::MixerUi,
    /// Arrangement view + drag state.
    pub arrange: arrangement::ArrangementState,
    /// Channel rack editing state.
    pub rack: channel_rack::RackState,
    /// Text shown in the status bar's left slot (hover readout).
    pub hover: Option<String>,
    /// Transient status message.
    pub status: String,
    /// Path of the current project, if it has been saved.
    pub path: Option<PathBuf>,
    /// Audio start failure, if the device could not be opened.
    pub audio_error: Option<String>,
    /// Frame time in milliseconds, smoothed.
    pub frame_ms: f32,
    /// Audition base octave (4 = C4 = MIDI 60).
    pub octave: i32,
    /// Currently sounding preview notes: (key, channel, pitch).
    previews: Vec<(Key, u32, u8)>,
    now: f64,
    coalesce: Option<(String, f64)>,
}

impl App {
    /// Builds the app, installs the theme and starts the audio device.
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        theme::install(&cc.egui_ctx);

        let song = Song::demo();
        let mut engine = Engine::new(song, 48_000);
        let audio_error = match engine.start_audio() {
            Ok(()) => {
                log::info!("audio device started");
                None
            }
            Err(err) => {
                log::error!("audio device failed to start: {err:#}");
                Some(format!("{err:#}"))
            }
        };

        let selected_channel = engine.song().channels.first().map(|c| c.id);
        let selected_pattern = engine.song().patterns.first().map(|p| p.id);
        let status = String::from("ready");

        Self {
            engine,
            history: History::new(HISTORY_DEPTH),
            tab: Tab::Piano,
            selected_channel,
            selected_pattern,
            selection: Vec::new(),
            piano: piano_roll::PianoRollState::default(),
            steps: step_seq::StepSeqState::default(),
            mixer: mixer::MixerUi::default(),
            arrange: arrangement::ArrangementState::default(),
            rack: channel_rack::RackState::default(),
            hover: None,
            status,
            path: None,
            audio_error,
            frame_ms: 0.0,
            octave: 4,
            previews: Vec::new(),
            now: 0.0,
            coalesce: None,
        }
    }

    /* ───────────────────────── editing plumbing ───────────────────────── */

    /// Snapshots the current song as one undo step.
    ///
    /// Call this *before* applying a mutation whose pre-state you still hold.
    pub fn begin_edit(&mut self) {
        self.history.push(self.engine.song().clone());
        self.coalesce = None;
    }

    /// Snapshots the song unless the same `key` already snapshotted recently.
    ///
    /// Used by continuous controls (sliders, drags) so a single gesture becomes
    /// one undo step instead of one per frame.
    pub fn begin_edit_keyed(&mut self, key: &str) {
        const WINDOW: f64 = 0.8;
        if let Some((last, at)) = &self.coalesce {
            if last == key && self.now - *at < WINDOW {
                self.coalesce = Some((String::from(key), self.now));
                return;
            }
        }
        self.history.push(self.engine.song().clone());
        self.coalesce = Some((String::from(key), self.now));
    }

    /// Convenience: marks a widget response as a keyed edit and returns whether
    /// the value actually changed.
    pub fn edited(&mut self, key: &str, resp: &Response) -> bool {
        if resp.changed() {
            self.begin_edit_keyed(key);
            true
        } else {
            false
        }
    }

    /// Restores the newest undo snapshot.
    pub fn undo(&mut self) {
        let current = self.engine.song().clone();
        match self.history.undo(current) {
            Some(prev) => {
                self.engine.set_song(prev);
                self.clamp_after_song_change();
                self.status = String::from("undo");
            }
            None => self.status = String::from("nothing to undo"),
        }
    }

    /// Re-applies the newest undone snapshot.
    pub fn redo(&mut self) {
        let current = self.engine.song().clone();
        match self.history.redo(current) {
            Some(next) => {
                self.engine.set_song(next);
                self.clamp_after_song_change();
                self.status = String::from("redo");
            }
            None => self.status = String::from("nothing to redo"),
        }
    }

    fn clamp_after_song_change(&mut self) {
        let song = self.engine.song();
        if let Some(id) = self.selected_channel {
            if song.channel(id).is_none() {
                self.selected_channel = song.channels.first().map(|c| c.id);
            }
        } else {
            self.selected_channel = song.channels.first().map(|c| c.id);
        }
        if let Some(id) = self.selected_pattern {
            if song.pattern(id).is_none() {
                self.selected_pattern = song.patterns.first().map(|p| p.id);
            }
        } else {
            self.selected_pattern = song.patterns.first().map(|p| p.id);
        }
        self.selection.clear();
        self.piano.drag = None;
        self.arrange.drag = None;
        self.steps.drag = None;
    }

    /* ─────────────────────────── lookups ─────────────────────────── */

    /// Pattern currently being edited.
    pub fn active_pattern_id(&self) -> Option<u32> {
        self.engine
            .active_pattern()
            .or(self.selected_pattern)
            .or_else(|| self.engine.song().patterns.first().map(|p| p.id))
    }

    /// Channel currently selected in the rack.
    pub fn selected_channel_id(&self) -> Option<u32> {
        self.selected_channel
    }

    /// Opens a pattern in the editors (used by the arrangement view).
    pub fn open_pattern(&mut self, pattern_id: u32) {
        self.selected_pattern = Some(pattern_id);
        self.tab = Tab::Piano;
        self.selection.clear();
    }

    /// Switches between pattern mode (one pattern loops) and arrangement mode.
    pub fn set_pattern_mode(&mut self, on: bool) {
        if on {
            let id = self
                .selected_pattern
                .or_else(|| self.engine.song().patterns.first().map(|p| p.id));
            self.engine.set_pattern_mode(id);
            if let Some(id) = id {
                self.selected_pattern = Some(id);
            }
        } else {
            self.engine.set_pattern_mode(None);
        }
    }

    /// Whether the engine is currently in pattern mode.
    pub fn in_pattern_mode(&self) -> bool {
        self.engine.active_pattern().is_some()
    }

    /* ─────────────────────────── audition ─────────────────────────── */

    /// Channel used for keyboard/piano audition: the selected synth, else the
    /// first synth in the project.
    pub fn audition_channel(&self) -> Option<u32> {
        let song = self.engine.song();
        if let Some(id) = self.selected_channel {
            if let Some(ch) = song.channel(id) {
                if matches!(ch.kind, fs_model::ChannelKind::Synth(_)) {
                    return Some(id);
                }
            }
        }
        song.channels
            .iter()
            .find(|c| matches!(c.kind, fs_model::ChannelKind::Synth(_)))
            .map(|c| c.id)
    }

    /// Fires a one-shot preview on the audition channel.
    pub fn preview(&mut self, pitch: u8, velocity: u8) {
        if let Some(id) = self.audition_channel() {
            self.engine.preview_note(id, pitch.min(127), velocity);
        }
    }

    /// Starts (or restarts) a held preview and remembers it for release.
    pub fn preview_hold(&mut self, key: Key, pitch: u8) {
        if let Some(id) = self.audition_channel() {
            let pitch = pitch.min(127);
            self.engine.preview_note(id, pitch, 100);
            self.previews.retain(|(k, _, _)| *k != key);
            self.previews.push((key, id, pitch));
        }
    }

    /// Releases a held preview.
    pub fn preview_release(&mut self, key: Key) {
        if let Some(pos) = self.previews.iter().position(|(k, _, _)| *k == key) {
            let (_, channel, pitch) = self.previews.remove(pos);
            self.engine.preview_off(channel, pitch);
        }
    }

    /// Releases every held preview (window unfocused, text field focused, ...).
    pub fn preview_release_all(&mut self) {
        for (_, channel, pitch) in std::mem::take(&mut self.previews) {
            self.engine.preview_off(channel, pitch);
        }
    }

    /* ─────────────────────────── file I/O ─────────────────────────── */

    /// Saves the project, prompting for a path when `save_as` or unsaved.
    pub fn save_project(&mut self, save_as: bool) {
        let existing = if save_as { None } else { self.path.clone() };
        let path = match existing {
            Some(p) => Some(p),
            None => rfd::FileDialog::new()
                .add_filter("ferrous project", &[PROJECT_EXT])
                .set_file_name(format!("{}.{}", self.engine.song().name, PROJECT_EXT))
                .save_file(),
        };
        let Some(path) = path else {
            self.status = String::from("save cancelled");
            return;
        };
        match self.engine.song().save(&path) {
            Ok(()) => {
                self.status = format!("saved {}", path.display());
                self.path = Some(path);
            }
            Err(err) => {
                log::error!("save to {} failed: {err}", path.display());
                self.status = format!("save failed: {err}");
            }
        }
    }

    /// Loads a project from disk, replacing the current song.
    pub fn load_project(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("ferrous project", &[PROJECT_EXT, "json"])
            .pick_file()
        else {
            self.status = String::from("load cancelled");
            return;
        };
        match Song::load(&path) {
            Ok(Some(song)) => {
                let channels = song.channels.len();
                self.engine.set_song(song);
                self.history.clear();
                self.clamp_after_song_change();
                self.path = Some(path.clone());
                self.status = format!("loaded {} ({channels} channels)", path.display());
            }
            Ok(None) => {
                log::error!("{} is not a valid ferrous project", path.display());
                self.status = format!("not a project: {}", path.display());
            }
            Err(err) => {
                log::error!("load from {} failed: {err}", path.display());
                self.status = format!("load failed: {err}");
            }
        }
    }

    /* ─────────────────────────── shortcuts ─────────────────────────── */

    fn handle_keys(&mut self, ctx: &egui::Context) {
        if ctx.wants_keyboard_input() {
            self.preview_release_all();
            return;
        }

        let mut digits: Vec<usize> = Vec::new();
        let mut start_previews: Vec<(Key, i32)> = Vec::new();
        let mut stop_previews: Vec<Key> = Vec::new();

        let (space, del, left, right, up, down, ctrl, shift, pointer_down) = ctx.input(|i| {
            (
                i.key_pressed(Key::Space),
                i.key_pressed(Key::Delete) || i.key_pressed(Key::Backspace),
                i.key_pressed(Key::ArrowLeft),
                i.key_pressed(Key::ArrowRight),
                i.key_pressed(Key::ArrowUp),
                i.key_pressed(Key::ArrowDown),
                i.modifiers.command || i.modifiers.ctrl,
                i.modifiers.shift,
                i.pointer.any_down(),
            )
        });

        ctx.input(|i| {
            for n in 1..=9usize {
                if i.key_pressed(digit_key(n)) {
                    digits.push(n);
                }
            }
            for (key, semis) in PREVIEW_KEYS {
                if i.key_pressed(key) {
                    start_previews.push((key, semis));
                }
                if i.key_released(key) {
                    stop_previews.push(key);
                }
            }
        });

        for key in stop_previews {
            self.preview_release(key);
        }
        for (key, semis) in start_previews {
            let pitch = self.octave * 12 + 12 + semis;
            self.preview_hold(key, pitch.clamp(0, 127) as u8);
        }

        if space && !pointer_down {
            self.engine.toggle();
            self.status = if self.engine.is_playing() {
                String::from("playing")
            } else {
                String::from("stopped")
            };
        }

        if ctrl && ctx.input(|i| i.key_pressed(Key::Z)) {
            if shift {
                self.redo();
            } else {
                self.undo();
            }
        }
        if ctrl && ctx.input(|i| i.key_pressed(Key::S)) {
            self.save_project(shift);
        }
        if ctrl && ctx.input(|i| i.key_pressed(Key::O)) {
            self.load_project();
        }

        for n in digits {
            if let Some(channel) = self.engine.song().channels.get(n - 1) {
                self.selected_channel = Some(channel.id);
                self.selection.clear();
                self.status = format!("channel {}", channel.name);
            }
        }

        if del {
            self.delete_selected_notes();
        }

        let (dx, dy) = match (left, right, up, down) {
            (true, false, false, false) => (-0.25f32, 0i32),
            (false, true, false, false) => (0.25, 0),
            (false, false, true, false) => (0.0, 1),
            (false, false, false, true) => (0.0, -1),
            _ => (0.0, 0),
        };
        if dx != 0.0 || dy != 0 {
            self.nudge_selected_notes(dx, dy);
        }
    }

    /// Removes every selected note from the active pattern.
    pub fn delete_selected_notes(&mut self) {
        let Some(pid) = self.active_pattern_id() else {
            return;
        };
        if self.selection.is_empty() {
            return;
        }
        let mut selection = self.selection.clone();
        selection.sort_unstable();
        selection.dedup();
        self.begin_edit();
        if let Some(pattern) = self.engine.song_mut().pattern_mut(pid) {
            for idx in selection.iter().rev() {
                if *idx < pattern.notes.len() {
                    pattern.notes.remove(*idx);
                }
            }
        }
        self.selection.clear();
        self.status = format!("deleted {} note(s)", selection.len());
    }

    /// Moves every selected note by `beats` and `semitones`.
    pub fn nudge_selected_notes(&mut self, beats: f32, semitones: i32) {
        let Some(pid) = self.active_pattern_id() else {
            return;
        };
        if self.selection.is_empty() {
            return;
        }
        self.begin_edit_keyed("nudge");
        if let Some(pattern) = self.engine.song_mut().pattern_mut(pid) {
            for idx in &self.selection {
                if let Some(note) = pattern.notes.get_mut(*idx) {
                    note.start = (note.start + beats).max(0.0);
                    let pitch = note.pitch as i32 + semitones;
                    note.pitch = pitch.clamp(0, 127) as u8;
                }
            }
        }
        self.status = format!("nudged {} note(s)", self.selection.len());
    }

    /* ─────────────────────────── frame ─────────────────────────── */

    fn tab_strip(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(0.0, 0.0);

            // A segmented control: one rounded trough, one pill per tab.
            let seg_h = 22.0;
            let labels: Vec<&str> = Tab::ALL.iter().map(|t| t.label()).collect();
            let widths: Vec<f32> = labels
                .iter()
                .map(|l| (l.chars().count() as f32 * 7.4 + 26.0).max(74.0))
                .collect();
            let total: f32 = widths.iter().sum::<f32>() + 4.0;

            let (trough, _) =
                ui.allocate_exact_size(egui::vec2(total, seg_h + 4.0), egui::Sense::hover());
            ui.painter()
                .rect_filled(trough, egui::Rounding::same(6.0), theme::PANEL_HI);
            ui.painter().rect_stroke(
                trough,
                egui::Rounding::same(6.0),
                egui::Stroke::new(1.0_f32, theme::GRID),
            );

            let mut x = trough.left() + 2.0;
            for (i, tab) in Tab::ALL.iter().enumerate() {
                let w = widths[i];
                let pill = egui::Rect::from_min_size(
                    egui::pos2(x, trough.top() + 2.0),
                    egui::vec2(w, seg_h),
                );
                let active = self.tab == *tab;
                let resp = ui.interact(pill, ui.id().with(("tab", i)), egui::Sense::click());

                if active {
                    ui.painter()
                        .rect_filled(pill, egui::Rounding::same(4.0), theme::PANEL_TOP);
                    ui.painter().rect_stroke(
                        pill,
                        egui::Rounding::same(4.0),
                        egui::Stroke::new(1.0_f32, theme::BLUE),
                    );
                } else if resp.hovered() {
                    ui.painter().rect_filled(
                        pill,
                        egui::Rounding::same(4.0),
                        theme::PANEL_TOP.gamma_multiply(0.5),
                    );
                }

                let color = if active {
                    theme::BONE
                } else if resp.hovered() {
                    theme::BONE.gamma_multiply(0.8)
                } else {
                    theme::MUTED
                };
                ui.painter().text(
                    pill.center(),
                    egui::Align2::CENTER_CENTER,
                    tab.label(),
                    theme::mono(11.0),
                    color,
                );

                if active {
                    // small accent dot on the left edge of the active pill
                    ui.painter().circle_filled(
                        egui::pos2(pill.left() + 8.0, pill.center().y),
                        2.0,
                        theme::BLUE,
                    );
                }

                if resp.clicked() {
                    self.tab = *tab;
                }
                x += w;
            }

            ui.add_space(14.0);

            let pattern_name = self
                .active_pattern_id()
                .and_then(|id| self.engine.song().pattern(id).map(|p| p.name.clone()))
                .unwrap_or_else(|| String::from("—"));
            ui.painter().text(
                egui::pos2(ui.cursor().left(), trough.center().y),
                egui::Align2::LEFT_CENTER,
                format!("PATTERN  {pattern_name}"),
                theme::mono(9.5),
                theme::MUTED,
            );
        });
    }

    fn center(&mut self, ui: &mut egui::Ui) {
        self.tab_strip(ui);
        theme::hrule(ui);
        ui.add_space(2.0);
        match self.tab {
            Tab::Piano => piano_roll::show(self, ui),
            Tab::Steps => step_seq::show(self, ui),
            Tab::Mixer => mixer::show(self, ui),
            Tab::Arrangement => arrangement::show(self, ui),
        }
    }

    fn status_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(6.0, 0.0);

            let hover = self.hover.clone().unwrap_or_else(|| self.status.clone());
            ui.add(
                egui::Label::new(
                    egui::RichText::new(hover)
                        .font(theme::mono(9.5))
                        .color(theme::BONE),
                )
                .selectable(false),
            );

            ui.add_space(6.0);
            theme::vrule(ui);
            ui.add_space(6.0);

            let sel = if self.selection.is_empty() {
                String::from("no selection")
            } else {
                format!("{} selected", self.selection.len())
            };
            ui.add(
                egui::Label::new(
                    egui::RichText::new(sel)
                        .font(theme::mono(9.5))
                        .color(theme::MUTED),
                )
                .selectable(false),
            );

            ui.add_space(6.0);
            theme::vrule(ui);
            ui.add_space(4.0);

            let undo_tint = if self.history.can_undo() {
                theme::BLUE
            } else {
                theme::MUTED
            };
            let redo_tint = if self.history.can_redo() {
                theme::BLUE
            } else {
                theme::MUTED
            };
            if widgets::link(ui, "undo", undo_tint).clicked() {
                self.undo();
            }
            if widgets::link(ui, "redo", redo_tint).clicked() {
                self.redo();
            }
            ui.add(
                egui::Label::new(
                    egui::RichText::new(format!(
                        "{}u/{}r",
                        self.history.undo_depth(),
                        self.history.redo_depth()
                    ))
                    .font(theme::mono(9.0))
                    .color(theme::MUTED),
                )
                .selectable(false),
            );

            ui.add_space(6.0);
            theme::vrule(ui);
            ui.add_space(4.0);

            if widgets::link(ui, "save", theme::AMBER).clicked() {
                self.save_project(false);
            }
            if widgets::link(ui, "save as", theme::AMBER).clicked() {
                self.save_project(true);
            }
            if widgets::link(ui, "load", theme::AMBER).clicked() {
                self.load_project();
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let help = "space play · 1-9 ch · ctrl+z undo · del notes";
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(help)
                            .font(theme::mono(9.0))
                            .color(theme::MUTED),
                    )
                    .truncate()
                    .selectable(false),
                );
                if self.audio_error.is_some() {
                    ui.add_space(8.0);
                    let label = ui.add(
                        egui::Label::new(
                            egui::RichText::new("audio offline")
                                .font(theme::mono(9.0))
                                .color(theme::AMBER),
                        )
                        .selectable(false),
                    );
                    if let Some(err) = &self.audio_error {
                        label.on_hover_text(err);
                    }
                }
            });
        });
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let dt = ctx.input(|i| i.stable_dt);
        let ms = dt * 1000.0;
        self.frame_ms = if self.frame_ms <= 0.0 {
            ms
        } else {
            self.frame_ms * 0.9 + ms * 0.1
        };
        self.now = ctx.input(|i| i.time);
        self.hover = None;

        self.handle_keys(ctx);

        egui::TopBottomPanel::top("transport")
            .exact_height(52.0)
            .frame(theme::panel_frame())
            .show(ctx, |ui| transport::show(self, ui));

        egui::TopBottomPanel::bottom("status")
            .exact_height(26.0)
            .frame(theme::panel_frame())
            .show(ctx, |ui| self.status_bar(ui));

        egui::SidePanel::left("channel_rack")
            .resizable(true)
            .default_width(258.0)
            .width_range(196.0..=400.0)
            .frame(theme::panel_frame())
            .show(ctx, |ui| channel_rack::show(self, ui));

        egui::SidePanel::right("inspector")
            .resizable(true)
            .default_width(280.0)
            .width_range(220.0..=420.0)
            .frame(theme::panel_frame())
            .show(ctx, |ui| inspector::show(self, ui));

        egui::CentralPanel::default()
            .frame(theme::editor_frame())
            .show(ctx, |ui| self.center(ui));

        // Keep the meters and playheads moving even when nothing is hovered.
        ctx.request_repaint();
    }
}

fn digit_key(n: usize) -> Key {
    match n {
        1 => Key::Num1,
        2 => Key::Num2,
        3 => Key::Num3,
        4 => Key::Num4,
        5 => Key::Num5,
        6 => Key::Num6,
        7 => Key::Num7,
        8 => Key::Num8,
        _ => Key::Num9,
    }
}
