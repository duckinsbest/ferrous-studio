//! Centre tab: piano roll editor.
//!
//! The model stores pattern notes without a channel field, so this editor edits
//! `Pattern::notes` for the active pattern; drum channels are driven from the
//! step sequencer instead.

use egui::{Align2, Color32, Key, PointerButton, Pos2, Rect, Sense, Stroke};
use fs_model::Note;

use crate::app::App;
use crate::theme;

/// Width of the piano-key gutter, in points.
const GUTTER: f32 = 38.0;
/// Height of the beat ruler, in points.
const RULER: f32 = 17.0;
/// Grab zone on a note's right edge, in points.
const EDGE: f32 = 5.0;

/// Piano roll view and drag state.
pub struct PianoRollState {
    /// Horizontal zoom, in points per beat.
    pub px_per_beat: f32,
    /// Vertical zoom, in points per semitone.
    pub px_per_semitone: f32,
    /// Leftmost visible beat.
    pub scroll_beat: f32,
    /// Lowest visible MIDI pitch.
    pub low_pitch: u8,
    /// Snap grid, in beats.
    pub snap: f32,
    /// Length of a freshly created note, in beats.
    pub default_len: f32,
    /// Active gesture.
    pub drag: Option<Drag>,
}

impl Default for PianoRollState {
    fn default() -> Self {
        Self {
            px_per_beat: 64.0,
            px_per_semitone: 15.0,
            scroll_beat: 0.0,
            low_pitch: 42,
            snap: 0.25,
            default_len: 0.5,
            drag: None,
        }
    }
}

/// The gesture currently in progress.
#[derive(Clone, Copy, Debug)]
pub enum Drag {
    /// Extending a note that was just created.
    Create { index: usize },
    /// Moving a note; `grab` is the beat offset inside the note.
    Move { index: usize, grab: f32 },
    /// Dragging a note's right edge.
    Resize { index: usize },
    /// Panning the view.
    Pan,
}

/// Draws the piano roll for the active pattern.
pub fn show(app: &mut App, ui: &mut egui::Ui) {
    let Some(pattern_id) = app.active_pattern_id() else {
        ui.add(
            egui::Label::new(
                egui::RichText::new("no pattern open")
                    .font(theme::mono(11.0))
                    .color(theme::MUTED),
            )
            .selectable(false),
        );
        return;
    };

    let (original, pattern_len) = match app.engine.song().pattern(pattern_id) {
        Some(p) => (p.notes.clone(), p.length),
        None => (Vec::new(), 16.0),
    };
    let mut notes = original.clone();

    let channel_color = app
        .selected_channel
        .and_then(|id| app.engine.song().channel(id))
        .map(|c| Color32::from_rgb(c.color[0], c.color[1], c.color[2]))
        .unwrap_or(theme::BLUE);

    let available = ui.available_size();
    let (rect, resp) = ui.allocate_exact_size(available, Sense::click_and_drag());
    let grid = Rect::from_min_max(
        egui::pos2(rect.left() + GUTTER, rect.top() + RULER),
        egui::pos2(rect.right() - 1.0, rect.bottom() - 1.0),
    );

    /* ───────────────────────── input ───────────────────────── */

    let space_down = ui.input(|i| i.key_down(Key::Space));

    if let Some(pos) = resp.interact_pointer_pos() {
        if resp.drag_started_by(PointerButton::Primary) {
            let (ppb, pps, scroll, low) = (
                app.piano.px_per_beat,
                app.piano.px_per_semitone,
                app.piano.scroll_beat,
                app.piano.low_pitch,
            );
            if pos.x < grid.left() {
                let pitch = pitch_at(pos.y, grid, low, pps);
                app.preview(pitch, 100);
                app.hover = Some(format!("audition {}", theme::pitch_name(pitch)));
                app.piano.drag = None;
            } else if space_down {
                app.piano.drag = Some(Drag::Pan);
            } else {
                let beat = beat_at(pos.x, grid, scroll, ppb);
                let pitch = pitch_at(pos.y, grid, low, pps);
                if let Some((index, on_edge)) = hit(&notes, pos, grid, scroll, ppb, low, pps) {
                    app.piano.drag = Some(if on_edge {
                        Drag::Resize { index }
                    } else {
                        Drag::Move {
                            index,
                            grab: beat - notes[index].start,
                        }
                    });
                    let shift = ui.input(|i| i.modifiers.shift);
                    if shift {
                        if !app.selection.contains(&index) {
                            app.selection.push(index);
                        }
                    } else {
                        app.selection = vec![index];
                    }
                } else {
                    let start = snap_floor(beat, app.piano.snap).max(0.0);
                    notes.push(Note {
                        pitch,
                        start,
                        length: app.piano.default_len,
                        velocity: 100,
                    });
                    let index = notes.len() - 1;
                    app.selection = vec![index];
                    app.piano.drag = Some(Drag::Create { index });
                }
            }
        }
    }

    if resp.dragged_by(PointerButton::Primary) {
        if let (Some(pos), Some(drag)) = (resp.interact_pointer_pos(), app.piano.drag) {
            let (ppb, pps, scroll, low) = (
                app.piano.px_per_beat,
                app.piano.px_per_semitone,
                app.piano.scroll_beat,
                app.piano.low_pitch,
            );
            let beat = beat_at(pos.x, grid, scroll, ppb);
            match drag {
                Drag::Move { index, grab } => {
                    if let Some(note) = notes.get_mut(index) {
                        note.start = snap_round((beat - grab).max(0.0), app.piano.snap);
                        note.pitch = pitch_at(pos.y, grid, low, pps);
                    }
                }
                Drag::Resize { index } | Drag::Create { index } => {
                    if let Some(note) = notes.get_mut(index) {
                        let end = snap_round(beat.max(note.start + app.piano.snap), app.piano.snap);
                        note.length = (end - note.start).max(app.piano.snap);
                    }
                }
                Drag::Pan => {
                    let delta = resp.drag_delta();
                    app.piano.scroll_beat =
                        (app.piano.scroll_beat - delta.x / app.piano.px_per_beat).max(0.0);
                    let shift_pitch = delta.y / app.piano.px_per_semitone;
                    app.piano.low_pitch =
                        ((app.piano.low_pitch as f32 + shift_pitch).clamp(0.0, 110.0)) as u8;
                }
            }
        }
    }

    if resp.dragged_by(PointerButton::Middle) {
        let delta = resp.drag_delta();
        app.piano.scroll_beat = (app.piano.scroll_beat - delta.x / app.piano.px_per_beat).max(0.0);
        let shift_pitch = delta.y / app.piano.px_per_semitone;
        app.piano.low_pitch = ((app.piano.low_pitch as f32 + shift_pitch).clamp(0.0, 110.0)) as u8;
    }

    if resp.drag_stopped_by(PointerButton::Primary) || resp.drag_stopped_by(PointerButton::Middle) {
        app.piano.drag = None;
    }

    if resp.clicked_by(PointerButton::Secondary) {
        if let Some(pos) = resp.interact_pointer_pos() {
            if pos.x >= grid.left() {
                let (ppb, pps, scroll, low) = (
                    app.piano.px_per_beat,
                    app.piano.px_per_semitone,
                    app.piano.scroll_beat,
                    app.piano.low_pitch,
                );
                if let Some((index, _)) = hit(&notes, pos, grid, scroll, ppb, low, pps) {
                    notes.remove(index);
                    app.selection.clear();
                }
            }
        }
    }

    // A plain click (no drag) selects a note, or creates one on empty grid.
    if resp.clicked_by(PointerButton::Primary) {
        if let Some(pos) = resp.interact_pointer_pos() {
            let (ppb, pps, scroll, low) = (
                app.piano.px_per_beat,
                app.piano.px_per_semitone,
                app.piano.scroll_beat,
                app.piano.low_pitch,
            );
            if pos.x < grid.left() {
                app.preview(pitch_at(pos.y, grid, low, pps), 100);
            } else if let Some((index, _)) = hit(&notes, pos, grid, scroll, ppb, low, pps) {
                app.selection = vec![index];
            } else {
                let beat = beat_at(pos.x, grid, scroll, ppb);
                let start = snap_floor(beat, app.piano.snap).max(0.0);
                notes.push(Note {
                    pitch: pitch_at(pos.y, grid, low, pps),
                    start,
                    length: app.piano.default_len,
                    velocity: 100,
                });
                app.selection = vec![notes.len() - 1];
            }
        }
    }

    // Zoom: wheel trims the horizontal scale, shift+wheel the vertical scale.
    if resp.hovered() {
        let (wheel, shift) = ui.input(|i| (i.raw_scroll_delta, i.modifiers.shift));
        if wheel.y.abs() > 0.01 {
            let pos = resp.hover_pos().unwrap_or(grid.center());
            if shift {
                let anchor =
                    pitch_at(pos.y, grid, app.piano.low_pitch, app.piano.px_per_semitone) as f32;
                app.piano.px_per_semitone =
                    (app.piano.px_per_semitone * (wheel.y * 0.002).exp()).clamp(4.0, 34.0);
                let low = anchor - (grid.bottom() - pos.y) / app.piano.px_per_semitone;
                app.piano.low_pitch = low.clamp(0.0, 110.0) as u8;
            } else {
                let anchor = beat_at(pos.x, grid, app.piano.scroll_beat, app.piano.px_per_beat);
                app.piano.px_per_beat =
                    (app.piano.px_per_beat * (wheel.y * 0.002).exp()).clamp(8.0, 260.0);
                app.piano.scroll_beat =
                    (anchor - (pos.x - grid.left()) / app.piano.px_per_beat).max(0.0);
            }
        }
    }

    // Hover readout for the status bar.
    if let Some(pos) = resp.hover_pos() {
        if grid.contains(pos) {
            let beat = beat_at(pos.x, grid, app.piano.scroll_beat, app.piano.px_per_beat);
            let pitch = pitch_at(pos.y, grid, app.piano.low_pitch, app.piano.px_per_semitone);
            let bar = (beat / 4.0).floor() as i32 + 1;
            let beat_in_bar = beat % 4.0;
            app.hover = Some(format!(
                "{}  bar {} beat {:.2}  ({:.2} beats)",
                theme::pitch_name(pitch),
                bar,
                beat_in_bar + 1.0,
                beat
            ));
        }
    }

    /* ───────────────────────── commit ───────────────────────── */

    if notes != original {
        app.begin_edit_keyed("piano-notes");
        if let Some(pattern) = app.engine.song_mut().pattern_mut(pattern_id) {
            pattern.notes = notes.clone();
        }
    }
    app.selection.retain(|i| *i < notes.len());

    /* ───────────────────────── paint ───────────────────────── */

    let ppb = app.piano.px_per_beat;
    let pps = app.piano.px_per_semitone;
    let scroll = app.piano.scroll_beat;
    let low = app.piano.low_pitch;

    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, theme::INK);

    // Pitch rows.
    let rows = ((grid.height() / pps).ceil() as i32 + 1).max(1);
    for i in 0..rows {
        let pitch = low as i32 + i;
        if !(0..=127).contains(&pitch) {
            continue;
        }
        let y_bottom = grid.bottom() - i as f32 * pps;
        let y_top = y_bottom - pps;
        let fill = if theme::is_black_key(pitch as u8) {
            Color32::from_rgb(0x0e, 0x0d, 0x13)
        } else {
            Color32::from_rgb(0x14, 0x12, 0x1a)
        };
        painter.rect_filled(
            Rect::from_min_max(
                egui::pos2(grid.left(), y_top),
                egui::pos2(grid.right(), y_bottom),
            ),
            0.0,
            fill,
        );
        let line = if pitch % 12 == 0 {
            theme::GRID_BAR
        } else {
            theme::GRID.gamma_multiply(0.55)
        };
        painter.line_segment(
            [
                egui::pos2(grid.left(), y_bottom),
                egui::pos2(grid.right(), y_bottom),
            ],
            Stroke::new(1.0_f32, line),
        );
    }

    // Vertical grid: 16ths, beats, bars.
    let step = if ppb > 90.0 { 0.25 } else { 1.0 };
    let first = snap_floor(scroll, step);
    let mut b = first;
    while b <= scroll + grid.width() / ppb {
        let x = grid.left() + (b - scroll) * ppb;
        let (color, width): (Color32, f32) = if (b % 4.0).abs() < 1e-3 {
            (theme::GRID_BAR, 1.0)
        } else if (b % 1.0).abs() < 1e-3 {
            (theme::GRID, 1.0)
        } else {
            (theme::GRID.gamma_multiply(0.45), 1.0)
        };
        painter.line_segment(
            [egui::pos2(x, grid.top()), egui::pos2(x, grid.bottom())],
            Stroke::new(width, color),
        );
        b += step;
    }

    // Pattern end marker.
    let end_x = grid.left() + (pattern_len - scroll) * ppb;
    if end_x > grid.left() && end_x < grid.right() {
        painter.line_segment(
            [
                egui::pos2(end_x, grid.top()),
                egui::pos2(end_x, grid.bottom()),
            ],
            Stroke::new(1.0_f32, theme::AMBER.gamma_multiply(0.5)),
        );
    }

    // Ruler.
    painter.rect_filled(
        Rect::from_min_max(
            egui::pos2(rect.left(), rect.top()),
            egui::pos2(rect.right(), grid.top()),
        ),
        0.0,
        theme::PANEL,
    );
    let mut bar = snap_floor(scroll, 4.0);
    while bar <= scroll + grid.width() / ppb {
        let x = grid.left() + (bar - scroll) * ppb;
        if x >= grid.left() - 1.0 {
            painter.text(
                egui::pos2(x + 3.0, grid.top() - 8.0),
                Align2::LEFT_CENTER,
                format!("{}", (bar / 4.0) as i32 + 1),
                theme::mono(9.0),
                theme::MUTED,
            );
            painter.line_segment(
                [egui::pos2(x, grid.top() - 4.0), egui::pos2(x, grid.top())],
                Stroke::new(1.0_f32, theme::GRID_BAR),
            );
        }
        bar += 4.0;
    }

    // Notes.
    for (index, note) in notes.iter().enumerate() {
        let r = note_rect(note, grid, scroll, ppb, low, pps);
        if r.right() < grid.left() || r.left() > grid.right() {
            continue;
        }
        let clipped = r.intersect(grid);
        let alpha = 0.30 + 0.70 * (note.velocity as f32 / 127.0);
        let selected = app.selection.contains(&index);
        painter.rect_filled(clipped, 2.0, channel_color.gamma_multiply(alpha));
        painter.rect_stroke(
            clipped,
            2.0,
            Stroke::new(
                1.0_f32,
                if selected {
                    theme::BONE
                } else {
                    channel_color.gamma_multiply(0.8)
                },
            ),
        );
        if clipped.width() > 22.0 {
            painter.text(
                egui::pos2(clipped.left() + 3.0, clipped.center().y),
                Align2::LEFT_CENTER,
                theme::pitch_name(note.pitch),
                theme::mono(8.5),
                theme::INK.gamma_multiply(0.85),
            );
        }
    }

    // Playhead.
    let play = app.engine.position_beats();
    let px = grid.left() + (play as f32 - scroll) * ppb;
    if px >= grid.left() && px <= grid.right() {
        painter.line_segment(
            [egui::pos2(px, grid.top()), egui::pos2(px, grid.bottom())],
            Stroke::new(1.0_f32, theme::MINT),
        );
    }

    // Piano gutter.
    let gutter_rect = Rect::from_min_max(
        egui::pos2(rect.left(), grid.top()),
        egui::pos2(grid.left(), grid.bottom()),
    );
    painter.rect_filled(gutter_rect, 0.0, theme::PANEL);
    for i in 0..rows {
        let pitch = low as i32 + i;
        if !(0..=127).contains(&pitch) {
            continue;
        }
        let pitch = pitch as u8;
        let y_bottom = grid.bottom() - i as f32 * pps;
        let y_top = y_bottom - pps;
        let key_rect = Rect::from_min_max(
            egui::pos2(gutter_rect.left(), y_top),
            egui::pos2(gutter_rect.right(), y_bottom),
        );
        let fill = if theme::is_black_key(pitch) {
            theme::PANEL_HI
        } else {
            theme::BONE.gamma_multiply(0.72)
        };
        painter.rect_filled(key_rect.shrink(0.5), 1.0, fill);
        painter.line_segment(
            [
                egui::pos2(gutter_rect.left(), y_bottom),
                egui::pos2(gutter_rect.right(), y_bottom),
            ],
            Stroke::new(1.0_f32, theme::INK),
        );
        if pitch % 12 == 0 && pps > 6.0 {
            painter.text(
                egui::pos2(gutter_rect.right() - 2.0, key_rect.center().y),
                Align2::RIGHT_CENTER,
                format!("C{}", pitch as i32 / 12 - 1),
                theme::mono(8.0),
                theme::INK,
            );
        }
    }

    // Frame lines.
    painter.line_segment(
        [
            egui::pos2(grid.left(), rect.top()),
            egui::pos2(grid.left(), rect.bottom()),
        ],
        Stroke::new(1.0_f32, theme::GRID_BAR),
    );
    painter.line_segment(
        [
            egui::pos2(rect.left(), grid.top()),
            egui::pos2(rect.right(), grid.top()),
        ],
        Stroke::new(1.0_f32, theme::GRID_BAR),
    );

    // Legend strip under the ruler, right aligned.
    painter.text(
        egui::pos2(rect.right() - 6.0, rect.top() + 8.0),
        Align2::RIGHT_CENTER,
        format!(
            "snap {:.2} · zoom {:.0}px/beat · {} notes",
            app.piano.snap,
            ppb,
            notes.len()
        ),
        theme::mono(8.5),
        theme::MUTED,
    );

    // Keep the gutter's hover cursor honest.
    if resp.hovered() && grid.contains(resp.hover_pos().unwrap_or(grid.center())) {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
    }
}

/* ───────────────────────── helpers ───────────────────────── */

fn beat_at(x: f32, grid: Rect, scroll: f32, px_per_beat: f32) -> f32 {
    scroll + (x - grid.left()) / px_per_beat.max(0.001)
}

fn pitch_at(y: f32, grid: Rect, low_pitch: u8, px_per_semitone: f32) -> u8 {
    let value = low_pitch as f32 + ((grid.bottom() - y) / px_per_semitone.max(0.001)).floor();
    value.clamp(0.0, 127.0) as u8
}

fn note_rect(note: &Note, grid: Rect, scroll: f32, ppb: f32, low: u8, pps: f32) -> Rect {
    let x0 = grid.left() + (note.start - scroll) * ppb;
    let x1 = x0 + note.length.max(0.05) * ppb;
    let y1 = grid.bottom() - (note.pitch as f32 - low as f32) * pps;
    let y0 = y1 - pps;
    Rect::from_min_max(egui::pos2(x0, y0), egui::pos2(x1, y1))
}

fn hit(
    notes: &[Note],
    pos: Pos2,
    grid: Rect,
    scroll: f32,
    ppb: f32,
    low: u8,
    pps: f32,
) -> Option<(usize, bool)> {
    for (index, note) in notes.iter().enumerate().rev() {
        let r = note_rect(note, grid, scroll, ppb, low, pps);
        if r.contains(pos) {
            return Some((index, pos.x > r.right() - EDGE));
        }
    }
    None
}

fn snap_floor(value: f32, step: f32) -> f32 {
    if step <= 0.0 {
        return value;
    }
    (value / step).floor() * step
}

fn snap_round(value: f32, step: f32) -> f32 {
    if step <= 0.0 {
        return value;
    }
    (value / step).round() * step
}
