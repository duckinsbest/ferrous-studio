//! Centre tab: 64-cell step sequencer for drum and sampler channels.

use egui::{Align2, Color32, PointerButton, Rect, Sense, Stroke, Vec2};
use fs_model::{ChannelKind, MAX_STEPS};

use crate::app::App;
use crate::theme;

/// Label column width, in points.
const LABEL_W: f32 = 104.0;
/// Height of one channel row, in points.
const ROW_H: f32 = 24.0;

/// Step sequencer interaction state.
#[derive(Default)]
pub struct StepSeqState {
    /// In-flight velocity drag: channel, step, press Y, base velocity.
    pub drag: Option<(u32, usize, f32, u8)>,
    /// Index of the step under the pointer, for the status bar.
    pub hover_step: Option<usize>,
}

/// Draws the step sequencer.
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

    let (pattern_len, rows, channels) = {
        let song = app.engine.song();
        let Some(pattern) = song.pattern(pattern_id) else {
            return;
        };
        let rows: Vec<(u32, Vec<u8>)> = song
            .channels
            .iter()
            .filter(|c| matches!(c.kind, ChannelKind::Drum(_) | ChannelKind::Sampler(_)))
            .map(|c| {
                let data = pattern
                    .steps
                    .iter()
                    .find(|r| r.channel_id == c.id)
                    .map(|r| r.data.clone())
                    .unwrap_or_else(|| vec![0u8; MAX_STEPS]);
                (c.id, data)
            })
            .collect();
        let channels: Vec<(u32, String, Color32, bool)> = song
            .channels
            .iter()
            .filter(|c| matches!(c.kind, ChannelKind::Drum(_) | ChannelKind::Sampler(_)))
            .map(|c| {
                (
                    c.id,
                    c.name.clone(),
                    Color32::from_rgb(c.color[0], c.color[1], c.color[2]),
                    matches!(c.kind, ChannelKind::Drum(_)),
                )
            })
            .collect();
        (pattern.length, rows, channels)
    };

    let steps = ((pattern_len * 4.0).round() as usize).clamp(1, MAX_STEPS);
    let available = ui.available_size();
    let (rect, resp) = ui.allocate_exact_size(available, Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, theme::INK);

    // Header ruler.
    let cell_w = ((rect.width() - LABEL_W - 4.0) / steps as f32).max(3.0);
    let header_h = 15.0;
    let grid_top = rect.top() + header_h + 2.0;
    painter.rect_filled(
        Rect::from_min_max(rect.min, egui::pos2(rect.right(), grid_top)),
        0.0,
        theme::PANEL,
    );
    for s in 0..steps {
        let x = rect.left() + LABEL_W + s as f32 * cell_w;
        let bar = s / 16;
        let beat = (s / 4) % 4;
        if s % 4 == 0 {
            let label = if s % 16 == 0 {
                format!("{}", bar + 1)
            } else {
                format!("{}.{}", bar + 1, beat + 1)
            };
            painter.text(
                egui::pos2(x + 2.0, rect.top() + header_h * 0.5),
                Align2::LEFT_CENTER,
                label,
                theme::mono(8.5),
                if s % 16 == 0 {
                    theme::BONE
                } else {
                    theme::MUTED
                },
            );
        }
    }

    if channels.is_empty() {
        painter.text(
            egui::pos2(rect.left() + 8.0, grid_top + 14.0),
            Align2::LEFT_CENTER,
            "no drum or sampler channels — add one in the rack",
            theme::mono(10.0),
            theme::MUTED,
        );
        return;
    }

    // Playhead column.
    let position = app.engine.position_beats() as f32;
    let local = if app.in_pattern_mode() {
        position % pattern_len.max(0.25)
    } else {
        position % pattern_len.max(0.25)
    };
    let play_step = ((local * 4.0).floor() as usize) % steps;
    let play_x = rect.left() + LABEL_W + play_step as f32 * cell_w;

    let mut edited_rows: Vec<(u32, usize, u8)> = Vec::new();
    let mut row_rects: Vec<(u32, Rect)> = Vec::new();

    for (row_index, (channel_id, data)) in rows.iter().enumerate() {
        let y = grid_top + row_index as f32 * ROW_H;
        if y > rect.bottom() {
            break;
        }
        let row_rect = Rect::from_min_max(
            egui::pos2(rect.left(), y),
            egui::pos2(rect.right(), (y + ROW_H).min(rect.bottom())),
        );
        if row_index % 2 == 0 {
            painter.rect_filled(row_rect, 0.0, Color32::from_rgb(0x11, 0x0f, 0x16));
        }

        let (_, name, color, is_drum) = channels
            .iter()
            .find(|(id, _, _, _)| id == channel_id)
            .cloned()
            .unwrap_or((*channel_id, String::from("?"), theme::BLUE, true));

        // Label cell.
        let label_rect = Rect::from_min_max(
            row_rect.min,
            egui::pos2(rect.left() + LABEL_W - 4.0, row_rect.bottom()),
        );
        painter.rect_filled(
            label_rect.shrink2(Vec2::new(0.0, 1.0)),
            0.0,
            theme::PANEL_HI,
        );
        painter.rect_filled(
            Rect::from_min_size(
                egui::pos2(label_rect.left() + 2.0, label_rect.top() + 4.0),
                Vec2::new(3.0, label_rect.height() - 8.0),
            ),
            0.0,
            color,
        );
        painter.text(
            egui::pos2(label_rect.left() + 9.0, label_rect.center().y),
            Align2::LEFT_CENTER,
            &name,
            theme::mono(9.5),
            if is_drum { theme::BONE } else { theme::VIOLET },
        );

        // Cells.
        for s in 0..steps {
            let x = rect.left() + LABEL_W + s as f32 * cell_w;
            let cell = Rect::from_min_max(
                egui::pos2(x + 1.0, row_rect.top() + 3.0),
                egui::pos2(x + cell_w - 1.0, row_rect.bottom() - 3.0),
            );
            if cell.width() < 1.0 {
                continue;
            }
            let velocity = data[s];
            let on = velocity > 0;
            let beat_start = s % 4 == 0;
            let base = if on {
                color.gamma_multiply(0.35 + 0.65 * (velocity as f32 / 127.0))
            } else if beat_start {
                theme::PANEL_TOP
            } else {
                theme::PANEL_HI
            };
            painter.rect_filled(cell, 1.0, base);
            painter.rect_stroke(
                cell,
                1.0,
                Stroke::new(
                    1.0_f32,
                    if on {
                        color.gamma_multiply(0.9)
                    } else if beat_start {
                        theme::GRID_BAR
                    } else {
                        theme::GRID
                    },
                ),
            );
            if on && cell.height() > 8.0 {
                let h = (cell.height() - 2.0) * (velocity as f32 / 127.0);
                painter.rect_filled(
                    Rect::from_min_max(
                        egui::pos2(cell.left() + 1.0, cell.bottom() - 1.0 - h),
                        egui::pos2(cell.right() - 1.0, cell.bottom() - 1.0),
                    ),
                    0.0,
                    theme::BONE.gamma_multiply(0.35),
                );
            }
        }

        // Playhead slice over this row.
        if play_step < steps {
            painter.rect_filled(
                Rect::from_min_max(
                    egui::pos2(play_x, row_rect.top()),
                    egui::pos2(play_x + cell_w, row_rect.bottom()),
                ),
                0.0,
                theme::MINT.gamma_multiply(0.10),
            );
        }

        row_rects.push((*channel_id, row_rect));
    }

    // Playhead line, limited to the populated rows.
    let rows_bottom = (grid_top + rows.len() as f32 * ROW_H).min(rect.bottom());
    painter.line_segment(
        [
            egui::pos2(play_x, grid_top),
            egui::pos2(play_x, rows_bottom),
        ],
        Stroke::new(1.0_f32, theme::MINT),
    );

    /* ───────────────────────── input ───────────────────────── */

    let step_at = |x: f32| -> Option<usize> {
        if x < rect.left() + LABEL_W {
            return None;
        }
        let s = ((x - rect.left() - LABEL_W) / cell_w).floor();
        if s < 0.0 || s >= steps as f32 {
            None
        } else {
            Some(s as usize)
        }
    };

    for (channel_id, row_rect) in row_rects {
        let row_resp = ui.interact(
            row_rect,
            ui.id().with(("step-row", channel_id, pattern_id)),
            Sense::click_and_drag(),
        );

        if row_resp.hovered() {
            if let Some(pos) = row_resp.hover_pos() {
                if let Some(step) = step_at(pos.x) {
                    app.steps.hover_step = Some(step);
                    app.hover = Some(format!(
                        "step {} · 1/{} · channel {}",
                        step + 1,
                        if step % 4 == 0 { "4" } else { "16" },
                        channel_id
                    ));
                }
            }
        }

        if row_resp.drag_started_by(PointerButton::Primary) {
            if let Some(pos) = row_resp.interact_pointer_pos() {
                if let Some(step) = step_at(pos.x) {
                    let base = rows
                        .iter()
                        .find(|(id, _)| *id == channel_id)
                        .map(|(_, data)| data[step])
                        .unwrap_or(0);
                    app.steps.drag = Some((channel_id, step, pos.y, base));
                }
            }
        }

        if row_resp.dragged_by(PointerButton::Primary) {
            if let (Some((ch, step, y0, base)), Some(pos)) =
                (app.steps.drag, row_resp.interact_pointer_pos())
            {
                if ch == channel_id {
                    let dy = y0 - pos.y;
                    let velocity = (base as f32 + dy * 2.0).clamp(1.0, 127.0) as u8;
                    edited_rows.push((channel_id, step, velocity));
                }
            }
        }

        if row_resp.clicked_by(PointerButton::Primary) {
            if let Some(pos) = row_resp.interact_pointer_pos() {
                if let Some(step) = step_at(pos.x) {
                    let current = rows
                        .iter()
                        .find(|(id, _)| *id == channel_id)
                        .map(|(_, data)| data[step])
                        .unwrap_or(0);
                    let next = if current > 0 { 0 } else { 110 };
                    edited_rows.push((channel_id, step, next));
                } else {
                    // Clicking the label auditions the channel.
                    app.preview(60, 100);
                }
            }
        }

        if row_resp.drag_stopped_by(PointerButton::Primary) {
            app.steps.drag = None;
        }
    }

    /* ───────────────────────── commit ───────────────────────── */

    if !edited_rows.is_empty() {
        app.begin_edit_keyed("steps");
        if let Some(pattern) = app.engine.song_mut().pattern_mut(pattern_id) {
            for (channel_id, step, velocity) in edited_rows {
                if step < MAX_STEPS {
                    pattern.row_mut(channel_id).data[step] = velocity;
                }
            }
        }
    }

    // Footer hint.
    painter.text(
        egui::pos2(rect.left() + 6.0, rect.bottom() - 7.0),
        Align2::LEFT_CENTER,
        format!(
            "{} rows · {} steps · click toggles · drag vertically sets velocity",
            channels.len(),
            steps
        ),
        theme::mono(8.5),
        theme::MUTED,
    );

    let _ = resp;
}
