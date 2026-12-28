//! Centre tab: arrangement / playlist timeline of pattern clips.

use egui::{Align2, Color32, PointerButton, Rect, Sense, Stroke, Vec2};
use fs_model::Clip;

use crate::app::App;
use crate::theme;

/// Width of the track header column, in points.
const HEADER_W: f32 = 96.0;
/// Height of the beat ruler, in points.
const RULER_H: f32 = 18.0;
/// Height of one track lane, in points.
const LANE_H: f32 = 46.0;

/// Arrangement view and drag state.
pub struct ArrangementState {
    /// Horizontal zoom, in points per beat.
    pub px_per_beat: f32,
    /// Leftmost visible beat.
    pub scroll_beat: f32,
    /// Active gesture.
    pub drag: Option<ClipDrag>,
    /// Currently selected clip id.
    pub selected_clip: Option<u32>,
}

impl Default for ArrangementState {
    fn default() -> Self {
        Self {
            px_per_beat: 26.0,
            scroll_beat: 0.0,
            drag: None,
            selected_clip: None,
        }
    }
}

/// The gesture currently in progress.
#[derive(Clone, Copy, Debug)]
pub enum ClipDrag {
    /// Sliding a clip; `grab` is the beat offset inside the clip.
    Move { id: u32, grab: f32 },
    /// Dragging a clip's right edge.
    Resize { id: u32 },
    /// Panning the timeline.
    Pan,
}

/// Draws the arrangement.
pub fn show(app: &mut App, ui: &mut egui::Ui) {
    let original: Vec<Clip> = app.engine.song().clips.clone();
    let mut clips = original.clone();
    let song_length = app.engine.song().length;
    let loop_region = {
        let song = app.engine.song();
        (song.loop_enabled, song.loop_start, song.loop_end)
    };
    let pattern_names: Vec<(u32, String)> = app
        .engine
        .song()
        .patterns
        .iter()
        .map(|p| (p.id, p.name.clone()))
        .collect();
    let track_colors: Vec<Color32> = app
        .engine
        .song()
        .channels
        .iter()
        .map(|c| Color32::from_rgb(c.color[0], c.color[1], c.color[2]))
        .collect();
    let track_names: Vec<String> = app
        .engine
        .song()
        .channels
        .iter()
        .map(|c| c.name.clone())
        .collect();

    let lanes = clips
        .iter()
        .map(|c| c.track + 1)
        .max()
        .unwrap_or(1)
        .max(track_names.len().min(12))
        .max(6);

    let available = ui.available_size();
    let (rect, resp) = ui.allocate_exact_size(available, Sense::click_and_drag());
    let grid = Rect::from_min_max(
        egui::pos2(rect.left() + HEADER_W, rect.top() + RULER_H),
        egui::pos2(rect.right() - 1.0, rect.bottom() - 1.0),
    );
    let ppb = app.arrange.px_per_beat;
    let scroll = app.arrange.scroll_beat;

    let beat_at = |x: f32| -> f32 { scroll + (x - grid.left()) / ppb.max(0.001) };
    let x_at = |beat: f32| -> f32 { grid.left() + (beat - scroll) * ppb };
    let lane_at = |y: f32| -> usize {
        (((y - grid.top()) / LANE_H).floor().max(0.0) as usize).min(lanes.saturating_sub(1))
    };

    /* ───────────────────────── input ───────────────────────── */

    if let Some(pos) = resp.interact_pointer_pos() {
        if resp.drag_started_by(PointerButton::Primary) {
            if pos.x >= grid.left() {
                if let Some(clip) = clip_at(&clips, pos, grid, ppb, scroll) {
                    app.arrange.drag = Some(ClipDrag::Move {
                        id: clip.id,
                        grab: beat_at(pos.x) - clip.start,
                    });
                    app.arrange.selected_clip = Some(clip.id);
                } else {
                    app.arrange.drag = Some(ClipDrag::Pan);
                }
            }
        }
        if resp.drag_started_by(PointerButton::Secondary) {
            if pos.x >= grid.left() {
                if let Some(clip) = clip_at(&clips, pos, grid, ppb, scroll) {
                    app.arrange.drag = Some(ClipDrag::Resize { id: clip.id });
                    app.arrange.selected_clip = Some(clip.id);
                }
            }
        }
    }

    if resp.dragged_by(PointerButton::Primary) {
        if let (Some(pos), Some(drag)) = (resp.interact_pointer_pos(), app.arrange.drag) {
            match drag {
                ClipDrag::Move { id, grab } => {
                    let lane = lane_at(pos.y);
                    let start = snap_round((beat_at(pos.x) - grab).max(0.0), 0.25);
                    if let Some(clip) = clips.iter_mut().find(|c| c.id == id) {
                        clip.start = start;
                        clip.track = lane;
                    }
                }
                ClipDrag::Pan => {
                    app.arrange.scroll_beat =
                        (app.arrange.scroll_beat - resp.drag_delta().x / ppb).max(0.0);
                }
                ClipDrag::Resize { .. } => {}
            }
        }
    }

    if resp.dragged_by(PointerButton::Secondary) {
        if let (Some(pos), Some(ClipDrag::Resize { id })) =
            (resp.interact_pointer_pos(), app.arrange.drag)
        {
            let end = snap_round(beat_at(pos.x).max(0.25), 0.25);
            if let Some(clip) = clips.iter_mut().find(|c| c.id == id) {
                clip.length = (end - clip.start).max(0.25);
            }
        }
    }

    if resp.drag_stopped_by(PointerButton::Primary)
        || resp.drag_stopped_by(PointerButton::Secondary)
    {
        app.arrange.drag = None;
    }

    if resp.double_clicked_by(PointerButton::Primary) {
        if let Some(pos) = resp.interact_pointer_pos() {
            if pos.x >= grid.left() {
                if let Some(clip) = clip_at(&clips, pos, grid, ppb, scroll) {
                    app.open_pattern(clip.pattern_id);
                    app.status = format!("opened pattern {}", clip.pattern_id);
                }
            }
        }
    }

    if resp.clicked_by(PointerButton::Primary) {
        if let Some(pos) = resp.interact_pointer_pos() {
            if pos.x >= grid.left() {
                if let Some(clip) = clip_at(&clips, pos, grid, ppb, scroll) {
                    app.arrange.selected_clip = Some(clip.id);
                } else {
                    app.arrange.selected_clip = None;
                }
            }
        }
    }

    if resp.clicked_by(PointerButton::Secondary) {
        if let Some(pos) = resp.interact_pointer_pos() {
            if pos.x < grid.left() {
                let lane = lane_at(pos.y);
                if let Some(name) = track_names.get(lane) {
                    app.status = format!("track {lane} · {name}");
                }
            }
        }
    }

    if resp.hovered() {
        let wheel = ui.input(|i| i.raw_scroll_delta);
        if wheel.y.abs() > 0.01 {
            let pos = resp.hover_pos().unwrap_or(grid.center());
            let anchor = beat_at(pos.x);
            app.arrange.px_per_beat =
                (app.arrange.px_per_beat * (wheel.y * 0.0015).exp()).clamp(6.0, 160.0);
            app.arrange.scroll_beat =
                (anchor - (pos.x - grid.left()) / app.arrange.px_per_beat).max(0.0);
        }
    }

    if let Some(pos) = resp.hover_pos() {
        if grid.contains(pos) {
            app.hover = Some(format!(
                "bar {:.0} · lane {} · {} clips",
                beat_at(pos.x) / 4.0 + 1.0,
                lane_at(pos.y) + 1,
                clips.len()
            ));
        }
    }

    /* ───────────────────────── commit ───────────────────────── */

    if clips != original {
        app.begin_edit_keyed("clips");
        app.engine.song_mut().clips = clips.clone();
    }

    /* ───────────────────────── paint ───────────────────────── */

    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, theme::INK);

    // Lane stripes.
    for lane in 0..lanes {
        let y = grid.top() + lane as f32 * LANE_H;
        let lane_rect = Rect::from_min_max(
            egui::pos2(rect.left(), y),
            egui::pos2(rect.right(), (y + LANE_H).min(rect.bottom())),
        );
        painter.rect_filled(
            lane_rect,
            0.0,
            if lane % 2 == 0 {
                Color32::from_rgb(0x10, 0x0e, 0x15)
            } else {
                Color32::from_rgb(0x0d, 0x0c, 0x12)
            },
        );
        painter.line_segment(
            [egui::pos2(rect.left(), y), egui::pos2(rect.right(), y)],
            Stroke::new(1.0_f32, theme::GRID),
        );

        // Header.
        let header = Rect::from_min_max(
            egui::pos2(rect.left(), y),
            egui::pos2(
                rect.left() + HEADER_W - 2.0,
                (y + LANE_H).min(rect.bottom()),
            ),
        );
        painter.rect_filled(header.shrink2(Vec2::new(0.0, 1.0)), 0.0, theme::PANEL_HI);
        let color = track_colors.get(lane).copied().unwrap_or(theme::MUTED);
        painter.rect_filled(
            Rect::from_min_size(
                egui::pos2(header.left() + 3.0, header.top() + 6.0),
                Vec2::new(3.0, (header.height() - 12.0).max(1.0)),
            ),
            0.0,
            color,
        );
        painter.text(
            egui::pos2(header.left() + 10.0, header.center().y),
            Align2::LEFT_CENTER,
            track_names
                .get(lane)
                .cloned()
                .unwrap_or_else(|| format!("track {}", lane + 1)),
            theme::mono(9.0),
            theme::BONE,
        );
    }

    // Loop region.
    if loop_region.0 {
        let x0 = x_at(loop_region.1).max(grid.left());
        let x1 = x_at(loop_region.2).min(grid.right());
        if x1 > x0 {
            painter.rect_filled(
                Rect::from_min_max(egui::pos2(x0, grid.top()), egui::pos2(x1, grid.bottom())),
                0.0,
                theme::AMBER.gamma_multiply(0.055),
            );
            for x in [x0, x1] {
                painter.line_segment(
                    [egui::pos2(x, grid.top()), egui::pos2(x, grid.bottom())],
                    Stroke::new(1.0_f32, theme::AMBER.gamma_multiply(0.55)),
                );
            }
        }
    }

    // Beat grid.
    let step = if ppb > 60.0 { 1.0 } else { 4.0 };
    let mut b = (scroll / step).floor() * step;
    while b <= scroll + grid.width() / ppb {
        let x = x_at(b);
        let bar = (b % 4.0).abs() < 1e-3;
        painter.line_segment(
            [egui::pos2(x, grid.top()), egui::pos2(x, grid.bottom())],
            Stroke::new(
                1.0_f32,
                if bar {
                    theme::GRID_BAR
                } else {
                    theme::GRID.gamma_multiply(0.5)
                },
            ),
        );
        b += step;
    }

    // Song end.
    let end_x = x_at(song_length);
    if end_x > grid.left() && end_x < grid.right() {
        painter.line_segment(
            [
                egui::pos2(end_x, grid.top()),
                egui::pos2(end_x, grid.bottom()),
            ],
            Stroke::new(1.0_f32, theme::RED.gamma_multiply(0.5)),
        );
    }

    // Clips.
    for clip in &clips {
        let x0 = x_at(clip.start);
        let x1 = x_at(clip.start + clip.length);
        let y = grid.top() + clip.track as f32 * LANE_H;
        let clip_rect = Rect::from_min_max(
            egui::pos2(x0 + 1.0, y + 3.0),
            egui::pos2(x1 - 1.0, (y + LANE_H - 3.0).min(grid.bottom())),
        );
        if clip_rect.right() < grid.left() || clip_rect.left() > grid.right() {
            continue;
        }
        let visible = clip_rect.intersect(grid);
        let color = track_colors.get(clip.track).copied().unwrap_or(theme::BLUE);
        let selected = app.arrange.selected_clip == Some(clip.id);
        painter.rect_filled(visible, 2.0, color.gamma_multiply(0.35));
        painter.rect_stroke(
            visible,
            2.0,
            Stroke::new(1.0_f32, if selected { theme::BONE } else { color }),
        );
        // Header band inside the clip.
        if visible.width() > 8.0 {
            painter.rect_filled(
                Rect::from_min_max(
                    visible.min,
                    egui::pos2(
                        visible.right(),
                        (visible.top() + 10.0).min(visible.bottom()),
                    ),
                ),
                2.0,
                color.gamma_multiply(0.55),
            );
        }
        if visible.width() > 34.0 {
            let name = pattern_names
                .iter()
                .find(|(id, _)| *id == clip.pattern_id)
                .map(|(_, n)| n.clone())
                .unwrap_or_else(|| format!("pattern {}", clip.pattern_id));
            painter.text(
                egui::pos2(visible.left() + 4.0, visible.top() + 5.0),
                Align2::LEFT_CENTER,
                name,
                theme::mono(8.5),
                theme::BONE,
            );
        }
    }

    // Ruler.
    painter.rect_filled(
        Rect::from_min_max(rect.min, egui::pos2(rect.right(), grid.top())),
        0.0,
        theme::PANEL,
    );
    let mut bar = (scroll / 4.0).floor() * 4.0;
    while bar <= scroll + grid.width() / ppb {
        let x = x_at(bar);
        if x >= grid.left() - 1.0 {
            painter.text(
                egui::pos2(x + 3.0, grid.top() - 9.0),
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

    // Playhead.
    let play = app.engine.position_beats() as f32;
    let px = x_at(play);
    if px >= grid.left() && px <= grid.right() {
        painter.line_segment(
            [egui::pos2(px, grid.top()), egui::pos2(px, grid.bottom())],
            Stroke::new(1.0_f32, theme::MINT),
        );
        painter.rect_filled(
            Rect::from_min_size(egui::pos2(px - 3.0, grid.top() - 6.0), Vec2::new(6.0, 6.0)),
            1.0,
            theme::MINT,
        );
    }

    // Header/grid dividers.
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

    painter.text(
        egui::pos2(rect.left() + 8.0, rect.bottom() - 8.0),
        Align2::LEFT_CENTER,
        "drag moves · right-drag resizes · double-click opens the pattern",
        theme::mono(8.5),
        theme::MUTED,
    );
}

fn clip_at(clips: &[Clip], pos: egui::Pos2, grid: Rect, ppb: f32, scroll: f32) -> Option<Clip> {
    let beat = scroll + (pos.x - grid.left()) / ppb.max(0.001);
    let lane = ((pos.y - grid.top()) / LANE_H).floor();
    if lane < 0.0 {
        return None;
    }
    let lane = lane as usize;
    clips
        .iter()
        .rev()
        .find(|c| c.track == lane && beat >= c.start && beat <= c.start + c.length)
        .copied()
}

fn snap_round(value: f32, step: f32) -> f32 {
    if step <= 0.0 {
        return value;
    }
    (value / step).round() * step
}
