//! Hand-built widgets: knobs, faders, meters, toggles and colour swatches.
//!
//! These are painted directly instead of composed from egui's stock widgets so
//! the whole surface stays square, thin and dense.

use egui::{Color32, Rect, Response, Sense, Stroke, Ui, Vec2};

use crate::theme;

/// Draws a circular knob.
///
/// Dragging vertically (with a little horizontal weight) changes `value`;
/// double-clicking resets it to `reset`; the scroll wheel trims it.
pub fn knob(
    ui: &mut Ui,
    value: &mut f32,
    min: f32,
    max: f32,
    diameter: f32,
    tint: Color32,
    reset: f32,
) -> Response {
    let (rect, mut resp) = ui.allocate_exact_size(Vec2::splat(diameter), Sense::click_and_drag());

    if resp.dragged() {
        let delta = resp.drag_delta();
        let speed = (max - min) / 140.0;
        *value = (*value - delta.y * speed + delta.x * speed * 0.25).clamp(min, max);
        resp.mark_changed();
    }
    if resp.double_clicked() {
        *value = reset.clamp(min, max);
        resp.mark_changed();
    }
    if resp.hovered() {
        let scroll = ui.input(|i| i.raw_scroll_delta.y);
        if scroll.abs() > 0.5 {
            *value = (*value + scroll * (max - min) * 0.0015).clamp(min, max);
            resp.mark_changed();
        }
    }

    let t = if (max - min).abs() < f32::EPSILON {
        0.0
    } else {
        ((*value - min) / (max - min)).clamp(0.0, 1.0)
    };
    let center = rect.center();
    let radius = (diameter * 0.5 - 2.0).max(3.0);
    let painter = ui.painter_at(rect);

    painter.circle_filled(center, radius, theme::PANEL_TOP);
    painter.circle_stroke(center, radius, Stroke::new(1.0_f32, theme::GRID));

    // 270° sweep from 135° (down-left) clockwise over the top to 45°.
    let start = 135f32.to_radians();
    let sweep = 270f32.to_radians();
    let steps = 22;
    let mut previous: Option<egui::Pos2> = None;
    for k in 0..=steps {
        let a = start + sweep * (k as f32 / steps as f32) * t;
        let p = center + Vec2::new(a.cos(), a.sin()) * radius;
        if let Some(prev) = previous {
            painter.line_segment([prev, p], Stroke::new(1.8_f32, tint));
        }
        previous = Some(p);
    }
    let a = start + sweep * t;
    painter.line_segment(
        [
            center,
            center + Vec2::new(a.cos(), a.sin()) * (radius - 1.0),
        ],
        Stroke::new(1.0_f32, theme::BONE),
    );

    if resp.hovered() {
        painter.circle_stroke(
            center,
            radius + 1.0,
            Stroke::new(1.0_f32, tint.gamma_multiply(0.6)),
        );
    }
    resp
}

/// Draws a vertical channel fader.
///
/// `value` is edited in place by dragging; the returned response reports
/// `changed()` when the value moved.
pub fn fader(
    ui: &mut Ui,
    value: &mut f32,
    min: f32,
    max: f32,
    size: Vec2,
    tint: Color32,
) -> Response {
    let (rect, mut resp) = ui.allocate_exact_size(size, Sense::click_and_drag());

    if resp.dragged() {
        let travel = (rect.height() - 14.0).max(8.0);
        let dy = -resp.drag_delta().y / travel;
        *value = (*value + dy * (max - min)).clamp(min, max);
        resp.mark_changed();
    }
    if resp.double_clicked() {
        *value = ((min + max) * 0.5).clamp(min, max);
        resp.mark_changed();
    }
    if resp.hovered() {
        let scroll = ui.input(|i| i.raw_scroll_delta.y);
        if scroll.abs() > 0.5 {
            *value = (*value + scroll * (max - min) * 0.0015).clamp(min, max);
            resp.mark_changed();
        }
    }

    let t = if (max - min).abs() < f32::EPSILON {
        0.0
    } else {
        ((*value - min) / (max - min)).clamp(0.0, 1.0)
    };
    let painter = ui.painter_at(rect);
    let rail = Rect::from_center_size(rect.center(), Vec2::new(3.0, rect.height() - 8.0));
    painter.rect_filled(rail, 0.0, theme::INK);
    painter.rect_stroke(rail, 0.0, Stroke::new(1.0_f32, theme::GRID));

    let cap_h = 10.0;
    let top = rect.bottom() - 4.0 - (rect.height() - 8.0) * t;
    let cap = Rect::from_min_max(
        egui::pos2(rect.left() + 1.0, top - cap_h * 0.5),
        egui::pos2(rect.right() - 1.0, top + cap_h * 0.5),
    );
    painter.rect_filled(cap, 1.0, theme::PANEL_TOP);
    painter.rect_stroke(cap, 1.0, Stroke::new(1.0_f32, tint));
    painter.line_segment(
        [
            egui::pos2(cap.left() + 2.0, top),
            egui::pos2(cap.right() - 2.0, top),
        ],
        Stroke::new(1.0_f32, tint),
    );
    resp
}

/// A segmented peak meter. Horizontal meters grow left to right.
pub fn meter(ui: &mut Ui, level: f32, size: Vec2, horizontal: bool) -> Response {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::hover());
    paint_meter(&ui.painter_at(rect), rect, level, horizontal);
    resp
}

/// Paints a meter into an existing rectangle (used inside custom strips).
pub fn paint_meter(painter: &egui::Painter, rect: Rect, level: f32, horizontal: bool) {
    painter.rect_filled(rect, 0.0, theme::INK);
    let level = level.clamp(0.0, 1.0);
    let segments = if horizontal { 28 } else { 18 };
    let gap = 1.0;
    for i in 0..segments {
        let t = (i as f32 + 0.5) / segments as f32;
        let on = level >= t;
        let color = if t > 0.92 {
            theme::RED
        } else if t > 0.72 {
            theme::AMBER
        } else {
            theme::MINT
        };
        let fill = if on { color } else { theme::PANEL_HI };
        let cell = if horizontal {
            let w = (rect.width() - gap * (segments as f32 - 1.0)) / segments as f32;
            Rect::from_min_size(
                egui::pos2(rect.left() + i as f32 * (w + gap), rect.top() + 1.0),
                Vec2::new(w.max(1.0), rect.height() - 2.0),
            )
        } else {
            let h = (rect.height() - gap * (segments as f32 - 1.0)) / segments as f32;
            Rect::from_min_size(
                egui::pos2(
                    rect.left() + 1.0,
                    rect.bottom() - (i + 1) as f32 * (h + gap) + gap,
                ),
                Vec2::new(rect.width() - 2.0, h.max(1.0)),
            )
        };
        painter.rect_filled(cell, 0.0, fill);
    }
    painter.rect_stroke(rect, 0.0, Stroke::new(1.0_f32, theme::GRID));
}

/// A tiny square toggle used for mute / solo / step cells.
pub fn toggle(ui: &mut Ui, on: bool, label: &str, tint: Color32) -> Response {
    let text = egui::RichText::new(label)
        .font(theme::mono(9.0))
        .color(if on { theme::INK } else { theme::MUTED });
    let fill = if on { tint } else { theme::PANEL_HI };
    let stroke = Stroke::new(1.0_f32, if on { tint } else { theme::GRID });
    ui.add(
        egui::Button::new(text)
            .fill(fill)
            .stroke(stroke)
            .rounding(egui::Rounding::same(1.0))
            .min_size(Vec2::new(15.0, 13.0)),
    )
}

/// A flat, quiet text action that only gains weight on hover.
pub fn link(ui: &mut Ui, label: &str, tint: Color32) -> Response {
    let text = egui::RichText::new(label)
        .font(theme::mono(9.5))
        .color(tint);
    ui.add(
        egui::Button::new(text)
            .frame(false)
            .min_size(Vec2::new(0.0, 12.0)),
    )
}

/// A colour swatch that can be clicked.
pub fn swatch(ui: &mut Ui, color: Color32, size: f32) -> Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(size), Sense::click());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 1.0, color);
    painter.rect_stroke(rect, 1.0, Stroke::new(1.0_f32, theme::INK));
    if resp.hovered() {
        painter.rect_stroke(rect, 1.0, Stroke::new(1.0_f32, theme::BONE));
    }
    resp
}

/// A thin horizontal value bar (used for effect mix inside narrow strips).
pub fn hbar(ui: &mut Ui, value: &mut f32, width: f32, tint: Color32) -> Response {
    let (rect, mut resp) = ui.allocate_exact_size(Vec2::new(width, 9.0), Sense::click_and_drag());
    if resp.dragged() || resp.clicked() {
        if let Some(pos) = resp.interact_pointer_pos() {
            *value = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
            resp.mark_changed();
        }
    }
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 1.0, theme::PANEL_TOP);
    painter.rect_filled(
        Rect::from_min_max(
            rect.min,
            egui::pos2(
                rect.left() + rect.width() * value.clamp(0.0, 1.0),
                rect.bottom(),
            ),
        ),
        1.0,
        tint.gamma_multiply(0.75),
    );
    painter.rect_stroke(rect, 1.0, Stroke::new(1.0_f32, theme::GRID));
    resp
}

/// Converts a linear amplitude to a short meter label in dB.
pub fn db_label(gain: f32) -> String {
    if gain <= 0.0001 {
        return String::from("-inf");
    }
    format!("{:+.1}", 20.0 * gain.log10())
}

/// Value for a small labelled drag field, right-aligned in a compact row.
pub fn labelled_drag(
    ui: &mut Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    speed: f32,
    suffix: &str,
) -> Response {
    ui.horizontal(|ui| {
        ui.add(
            egui::Label::new(
                egui::RichText::new(label)
                    .font(theme::mono(9.0))
                    .color(theme::MUTED),
            )
            .selectable(false),
        );
        ui.add(
            egui::DragValue::new(value)
                .range(range)
                .speed(speed)
                .suffix(suffix)
                .fixed_decimals(2),
        )
    })
    .inner
}
