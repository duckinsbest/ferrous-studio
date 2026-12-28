//! Visual identity: palette, typography and the egui style install pass.
//!
//! Modelled on the classic tracker layout: neutral greys, an amber accent for
//! anything active, and round LED-style toggles in the step sequencer.

use egui::{Color32, FontId, Rounding, Stroke, TextStyle, Vec2};

/* ───────────────────────────── palette ───────────────────────────── */

/// Deepest background, used behind the editors.
pub const INK: Color32 = Color32::from_rgb(0x1a, 0x1a, 0x1a);
/// Panel background.
pub const PANEL: Color32 = Color32::from_rgb(0x2b, 0x2b, 0x2b);
/// Raised surface inside a panel (strip backgrounds, widget fills).
pub const PANEL_HI: Color32 = Color32::from_rgb(0x36, 0x36, 0x36);
/// Highest surface (hovered rows, popups).
pub const PANEL_TOP: Color32 = Color32::from_rgb(0x44, 0x44, 0x44);
/// Primary text.
pub const BONE: Color32 = Color32::from_rgb(0xdc, 0xdc, 0xdc);
/// Secondary / disabled text.
pub const MUTED: Color32 = Color32::from_rgb(0x92, 0x92, 0x92);
/// Hairline separators and grid lines.
pub const GRID: Color32 = Color32::from_rgb(0x3a, 0x3a, 0x3a);
/// Stronger grid line, every bar.
pub const GRID_BAR: Color32 = Color32::from_rgb(0x52, 0x52, 0x52);
/// Primary accent: amber, used for anything active.
pub const BLUE: Color32 = Color32::from_rgb(0xf5, 0xa6, 0x23);
/// Secondary accent: the FL selection blue.
pub const AMBER: Color32 = Color32::from_rgb(0x4a, 0x9e, 0xff);
/// Alarm, record, mute, clipping.
pub const RED: Color32 = Color32::from_rgb(0xe0, 0x45, 0x45);
/// Tertiary accent, automation and sends.
pub const VIOLET: Color32 = Color32::from_rgb(0x9b, 0x7c, 0xd8);
/// Rising meter colour.
pub const MINT: Color32 = Color32::from_rgb(0x5f, 0xc9, 0x6a);

/* ───────────────────────────── helpers ───────────────────────────── */

/// Monospace font at the given point size — the only typeface in the app.
pub fn mono(size: f32) -> FontId {
    FontId::monospace(size)
}

/// Human-readable name for a MIDI pitch, e.g. `C#4`.
pub fn pitch_name(pitch: u8) -> String {
    const NAMES: [&str; 12] = [
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
    ];
    let octave = pitch as i32 / 12 - 1;
    format!("{}{}", NAMES[(pitch % 12) as usize], octave)
}

/// `true` when the pitch is a black key.
pub fn is_black_key(pitch: u8) -> bool {
    matches!(pitch % 12, 1 | 3 | 6 | 8 | 10)
}

/// Frame used by every outer panel: flat fill, hairline edge, no rounding.
pub fn panel_frame() -> egui::Frame {
    egui::Frame::none()
        .fill(PANEL)
        .inner_margin(egui::Margin::symmetric(7.0, 5.0))
        .stroke(Stroke::new(1.0_f32, GRID))
}

/// Frame for the darkest editor surfaces.
pub fn editor_frame() -> egui::Frame {
    egui::Frame::none()
        .fill(INK)
        .inner_margin(egui::Margin::same(0.0))
}

/// Frame for a raised sub-surface (a strip, a device block).
pub fn sub_frame() -> egui::Frame {
    egui::Frame::none()
        .fill(PANEL_HI)
        .inner_margin(egui::Margin::symmetric(5.0, 4.0))
        .rounding(Rounding::same(2.0))
        .stroke(Stroke::new(1.0_f32, GRID))
}

/// A 1px horizontal rule spanning the available width.
pub fn hrule(ui: &mut egui::Ui) {
    let width = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 1.0), egui::Sense::hover());
    ui.painter().line_segment(
        [rect.left_center(), rect.right_center()],
        Stroke::new(1.0_f32, GRID),
    );
}

/// A 1px vertical rule filling the remaining height.
pub fn vrule(ui: &mut egui::Ui) {
    let height = ui.available_height();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(1.0, height), egui::Sense::hover());
    ui.painter().line_segment(
        [rect.center_top(), rect.center_bottom()],
        Stroke::new(1.0_f32, GRID),
    );
}

/// Inline caption, for use inside a horizontal row.
pub fn caption(ui: &mut egui::Ui, text: &str) {
    ui.add(
        egui::Label::new(
            egui::RichText::new(text.to_uppercase())
                .font(mono(9.0))
                .color(MUTED),
        )
        .selectable(false),
    );
}

/// Full-width section header, for use in a vertical stack.
///
/// A dark bar with an amber left edge — the FL panel-header shape.
pub fn section(ui: &mut egui::Ui, text: &str) {
    let width = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 18.0), egui::Sense::hover());

    ui.painter().rect_filled(rect, 0.0, PANEL_HI);
    ui.painter().rect_filled(
        egui::Rect::from_min_size(rect.left_top(), Vec2::new(2.0, rect.height())),
        0.0,
        BLUE,
    );
    ui.painter().text(
        rect.left_center() + Vec2::new(9.0, 0.0),
        egui::Align2::LEFT_CENTER,
        text.to_uppercase(),
        mono(9.5),
        BONE,
    );
    ui.add_space(3.0);
}

/// Draws a round LED toggle, the step-sequencer primitive.
///
/// Returns the response so the caller can read `clicked()`.
pub fn led(ui: &mut egui::Ui, on: bool, color: Color32, diameter: f32) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(diameter), egui::Sense::click());
    let c = rect.center();
    let r = diameter * 0.42;

    // socket
    ui.painter()
        .circle_filled(c, r, if resp.hovered() { PANEL_TOP } else { INK });
    ui.painter()
        .circle_stroke(c, r, Stroke::new(1.0_f32, GRID_BAR));

    if on {
        ui.painter().circle_filled(c, r * 0.72, color);
        // a soft rim so the LED reads as lit rather than painted
        ui.painter()
            .circle_stroke(c, r * 0.72, Stroke::new(1.0_f32, color.gamma_multiply(0.5)));
    } else if resp.hovered() {
        ui.painter()
            .circle_filled(c, r * 0.55, color.gamma_multiply(0.25));
    }

    resp
}

/* ───────────────────────────── install ───────────────────────────── */

/// Installs the palette, typography and spacing on the given context.
///
/// Called exactly once at startup, before the first frame.
pub fn install(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();

    let mut visuals = egui::Visuals::dark();
    visuals.override_text_color = Some(BONE);
    visuals.panel_fill = PANEL;
    visuals.window_fill = PANEL;
    visuals.extreme_bg_color = INK;
    visuals.faint_bg_color = PANEL_HI;
    visuals.code_bg_color = INK;
    visuals.window_rounding = Rounding::same(3.0);
    visuals.menu_rounding = Rounding::same(3.0);
    visuals.window_stroke = Stroke::new(1.0_f32, GRID_BAR);
    visuals.selection.bg_fill = BLUE.gamma_multiply(0.40);
    visuals.selection.stroke = Stroke::new(1.0_f32, BLUE);
    visuals.hyperlink_color = AMBER;
    visuals.warn_fg_color = BLUE;
    visuals.error_fg_color = RED;
    visuals.striped = true;

    let w = &mut visuals.widgets;
    for widget in [
        &mut w.noninteractive,
        &mut w.inactive,
        &mut w.hovered,
        &mut w.active,
        &mut w.open,
    ] {
        widget.rounding = Rounding::same(2.0);
        widget.expansion = 0.0;
    }
    w.noninteractive.bg_fill = PANEL;
    w.noninteractive.weak_bg_fill = PANEL;
    w.noninteractive.bg_stroke = Stroke::new(1.0_f32, GRID);
    w.noninteractive.fg_stroke = Stroke::new(1.0_f32, MUTED);

    w.inactive.bg_fill = PANEL_HI;
    w.inactive.weak_bg_fill = PANEL_HI;
    w.inactive.bg_stroke = Stroke::new(1.0_f32, GRID_BAR);
    w.inactive.fg_stroke = Stroke::new(1.0_f32, BONE);

    w.hovered.bg_fill = PANEL_TOP;
    w.hovered.weak_bg_fill = PANEL_TOP;
    w.hovered.bg_stroke = Stroke::new(1.0_f32, BLUE.gamma_multiply(0.75));
    w.hovered.fg_stroke = Stroke::new(1.0_f32, BONE);

    w.active.bg_fill = BLUE.gamma_multiply(0.45);
    w.active.weak_bg_fill = BLUE.gamma_multiply(0.45);
    w.active.bg_stroke = Stroke::new(1.0_f32, BLUE);
    w.active.fg_stroke = Stroke::new(1.0_f32, BONE);

    w.open.bg_fill = PANEL_TOP;
    w.open.weak_bg_fill = PANEL_TOP;
    w.open.bg_stroke = Stroke::new(1.0_f32, GRID_BAR);
    w.open.fg_stroke = Stroke::new(1.0_f32, BONE);

    style.visuals = visuals;

    style.text_styles = [
        (TextStyle::Small, mono(10.0)),
        (TextStyle::Body, mono(12.0)),
        (TextStyle::Button, mono(11.5)),
        (TextStyle::Heading, mono(14.0)),
        (TextStyle::Monospace, mono(12.0)),
    ]
    .into();

    style.spacing.item_spacing = Vec2::new(4.0, 3.0);
    style.spacing.button_padding = Vec2::new(6.0, 3.0);
    style.spacing.interact_size = Vec2::new(20.0, 17.0);
    style.spacing.slider_width = 110.0;
    style.spacing.indent = 9.0;
    style.spacing.window_margin = egui::Margin::same(7.0);
    style.spacing.menu_margin = egui::Margin::same(5.0);
    style.animation_time = 0.06;

    ctx.set_style(style);
}
