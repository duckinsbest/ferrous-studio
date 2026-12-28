//! Top transport bar: transport buttons, tempo, position, loop and master meter.

use egui::Vec2;

use crate::app::App;
use crate::{theme, widgets};

/// Formats a beat position as `bar:beat:tick` (four beats per bar, 960 ticks).
pub fn position_text(beats: f64) -> String {
    let beats = beats.max(0.0);
    let bar = (beats / 4.0).floor() as i64 + 1;
    let beat = (beats % 4.0).floor() as i64 + 1;
    let ticks = ((beats.fract() * 960.0).floor() as i64).clamp(0, 959);
    format!("{bar:>3}:{beat}:{ticks:03}")
}

/// Draws the transport bar.
pub fn show(app: &mut App, ui: &mut egui::Ui) {
    ui.horizontal_centered(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(3.0, 2.0);

        // ── transport ────────────────────────────────────────────────
        let playing = app.engine.is_playing();
        let play = widgets::toggle(ui, playing, "▶", theme::MINT);
        if play.clicked() {
            app.engine.toggle();
            app.status = if app.engine.is_playing() {
                String::from("playing")
            } else {
                String::from("stopped")
            };
        }
        let stop = widgets::toggle(ui, false, "■", theme::RED);
        if stop.clicked() {
            app.engine.stop();
            app.engine.seek(0.0);
            app.status = String::from("stopped");
        }
        if widgets::toggle(ui, false, "⏮", theme::MUTED).clicked() {
            app.engine.seek(0.0);
        }

        theme::vrule(ui);

        // ── position ─────────────────────────────────────────────────
        let beats = app.engine.position_beats();
        ui.add(
            egui::Label::new(
                egui::RichText::new(position_text(beats))
                    .font(theme::mono(16.0))
                    .color(theme::BONE),
            )
            .selectable(false),
        );
        ui.add(
            egui::Label::new(
                egui::RichText::new("bar:beat:tick")
                    .font(theme::mono(8.5))
                    .color(theme::MUTED),
            )
            .selectable(false),
        );

        theme::vrule(ui);

        // ── tempo / swing ────────────────────────────────────────────
        theme::caption(ui, "bpm");
        let bpm_resp = ui.add(
            egui::DragValue::new(&mut app.engine.song_mut().bpm)
                .range(40.0..=300.0)
                .speed(0.5)
                .fixed_decimals(1)
                .min_decimals(1),
        );
        app.edited("bpm", &bpm_resp);

        theme::caption(ui, "swing");
        let swing_resp = ui.add(
            egui::DragValue::new(&mut app.engine.song_mut().swing)
                .range(0.0..=1.0)
                .speed(0.005)
                .fixed_decimals(2),
        );
        app.edited("swing", &swing_resp);

        theme::vrule(ui);

        // ── loop ─────────────────────────────────────────────────────
        let loop_on = app.engine.song().loop_enabled;
        if widgets::toggle(ui, loop_on, "loop", theme::AMBER).clicked() {
            app.begin_edit();
            app.engine.song_mut().loop_enabled = !loop_on;
        }
        let (mut ls, mut le) = {
            let song = app.engine.song();
            (song.loop_start, song.loop_end)
        };
        let ls_resp = ui.add(
            egui::DragValue::new(&mut ls)
                .range(0.0..=512.0)
                .speed(0.1)
                .prefix("in ")
                .fixed_decimals(2),
        );
        if ls_resp.changed() {
            app.begin_edit_keyed("loop");
            let end = app.engine.song().loop_end;
            let song = app.engine.song_mut();
            song.loop_start = ls.clamp(0.0, (end - 0.25).max(0.0));
        }
        let le_resp = ui.add(
            egui::DragValue::new(&mut le)
                .range(0.25..=1024.0)
                .speed(0.1)
                .prefix("out ")
                .fixed_decimals(2),
        );
        if le_resp.changed() {
            app.begin_edit_keyed("loop");
            let start = app.engine.song().loop_start;
            let song = app.engine.song_mut();
            song.loop_end = le.max(start + 0.25);
        }

        theme::vrule(ui);

        // ── mode switch ──────────────────────────────────────────────
        let pattern_mode = app.in_pattern_mode();
        if widgets::toggle(ui, pattern_mode, "pattern", theme::BLUE).clicked() {
            app.set_pattern_mode(true);
        }
        if widgets::toggle(ui, !pattern_mode, "song", theme::VIOLET).clicked() {
            app.set_pattern_mode(false);
        }

        // ── right hand side: meter + status ──────────────────────────
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing = Vec2::new(3.0, 2.0);

            let audio_ok = app.engine.audio_running();
            let (dot, label) = if audio_ok {
                (theme::MINT, "audio")
            } else {
                (theme::RED, "no audio")
            };
            ui.add(
                egui::Label::new(
                    egui::RichText::new(format!("● {label}"))
                        .font(theme::mono(9.0))
                        .color(dot),
                )
                .selectable(false),
            );

            ui.add(
                egui::Label::new(
                    egui::RichText::new(format!("{:.1} ms", app.frame_ms))
                        .font(theme::mono(9.0))
                        .color(theme::MUTED),
                )
                .selectable(false),
            );

            let peak = app.engine.master_peak().clamp(0.0, 1.0);
            widgets::meter(ui, peak, Vec2::new(86.0, 11.0), true);
            ui.add(
                egui::Label::new(
                    egui::RichText::new("master")
                        .font(theme::mono(9.0))
                        .color(theme::MUTED),
                )
                .selectable(false),
            );
        });
    });
}
