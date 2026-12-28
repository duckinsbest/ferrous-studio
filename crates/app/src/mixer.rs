//! Centre tab: mixer console with faders, meters, sends and insert effects.

use egui::{Align, Color32, Layout, Rect, Sense, Stroke, Ui, Vec2};
use fs_model::{Effect, EffectKind, MixerTrack};

use crate::app::App;
use crate::{theme, widgets};

/// Width of a channel strip, in points.
const STRIP_W: f32 = 88.0;
/// Height of a fader, in points.

/// Mixer-local state.
pub struct MixerUi {
    /// Index of the strip under the pointer, if any.
    pub hovered: Option<usize>,
}

impl Default for MixerUi {
    fn default() -> Self {
        Self { hovered: None }
    }
}

/// Result of drawing one strip.
#[derive(Default)]
struct StripOut {
    changed: bool,
}

/// Everything a strip needs to draw, borrowed from the mixer state.
struct StripParams<'a> {
    title: &'a str,
    subtitle: &'a str,
    color: Color32,
    gain: Option<&'a mut f32>,
    pan: Option<&'a mut f32>,
    mute: Option<&'a mut bool>,
    solo: Option<&'a mut bool>,
    sends: Option<(&'a mut f32, &'a mut f32)>,
    effects: &'a mut Vec<Effect>,
    peak: f32,
    fader_h: f32,
}

/// Draws the mixer.
pub fn show(app: &mut App, ui: &mut egui::Ui) {
    let before = app.engine.song().mixer.clone();
    let mut tracks: Vec<MixerTrack> = before.tracks.clone();
    let mut aux = before.aux.clone();
    let mut master_gain = before.master_gain;
    let mut master_effects = before.master_effects.clone();

    let peaks: Vec<f32> = (0..tracks.len())
        .map(|i| app.engine.track_peak(i))
        .collect();
    let master_peak = app.engine.master_peak();

    // The scroll viewport only needs to be as tall as a strip, so its
    // horizontal scrollbar sits right under the faders.
    // strips stretch to the panel height instead of leaving dead space
    let fader_h = (ui.available_height() - 250.0).clamp(148.0, 560.0);
    let height = (fader_h + 214.0).min(ui.available_height() - 2.0);
    ui.horizontal_top(|ui| {
        let master_w = (STRIP_W + 6.0) * 3.0 + 10.0;
        let scroll_w = (ui.available_width() - master_w).max(160.0);

        ui.allocate_ui_with_layout(
            Vec2::new(scroll_w, height),
            Layout::left_to_right(Align::Min),
            |ui| {
                egui::ScrollArea::horizontal()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.horizontal_top(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(2.0, 2.0);

                            let count = tracks.len().min(16);
                            for i in 0..count {
                                let color = track_color(app, i);
                                let peak = peaks.get(i).copied().unwrap_or(0.0);
                                let MixerTrack {
                                    name,
                                    gain,
                                    pan,
                                    mute,
                                    solo,
                                    sends,
                                    effects,
                                } = &mut tracks[i];
                                let send_split = sends.split_at_mut(1);
                                let out = strip(
                                    ui,
                                    StripParams {
                                        title: name,
                                        subtitle: &format!("{}", i + 1),
                                        color,
                                        gain: Some(gain),
                                        pan: Some(pan),
                                        mute: Some(mute),
                                        solo: Some(solo),
                                        sends: Some((&mut send_split.0[0], &mut send_split.1[0])),
                                        effects,
                                        peak,
                                        fader_h,
                                    },
                                );
                                if out.changed {
                                    app.mixer.hovered = Some(i);
                                }
                            }
                        });
                    });
            },
        );

        // Aux returns and master stay pinned on the right.
        ui.add_space(4.0);
        for a in 0..2 {
            let color = if a == 0 { theme::BLUE } else { theme::VIOLET };
            let out = strip(
                ui,
                StripParams {
                    title: if a == 0 { "aux 1" } else { "aux 2" },
                    subtitle: "return",
                    color,
                    gain: None,
                    pan: None,
                    mute: None,
                    solo: None,
                    sends: None,
                    effects: &mut aux[a],
                    peak: 0.0,
                    fader_h,
                },
            );
            let _ = out;
        }

        // Master strip, pinned right.
        let out = strip(
            ui,
            StripParams {
                title: "master",
                subtitle: "out",
                color: theme::AMBER,
                gain: Some(&mut master_gain),
                pan: None,
                mute: None,
                solo: None,
                sends: None,
                effects: &mut master_effects,
                fader_h,
                peak: master_peak,
            },
        );
        let _ = out;
    });

    let changed = tracks != before.tracks
        || aux != before.aux
        || (master_gain - before.master_gain).abs() > f32::EPSILON
        || master_effects != before.master_effects;

    if changed {
        app.begin_edit_keyed("mixer");
        let mixer = &mut app.engine.song_mut().mixer;
        mixer.tracks = tracks;
        mixer.aux = aux;
        mixer.master_gain = master_gain;
        mixer.master_effects = master_effects;
    }
}

fn track_color(app: &App, index: usize) -> Color32 {
    app.engine
        .song()
        .channels
        .iter()
        .find(|c| c.mixer_track == index)
        .map(|c| Color32::from_rgb(c.color[0], c.color[1], c.color[2]))
        .unwrap_or(theme::BLUE)
}

fn strip(ui: &mut Ui, p: StripParams<'_>) -> StripOut {
    let mut out = StripOut::default();
    let mut p = p;

    let frame = egui::Frame::none()
        .fill(theme::PANEL)
        .inner_margin(egui::Margin::symmetric(3.0, 3.0))
        .stroke(Stroke::new(1.0_f32, theme::GRID));

    frame.show(ui, |ui| {
        ui.set_width(STRIP_W);
        // The parent lays strips out horizontally; force a vertical stack here.
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(2.0, 2.0);

            // Header: colour band, name, index.
            ui.painter().rect_filled(
                Rect::from_min_size(ui.cursor().min, Vec2::new(STRIP_W - 6.0, 2.0)),
                0.0,
                p.color,
            );
            ui.add_space(3.0);
            ui.add(
                egui::Label::new(
                    egui::RichText::new(p.title)
                        .font(theme::mono(9.0))
                        .color(theme::BONE),
                )
                .truncate()
                .selectable(false),
            );
            ui.add(
                egui::Label::new(
                    egui::RichText::new(p.subtitle)
                        .font(theme::mono(8.0))
                        .color(theme::MUTED),
                )
                .selectable(false),
            );

            // Meter + fader.
            ui.horizontal(|ui| {
                let (meter_rect, _) =
                    ui.allocate_exact_size(Vec2::new(7.0, p.fader_h), Sense::hover());
                widgets::paint_meter(ui.painter(), meter_rect, p.peak, false);
                match p.gain.as_deref_mut() {
                    Some(gain) => {
                        let resp = widgets::fader(
                            ui,
                            gain,
                            0.0,
                            1.5,
                            Vec2::new(STRIP_W - 24.0, p.fader_h),
                            p.color,
                        );
                        if resp.changed() {
                            out.changed = true;
                        }
                    }
                    None => {
                        let (r, _) = ui.allocate_exact_size(
                            Vec2::new(STRIP_W - 24.0, p.fader_h),
                            Sense::hover(),
                        );
                        ui.painter()
                            .rect_filled(r.shrink2(Vec2::new(30.0, 0.0)), 0.0, theme::INK);
                        ui.painter().text(
                            r.center(),
                            egui::Align2::CENTER_CENTER,
                            "fx",
                            theme::mono(9.0),
                            theme::MUTED,
                        );
                    }
                }
            });
            if let Some(gain) = p.gain.as_deref() {
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(format!("{} dB", widgets::db_label(*gain)))
                            .font(theme::mono(8.0))
                            .color(theme::MUTED),
                    )
                    .selectable(false),
                );
            }

            // Pan + sends.
            ui.horizontal(|ui| {
                if let Some(pan) = p.pan.as_deref_mut() {
                    let resp = widgets::knob(ui, pan, -1.0, 1.0, 24.0, theme::VIOLET, 0.0);
                    if resp.changed() {
                        out.changed = true;
                    }
                }
                if let Some((a, b)) = p.sends.as_mut() {
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(2.0, 0.0);
                        let ra = widgets::knob(ui, a, 0.0, 1.0, 16.0, theme::BLUE, 0.0);
                        if ra.changed() {
                            out.changed = true;
                        }
                        let rb = widgets::knob(ui, b, 0.0, 1.0, 16.0, theme::VIOLET, 0.0);
                        if rb.changed() {
                            out.changed = true;
                        }
                    });
                }
            });

            // Mute / solo.
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(2.0, 2.0);
                if let Some(mute) = p.mute.as_deref_mut() {
                    if widgets::toggle(ui, *mute, "m", theme::RED).clicked() {
                        *mute = !*mute;
                        out.changed = true;
                    }
                }
                if let Some(solo) = p.solo.as_deref_mut() {
                    if widgets::toggle(ui, *solo, "s", theme::AMBER).clicked() {
                        *solo = !*solo;
                        out.changed = true;
                    }
                }
            });

            theme::hrule(ui);

            // Insert chain.
            let mut remove: Option<usize> = None;
            let mut add: Option<EffectKind> = None;
            let count = p.effects.len();
            for (index, effect) in p.effects.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(2.0, 1.0);
                    if widgets::toggle(ui, effect.enabled, "▪", theme::MINT).clicked() {
                        effect.enabled = !effect.enabled;
                        out.changed = true;
                    }
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(effect.kind.label())
                                .font(theme::mono(8.0))
                                .color(if effect.enabled {
                                    theme::BONE
                                } else {
                                    theme::MUTED
                                }),
                        )
                        .truncate()
                        .selectable(false),
                    );
                    if widgets::link(ui, "×", theme::RED).clicked() {
                        remove = Some(index);
                    }
                });
                let resp = widgets::hbar(ui, &mut effect.mix, STRIP_W - 14.0, p.color);
                if resp.changed() {
                    out.changed = true;
                }
                if index + 1 < count {
                    ui.add_space(1.0);
                }
            }
            if let Some(index) = remove {
                p.effects.remove(index);
                out.changed = true;
            }

            ui.menu_button(
                egui::RichText::new("+ fx")
                    .font(theme::mono(8.5))
                    .color(theme::BLUE),
                |ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(2.0, 1.0);
                    for kind in EffectKind::ALL {
                        if ui
                            .add(
                                egui::Button::new(
                                    egui::RichText::new(kind.label())
                                        .font(theme::mono(9.5))
                                        .color(theme::BONE),
                                )
                                .frame(false),
                            )
                            .clicked()
                        {
                            add = Some(kind);
                            ui.close_menu();
                        }
                    }
                },
            );
            if let Some(kind) = add {
                p.effects.push(Effect::new(kind));
                out.changed = true;
            }
        });
    });

    out
}
