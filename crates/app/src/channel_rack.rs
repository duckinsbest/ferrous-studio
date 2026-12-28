//! Left panel: the channel rack.

use egui::{Color32, Key, Sense, Vec2};
use fs_model::{Channel, ChannelKind, DrumSettings, SamplerSettings, SynthSettings};

use crate::app::App;
use crate::{theme, widgets};

/// Rack-local editing state.
#[derive(Default)]
pub struct RackState {
    /// Channel being renamed, with the in-progress text.
    pub renaming: Option<(u32, String)>,
}

/// Palette cycled through when new channels are created.
const NEW_COLORS: [[u8; 3]; 6] = [
    [110, 170, 240],
    [230, 150, 90],
    [143, 111, 208],
    [95, 192, 138],
    [224, 83, 63],
    [200, 200, 140],
];

/// Draws the channel rack.
pub fn show(app: &mut App, ui: &mut egui::Ui) {
    let count = app.engine.song().channels.len();

    ui.horizontal(|ui| {
        theme::caption(ui, "channel rack");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.add(
                egui::Label::new(
                    egui::RichText::new(format!("{count}"))
                        .font(theme::mono(9.5))
                        .color(theme::MUTED),
                )
                .selectable(false),
            );
        });
    });
    theme::hrule(ui);

    let list_height = (ui.available_height() - 58.0).max(80.0);
    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .max_height(list_height)
        .show(ui, |ui| {
            let ids: Vec<u32> = app.engine.song().channels.iter().map(|c| c.id).collect();
            if ids.is_empty() {
                ui.add_space(8.0);
                ui.add(
                    egui::Label::new(
                        egui::RichText::new("no channels — add a synth below")
                            .font(theme::mono(9.5))
                            .color(theme::MUTED),
                    )
                    .selectable(false),
                );
            }
            for id in ids {
                channel_row(app, ui, id);
            }
        });

    theme::hrule(ui);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(3.0, 2.0);
        if widgets::link(ui, "+ synth", theme::BLUE).clicked() {
            add_channel(app, Kind::Synth);
        }
        if widgets::link(ui, "+ sampler", theme::VIOLET).clicked() {
            add_channel(app, Kind::Sampler);
        }
        if widgets::link(ui, "+ drum", theme::AMBER).clicked() {
            add_channel(app, Kind::Drum);
        }
    });
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(3.0, 2.0);
        let has_selection = app.selected_channel.is_some();
        if widgets::link(
            ui,
            "delete",
            if has_selection {
                theme::RED
            } else {
                theme::MUTED
            },
        )
        .clicked()
            && has_selection
        {
            delete_selected(app);
        }
        if widgets::link(ui, "▲", theme::MUTED).clicked() {
            reorder(app, -1);
        }
        if widgets::link(ui, "▼", theme::MUTED).clicked() {
            reorder(app, 1);
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let octave = app.octave;
            ui.add(
                egui::Label::new(
                    egui::RichText::new(format!("oct {octave}"))
                        .font(theme::mono(9.0))
                        .color(theme::MUTED),
                )
                .selectable(false),
            );
        });
    });
}

fn channel_row(app: &mut App, ui: &mut egui::Ui, id: u32) {
    let Some(channel) = app.engine.song().channel(id) else {
        return;
    };
    let name = channel.name.clone();
    let color = Color32::from_rgb(channel.color[0], channel.color[1], channel.color[2]);
    let mut volume = channel.volume;
    let mut pan = channel.pan;
    let mute = channel.mute;
    let solo = channel.solo;
    let kind_label = match &channel.kind {
        ChannelKind::Synth(_) => "synth",
        ChannelKind::Sampler(_) => "sampler",
        ChannelKind::Drum(_) => "drum",
    };
    let selected = app.selected_channel == Some(id);
    let renaming = app
        .rack
        .renaming
        .as_ref()
        .filter(|(rid, _)| *rid == id)
        .map(|(_, t)| t.clone());

    let fill = if selected {
        theme::PANEL_TOP
    } else {
        theme::PANEL_HI
    };
    let frame = theme::sub_frame()
        .fill(fill)
        .inner_margin(egui::Margin::symmetric(5.0, 3.0))
        .stroke(egui::Stroke::new(
            1.0_f32,
            if selected { theme::BLUE } else { theme::GRID },
        ));

    let inner = frame.show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(3.0, 2.0);
            widgets::swatch(ui, color, 9.0);
            if let Some(mut text) = renaming {
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut text)
                        .font(theme::mono(10.5))
                        .desired_width(ui.available_width() - 46.0),
                );
                if resp.changed() {
                    if let Some(slot) = app.rack.renaming.as_mut() {
                        slot.1 = text.clone();
                    }
                }
                let commit = resp.lost_focus() || ui.input(|i| i.key_pressed(Key::Enter));
                if commit {
                    app.begin_edit();
                    if let Some(ch) = app.engine.song_mut().channel_mut(id) {
                        ch.name = text.trim().to_string();
                    }
                    app.rack.renaming = None;
                }
            } else {
                let label = ui.add(
                    egui::Label::new(egui::RichText::new(&name).font(theme::mono(10.5)).color(
                        if selected {
                            theme::BONE
                        } else {
                            theme::BONE.gamma_multiply(0.85)
                        },
                    ))
                    .truncate()
                    .selectable(false),
                );
                if label.double_clicked() {
                    app.rack.renaming = Some((id, name.clone()));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(2.0, 2.0);
                    if widgets::toggle(ui, mute, "m", theme::RED).clicked() {
                        app.begin_edit();
                        if let Some(ch) = app.engine.song_mut().channel_mut(id) {
                            ch.mute = !ch.mute;
                        }
                    }
                    if widgets::toggle(ui, solo, "s", theme::AMBER).clicked() {
                        app.begin_edit();
                        if let Some(ch) = app.engine.song_mut().channel_mut(id) {
                            ch.solo = !ch.solo;
                        }
                    }
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(kind_label)
                                .font(theme::mono(8.5))
                                .color(theme::MUTED),
                        )
                        .selectable(false),
                    );
                });
            }
        });

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(3.0, 2.0);
            let vol = widgets::knob(ui, &mut volume, 0.0, 1.5, 22.0, color, 0.8);
            if vol.changed() {
                app.begin_edit_keyed("chan-vol");
                if let Some(ch) = app.engine.song_mut().channel_mut(id) {
                    ch.volume = volume;
                }
            }
            ui.add(
                egui::Label::new(
                    egui::RichText::new("vol")
                        .font(theme::mono(8.0))
                        .color(theme::MUTED),
                )
                .selectable(false),
            );
            let pan_k = widgets::knob(ui, &mut pan, -1.0, 1.0, 22.0, theme::VIOLET, 0.0);
            if pan_k.changed() {
                app.begin_edit_keyed("chan-pan");
                if let Some(ch) = app.engine.song_mut().channel_mut(id) {
                    ch.pan = pan;
                }
            }
            ui.add(
                egui::Label::new(
                    egui::RichText::new(if pan.abs() < 0.02 {
                        String::from("pan c")
                    } else if pan < 0.0 {
                        format!("pan L{:.0}", -pan * 100.0)
                    } else {
                        format!("pan R{:.0}", pan * 100.0)
                    })
                    .font(theme::mono(8.0))
                    .color(theme::MUTED),
                )
                .selectable(false),
            );
        });
    });

    // Clicking the empty part of the row selects the channel.
    let rect = inner.response.rect;
    let row_resp = ui.interact(rect, ui.id().with(("rack-row", id)), Sense::click());
    if row_resp.clicked() && app.selected_channel != Some(id) {
        app.selected_channel = Some(id);
        app.selection.clear();
        app.status = format!("channel {name}");
    }
}

/// Which kind of channel the add buttons create.
enum Kind {
    Synth,
    Sampler,
    Drum,
}

fn add_channel(app: &mut App, kind: Kind) {
    app.begin_edit();
    let song = app.engine.song_mut();
    let id = song.alloc_id();
    let index = song.channels.len();
    let color = NEW_COLORS[index % NEW_COLORS.len()];
    let name = match kind {
        Kind::Synth => format!("synth {}", index + 1),
        Kind::Sampler => format!("sampler {}", index + 1),
        Kind::Drum => format!("drum {}", index + 1),
    };
    let channel_kind = match kind {
        Kind::Synth => ChannelKind::Synth(SynthSettings::default()),
        Kind::Sampler => ChannelKind::Sampler(SamplerSettings::default()),
        Kind::Drum => ChannelKind::Drum(DrumSettings::default()),
    };
    let mixer_tracks = song.mixer.tracks.len().max(1);
    let mut channel = Channel::new(id, name, channel_kind);
    channel.color = color;
    channel.mixer_track = index % mixer_tracks;
    song.channels.push(channel);
    app.selected_channel = Some(id);
    app.status = format!("added channel {id}");
}

fn delete_selected(app: &mut App) {
    let Some(id) = app.selected_channel else {
        return;
    };
    app.begin_edit();
    let song = app.engine.song_mut();
    song.channels.retain(|c| c.id != id);
    for pattern in &mut song.patterns {
        pattern.steps.retain(|row| row.channel_id != id);
    }
    app.selected_channel = app.engine.song().channels.first().map(|c| c.id);
    app.selection.clear();
    app.status = String::from("channel deleted");
}

fn reorder(app: &mut App, delta: i32) {
    let Some(id) = app.selected_channel else {
        return;
    };
    let Some(pos) = app.engine.song().channels.iter().position(|c| c.id == id) else {
        return;
    };
    let target = pos as i32 + delta;
    let len = app.engine.song().channels.len() as i32;
    if target < 0 || target >= len {
        return;
    }
    app.begin_edit();
    let song = app.engine.song_mut();
    let channel = song.channels.remove(pos);
    song.channels.insert(target as usize, channel);
    app.status = String::from("channel reordered");
}
