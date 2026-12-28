//! Right panel: device inspector for the selected channel.

use egui::Vec2;
use fs_model::{
    ChannelKind, DrumKind, DrumSettings, Envelope, FilterKind, SamplerSettings, SynthSettings,
    Waveform,
};

use crate::app::App;
use crate::{theme, widgets};

/// Draws the inspector for the selected channel.
pub fn show(app: &mut App, ui: &mut egui::Ui) {
    let Some(channel_id) = app.selected_channel_id() else {
        empty(ui, "no channel selected");
        return;
    };
    let Some(original) = app.engine.song().channel(channel_id).cloned() else {
        empty(ui, "channel is gone");
        return;
    };
    let mut channel = original.clone();

    ui.horizontal(|ui| {
        theme::section(ui, "device");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let kind = match &channel.kind {
                ChannelKind::Synth(_) => "synth",
                ChannelKind::Sampler(_) => "sampler",
                ChannelKind::Drum(_) => "drum",
            };
            ui.add(
                egui::Label::new(
                    egui::RichText::new(kind)
                        .font(theme::mono(9.0))
                        .color(theme::BLUE),
                )
                .selectable(false),
            );
        });
    });
    theme::hrule(ui);

    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.add(
                egui::Label::new(
                    egui::RichText::new(&channel.name)
                        .font(theme::mono(12.0))
                        .color(theme::BONE),
                )
                .selectable(false),
            );
            ui.add_space(2.0);

            match &mut channel.kind {
                ChannelKind::Synth(synth) => synth_ui(app, ui, synth),
                ChannelKind::Sampler(sampler) => sampler_ui(app, ui, sampler),
                ChannelKind::Drum(drum) => drum_ui(ui, drum),
            }
        });

    if channel != original {
        app.begin_edit_keyed("inspector");
        if let Some(target) = app.engine.song_mut().channel_mut(channel_id) {
            target.kind = channel.kind;
        }
    }
}

fn empty(ui: &mut egui::Ui, message: &str) {
    ui.add_space(6.0);
    ui.add(
        egui::Label::new(
            egui::RichText::new(message)
                .font(theme::mono(10.0))
                .color(theme::MUTED),
        )
        .selectable(false),
    );
}

/* ───────────────────────────── synth ───────────────────────────── */

fn synth_ui(app: &mut App, ui: &mut egui::Ui, synth: &mut SynthSettings) {
    for index in 0..2 {
        theme::section(ui, &format!("osc {}", index + 1));
        ui.horizontal(|ui| {
            ui.add_space(2.0);
            combo(
                ui,
                ("wave", index),
                &mut synth.osc[index].wave,
                &Waveform::ALL,
                Waveform::label,
            );
            ui.add(
                egui::Label::new(
                    egui::RichText::new("lvl")
                        .font(theme::mono(8.5))
                        .color(theme::MUTED),
                )
                .selectable(false),
            );
            ui.add(
                egui::Slider::new(&mut synth.osc[index].level, 0.0..=1.0)
                    .show_value(false)
                    .clamping(egui::SliderClamping::Always),
            );
        });
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(3.0, 2.0);
            let mut coarse = synth.osc[index].coarse as f32;
            let coarse_resp =
                widgets::labelled_drag(ui, "coarse", &mut coarse, -24.0..=24.0, 0.2, " st");
            if coarse_resp.changed() {
                synth.osc[index].coarse = coarse.clamp(-24.0, 24.0) as i8;
            }
            widgets::labelled_drag(
                ui,
                "fine",
                &mut synth.osc[index].fine,
                -100.0..=100.0,
                0.5,
                " ct",
            );
        });
        ui.horizontal(|ui| {
            ui.add(
                egui::Label::new(
                    egui::RichText::new("spread")
                        .font(theme::mono(8.5))
                        .color(theme::MUTED),
                )
                .selectable(false),
            );
            ui.add(
                egui::Slider::new(&mut synth.osc[index].spread, 0.0..=1.0)
                    .show_value(false)
                    .clamping(egui::SliderClamping::Always),
            );
        });
        ui.add_space(3.0);
    }

    theme::hrule(ui);
    theme::section(ui, "amp envelope");
    envelope_ui(ui, &mut synth.amp_env, "amp");

    theme::hrule(ui);
    theme::section(ui, "filter");
    ui.horizontal(|ui| {
        ui.add_space(2.0);
        combo(
            ui,
            "filter-kind",
            &mut synth.filter.kind,
            &FilterKind::ALL,
            FilterKind::label,
        );
    });
    slider_row(ui, "cutoff", &mut synth.filter.cutoff, 0.0..=1.0);
    slider_row(ui, "reso", &mut synth.filter.resonance, 0.0..=1.0);
    slider_row(ui, "env amt", &mut synth.filter.env_amount, 0.0..=1.0);

    theme::section(ui, "filter envelope");
    envelope_ui(ui, &mut synth.filter_env, "flt");

    theme::hrule(ui);
    theme::section(ui, "voice");
    ui.horizontal(|ui| {
        let mut poly = synth.polyphony as f32;
        let resp = widgets::labelled_drag(ui, "poly", &mut poly, 1.0..=32.0, 0.2, "");
        if resp.changed() {
            synth.polyphony = poly.clamp(1.0, 32.0) as u8;
        }
        let mut glide = synth.glide;
        let resp = widgets::labelled_drag(ui, "glide", &mut glide, 0.0..=1.0, 0.005, "");
        if resp.changed() {
            synth.glide = glide.clamp(0.0, 1.0);
        }
    });

    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(3.0, 2.0);
        if widgets::link(ui, "pluck", theme::BLUE).clicked() {
            synth.amp_env = Envelope::pluck();
            app.begin_edit();
        }
        if widgets::link(ui, "pad", theme::VIOLET).clicked() {
            synth.amp_env = Envelope::pad();
            app.begin_edit();
        }
        if widgets::link(ui, "perc", theme::AMBER).clicked() {
            synth.amp_env = Envelope::perc();
            app.begin_edit();
        }
    });
}

/* ──────────────────────────── sampler ──────────────────────────── */

fn sampler_ui(app: &mut App, ui: &mut egui::Ui, sampler: &mut SamplerSettings) {
    theme::section(ui, "sample");
    let name = sampler
        .path
        .as_deref()
        .map(|p| {
            std::path::Path::new(p)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(p)
                .to_string()
        })
        .unwrap_or_else(|| String::from("no file loaded"));
    ui.add(
        egui::Label::new(egui::RichText::new(name).font(theme::mono(9.5)).color(
            if sampler.path.is_some() {
                theme::BONE
            } else {
                theme::MUTED
            },
        ))
        .truncate()
        .selectable(false),
    );
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(3.0, 2.0);
        if widgets::link(ui, "load…", theme::AMBER).clicked() {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("audio", &["wav", "flac", "ogg", "aiff", "mp3"])
                .pick_file()
            {
                sampler.path = Some(path.to_string_lossy().to_string());
                app.begin_edit();
            }
        }
        if widgets::link(ui, "clear", theme::MUTED).clicked() {
            sampler.path = None;
            app.begin_edit();
        }
    });

    theme::hrule(ui);
    ui.horizontal(|ui| {
        let mut root = sampler.root_note as f32;
        let resp = widgets::labelled_drag(ui, "root", &mut root, 0.0..=127.0, 0.2, "");
        if resp.changed() {
            sampler.root_note = root.clamp(0.0, 127.0) as u8;
        }
        ui.add(
            egui::Label::new(
                egui::RichText::new(theme::pitch_name(sampler.root_note))
                    .font(theme::mono(9.0))
                    .color(theme::MUTED),
            )
            .selectable(false),
        );
    });
    slider_row(ui, "gain", &mut sampler.gain, 0.0..=1.0);
    slider_row(ui, "start", &mut sampler.start, 0.0..=1.0);
    slider_row(ui, "end", &mut sampler.end, 0.0..=1.0);
    ui.horizontal(|ui| {
        let mut reverse = sampler.reverse;
        if widgets::toggle(ui, reverse, "rev", theme::RED).clicked() {
            reverse = !reverse;
        }
        if reverse != sampler.reverse {
            sampler.reverse = reverse;
            app.begin_edit();
        }
        ui.add(
            egui::Label::new(
                egui::RichText::new("reverse playback")
                    .font(theme::mono(8.5))
                    .color(theme::MUTED),
            )
            .selectable(false),
        );
    });

    theme::hrule(ui);
    theme::section(ui, "amp envelope");
    envelope_ui(ui, &mut sampler.amp_env, "amp");
}

/* ───────────────────────────── drum ────────────────────────────── */

fn drum_ui(ui: &mut egui::Ui, drum: &mut DrumSettings) {
    theme::section(ui, "drum");
    ui.horizontal(|ui| {
        ui.add_space(2.0);
        combo(
            ui,
            "drum-kind",
            &mut drum.kind,
            &DrumKind::ALL,
            DrumKind::label,
        );
    });
    ui.add_space(2.0);
    slider_row(ui, "tone", &mut drum.tone, 0.0..=1.0);
    slider_row(ui, "dec", &mut drum.decay, 0.0..=1.0);
    slider_row(ui, "gain", &mut drum.gain, 0.0..=1.0);

    theme::hrule(ui);
    ui.add(
        egui::Label::new(
            egui::RichText::new("pattern steps drive this channel; the piano roll edits the pattern's melodic notes.")
                .font(theme::mono(8.5))
                .color(theme::MUTED),
        )
        .selectable(false),
    );
}

/* ──────────────────────────── helpers ──────────────────────────── */

fn envelope_ui(ui: &mut egui::Ui, env: &mut Envelope, _prefix: &str) {
    slider_row(ui, "atk", &mut env.attack, 0.0..=4.0);
    slider_row(ui, "dec", &mut env.decay, 0.0..=4.0);
    slider_row(ui, "sus", &mut env.sustain, 0.0..=1.0);
    slider_row(ui, "rel", &mut env.release, 0.0..=8.0);
    slider_row(ui, "vel", &mut env.vel_sens, 0.0..=1.0);
}

fn slider_row(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
) {
    ui.horizontal(|ui| {
        ui.add(
            egui::Label::new(
                egui::RichText::new(label)
                    .font(theme::mono(8.5))
                    .color(theme::MUTED),
            )
            .selectable(false),
        );
        ui.add(
            egui::Slider::new(value, range)
                .show_value(true)
                .clamping(egui::SliderClamping::Always),
        );
    });
}

fn combo<T: PartialEq + Copy>(
    ui: &mut egui::Ui,
    id: impl std::hash::Hash,
    current: &mut T,
    all: &[T],
    label: fn(T) -> &'static str,
) {
    egui::ComboBox::from_id_salt(id)
        .width(ui.available_width().min(150.0))
        .selected_text(
            egui::RichText::new(label(*current))
                .font(theme::mono(10.0))
                .color(theme::BONE),
        )
        .show_ui(ui, |ui| {
            for candidate in all {
                if ui
                    .selectable_label(
                        *current == *candidate,
                        egui::RichText::new(label(*candidate)).font(theme::mono(10.0)),
                    )
                    .clicked()
                {
                    *current = *candidate;
                }
            }
        });
}
