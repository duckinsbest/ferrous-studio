//! Ferrous Studio — a dense, dark, pattern-based digital audio workstation.
//!
//! The binary is a thin shell: [`app::App`] owns the engine and every editor
//! pane. Audio is produced by `fs-engine`; this crate is purely the surface.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod app;
mod arrangement;
mod channel_rack;
mod history;
mod inspector;
mod mixer;
mod piano_roll;
mod step_seq;
mod theme;
mod transport;
mod widgets;

use anyhow::Context as _;

fn main() -> anyhow::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .format_timestamp_millis()
        .init();

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1580.0, 950.0])
            .with_min_inner_size([1120.0, 700.0])
            .with_title("ferrous studio"),
        ..Default::default()
    };

    eframe::run_native(
        "ferrous-studio",
        options,
        Box::new(|cc| Ok(Box::new(app::App::new(cc)))),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))
    .context("running the ferrous studio window")
}
