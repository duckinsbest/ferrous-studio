//! Renders `Song::demo()` to a WAV file so the audio path can be verified by ear.
//!
//! ```bash
//! cargo run --release -p fs-engine --example render_demo -- /tmp/demo.wav 8
//! ```

use std::path::PathBuf;

use fs_engine::Engine;
use fs_model::Song;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let path = PathBuf::from(args.next().unwrap_or_else(|| String::from("demo.wav")));
    let seconds: f32 = args.next().and_then(|s| s.parse().ok()).unwrap_or(8.0);

    let song = Song::demo();
    let mut engine = Engine::new(song, 48_000);

    engine.seek(0.0);
    engine.play();

    let samples = engine.render_offline(seconds);
    let peak = samples.iter().fold(0.0f32, |a, b| a.max(b.abs()));
    let rms = (samples.iter().map(|s| s * s).sum::<f32>() / samples.len().max(1) as f32).sqrt();

    engine.export_wav(&path, seconds)?;

    println!("wrote   {}", path.display());
    println!(
        "frames  {} ({} ch, {} Hz)",
        samples.len(),
        2,
        engine.sample_rate()
    );
    println!("peak    {peak:.4}");
    println!("rms     {rms:.4}");
    println!("voices  {}", engine.active_voice_count());

    assert!(peak.is_finite(), "peak is not finite");
    assert!(peak > 0.001, "audio is silent");

    Ok(())
}
