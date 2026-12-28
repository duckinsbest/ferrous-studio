//! Visualiser scene geometry.
//!
//! This module computes drawable primitives only — no GPU, no UI framework.
//! The app turns a [`Scene`] into pixels. Every generator is bounded to at
//! most [`MAX_SHAPES`] shapes and guarantees finite coordinates.

use crate::spectrum::Spectrum;

/// Hard cap on primitives in one scene.
pub const MAX_SHAPES: usize = 512;

/// One drawable primitive in scene space (`0..width`, `0..height`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shape {
    /// Filled circle.
    Circle {
        /// Centre X.
        x: f32,
        /// Centre Y.
        y: f32,
        /// Radius.
        r: f32,
    },
    /// Axis-aligned rectangle.
    Rect {
        /// Top-left X.
        x: f32,
        /// Top-left Y.
        y: f32,
        /// Width.
        w: f32,
        /// Height.
        h: f32,
    },
    /// Straight line segment.
    Line {
        /// Start X.
        x1: f32,
        /// Start Y.
        y1: f32,
        /// End X.
        x2: f32,
        /// End Y.
        y2: f32,
    },
}

impl Shape {
    /// True when every coordinate is finite.
    pub fn is_finite(&self) -> bool {
        match *self {
            Shape::Circle { x, y, r } => x.is_finite() && y.is_finite() && r.is_finite(),
            Shape::Rect { x, y, w, h } => {
                x.is_finite() && y.is_finite() && w.is_finite() && h.is_finite()
            }
            Shape::Line { x1, y1, x2, y2 } => {
                x1.is_finite() && y1.is_finite() && x2.is_finite() && y2.is_finite()
            }
        }
    }
}

/// A frame's worth of geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    /// Primitives, in paint order.
    pub shapes: Vec<Shape>,
    /// Background colour, linear RGB `0..1`.
    pub background: [f32; 3],
    /// Global alpha `0..1`.
    pub alpha: f32,
}

impl Scene {
    /// Empty scene with the given background.
    pub fn empty(background: [f32; 3]) -> Self {
        Self {
            shapes: Vec::new(),
            background,
            alpha: 1.0,
        }
    }
}

/// How the spectrum is turned into geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisualStyle {
    /// Log-spaced vertical bars.
    Bars,
    /// Radiating spokes around a centre point.
    Radial,
    /// Scattered particles driven by bin energy.
    Particles,
    /// A single waveform-like polyline.
    Waveform,
    /// Nested rectangles receding into a vanishing point.
    Tunnel,
}

impl VisualStyle {
    /// All styles in display order.
    pub const ALL: [VisualStyle; 5] = [
        VisualStyle::Bars,
        VisualStyle::Radial,
        VisualStyle::Particles,
        VisualStyle::Waveform,
        VisualStyle::Tunnel,
    ];

    /// Human-readable label.
    pub fn label(self) -> &'static str {
        match self {
            VisualStyle::Bars => "bars",
            VisualStyle::Radial => "radial",
            VisualStyle::Particles => "particles",
            VisualStyle::Waveform => "waveform",
            VisualStyle::Tunnel => "tunnel",
        }
    }
}

fn finite(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

fn norm_energy(spec: &Spectrum, index: usize, count: usize) -> f32 {
    if spec.bins.is_empty() || count == 0 {
        return 0.0;
    }
    let pos = (index as f32 / count as f32 * (spec.bins.len() - 1) as f32) as usize;
    let m = finite(spec.bins[pos.min(spec.bins.len() - 1)], 0.0).abs();
    (m * 2.0).clamp(0.0, 1.0)
}

/// Builds a bounded scene for `spec` at the given pixel size.
///
/// `width` and `height` are treated as at least `1`. Shape counts stay within
/// [`MAX_SHAPES`] for every style.
pub fn scene_from_spectrum(spec: &Spectrum, width: u32, height: u32, style: VisualStyle) -> Scene {
    let w = width.max(1) as f32;
    let h = height.max(1) as f32;
    let bg = match style {
        VisualStyle::Bars => [0.08, 0.07, 0.06],
        VisualStyle::Radial => [0.06, 0.08, 0.08],
        VisualStyle::Particles => [0.05, 0.05, 0.07],
        VisualStyle::Waveform => [0.07, 0.06, 0.05],
        VisualStyle::Tunnel => [0.04, 0.05, 0.06],
    };
    let mut scene = Scene::empty(bg);

    match style {
        VisualStyle::Bars => {
            let count = 64usize;
            let gap = w * 0.01;
            let bw = (w - gap * (count as f32 + 1.0)) / count as f32;
            for i in 0..count {
                let e = norm_energy(spec, i, count);
                let bh = (h * 0.85 * e).max(1.0);
                let x = gap + i as f32 * (bw + gap);
                scene.shapes.push(Shape::Rect {
                    x: finite(x, 0.0),
                    y: finite(h - bh, 0.0),
                    w: finite(bw.max(0.5), 0.5),
                    h: finite(bh, 1.0),
                });
            }
        }
        VisualStyle::Radial => {
            let count = 64usize;
            let cx = w * 0.5;
            let cy = h * 0.5;
            let base = w.min(h) * 0.08;
            let reach = w.min(h) * 0.42;
            for i in 0..count {
                let angle = i as f32 / count as f32 * std::f32::consts::TAU;
                let e = norm_energy(spec, i, count);
                let r = base + reach * e;
                let (s, c) = angle.sin_cos();
                scene.shapes.push(Shape::Line {
                    x1: finite(cx + c * base, cx),
                    y1: finite(cy + s * base, cy),
                    x2: finite(cx + c * r, cx),
                    y2: finite(cy + s * r, cy),
                });
            }
        }
        VisualStyle::Particles => {
            let count = 180usize;
            for i in 0..count {
                let e = norm_energy(spec, i, count);
                let hx = ((i as u32).wrapping_mul(2_654_435_761) >> 8) & 0xFFFF;
                let hy = ((i as u32).wrapping_mul(40_503) ^ 0x9E37) & 0xFFFF;
                let px = (hx as f32 / 65_535.0) * w;
                let py = (hy as f32 / 65_535.0) * h;
                let r = 0.5 + e * (w.min(h) * 0.012);
                scene.shapes.push(Shape::Circle {
                    x: finite(px, w * 0.5),
                    y: finite(py, h * 0.5),
                    r: finite(r, 0.5),
                });
            }
        }
        VisualStyle::Waveform => {
            let count = 128usize;
            let mid = h * 0.5;
            let mut prev = (0.0f32, mid);
            for i in 0..=count {
                let e = norm_energy(spec, i, count + 1);
                let x = i as f32 / count as f32 * w;
                let y = mid - (e - 0.25) * h * 0.7;
                if i > 0 {
                    scene.shapes.push(Shape::Line {
                        x1: finite(prev.0, 0.0),
                        y1: finite(prev.1, mid),
                        x2: finite(x, 0.0),
                        y2: finite(y, mid),
                    });
                }
                prev = (x, y);
            }
        }
        VisualStyle::Tunnel => {
            let count = 48usize;
            let mean = if spec.bins.is_empty() {
                0.0
            } else {
                let sum: f32 = spec.bins.iter().map(|m| finite(*m, 0.0).abs()).sum();
                (sum / spec.bins.len() as f32 * 3.0).clamp(0.0, 1.0)
            };
            let cx = w * 0.5;
            let cy = h * 0.5;
            for i in 0..count {
                let t = (i as f32 + 1.0) / count as f32;
                let scale = (1.0 - t) * (0.9 + 0.1 * mean);
                let rw = w * 0.5 * scale;
                let rh = h * 0.5 * scale;
                scene.shapes.push(Shape::Rect {
                    x: finite(cx - rw, 0.0),
                    y: finite(cy - rh, 0.0),
                    w: finite(rw * 2.0, 1.0),
                    h: finite(rh * 2.0, 1.0),
                });
            }
        }
    }

    if scene.shapes.len() > MAX_SHAPES {
        scene.shapes.truncate(MAX_SHAPES);
    }
    scene
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fft::WindowKind;
    use crate::spectrum::analyse;
    use std::f32::consts::PI;

    #[test]
    fn all_styles_are_bounded_and_finite() {
        let sr = 48_000u32;
        let n = 2048;
        let samples: Vec<f32> = (0..n)
            .map(|i| 0.6 * (2.0 * PI * 440.0 * i as f32 / sr as f32).sin())
            .collect();
        let spec = analyse(&samples, sr, n, WindowKind::Hann);
        for style in VisualStyle::ALL {
            let scene = scene_from_spectrum(&spec, 1280, 720, style);
            assert!(!scene.shapes.is_empty(), "{style:?} produced no shapes");
            assert!(
                scene.shapes.len() <= MAX_SHAPES,
                "{style:?} too many shapes"
            );
            assert!(scene.alpha.is_finite());
            assert!(scene.background.iter().all(|c| c.is_finite()));
            for (i, s) in scene.shapes.iter().enumerate() {
                assert!(s.is_finite(), "{style:?} shape {i} not finite: {s:?}");
            }
        }
    }

    #[test]
    fn empty_spectrum_is_still_finite() {
        let spec = Spectrum {
            bins: Vec::new(),
            sample_rate: 48_000,
        };
        for style in VisualStyle::ALL {
            let scene = scene_from_spectrum(&spec, 0, 0, style);
            assert!(scene.shapes.iter().all(|s| s.is_finite()));
            assert!(scene.shapes.len() <= MAX_SHAPES);
        }
    }
}
