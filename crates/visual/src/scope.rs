//! Trigger-stabilised waveform capture.

/// Samples captured around a trigger point.
#[derive(Debug, Clone, PartialEq)]
pub struct ScopeCapture {
    /// Captured window, oldest sample first.
    pub samples: Vec<f32>,
    /// True when a real edge was found; false when the window is free-running.
    pub triggered: bool,
}

/// Captures `window` samples starting at the first rising/falling crossing of
/// `trigger`.
///
/// The window starts on the sample at or beyond the crossing, so
/// `samples[0]` is the first sample on the far side of the threshold. When no
/// crossing exists the first `window` samples are returned with
/// [`ScopeCapture::triggered`] set to `false`.
pub fn capture(samples: &[f32], trigger: f32, rising: bool, window: usize) -> ScopeCapture {
    capture_with_holdoff(samples, trigger, rising, window, 0)
}

/// As [`capture`], but ignores the first `holdoff` samples so retriggering on
/// the tail of the previous capture cannot happen.
pub fn capture_with_holdoff(
    samples: &[f32],
    trigger: f32,
    rising: bool,
    window: usize,
    holdoff: usize,
) -> ScopeCapture {
    let w = window.max(1);
    if samples.is_empty() {
        return ScopeCapture {
            samples: Vec::new(),
            triggered: false,
        };
    }
    let w = w.min(samples.len());
    let trigger = if trigger.is_finite() { trigger } else { 0.0 };

    let first = holdoff.min(samples.len().saturating_sub(1)) + 1;
    for i in first..samples.len() {
        let a = samples[i - 1];
        let b = samples[i];
        if !a.is_finite() || !b.is_finite() {
            continue;
        }
        let hit = if rising {
            a < trigger && b >= trigger
        } else {
            a > trigger && b <= trigger
        };
        if hit {
            let end = (i + w).min(samples.len());
            return ScopeCapture {
                samples: samples[i..end].to_vec(),
                triggered: true,
            };
        }
    }

    ScopeCapture {
        samples: samples[..w].to_vec(),
        triggered: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rising_edge_lands_on_the_right_sample() {
        let samples = [0.0, 0.0, 0.0, 0.2, 0.6, 1.0, 0.8, 0.0];
        let cap = capture(&samples, 0.5, true, 4);
        assert!(cap.triggered);
        assert_eq!(cap.samples.len(), 4);
        assert!((cap.samples[0] - 0.6).abs() < 1e-6);
        assert!((cap.samples[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn falling_edge_and_holdoff() {
        let samples = [1.0, 0.8, 0.2, 0.0, 1.0, 0.2];
        let cap = capture(&samples, 0.5, false, 2);
        assert!(cap.triggered);
        assert!((cap.samples[0] - 0.2).abs() < 1e-6);
        // hold-off skips the first falling edge
        let cap = capture_with_holdoff(&samples, 0.5, false, 2, 2);
        assert!(cap.triggered);
        assert!((cap.samples[0] - 0.2).abs() < 1e-6);
    }

    #[test]
    fn no_trigger_is_free_running() {
        let samples = [0.0, 0.1, 0.2, 0.3];
        let cap = capture(&samples, 0.9, true, 2);
        assert!(!cap.triggered);
        assert_eq!(cap.samples, vec![0.0, 0.1]);
    }
}
