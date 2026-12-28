//! Kernel implementations: portable scalar reference plus runtime-selected SIMD.
//!
//! The scalar module is normative. Every SIMD path must reproduce it within
//! `1e-5` relative error (the tests in this file enforce that across odd
//! lengths, empty slices and aliased buffers).
//!
//! Each kernel has three layers:
//!
//! 1. `scalar::*` — plain, readable, obviously correct.
//! 2. `x86::avx2::*` / `arm::neon::*` — the fast paths, `#[target_feature]`
//!    annotated so the compiler may emit the wide instructions.
//! 3. the public safe wrapper (this module's root) which truncates operands to
//!    a common length and calls the pointer chosen by [`crate::dispatch`].

use crate::dispatch;

/// Transposed direct form II biquad coefficients.
///
/// `a0` is normalised to 1 and is therefore implicit.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BiquadCoeffs {
    /// Feed-forward coefficient for the current sample.
    pub b0: f32,
    /// Feed-forward coefficient for the previous sample.
    pub b1: f32,
    /// Feed-forward coefficient for the sample before that.
    pub b2: f32,
    /// Feedback coefficient for the previous output (sign already applied).
    pub a1: f32,
    /// Feedback coefficient for the output before that (sign already applied).
    pub a2: f32,
}

/// Two-word delay state for one transposed direct form II biquad.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BiquadState {
    /// First delay word.
    pub z1: f32,
    /// Second delay word.
    pub z2: f32,
}

/// `dst[i] += src[i]` over the shorter of the two slices.
#[inline]
pub fn add_into(dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    if n == 0 {
        return;
    }
    // SAFETY: `dispatch::add_into_impl` returns a pointer whose required CPU
    // features were verified with `is_x86_feature_detected!` /
    // `is_aarch64_feature_detected!` before it was cached.
    unsafe { (dispatch::add_into_impl())(&mut dst[..n], &src[..n]) }
}

/// `dst[i] *= g`.
#[inline]
pub fn scale_into(dst: &mut [f32], g: f32) {
    if dst.is_empty() {
        return;
    }
    // SAFETY: see [`add_into`] — the pointer was feature-checked at selection.
    unsafe { (dispatch::scale_into_impl())(dst, g) }
}

/// `dst[i] += src[i] * g` over the shorter of the two slices.
#[inline]
pub fn mix_into(dst: &mut [f32], src: &[f32], g: f32) {
    let n = dst.len().min(src.len());
    if n == 0 {
        return;
    }
    // SAFETY: see [`add_into`].
    unsafe { (dispatch::mix_into_impl())(&mut dst[..n], &src[..n], g) }
}

/// Stereo gain/pan: writes `src_l * gl` and `src_r * gr` into the two outputs.
///
/// All four slices are truncated to their common length.
#[inline]
pub fn gain_pan_into(
    dst_l: &mut [f32],
    dst_r: &mut [f32],
    src_l: &[f32],
    src_r: &[f32],
    gl: f32,
    gr: f32,
) {
    let n = dst_l
        .len()
        .min(dst_r.len())
        .min(src_l.len())
        .min(src_r.len());
    if n == 0 {
        return;
    }
    // SAFETY: see [`add_into`].
    unsafe {
        (dispatch::gain_pan_impl())(
            &mut dst_l[..n],
            &mut dst_r[..n],
            &src_l[..n],
            &src_r[..n],
            gl,
            gr,
        )
    }
}

/// Branchless `tanh`-style soft clipper. Output is always within `[-1, 1]`.
#[inline]
pub fn soft_clip_into(dst: &mut [f32]) {
    if dst.is_empty() {
        return;
    }
    // SAFETY: see [`add_into`].
    unsafe { (dispatch::soft_clip_impl())(dst) }
}

/// Peak absolute sample value, `0.0` for an empty slice.
#[inline]
pub fn peak(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    // SAFETY: see [`add_into`].
    unsafe { (dispatch::peak_impl())(samples) }
}

/// Root-mean-square level, `0.0` for an empty slice.
#[inline]
pub fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    // SAFETY: see [`add_into`].
    unsafe { (dispatch::rms_impl())(samples) }
}

/// Interleaves `l` and `r` into `dst` as `[l0, r0, l1, r1, ...]`.
#[inline]
pub fn interleave_into(dst: &mut [f32], l: &[f32], r: &[f32]) {
    let n = (dst.len() / 2).min(l.len()).min(r.len());
    if n == 0 {
        return;
    }
    // SAFETY: see [`add_into`].
    unsafe { (dispatch::interleave_impl())(&mut dst[..n * 2], &l[..n], &r[..n]) }
}

/// Splits an interleaved buffer back into `l` and `r`.
#[inline]
pub fn deinterleave(l: &mut [f32], r: &mut [f32], src: &[f32]) {
    let n = l.len().min(r.len()).min(src.len() / 2);
    if n == 0 {
        return;
    }
    // SAFETY: see [`add_into`].
    unsafe { (dispatch::deinterleave_impl())(&mut l[..n], &mut r[..n], &src[..n * 2]) }
}

/// Runs one biquad section in place over `buf` (transposed direct form II).
#[inline]
pub fn biquad_process(coeffs: &BiquadCoeffs, state: &mut BiquadState, buf: &mut [f32]) {
    if buf.is_empty() {
        return;
    }
    // SAFETY: see [`add_into`].
    unsafe { (dispatch::biquad_impl())(coeffs, state, buf) }
}

/// Runs four independent biquad sections in lock-step, one per channel.
///
/// This is the vectorisable shape: four recurrences that share coefficients but
/// own separate state, so the arithmetic for one sample index across all four
/// channels is a single 4-wide operation with no loop-carried dependency
/// between lanes.
#[inline]
pub fn biquad_process4(
    coeffs: &BiquadCoeffs,
    states: &mut [BiquadState; 4],
    ch0: &mut [f32],
    ch1: &mut [f32],
    ch2: &mut [f32],
    ch3: &mut [f32],
) {
    let n = ch0.len().min(ch1.len()).min(ch2.len()).min(ch3.len());
    if n == 0 {
        return;
    }
    // SAFETY: see [`add_into`].
    unsafe {
        (dispatch::biquad4_impl())(
            coeffs,
            states,
            &mut ch0[..n],
            &mut ch1[..n],
            &mut ch2[..n],
            &mut ch3[..n],
        )
    }
}

/// Direct-form FIR over `buf` in place, using `history` as the delay line.
///
/// `history` must be at least `taps.len()` long; extra entries are ignored.
#[inline]
pub fn fir_process(taps: &[f32], history: &mut [f32], buf: &mut [f32]) {
    let m = taps.len().min(history.len());
    if m == 0 || buf.is_empty() {
        return;
    }
    // SAFETY: see [`add_into`].
    unsafe { (dispatch::fir_impl())(&taps[..m], &mut history[..m], buf) }
}

/// Short linear convolution: `dst[i + j] += a[i] * b[j]`.
///
/// `dst` is truncated to its own length; a full convolution needs
/// `a.len() + b.len() - 1` samples.
#[inline]
pub fn conv_into(dst: &mut [f32], a: &[f32], b: &[f32]) {
    if dst.is_empty() || a.is_empty() || b.is_empty() {
        return;
    }
    // SAFETY: see [`add_into`].
    unsafe { (dispatch::conv_impl())(dst, a, b) }
}

// ---------------------------------------------------------------------------
// Portable reference implementations
// ---------------------------------------------------------------------------

/// Portable scalar reference implementations. Normative for every test.
pub mod scalar {
    use super::{BiquadCoeffs, BiquadState};

    /// `dst[i] += src[i]`.
    pub fn add_into(dst: &mut [f32], src: &[f32]) {
        let n = dst.len().min(src.len());
        for i in 0..n {
            dst[i] += src[i];
        }
    }

    /// `dst[i] *= g`.
    pub fn scale_into(dst: &mut [f32], g: f32) {
        for x in dst.iter_mut() {
            *x *= g;
        }
    }

    /// `dst[i] += src[i] * g`.
    pub fn mix_into(dst: &mut [f32], src: &[f32], g: f32) {
        let n = dst.len().min(src.len());
        for i in 0..n {
            dst[i] += src[i] * g;
        }
    }

    /// Stereo gain/pan write.
    pub fn gain_pan_into(
        dst_l: &mut [f32],
        dst_r: &mut [f32],
        src_l: &[f32],
        src_r: &[f32],
        gl: f32,
        gr: f32,
    ) {
        let n = dst_l
            .len()
            .min(dst_r.len())
            .min(src_l.len())
            .min(src_r.len());
        for i in 0..n {
            dst_l[i] = src_l[i] * gl;
            dst_r[i] = src_r[i] * gr;
        }
    }

    /// Scalar soft clip of a single sample.
    ///
    /// `f(x) = x * (27 + x^2) / (27 + 9x^2)` is a Padé approximant of `tanh`
    /// that is exact at `x = 0` and `x = ±3`; the input is clamped to `±3` first
    /// so the result is monotonic non-decreasing and never leaves `[-1, 1]`.
    #[inline]
    pub fn soft_clip_sample(x: f32) -> f32 {
        let xc = x.clamp(-3.0, 3.0);
        let x2 = xc * xc;
        xc * (27.0 + x2) / (27.0 + 9.0 * x2)
    }

    /// In-place soft clip.
    pub fn soft_clip_into(dst: &mut [f32]) {
        for x in dst.iter_mut() {
            *x = soft_clip_sample(*x);
        }
    }

    /// Peak absolute value.
    pub fn peak(samples: &[f32]) -> f32 {
        let mut m = 0.0f32;
        for &x in samples {
            let a = x.abs();
            if a > m {
                m = a;
            }
        }
        m
    }

    /// Root mean square.
    pub fn rms(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let mut sum = 0.0f64;
        for &x in samples {
            sum += (x as f64) * (x as f64);
        }
        (sum / samples.len() as f64).sqrt() as f32
    }

    /// Interleave two mono buffers.
    pub fn interleave_into(dst: &mut [f32], l: &[f32], r: &[f32]) {
        let n = (dst.len() / 2).min(l.len()).min(r.len());
        for i in 0..n {
            dst[2 * i] = l[i];
            dst[2 * i + 1] = r[i];
        }
    }

    /// Split an interleaved buffer.
    pub fn deinterleave(l: &mut [f32], r: &mut [f32], src: &[f32]) {
        let n = l.len().min(r.len()).min(src.len() / 2);
        for i in 0..n {
            l[i] = src[2 * i];
            r[i] = src[2 * i + 1];
        }
    }

    /// Transposed direct form II biquad, in place.
    pub fn biquad_process(coeffs: &BiquadCoeffs, state: &mut BiquadState, buf: &mut [f32]) {
        let (b0, b1, b2, a1, a2) = (coeffs.b0, coeffs.b1, coeffs.b2, coeffs.a1, coeffs.a2);
        let (mut z1, mut z2) = (state.z1, state.z2);
        for x in buf.iter_mut() {
            let xn = *x;
            let yn = b0 * xn + z1;
            z1 = b1 * xn - a1 * yn + z2;
            z2 = b2 * xn - a2 * yn;
            *x = yn;
        }
        state.z1 = z1;
        state.z2 = z2;
    }

    /// Four independent biquad sections, one per channel.
    pub fn biquad_process4(
        coeffs: &BiquadCoeffs,
        states: &mut [BiquadState; 4],
        ch0: &mut [f32],
        ch1: &mut [f32],
        ch2: &mut [f32],
        ch3: &mut [f32],
    ) {
        let n = ch0.len().min(ch1.len()).min(ch2.len()).min(ch3.len());
        for i in 0..n {
            let run = |x: f32, st: &mut BiquadState| -> f32 {
                let y = coeffs.b0 * x + st.z1;
                st.z1 = coeffs.b1 * x - coeffs.a1 * y + st.z2;
                st.z2 = coeffs.b2 * x - coeffs.a2 * y;
                y
            };
            ch0[i] = run(ch0[i], &mut states[0]);
            ch1[i] = run(ch1[i], &mut states[1]);
            ch2[i] = run(ch2[i], &mut states[2]);
            ch3[i] = run(ch3[i], &mut states[3]);
        }
    }

    /// Direct-form FIR with a shift-register delay line.
    pub fn fir_process(taps: &[f32], history: &mut [f32], buf: &mut [f32]) {
        let m = taps.len().min(history.len());
        if m == 0 {
            return;
        }
        for x in buf.iter_mut() {
            if m > 1 {
                history.copy_within(0..m - 1, 1);
            }
            history[0] = *x;
            let mut acc = 0.0f32;
            for j in 0..m {
                acc += taps[j] * history[j];
            }
            *x = acc;
        }
    }

    /// Short convolution accumulate.
    pub fn conv_into(dst: &mut [f32], a: &[f32], b: &[f32]) {
        for i in 0..a.len() {
            let ai = a[i];
            let room = dst.len().saturating_sub(i).min(b.len());
            for j in 0..room {
                dst[i + j] += ai * b[j];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// x86_64: AVX2 + FMA
// ---------------------------------------------------------------------------

/// x86_64 SIMD paths.
#[cfg(target_arch = "x86_64")]
pub mod x86 {
    /// AVX2 + FMA implementations (8 floats per vector).
    pub mod avx2 {
        use super::super::{BiquadCoeffs, BiquadState};
        use std::arch::x86_64::*;

        /// Horizontal sum of eight lanes.
        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn hsum256(v: __m256) -> f32 {
            // SAFETY: register-only shuffles on a live `__m256`; the AVX2
            // feature they require is enabled by this function's attribute.
            let lo = _mm256_castps256_ps128(v);
            let hi = _mm256_extractf128_ps(v, 1);
            let s = _mm_add_ps(lo, hi);
            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
            _mm_cvtss_f32(s)
        }

        /// Horizontal maximum of eight lanes.
        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn hmax256(v: __m256) -> f32 {
            // SAFETY: register-only shuffles; the AVX2 feature they need is
            // enabled by this function's attribute.
            let lo = _mm256_castps256_ps128(v);
            let hi = _mm256_extractf128_ps(v, 1);
            let s = _mm_max_ps(lo, hi);
            let s = _mm_max_ps(s, _mm_movehl_ps(s, s));
            let s = _mm_max_ss(s, _mm_shuffle_ps(s, s, 0x55));
            _mm_cvtss_f32(s)
        }

        /// `dst[i] += src[i]`.
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn add_into(dst: &mut [f32], src: &[f32]) {
            let n = dst.len().min(src.len());
            let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
            let mut i = 0usize;
            // SAFETY: `i + 8 <= n`, so both unaligned loads and the store stay
            // inside their allocations. Loads precede the matching store.
            unsafe {
                while i + 8 <= n {
                    let a = _mm256_loadu_ps(dp.add(i));
                    let b = _mm256_loadu_ps(sp.add(i));
                    _mm256_storeu_ps(dp.add(i), _mm256_add_ps(a, b));
                    i += 8;
                }
                while i < n {
                    *dp.add(i) += *sp.add(i);
                    i += 1;
                }
            }
        }

        /// `dst[i] *= g`.
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn scale_into(dst: &mut [f32], g: f32) {
            let n = dst.len();
            let dp = dst.as_mut_ptr();
            let mut i = 0usize;
            // SAFETY: bounds checked by the loop guards; unaligned ops are
            // permitted on any alignment.
            unsafe {
                let gv = _mm256_set1_ps(g);
                while i + 8 <= n {
                    let a = _mm256_loadu_ps(dp.add(i));
                    _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(a, gv));
                    i += 8;
                }
                while i < n {
                    *dp.add(i) *= g;
                    i += 1;
                }
            }
        }

        /// `dst[i] += src[i] * g`.
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn mix_into(dst: &mut [f32], src: &[f32], g: f32) {
            let n = dst.len().min(src.len());
            let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
            let mut i = 0usize;
            // SAFETY: `i + 8 <= n`; loads precede stores; unaligned ops allowed.
            unsafe {
                let gv = _mm256_set1_ps(g);
                while i + 8 <= n {
                    let a = _mm256_loadu_ps(dp.add(i));
                    let b = _mm256_loadu_ps(sp.add(i));
                    _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(b, gv, a));
                    i += 8;
                }
                while i < n {
                    *dp.add(i) += *sp.add(i) * g;
                    i += 1;
                }
            }
        }

        /// Stereo gain/pan write.
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn gain_pan_into(
            dst_l: &mut [f32],
            dst_r: &mut [f32],
            src_l: &[f32],
            src_r: &[f32],
            gl: f32,
            gr: f32,
        ) {
            let n = dst_l
                .len()
                .min(dst_r.len())
                .min(src_l.len())
                .min(src_r.len());
            let (dl, dr) = (dst_l.as_mut_ptr(), dst_r.as_mut_ptr());
            let (sl, sr) = (src_l.as_ptr(), src_r.as_ptr());
            let mut i = 0usize;
            // SAFETY: `i + 8 <= n` bounds every access; four independent
            // buffers, no overlap assumptions violated.
            unsafe {
                let gvl = _mm256_set1_ps(gl);
                let gvr = _mm256_set1_ps(gr);
                while i + 8 <= n {
                    let l = _mm256_loadu_ps(sl.add(i));
                    let r = _mm256_loadu_ps(sr.add(i));
                    _mm256_storeu_ps(dl.add(i), _mm256_mul_ps(l, gvl));
                    _mm256_storeu_ps(dr.add(i), _mm256_mul_ps(r, gvr));
                    i += 8;
                }
                while i < n {
                    *dl.add(i) = *sl.add(i) * gl;
                    *dr.add(i) = *sr.add(i) * gr;
                    i += 1;
                }
            }
        }

        /// Branchless Padé soft clip.
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn soft_clip_into(dst: &mut [f32]) {
            let n = dst.len();
            let dp = dst.as_mut_ptr();
            let mut i = 0usize;
            // SAFETY: `i + 8 <= n` guards both load and store.
            unsafe {
                let three = _mm256_set1_ps(3.0);
                let neg_three = _mm256_set1_ps(-3.0);
                let c27 = _mm256_set1_ps(27.0);
                let c9 = _mm256_set1_ps(9.0);
                while i + 8 <= n {
                    let x = _mm256_loadu_ps(dp.add(i));
                    let xc = _mm256_min_ps(_mm256_max_ps(x, neg_three), three);
                    let x2 = _mm256_mul_ps(xc, xc);
                    let num = _mm256_fmadd_ps(xc, _mm256_add_ps(c27, x2), _mm256_setzero_ps());
                    let den = _mm256_fmadd_ps(c9, x2, c27);
                    _mm256_storeu_ps(dp.add(i), _mm256_div_ps(num, den));
                    i += 8;
                }
                while i < n {
                    *dp.add(i) = super::super::scalar::soft_clip_sample(*dp.add(i));
                    i += 1;
                }
            }
        }

        /// Peak absolute value.
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn peak(samples: &[f32]) -> f32 {
            let n = samples.len();
            let sp = samples.as_ptr();
            let mut i = 0usize;
            // SAFETY: `i + 8 <= n`; `andnot` with -0.0 clears the sign bit.
            unsafe {
                let sign = _mm256_set1_ps(-0.0);
                let mut acc = _mm256_setzero_ps();
                while i + 8 <= n {
                    let v = _mm256_loadu_ps(sp.add(i));
                    acc = _mm256_max_ps(acc, _mm256_andnot_ps(sign, v));
                    i += 8;
                }
                let mut m = hmax256(acc);
                while i < n {
                    let a = (*sp.add(i)).abs();
                    if a > m {
                        m = a;
                    }
                    i += 1;
                }
                m
            }
        }

        /// Root mean square.
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn rms(samples: &[f32]) -> f32 {
            let n = samples.len();
            if n == 0 {
                return 0.0;
            }
            let sp = samples.as_ptr();
            let mut i = 0usize;
            // SAFETY: `i + 8 <= n`; FMA accumulation into a zeroed vector.
            unsafe {
                let mut acc = _mm256_setzero_ps();
                while i + 8 <= n {
                    let v = _mm256_loadu_ps(sp.add(i));
                    acc = _mm256_fmadd_ps(v, v, acc);
                    i += 8;
                }
                let mut sum = hsum256(acc) as f64;
                while i < n {
                    let v = *sp.add(i) as f64;
                    sum += v * v;
                    i += 1;
                }
                (sum / n as f64).sqrt() as f32
            }
        }

        /// Interleave `l` and `r`.
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn interleave_into(dst: &mut [f32], l: &[f32], r: &[f32]) {
            let n = (dst.len() / 2).min(l.len()).min(r.len());
            let (dp, lp, rp) = (dst.as_mut_ptr(), l.as_ptr(), r.as_ptr());
            let mut i = 0usize;
            // SAFETY: each iteration consumes 8 l/r samples and writes 16
            // outputs, all within `n` pairs.
            unsafe {
                while i + 8 <= n {
                    let lv = _mm256_loadu_ps(lp.add(i));
                    let rv = _mm256_loadu_ps(rp.add(i));
                    let lo = _mm256_unpacklo_ps(lv, rv);
                    let hi = _mm256_unpackhi_ps(lv, rv);
                    _mm256_storeu_ps(dp.add(2 * i), _mm256_permute2f128_ps(lo, hi, 0x20));
                    _mm256_storeu_ps(dp.add(2 * i + 8), _mm256_permute2f128_ps(lo, hi, 0x31));
                    i += 8;
                }
                while i < n {
                    *dp.add(2 * i) = *lp.add(i);
                    *dp.add(2 * i + 1) = *rp.add(i);
                    i += 1;
                }
            }
        }

        /// Deinterleave `src` into `l` and `r`.
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn deinterleave(l: &mut [f32], r: &mut [f32], src: &[f32]) {
            let n = l.len().min(r.len()).min(src.len() / 2);
            let (lp, rp, sp) = (l.as_mut_ptr(), r.as_mut_ptr(), src.as_ptr());
            let mut i = 0usize;
            // SAFETY: reads 16 interleaved samples, writes 8 to each output,
            // all inside `n` pairs.
            unsafe {
                while i + 8 <= n {
                    let a = _mm256_loadu_ps(sp.add(2 * i));
                    let b = _mm256_loadu_ps(sp.add(2 * i + 8));
                    // `a` holds pairs 0..3, `b` holds pairs 4..7. Re-group the
                    // 128-bit halves first, then the in-lane shuffle collects
                    // evens (left) and odds (right) in order.
                    let t0 = _mm256_permute2f128_ps(a, b, 0x20);
                    let t1 = _mm256_permute2f128_ps(a, b, 0x31);
                    _mm256_storeu_ps(lp.add(i), _mm256_shuffle_ps(t0, t1, 0x88));
                    _mm256_storeu_ps(rp.add(i), _mm256_shuffle_ps(t0, t1, 0xDD));
                    i += 8;
                }
                while i < n {
                    *lp.add(i) = *sp.add(2 * i);
                    *rp.add(i) = *sp.add(2 * i + 1);
                    i += 1;
                }
            }
        }

        /// Transposed direct form II biquad.
        ///
        /// The recurrence is strictly serial in time, so this path is
        /// latency-bound rather than throughput-bound: the win over scalar comes
        /// from FMA folding the `b0*x + z1` and state updates into one
        /// instruction each. `biquad_process4` is the shape that vectorises.
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn biquad_process(
            coeffs: &BiquadCoeffs,
            state: &mut BiquadState,
            buf: &mut [f32],
        ) {
            let (b0, b1, b2, a1, a2) = (coeffs.b0, coeffs.b1, coeffs.b2, coeffs.a1, coeffs.a2);
            let mut z1 = state.z1;
            let mut z2 = state.z2;
            // SAFETY: scalar FMA on plain `f32` values; no memory access.
            for x in buf.iter_mut() {
                let xn = *x;
                let yn = b0.mul_add(xn, z1);
                z1 = b1.mul_add(xn, z2) - a1 * yn;
                z2 = b2 * xn - a2 * yn;
                *x = yn;
            }
            state.z1 = z1;
            state.z2 = z2;
        }

        /// Four biquad sections processed 4-wide across channels.
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn biquad_process4(
            coeffs: &BiquadCoeffs,
            states: &mut [BiquadState; 4],
            ch0: &mut [f32],
            ch1: &mut [f32],
            ch2: &mut [f32],
            ch3: &mut [f32],
        ) {
            let n = ch0.len().min(ch1.len()).min(ch2.len()).min(ch3.len());
            let (p0, p1, p2, p3) = (
                ch0.as_mut_ptr(),
                ch1.as_mut_ptr(),
                ch2.as_mut_ptr(),
                ch3.as_mut_ptr(),
            );
            // SAFETY: all four pointers are valid for `n` elements; the
            // 4-lane vectors are assembled from scalar loads and scattered back
            // through a stack temporary, so no out-of-bounds access occurs.
            unsafe {
                let b0 = _mm_set1_ps(coeffs.b0);
                let b1 = _mm_set1_ps(coeffs.b1);
                let b2 = _mm_set1_ps(coeffs.b2);
                let a1 = _mm_set1_ps(coeffs.a1);
                let a2 = _mm_set1_ps(coeffs.a2);
                let mut z1 = _mm_setr_ps(states[0].z1, states[1].z1, states[2].z1, states[3].z1);
                let mut z2 = _mm_setr_ps(states[0].z2, states[1].z2, states[2].z2, states[3].z2);
                let mut out = [0.0f32; 4];
                for i in 0..n {
                    let x = _mm_setr_ps(*p0.add(i), *p1.add(i), *p2.add(i), *p3.add(i));
                    let y = _mm_fmadd_ps(b0, x, z1);
                    z1 = _mm_sub_ps(_mm_fmadd_ps(b1, x, z2), _mm_mul_ps(a1, y));
                    z2 = _mm_sub_ps(_mm_mul_ps(b2, x), _mm_mul_ps(a2, y));
                    _mm_storeu_ps(out.as_mut_ptr(), y);
                    *p0.add(i) = out[0];
                    *p1.add(i) = out[1];
                    *p2.add(i) = out[2];
                    *p3.add(i) = out[3];
                }
                _mm_storeu_ps(out.as_mut_ptr(), z1);
                states[0].z1 = out[0];
                states[1].z1 = out[1];
                states[2].z1 = out[2];
                states[3].z1 = out[3];
                _mm_storeu_ps(out.as_mut_ptr(), z2);
                states[0].z2 = out[0];
                states[1].z2 = out[1];
                states[2].z2 = out[2];
                states[3].z2 = out[3];
            }
        }

        /// FIR with a shift-register delay line and vectorised tap dot product.
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn fir_process(taps: &[f32], history: &mut [f32], buf: &mut [f32]) {
            let m = taps.len().min(history.len());
            if m == 0 {
                return;
            }
            let tp = taps.as_ptr();
            let hp = history.as_mut_ptr();
            // SAFETY: `hp` is valid for `m` elements and every vector access is
            // guarded by `j + 8 <= m`. The shift is a forward `memmove` of a
            // strictly overlapping region, which `copy_within` handles.
            unsafe {
                for x in buf.iter_mut() {
                    if m > 1 {
                        std::ptr::copy(hp, hp.add(1), m - 1);
                    }
                    *hp = *x;
                    let mut acc = _mm256_setzero_ps();
                    let mut j = 0usize;
                    while j + 8 <= m {
                        acc = _mm256_fmadd_ps(
                            _mm256_loadu_ps(tp.add(j)),
                            _mm256_loadu_ps(hp.add(j)),
                            acc,
                        );
                        j += 8;
                    }
                    let mut sum = hsum256(acc);
                    while j < m {
                        sum += *tp.add(j) * *hp.add(j);
                        j += 1;
                    }
                    *x = sum;
                }
            }
        }

        /// Short convolution accumulate.
        ///
        /// Four taps are folded per pass so the destination block is loaded and
        /// stored once for every four rows instead of once per row. That is what
        /// keeps this faster than the reference: the naive form re-reads a
        /// just-written cache line at offset +1 on every row, which stalls on
        /// store-to-load forwarding.
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn conv_into(dst: &mut [f32], a: &[f32], b: &[f32]) {
            let bp = b.as_ptr();
            let dp = dst.as_mut_ptr();
            let dl = dst.len();
            let bl = b.len();
            let al = a.len();
            let mut i = 0usize;
            // SAFETY: every write is bounded by `room`, which is derived from
            // `dst.len() - i`; the vector loop additionally requires
            // `j + 8 <= room` and `j >= 3`, so `bp.add(j - 3)` stays in range.
            unsafe {
                while i + 4 <= al {
                    let a0 = _mm256_set1_ps(*a.get_unchecked(i));
                    let a1 = _mm256_set1_ps(*a.get_unchecked(i + 1));
                    let a2 = _mm256_set1_ps(*a.get_unchecked(i + 2));
                    let a3 = _mm256_set1_ps(*a.get_unchecked(i + 3));
                    // The four rows reach three positions further than row `i`
                    // alone, so the block window is `bl + 3` wide (clipped by the
                    // destination).
                    let room = dl.saturating_sub(i).min(bl + 3);
                    if room == 0 {
                        break;
                    }
                    let vec_end = room.min(bl);
                    let mut j = 0usize;
                    while j < 3 && j < room {
                        let mut acc = *dp.add(i + j);
                        if j < bl {
                            acc += *a.get_unchecked(i) * *bp.add(j);
                        }
                        if j >= 1 {
                            acc += *a.get_unchecked(i + 1) * *bp.add(j - 1);
                        }
                        if j >= 2 {
                            acc += *a.get_unchecked(i + 2) * *bp.add(j - 2);
                        }
                        *dp.add(i + j) = acc;
                        j += 1;
                    }
                    while j + 8 <= vec_end {
                        let mut acc = _mm256_loadu_ps(dp.add(i + j));
                        acc = _mm256_fmadd_ps(a0, _mm256_loadu_ps(bp.add(j)), acc);
                        acc = _mm256_fmadd_ps(a1, _mm256_loadu_ps(bp.add(j - 1)), acc);
                        acc = _mm256_fmadd_ps(a2, _mm256_loadu_ps(bp.add(j - 2)), acc);
                        acc = _mm256_fmadd_ps(a3, _mm256_loadu_ps(bp.add(j - 3)), acc);
                        _mm256_storeu_ps(dp.add(i + j), acc);
                        j += 8;
                    }
                    while j < room {
                        let mut acc = *dp.add(i + j);
                        if j < bl {
                            acc += *a.get_unchecked(i) * *bp.add(j);
                        }
                        if j >= 1 {
                            acc += *a.get_unchecked(i + 1) * *bp.add(j - 1);
                        }
                        if j >= 2 {
                            acc += *a.get_unchecked(i + 2) * *bp.add(j - 2);
                        }
                        if j >= 3 {
                            acc += *a.get_unchecked(i + 3) * *bp.add(j - 3);
                        }
                        *dp.add(i + j) = acc;
                        j += 1;
                    }
                    i += 4;
                }
                while i < al {
                    let room = dl.saturating_sub(i).min(bl);
                    if room == 0 {
                        break;
                    }
                    let av = _mm256_set1_ps(*a.get_unchecked(i));
                    let mut j = 0usize;
                    while j + 8 <= room {
                        let d = _mm256_loadu_ps(dp.add(i + j));
                        let bv = _mm256_loadu_ps(bp.add(j));
                        _mm256_storeu_ps(dp.add(i + j), _mm256_fmadd_ps(av, bv, d));
                        j += 8;
                    }
                    while j < room {
                        *dp.add(i + j) += *a.get_unchecked(i) * *bp.add(j);
                        j += 1;
                    }
                    i += 1;
                }
            }
        }
    }

    /// SSE4.1 implementations (4 floats per vector).
    ///
    /// These exist so a CPU that predates AVX2 still gets vectorised elementwise
    /// work. The recursive kernels (biquad, FIR, convolution) fall back to the
    /// scalar reference at this level: they are latency- or shuffle-bound and
    /// 128-bit width buys nothing measurable.
    pub mod sse41 {
        use std::arch::x86_64::*;

        /// `dst[i] += src[i]`.
        #[target_feature(enable = "sse4.1")]
        pub unsafe fn add_into(dst: &mut [f32], src: &[f32]) {
            let n = dst.len().min(src.len());
            let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
            let mut i = 0usize;
            // SAFETY: `i + 4 <= n` bounds every load and store.
            unsafe {
                while i + 4 <= n {
                    let a = _mm_loadu_ps(dp.add(i));
                    let b = _mm_loadu_ps(sp.add(i));
                    _mm_storeu_ps(dp.add(i), _mm_add_ps(a, b));
                    i += 4;
                }
                while i < n {
                    *dp.add(i) += *sp.add(i);
                    i += 1;
                }
            }
        }

        /// `dst[i] *= g`.
        #[target_feature(enable = "sse4.1")]
        pub unsafe fn scale_into(dst: &mut [f32], g: f32) {
            let n = dst.len();
            let dp = dst.as_mut_ptr();
            let mut i = 0usize;
            // SAFETY: `i + 4 <= n`.
            unsafe {
                let gv = _mm_set1_ps(g);
                while i + 4 <= n {
                    let a = _mm_loadu_ps(dp.add(i));
                    _mm_storeu_ps(dp.add(i), _mm_mul_ps(a, gv));
                    i += 4;
                }
                while i < n {
                    *dp.add(i) *= g;
                    i += 1;
                }
            }
        }

        /// `dst[i] += src[i] * g`.
        #[target_feature(enable = "sse4.1")]
        pub unsafe fn mix_into(dst: &mut [f32], src: &[f32], g: f32) {
            let n = dst.len().min(src.len());
            let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
            let mut i = 0usize;
            // SAFETY: `i + 4 <= n`.
            unsafe {
                let gv = _mm_set1_ps(g);
                while i + 4 <= n {
                    let a = _mm_loadu_ps(dp.add(i));
                    let b = _mm_loadu_ps(sp.add(i));
                    _mm_storeu_ps(dp.add(i), _mm_add_ps(a, _mm_mul_ps(b, gv)));
                    i += 4;
                }
                while i < n {
                    *dp.add(i) += *sp.add(i) * g;
                    i += 1;
                }
            }
        }

        /// Stereo gain/pan write.
        #[target_feature(enable = "sse4.1")]
        pub unsafe fn gain_pan_into(
            dst_l: &mut [f32],
            dst_r: &mut [f32],
            src_l: &[f32],
            src_r: &[f32],
            gl: f32,
            gr: f32,
        ) {
            let n = dst_l
                .len()
                .min(dst_r.len())
                .min(src_l.len())
                .min(src_r.len());
            let (dl, dr) = (dst_l.as_mut_ptr(), dst_r.as_mut_ptr());
            let (sl, sr) = (src_l.as_ptr(), src_r.as_ptr());
            let mut i = 0usize;
            // SAFETY: `i + 4 <= n` bounds all four buffers.
            unsafe {
                let gvl = _mm_set1_ps(gl);
                let gvr = _mm_set1_ps(gr);
                while i + 4 <= n {
                    let l = _mm_loadu_ps(sl.add(i));
                    let r = _mm_loadu_ps(sr.add(i));
                    _mm_storeu_ps(dl.add(i), _mm_mul_ps(l, gvl));
                    _mm_storeu_ps(dr.add(i), _mm_mul_ps(r, gvr));
                    i += 4;
                }
                while i < n {
                    *dl.add(i) = *sl.add(i) * gl;
                    *dr.add(i) = *sr.add(i) * gr;
                    i += 1;
                }
            }
        }

        /// Branchless Padé soft clip.
        #[target_feature(enable = "sse4.1")]
        pub unsafe fn soft_clip_into(dst: &mut [f32]) {
            let n = dst.len();
            let dp = dst.as_mut_ptr();
            let mut i = 0usize;
            // SAFETY: `i + 4 <= n`.
            unsafe {
                let three = _mm_set1_ps(3.0);
                let neg_three = _mm_set1_ps(-3.0);
                let c27 = _mm_set1_ps(27.0);
                let c9 = _mm_set1_ps(9.0);
                while i + 4 <= n {
                    let x = _mm_loadu_ps(dp.add(i));
                    let xc = _mm_min_ps(_mm_max_ps(x, neg_three), three);
                    let x2 = _mm_mul_ps(xc, xc);
                    let num = _mm_mul_ps(xc, _mm_add_ps(c27, x2));
                    let den = _mm_add_ps(c27, _mm_mul_ps(c9, x2));
                    _mm_storeu_ps(dp.add(i), _mm_div_ps(num, den));
                    i += 4;
                }
                while i < n {
                    *dp.add(i) = super::super::scalar::soft_clip_sample(*dp.add(i));
                    i += 1;
                }
            }
        }

        /// Peak absolute value.
        #[target_feature(enable = "sse4.1")]
        pub unsafe fn peak(samples: &[f32]) -> f32 {
            let n = samples.len();
            let sp = samples.as_ptr();
            let mut i = 0usize;
            // SAFETY: `i + 4 <= n`; `andnot` clears the sign bit.
            unsafe {
                let sign = _mm_set1_ps(-0.0);
                let mut acc = _mm_setzero_ps();
                while i + 4 <= n {
                    let v = _mm_loadu_ps(sp.add(i));
                    acc = _mm_max_ps(acc, _mm_andnot_ps(sign, v));
                    i += 4;
                }
                let mut m = _mm_cvtss_f32(acc);
                let mut lanes = [0.0f32; 4];
                _mm_storeu_ps(lanes.as_mut_ptr(), acc);
                for lane in lanes {
                    m = m.max(lane);
                }
                while i < n {
                    let a = (*sp.add(i)).abs();
                    if a > m {
                        m = a;
                    }
                    i += 1;
                }
                m
            }
        }

        /// Root mean square.
        #[target_feature(enable = "sse4.1")]
        pub unsafe fn rms(samples: &[f32]) -> f32 {
            let n = samples.len();
            if n == 0 {
                return 0.0;
            }
            let sp = samples.as_ptr();
            let mut i = 0usize;
            // SAFETY: `i + 4 <= n`.
            unsafe {
                let mut acc = _mm_setzero_ps();
                while i + 4 <= n {
                    let v = _mm_loadu_ps(sp.add(i));
                    acc = _mm_add_ps(acc, _mm_mul_ps(v, v));
                    i += 4;
                }
                let mut lanes = [0.0f32; 4];
                _mm_storeu_ps(lanes.as_mut_ptr(), acc);
                let mut sum = lanes.iter().map(|&v| v as f64).sum::<f64>();
                while i < n {
                    let v = *sp.add(i) as f64;
                    sum += v * v;
                    i += 1;
                }
                (sum / n as f64).sqrt() as f32
            }
        }

        /// Interleave `l` and `r`.
        #[target_feature(enable = "sse4.1")]
        pub unsafe fn interleave_into(dst: &mut [f32], l: &[f32], r: &[f32]) {
            let n = (dst.len() / 2).min(l.len()).min(r.len());
            let (dp, lp, rp) = (dst.as_mut_ptr(), l.as_ptr(), r.as_ptr());
            let mut i = 0usize;
            // SAFETY: reads 4 pairs, writes 8 outputs, all within `n`.
            unsafe {
                while i + 4 <= n {
                    let lv = _mm_loadu_ps(lp.add(i));
                    let rv = _mm_loadu_ps(rp.add(i));
                    _mm_storeu_ps(dp.add(2 * i), _mm_unpacklo_ps(lv, rv));
                    _mm_storeu_ps(dp.add(2 * i + 4), _mm_unpackhi_ps(lv, rv));
                    i += 4;
                }
                while i < n {
                    *dp.add(2 * i) = *lp.add(i);
                    *dp.add(2 * i + 1) = *rp.add(i);
                    i += 1;
                }
            }
        }

        /// Deinterleave `src` into `l` and `r`.
        #[target_feature(enable = "sse4.1")]
        pub unsafe fn deinterleave(l: &mut [f32], r: &mut [f32], src: &[f32]) {
            let n = l.len().min(r.len()).min(src.len() / 2);
            let (lp, rp, sp) = (l.as_mut_ptr(), r.as_mut_ptr(), src.as_ptr());
            let mut i = 0usize;
            // SAFETY: reads 8 interleaved samples, writes 4 to each output.
            unsafe {
                while i + 4 <= n {
                    let a = _mm_loadu_ps(sp.add(2 * i));
                    let b = _mm_loadu_ps(sp.add(2 * i + 4));
                    _mm_storeu_ps(lp.add(i), _mm_shuffle_ps(a, b, 0x88));
                    _mm_storeu_ps(rp.add(i), _mm_shuffle_ps(a, b, 0xDD));
                    i += 4;
                }
                while i < n {
                    *lp.add(i) = *sp.add(2 * i);
                    *rp.add(i) = *sp.add(2 * i + 1);
                    i += 1;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// aarch64: NEON
// ---------------------------------------------------------------------------

/// aarch64 SIMD paths.
#[cfg(target_arch = "aarch64")]
pub mod arm {
    /// NEON implementations (4 floats per vector).
    pub mod neon {
        use super::super::{BiquadCoeffs, BiquadState};
        use std::arch::aarch64::*;

        /// `dst[i] += src[i]`.
        #[target_feature(enable = "neon")]
        pub unsafe fn add_into(dst: &mut [f32], src: &[f32]) {
            let n = dst.len().min(src.len());
            let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
            let mut i = 0usize;
            // SAFETY: `i + 4 <= n` bounds every load and store.
            unsafe {
                while i + 4 <= n {
                    let a = vld1q_f32(dp.add(i));
                    let b = vld1q_f32(sp.add(i));
                    vst1q_f32(dp.add(i), vaddq_f32(a, b));
                    i += 4;
                }
                while i < n {
                    *dp.add(i) += *sp.add(i);
                    i += 1;
                }
            }
        }

        /// `dst[i] *= g`.
        #[target_feature(enable = "neon")]
        pub unsafe fn scale_into(dst: &mut [f32], g: f32) {
            let n = dst.len();
            let dp = dst.as_mut_ptr();
            let mut i = 0usize;
            // SAFETY: `i + 4 <= n`.
            unsafe {
                let gv = vdupq_n_f32(g);
                while i + 4 <= n {
                    let a = vld1q_f32(dp.add(i));
                    vst1q_f32(dp.add(i), vmulq_f32(a, gv));
                    i += 4;
                }
                while i < n {
                    *dp.add(i) *= g;
                    i += 1;
                }
            }
        }

        /// `dst[i] += src[i] * g`.
        #[target_feature(enable = "neon")]
        pub unsafe fn mix_into(dst: &mut [f32], src: &[f32], g: f32) {
            let n = dst.len().min(src.len());
            let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
            let mut i = 0usize;
            // SAFETY: `i + 4 <= n`.
            unsafe {
                let gv = vdupq_n_f32(g);
                while i + 4 <= n {
                    let a = vld1q_f32(dp.add(i));
                    let b = vld1q_f32(sp.add(i));
                    vst1q_f32(dp.add(i), vfmaq_f32(a, b, gv));
                    i += 4;
                }
                while i < n {
                    *dp.add(i) += *sp.add(i) * g;
                    i += 1;
                }
            }
        }

        /// Stereo gain/pan write.
        #[target_feature(enable = "neon")]
        pub unsafe fn gain_pan_into(
            dst_l: &mut [f32],
            dst_r: &mut [f32],
            src_l: &[f32],
            src_r: &[f32],
            gl: f32,
            gr: f32,
        ) {
            let n = dst_l
                .len()
                .min(dst_r.len())
                .min(src_l.len())
                .min(src_r.len());
            let (dl, dr) = (dst_l.as_mut_ptr(), dst_r.as_mut_ptr());
            let (sl, sr) = (src_l.as_ptr(), src_r.as_ptr());
            let mut i = 0usize;
            // SAFETY: `i + 4 <= n` bounds all four buffers.
            unsafe {
                let gvl = vdupq_n_f32(gl);
                let gvr = vdupq_n_f32(gr);
                while i + 4 <= n {
                    let l = vld1q_f32(sl.add(i));
                    let r = vld1q_f32(sr.add(i));
                    vst1q_f32(dl.add(i), vmulq_f32(l, gvl));
                    vst1q_f32(dr.add(i), vmulq_f32(r, gvr));
                    i += 4;
                }
                while i < n {
                    *dl.add(i) = *sl.add(i) * gl;
                    *dr.add(i) = *sr.add(i) * gr;
                    i += 1;
                }
            }
        }

        /// Branchless Padé soft clip.
        #[target_feature(enable = "neon")]
        pub unsafe fn soft_clip_into(dst: &mut [f32]) {
            let n = dst.len();
            let dp = dst.as_mut_ptr();
            let mut i = 0usize;
            // SAFETY: `i + 4 <= n`.
            unsafe {
                let three = vdupq_n_f32(3.0);
                let neg_three = vdupq_n_f32(-3.0);
                let c27 = vdupq_n_f32(27.0);
                let c9 = vdupq_n_f32(9.0);
                while i + 4 <= n {
                    let x = vld1q_f32(dp.add(i));
                    let xc = vminq_f32(vmaxq_f32(x, neg_three), three);
                    let x2 = vmulq_f32(xc, xc);
                    let num = vmulq_f32(xc, vaddq_f32(c27, x2));
                    let den = vfmaq_f32(c27, c9, x2);
                    vst1q_f32(dp.add(i), vdivq_f32(num, den));
                    i += 4;
                }
                while i < n {
                    *dp.add(i) = super::super::scalar::soft_clip_sample(*dp.add(i));
                    i += 1;
                }
            }
        }

        /// Peak absolute value.
        #[target_feature(enable = "neon")]
        pub unsafe fn peak(samples: &[f32]) -> f32 {
            let n = samples.len();
            let sp = samples.as_ptr();
            let mut i = 0usize;
            // SAFETY: `i + 4 <= n`.
            unsafe {
                let mut acc = vdupq_n_f32(0.0);
                while i + 4 <= n {
                    let v = vld1q_f32(sp.add(i));
                    acc = vmaxq_f32(acc, vabsq_f32(v));
                    i += 4;
                }
                let mut m = vmaxvq_f32(acc);
                while i < n {
                    let a = (*sp.add(i)).abs();
                    if a > m {
                        m = a;
                    }
                    i += 1;
                }
                m
            }
        }

        /// Root mean square.
        #[target_feature(enable = "neon")]
        pub unsafe fn rms(samples: &[f32]) -> f32 {
            let n = samples.len();
            if n == 0 {
                return 0.0;
            }
            let sp = samples.as_ptr();
            let mut i = 0usize;
            // SAFETY: `i + 4 <= n`.
            unsafe {
                let mut acc = vdupq_n_f32(0.0);
                while i + 4 <= n {
                    let v = vld1q_f32(sp.add(i));
                    acc = vfmaq_f32(acc, v, v);
                    i += 4;
                }
                let mut sum = vaddvq_f32(acc) as f64;
                while i < n {
                    let v = *sp.add(i) as f64;
                    sum += v * v;
                    i += 1;
                }
                (sum / n as f64).sqrt() as f32
            }
        }

        /// Interleave `l` and `r`.
        #[target_feature(enable = "neon")]
        pub unsafe fn interleave_into(dst: &mut [f32], l: &[f32], r: &[f32]) {
            let n = (dst.len() / 2).min(l.len()).min(r.len());
            let (dp, lp, rp) = (dst.as_mut_ptr(), l.as_ptr(), r.as_ptr());
            let mut i = 0usize;
            // SAFETY: reads 4 pairs, writes 8 outputs, all within `n`.
            unsafe {
                while i + 4 <= n {
                    let lv = vld1q_f32(lp.add(i));
                    let rv = vld1q_f32(rp.add(i));
                    vst1q_f32(dp.add(2 * i), vzip1q_f32(lv, rv));
                    vst1q_f32(dp.add(2 * i + 4), vzip2q_f32(lv, rv));
                    i += 4;
                }
                while i < n {
                    *dp.add(2 * i) = *lp.add(i);
                    *dp.add(2 * i + 1) = *rp.add(i);
                    i += 1;
                }
            }
        }

        /// Deinterleave `src` into `l` and `r`.
        #[target_feature(enable = "neon")]
        pub unsafe fn deinterleave(l: &mut [f32], r: &mut [f32], src: &[f32]) {
            let n = l.len().min(r.len()).min(src.len() / 2);
            let (lp, rp, sp) = (l.as_mut_ptr(), r.as_mut_ptr(), src.as_ptr());
            let mut i = 0usize;
            // SAFETY: reads 8 interleaved samples, writes 4 to each output.
            unsafe {
                while i + 4 <= n {
                    let a = vld1q_f32(sp.add(2 * i));
                    let b = vld1q_f32(sp.add(2 * i + 4));
                    vst1q_f32(lp.add(i), vuzp1q_f32(a, b));
                    vst1q_f32(rp.add(i), vuzp2q_f32(a, b));
                    i += 4;
                }
                while i < n {
                    *lp.add(i) = *sp.add(2 * i);
                    *rp.add(i) = *sp.add(2 * i + 1);
                    i += 1;
                }
            }
        }

        /// Transposed direct form II biquad (FMA, serial recurrence).
        #[target_feature(enable = "neon")]
        pub unsafe fn biquad_process(
            coeffs: &BiquadCoeffs,
            state: &mut BiquadState,
            buf: &mut [f32],
        ) {
            let (b0, b1, b2, a1, a2) = (coeffs.b0, coeffs.b1, coeffs.b2, coeffs.a1, coeffs.a2);
            let mut z1 = state.z1;
            let mut z2 = state.z2;
            // SAFETY: scalar arithmetic on `f32` values only.
            for x in buf.iter_mut() {
                let xn = *x;
                let yn = b0.mul_add(xn, z1);
                z1 = b1.mul_add(xn, z2) - a1 * yn;
                z2 = b2 * xn - a2 * yn;
                *x = yn;
            }
            state.z1 = z1;
            state.z2 = z2;
        }

        /// Four biquad sections processed 4-wide across channels.
        #[target_feature(enable = "neon")]
        pub unsafe fn biquad_process4(
            coeffs: &BiquadCoeffs,
            states: &mut [BiquadState; 4],
            ch0: &mut [f32],
            ch1: &mut [f32],
            ch2: &mut [f32],
            ch3: &mut [f32],
        ) {
            let n = ch0.len().min(ch1.len()).min(ch2.len()).min(ch3.len());
            let (p0, p1, p2, p3) = (
                ch0.as_mut_ptr(),
                ch1.as_mut_ptr(),
                ch2.as_mut_ptr(),
                ch3.as_mut_ptr(),
            );
            // SAFETY: all four pointers are valid for `n` elements; lanes are
            // assembled from scalar loads and scattered through a stack buffer.
            unsafe {
                let b0 = vdupq_n_f32(coeffs.b0);
                let b1 = vdupq_n_f32(coeffs.b1);
                let b2 = vdupq_n_f32(coeffs.b2);
                let a1 = vdupq_n_f32(coeffs.a1);
                let a2 = vdupq_n_f32(coeffs.a2);
                let mut z1 = vld1q_f32([states[0].z1, states[1].z1, states[2].z1, states[3].z1].as_ptr());
                let mut z2 = vld1q_f32([states[0].z2, states[1].z2, states[2].z2, states[3].z2].as_ptr());
                let mut out = [0.0f32; 4];
                for i in 0..n {
                    let x = vld1q_f32([*p0.add(i), *p1.add(i), *p2.add(i), *p3.add(i)].as_ptr());
                    let y = vfmaq_f32(z1, b0, x);
                    z1 = vsubq_f32(vfmaq_f32(z2, b1, x), vmulq_f32(a1, y));
                    z2 = vsubq_f32(vmulq_f32(b2, x), vmulq_f32(a2, y));
                    vst1q_f32(out.as_mut_ptr(), y);
                    *p0.add(i) = out[0];
                    *p1.add(i) = out[1];
                    *p2.add(i) = out[2];
                    *p3.add(i) = out[3];
                }
                vst1q_f32(out.as_mut_ptr(), z1);
                states[0].z1 = out[0];
                states[1].z1 = out[1];
                states[2].z1 = out[2];
                states[3].z1 = out[3];
                vst1q_f32(out.as_mut_ptr(), z2);
                states[0].z2 = out[0];
                states[1].z2 = out[1];
                states[2].z2 = out[2];
                states[3].z2 = out[3];
            }
        }

        /// FIR with a shift-register delay line and vectorised tap dot product.
        #[target_feature(enable = "neon")]
        pub unsafe fn fir_process(taps: &[f32], history: &mut [f32], buf: &mut [f32]) {
            let m = taps.len().min(history.len());
            if m == 0 {
                return;
            }
            let tp = taps.as_ptr();
            let hp = history.as_mut_ptr();
            // SAFETY: `hp` is valid for `m` elements; vector access guarded by
            // `j + 4 <= m`; forward `memmove` of an overlapping region is legal.
            unsafe {
                for x in buf.iter_mut() {
                    if m > 1 {
                        std::ptr::copy(hp, hp.add(1), m - 1);
                    }
                    *hp = *x;
                    let mut acc = vdupq_n_f32(0.0);
                    let mut j = 0usize;
                    while j + 4 <= m {
                        acc = vfmaq_f32(
                            acc,
                            vld1q_f32(tp.add(j)),
                            vld1q_f32(hp.add(j)),
                        );
                        j += 4;
                    }
                    let mut sum = vaddvq_f32(acc);
                    while j < m {
                        sum += *tp.add(j) * *hp.add(j);
                        j += 1;
                    }
                    *x = sum;
                }
            }
        }

        /// Short convolution accumulate.
        #[target_feature(enable = "neon")]
        pub unsafe fn conv_into(dst: &mut [f32], a: &[f32], b: &[f32]) {
            let bp = b.as_ptr();
            let dp = dst.as_mut_ptr();
            // SAFETY: `room` bounds every write; vector loop needs `j + 4 <= room`.
            unsafe {
                for i in 0..a.len() {
                    let room = dst.len().saturating_sub(i).min(b.len());
                    if room == 0 {
                        break;
                    }
                    let ai = *a.get_unchecked(i);
                    let av = vdupq_n_f32(ai);
                    let mut j = 0usize;
                    while j + 4 <= room {
                        let d = vld1q_f32(dp.add(i + j));
                        let bv = vld1q_f32(bp.add(j));
                        vst1q_f32(dp.add(i + j), vfmaq_f32(d, av, bv));
                        j += 4;
                    }
                    while j < room {
                        *dp.add(i + j) += ai * *bp.add(j);
                        j += 1;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SimdLevel;

    const LENS: [usize; 5] = [1, 7, 64, 1023, 4096];
    const TOL: f32 = 1e-5;

    /// Deterministic xorshift so failures are reproducible.
    struct Rng(u32);

    impl Rng {
        fn new(seed: u32) -> Self {
            Rng(seed | 1)
        }
        fn next_u32(&mut self) -> u32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            self.0 = x;
            x
        }
        fn f32(&mut self) -> f32 {
            (self.next_u32() >> 8) as f32 / 8_388_608.0 - 1.0
        }
        fn vec(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.f32()).collect()
        }
    }

    fn close(a: f32, b: f32) -> bool {
        let diff = (a - b).abs();
        diff <= TOL || diff <= TOL * a.abs().max(b.abs())
    }

    fn assert_close(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length mismatch");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(close(*g, *w), "{what}: index {i}: {g} vs {w}");
        }
    }

    fn coeffs() -> BiquadCoeffs {
        BiquadCoeffs {
            b0: 0.067_455_18,
            b1: 0.134_910_36,
            b2: 0.067_455_18,
            a1: -1.142_980_3,
            a2: 0.412_801_03,
        }
    }

    /// Naive direct form I, the textbook definition the TDF-II must agree with.
    fn biquad_df1(c: &BiquadCoeffs, x: &[f32]) -> Vec<f32> {
        let (mut x1, mut x2, mut y1, mut y2) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        x.iter()
            .map(|&xn| {
                let yn = c.b0 * xn + c.b1 * x1 + c.b2 * x2 - c.a1 * y1 - c.a2 * y2;
                x2 = x1;
                x1 = xn;
                y2 = y1;
                y1 = yn;
                yn
            })
            .collect()
    }

    #[test]
    fn add_into_matches_scalar() {
        for &n in &LENS {
            let mut r = Rng::new(n as u32 + 1);
            let a = r.vec(n);
            let b = r.vec(n);
            let mut want = a.clone();
            scalar::add_into(&mut want, &b);
            let mut got = a.clone();
            add_into(&mut got, &b);
            assert_close(&got, &want, "add_into");
        }
    }

    #[test]
    fn add_into_truncates_to_shorter() {
        let mut got = vec![1.0f32; 9];
        add_into(&mut got, &[2.0; 4]);
        assert_eq!(got[..4], [3.0; 4]);
        assert_eq!(got[4..], [1.0; 5]);
    }

    #[test]
    fn scale_into_matches_scalar() {
        for &n in &LENS {
            let mut r = Rng::new(n as u32 + 2);
            let a = r.vec(n);
            let mut want = a.clone();
            scalar::scale_into(&mut want, 0.37);
            let mut got = a.clone();
            scale_into(&mut got, 0.37);
            assert_close(&got, &want, "scale_into");
        }
    }

    #[test]
    fn mix_into_matches_scalar() {
        for &n in &LENS {
            let mut r = Rng::new(n as u32 + 3);
            let a = r.vec(n);
            let b = r.vec(n);
            let mut want = a.clone();
            scalar::mix_into(&mut want, &b, 0.81);
            let mut got = a.clone();
            mix_into(&mut got, &b, 0.81);
            assert_close(&got, &want, "mix_into");
        }
    }

    #[test]
    fn gain_pan_matches_scalar() {
        for &n in &LENS {
            let mut r = Rng::new(n as u32 + 4);
            let l = r.vec(n);
            let rr = r.vec(n);
            let mut wl = vec![0.0f32; n];
            let mut wr = vec![0.0f32; n];
            scalar::gain_pan_into(&mut wl, &mut wr, &l, &rr, 0.25, 0.9);
            let mut gl = vec![0.0f32; n];
            let mut gr = vec![0.0f32; n];
            gain_pan_into(&mut gl, &mut gr, &l, &rr, 0.25, 0.9);
            assert_close(&gl, &wl, "gain_pan l");
            assert_close(&gr, &wr, "gain_pan r");
        }
    }

    #[test]
    fn soft_clip_matches_scalar() {
        for &n in &LENS {
            let mut r = Rng::new(n as u32 + 5);
            let a: Vec<f32> = r.vec(n).into_iter().map(|x| x * 6.0).collect();
            let mut want = a.clone();
            scalar::soft_clip_into(&mut want);
            let mut got = a.clone();
            soft_clip_into(&mut got);
            assert_close(&got, &want, "soft_clip");
        }
    }

    #[test]
    fn soft_clip_is_bounded_and_monotonic() {
        let mut xs: Vec<f32> = (-600..=600).map(|i| i as f32 * 0.02).collect();
        xs.push(1e9);
        xs.push(-1e9);
        xs.push(f32::INFINITY);
        xs.push(f32::NEG_INFINITY);
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut ys = xs.clone();
        soft_clip_into(&mut ys);
        for &y in &ys {
            assert!(y.is_finite(), "non-finite output {y}");
            assert!(y.abs() <= 1.0 + 1e-6, "out of range {y}");
        }
        for w in ys.windows(2) {
            assert!(w[1] >= w[0], "not monotonic: {} then {}", w[0], w[1]);
        }
    }

    #[test]
    fn peak_matches_naive() {
        for &n in &LENS {
            let mut r = Rng::new(n as u32 + 6);
            let a: Vec<f32> = r.vec(n).into_iter().map(|x| x * 3.0).collect();
            let want = a.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            assert!(close(peak(&a), want), "peak {n}");
        }
    }

    #[test]
    fn rms_matches_naive() {
        for &n in &LENS {
            let mut r = Rng::new(n as u32 + 7);
            let a = r.vec(n);
            let want = (a.iter().map(|x| (x * x) as f64).sum::<f64>() / n as f64).sqrt() as f32;
            assert!(close(rms(&a), want), "rms {n}");
        }
    }

    #[test]
    fn interleave_deinterleave_round_trip() {
        for &n in &LENS {
            let mut r = Rng::new(n as u32 + 8);
            let l = r.vec(n);
            let rr = r.vec(n);
            let mut inter = vec![0.0f32; 2 * n];
            interleave_into(&mut inter, &l, &rr);
            for i in 0..n {
                assert_eq!(inter[2 * i], l[i]);
                assert_eq!(inter[2 * i + 1], rr[i]);
            }
            let mut gl = vec![0.0f32; n];
            let mut gr = vec![0.0f32; n];
            deinterleave(&mut gl, &mut gr, &inter);
            assert_eq!(gl, l, "left round trip {n}");
            assert_eq!(gr, rr, "right round trip {n}");
        }
    }

    #[test]
    fn biquad_matches_direct_form_one() {
        let c = coeffs();
        for &n in &LENS {
            let mut r = Rng::new(n as u32 + 9);
            let x = r.vec(n);
            let want = biquad_df1(&c, &x);
            let mut got = x.clone();
            let mut st = BiquadState::default();
            biquad_process(&c, &mut st, &mut got);
            assert_close(&got, &want, "biquad");
        }
    }

    #[test]
    fn biquad_state_persists_across_blocks() {
        let c = coeffs();
        let mut r = Rng::new(77);
        let x = r.vec(512);
        let want = biquad_df1(&c, &x);
        let mut got = x.clone();
        let mut st = BiquadState::default();
        biquad_process(&c, &mut st, &mut got[..200]);
        biquad_process(&c, &mut st, &mut got[200..]);
        assert_close(&got, &want, "biquad split blocks");
    }

    #[test]
    fn biquad_process4_matches_four_scalar_runs() {
        let c = coeffs();
        for &n in &LENS {
            let mut r = Rng::new(n as u32 + 10);
            let chans: Vec<Vec<f32>> = (0..4).map(|_| r.vec(n)).collect();
            let mut wants: Vec<Vec<f32>> = Vec::new();
            for ch in &chans {
                let mut v = ch.clone();
                let mut st = BiquadState::default();
                scalar::biquad_process(&c, &mut st, &mut v);
                wants.push(v);
            }
            let (mut a, mut b, mut cc, mut d) = (
                chans[0].clone(),
                chans[1].clone(),
                chans[2].clone(),
                chans[3].clone(),
            );
            let mut states = [BiquadState::default(); 4];
            biquad_process4(&c, &mut states, &mut a, &mut b, &mut cc, &mut d);
            assert_close(&a, &wants[0], "ch0");
            assert_close(&b, &wants[1], "ch1");
            assert_close(&cc, &wants[2], "ch2");
            assert_close(&d, &wants[3], "ch3");
        }
    }

    #[test]
    fn fir_matches_naive_convolution() {
        let mut r = Rng::new(31);
        let taps: Vec<f32> = (0..17).map(|i| r.f32() * (-0.5f32).powi(i as i32)).collect();
        for &n in &LENS {
            let x = r.vec(n);
            let mut want = vec![0.0f32; n];
            for i in 0..n {
                let mut acc = 0.0f32;
                for j in 0..taps.len() {
                    if i >= j {
                        acc += taps[j] * x[i - j];
                    }
                }
                want[i] = acc;
            }
            let mut got = x.clone();
            let mut hist = vec![0.0f32; taps.len()];
            fir_process(&taps, &mut hist, &mut got);
            assert_close(&got, &want, "fir");
        }
    }

    #[test]
    fn conv_matches_naive() {
        for &n in &LENS {
            let mut r = Rng::new(n as u32 + 11);
            let a = r.vec(n);
            let b = r.vec(9);
            let mut want = vec![0.0f32; n + b.len() - 1];
            for i in 0..a.len() {
                for j in 0..b.len() {
                    want[i + j] += a[i] * b[j];
                }
            }
            let mut got = vec![0.0f32; want.len()];
            conv_into(&mut got, &a, &b);
            assert_close(&got, &want, "conv");
        }
    }

    #[test]
    fn conv_respects_short_destination() {
        let a = [1.0f32, 2.0, 3.0];
        let b = [4.0f32, 5.0, 6.0];
        let mut got = vec![0.0f32; 4];
        conv_into(&mut got, &a, &b);
        assert_eq!(got, [4.0, 13.0, 28.0, 27.0]);
    }

    /// Exact `dst == src` overlap, expressed through raw pointers because the
    /// safe signatures forbid it by construction. The kernels load each lane
    /// group before storing it, so the probe must see `x + x`, not `x + (x+x)`.
    #[test]
    fn aliasing_exact_overlap() {
        for &n in &LENS {
            let mut r = Rng::new(n as u32 + 12);
            let original = r.vec(n);

            let mut buf = original.clone();
            let want: Vec<f32> = original.iter().map(|x| x + x).collect();
            let p = buf.as_mut_ptr();
            // SAFETY: `buf` is exclusively owned for this block and the kernel
            // performs a per-lane load followed by the matching store, so the
            // shared/unique alias never yields two live references to the same
            // element inside one operation.
            unsafe {
                let dst = std::slice::from_raw_parts_mut(p, n);
                let src = std::slice::from_raw_parts(p as *const f32, n);
                add_into(dst, src);
            }
            assert_close(&buf, &want, "aliased add_into");

            let mut buf = original.clone();
            let want: Vec<f32> = original.iter().map(|x| x + x * 0.5).collect();
            let p = buf.as_mut_ptr();
            // SAFETY: as above, for `mix_into`.
            unsafe {
                let dst = std::slice::from_raw_parts_mut(p, n);
                let src = std::slice::from_raw_parts(p as *const f32, n);
                mix_into(dst, src, 0.5);
            }
            assert_close(&buf, &want, "aliased mix_into");

            let mut buf = original.clone();
            let want: Vec<f32> = original.iter().map(|x| x * 0.25).collect();
            let p = buf.as_mut_ptr();
            // SAFETY: as above, for `scale_into` (single buffer, no alias).
            unsafe {
                let dst = std::slice::from_raw_parts_mut(p, n);
                scale_into(dst, 0.25);
            }
            assert_close(&buf, &want, "aliased scale_into");
        }
    }

    #[test]
    fn empty_slices_do_not_panic() {
        add_into(&mut [], &[]);
        add_into(&mut [], &[1.0]);
        add_into(&mut [1.0], &[]);
        scale_into(&mut [], 2.0);
        mix_into(&mut [], &[], 2.0);
        gain_pan_into(&mut [], &mut [], &[], &[], 1.0, 1.0);
        soft_clip_into(&mut []);
        assert_eq!(peak(&[]), 0.0);
        assert_eq!(rms(&[]), 0.0);
        interleave_into(&mut [], &[], &[]);
        deinterleave(&mut [], &mut [], &[]);
        let c = coeffs();
        let mut st = BiquadState::default();
        biquad_process(&c, &mut st, &mut []);
        let mut states = [BiquadState::default(); 4];
        biquad_process4(&c, &mut states, &mut [], &mut [], &mut [], &mut []);
        fir_process(&[], &mut [], &mut []);
        fir_process(&[1.0, 2.0], &mut [0.0, 0.0], &mut []);
        conv_into(&mut [], &[1.0], &[1.0]);
    }

    #[test]
    fn odd_lengths_do_not_touch_the_tail() {
        // Sentinel beyond the logical length must survive untouched.
        let mut buf = vec![0.0f32; 33];
        buf[30] = 7.5;
        let src = vec![1.0f32; 30];
        add_into(&mut buf, &src);
        assert_eq!(buf[30], 7.5);
        assert_eq!(buf[29], 1.0);
        assert_eq!(buf[31], 0.0);
    }

    #[test]
    fn detected_is_plausible() {
        let level = crate::detected();
        assert!(matches!(
            level,
            SimdLevel::Scalar | SimdLevel::Sse41 | SimdLevel::Avx2 | SimdLevel::Neon
        ));
        #[cfg(target_arch = "x86_64")]
        assert!(matches!(
            level,
            SimdLevel::Scalar | SimdLevel::Sse41 | SimdLevel::Avx2
        ));
        #[cfg(target_arch = "aarch64")]
        assert!(matches!(level, SimdLevel::Scalar | SimdLevel::Neon));
        assert!(level.lanes() >= 1);
        assert!(!crate::describe().is_empty());
    }

    #[test]
    fn dispatch_is_cached_and_stable() {
        let a = dispatch::add_into_impl() as usize;
        let b = dispatch::add_into_impl() as usize;
        assert_eq!(a, b, "function pointer must be cached");
    }
}
