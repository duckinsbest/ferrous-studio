//! Runtime CPU feature detection and the cached function-pointer table.
//!
//! Nothing here is decided at compile time. The crate is built once for a
//! baseline target (`x86-64` or `aarch64`) and every kernel asks the CPU what it
//! can do on the first call, caches the answer in a [`OnceLock`], and then jumps
//! straight through the pointer for the rest of the process's life. That is a
//! single relaxed atomic load per call after the first — cheaper than the branch
//! predictor work a per-call `is_x86_feature_detected!` would cost.
//!
//! ## Levels
//!
//! | level | meaning | kernels used |
//! |---|---|---|
//! | [`SimdLevel::Avx2`] | AVX2 + FMA present | 8-wide AVX2/FMA paths |
//! | [`SimdLevel::Sse41`] | SSE4.1, no AVX2 | 4-wide SSE paths for elementwise/reduction kernels; scalar for the recursive ones |
//! | [`SimdLevel::Neon`] | aarch64 with NEON | 4-wide NEON paths |
//! | [`SimdLevel::Scalar`] | none of the above | portable reference |
//!
//! The recursive kernels (biquad, FIR, convolution) are latency- or
//! shuffle-bound; 128-bit SIMD buys nothing measurable there, so at the SSE4.1
//! level they deliberately run the scalar reference. [`SimdLevel::Sse41`] is
//! still reported honestly, because it describes the *machine*, not the table.

use std::sync::OnceLock;

use crate::kernels::{scalar, BiquadCoeffs, BiquadState};

/// The widest SIMD capability the crate can use on this machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SimdLevel {
    /// No usable vector ISA: the portable reference runs everything.
    Scalar,
    /// SSE4.1 only (x86_64 without AVX2).
    Sse41,
    /// AVX2 + FMA (x86_64).
    Avx2,
    /// Advanced SIMD (aarch64).
    Neon,
}

impl SimdLevel {
    /// Short lowercase name, stable enough for logs and benchmark headers.
    pub fn as_str(self) -> &'static str {
        match self {
            SimdLevel::Scalar => "scalar",
            SimdLevel::Sse41 => "sse4.1",
            SimdLevel::Avx2 => "avx2+fma",
            SimdLevel::Neon => "neon",
        }
    }

    /// Width in `f32` lanes of the level's best kernel path.
    pub fn lanes(self) -> usize {
        match self {
            SimdLevel::Scalar => 1,
            SimdLevel::Sse41 | SimdLevel::Neon => 4,
            SimdLevel::Avx2 => 8,
        }
    }
}

/// Detects the best available level for this process.
///
/// Uses `std::arch::is_x86_feature_detected!` / `is_aarch64_feature_detected!`,
/// which consult CPUID and the OS's XSAVE state, so AVX2 is only reported when
/// the kernel has actually enabled the wide register file.
pub fn detected() -> SimdLevel {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return SimdLevel::Avx2;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            return SimdLevel::Sse41;
        }
        SimdLevel::Scalar
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            SimdLevel::Neon
        } else {
            SimdLevel::Scalar
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        SimdLevel::Scalar
    }
}

/// Human-readable one-liner, e.g. `"avx2+fma (8 lanes, x86_64)"`.
pub fn describe() -> &'static str {
    match detected() {
        SimdLevel::Scalar => "scalar (1 lane, no usable SIMD)",
        SimdLevel::Sse41 => "sse4.1 (4 lanes, x86_64)",
        SimdLevel::Avx2 => "avx2+fma (8 lanes, x86_64)",
        SimdLevel::Neon => "neon (4 lanes, aarch64)",
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_sse41() -> bool {
    std::arch::is_x86_feature_detected!("sse4.1")
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn has_neon() -> bool {
    std::arch::is_aarch64_feature_detected!("neon")
}

// ---------------------------------------------------------------------------
// Function-pointer table
// ---------------------------------------------------------------------------
//
// Every pointer is `unsafe fn`: calling it requires the features it was
// compiled for, and the only place that guarantee exists is the detection code
// in this module. The public wrappers in `kernels` therefore wrap the call in
// one `unsafe` block with a SAFETY comment pointing back here.

type AddIntoFn = unsafe fn(&mut [f32], &[f32]);
type ScaleIntoFn = unsafe fn(&mut [f32], f32);
type MixIntoFn = unsafe fn(&mut [f32], &[f32], f32);
type GainPanFn = unsafe fn(&mut [f32], &mut [f32], &[f32], &[f32], f32, f32);
type UnaryFn = unsafe fn(&mut [f32]);
type PeakFn = unsafe fn(&[f32]) -> f32;
type RmsFn = unsafe fn(&[f32]) -> f32;
type InterleaveFn = unsafe fn(&mut [f32], &[f32], &[f32]);
type DeinterleaveFn = unsafe fn(&mut [f32], &mut [f32], &[f32]);
type BiquadFn = unsafe fn(&BiquadCoeffs, &mut BiquadState, &mut [f32]);
type Biquad4Fn = unsafe fn(
    &BiquadCoeffs,
    &mut [BiquadState; 4],
    &mut [f32],
    &mut [f32],
    &mut [f32],
    &mut [f32],
);
type FirFn = unsafe fn(&[f32], &mut [f32], &mut [f32]);
type ConvFn = unsafe fn(&mut [f32], &[f32], &[f32]);

static ADD_INTO: OnceLock<AddIntoFn> = OnceLock::new();
static SCALE_INTO: OnceLock<ScaleIntoFn> = OnceLock::new();
static MIX_INTO: OnceLock<MixIntoFn> = OnceLock::new();
static GAIN_PAN: OnceLock<GainPanFn> = OnceLock::new();
static SOFT_CLIP: OnceLock<UnaryFn> = OnceLock::new();
static PEAK: OnceLock<PeakFn> = OnceLock::new();
static RMS: OnceLock<RmsFn> = OnceLock::new();
static INTERLEAVE: OnceLock<InterleaveFn> = OnceLock::new();
static DEINTERLEAVE: OnceLock<DeinterleaveFn> = OnceLock::new();
static BIQUAD: OnceLock<BiquadFn> = OnceLock::new();
static BIQUAD4: OnceLock<Biquad4Fn> = OnceLock::new();
static FIR: OnceLock<FirFn> = OnceLock::new();
static CONV: OnceLock<ConvFn> = OnceLock::new();

/// Cached implementation for [`crate::add_into`].
pub(crate) fn add_into_impl() -> AddIntoFn {
    *ADD_INTO.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2() {
                return crate::kernels::x86::avx2::add_into;
            }
            if has_sse41() {
                return crate::kernels::x86::sse41::add_into;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if has_neon() {
                return crate::kernels::arm::neon::add_into;
            }
        }
        scalar::add_into
    })
}

/// Cached implementation for [`crate::scale_into`].
pub(crate) fn scale_into_impl() -> ScaleIntoFn {
    *SCALE_INTO.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2() {
                return crate::kernels::x86::avx2::scale_into;
            }
            if has_sse41() {
                return crate::kernels::x86::sse41::scale_into;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if has_neon() {
                return crate::kernels::arm::neon::scale_into;
            }
        }
        scalar::scale_into
    })
}

/// Cached implementation for [`crate::mix_into`].
pub(crate) fn mix_into_impl() -> MixIntoFn {
    *MIX_INTO.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2() {
                return crate::kernels::x86::avx2::mix_into;
            }
            if has_sse41() {
                return crate::kernels::x86::sse41::mix_into;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if has_neon() {
                return crate::kernels::arm::neon::mix_into;
            }
        }
        scalar::mix_into
    })
}

/// Cached implementation for [`crate::gain_pan_into`].
pub(crate) fn gain_pan_impl() -> GainPanFn {
    *GAIN_PAN.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2() {
                return crate::kernels::x86::avx2::gain_pan_into;
            }
            if has_sse41() {
                return crate::kernels::x86::sse41::gain_pan_into;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if has_neon() {
                return crate::kernels::arm::neon::gain_pan_into;
            }
        }
        scalar::gain_pan_into
    })
}

/// Cached implementation for [`crate::soft_clip_into`].
pub(crate) fn soft_clip_impl() -> UnaryFn {
    *SOFT_CLIP.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2() {
                return crate::kernels::x86::avx2::soft_clip_into;
            }
            if has_sse41() {
                return crate::kernels::x86::sse41::soft_clip_into;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if has_neon() {
                return crate::kernels::arm::neon::soft_clip_into;
            }
        }
        scalar::soft_clip_into
    })
}

/// Cached implementation for [`crate::peak`].
pub(crate) fn peak_impl() -> PeakFn {
    *PEAK.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2() {
                return crate::kernels::x86::avx2::peak;
            }
            if has_sse41() {
                return crate::kernels::x86::sse41::peak;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if has_neon() {
                return crate::kernels::arm::neon::peak;
            }
        }
        scalar::peak
    })
}

/// Cached implementation for [`crate::rms`].
pub(crate) fn rms_impl() -> RmsFn {
    *RMS.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2() {
                return crate::kernels::x86::avx2::rms;
            }
            if has_sse41() {
                return crate::kernels::x86::sse41::rms;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if has_neon() {
                return crate::kernels::arm::neon::rms;
            }
        }
        scalar::rms
    })
}

/// Cached implementation for [`crate::interleave_into`].
pub(crate) fn interleave_impl() -> InterleaveFn {
    *INTERLEAVE.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2() {
                return crate::kernels::x86::avx2::interleave_into;
            }
            if has_sse41() {
                return crate::kernels::x86::sse41::interleave_into;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if has_neon() {
                return crate::kernels::arm::neon::interleave_into;
            }
        }
        scalar::interleave_into
    })
}

/// Cached implementation for [`crate::deinterleave`].
pub(crate) fn deinterleave_impl() -> DeinterleaveFn {
    *DEINTERLEAVE.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2() {
                return crate::kernels::x86::avx2::deinterleave;
            }
            if has_sse41() {
                return crate::kernels::x86::sse41::deinterleave;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if has_neon() {
                return crate::kernels::arm::neon::deinterleave;
            }
        }
        scalar::deinterleave
    })
}

/// Cached implementation for [`crate::biquad_process`].
pub(crate) fn biquad_impl() -> BiquadFn {
    *BIQUAD.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2() {
                return crate::kernels::x86::avx2::biquad_process;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if has_neon() {
                return crate::kernels::arm::neon::biquad_process;
            }
        }
        scalar::biquad_process
    })
}

/// Cached implementation for [`crate::biquad_process4`].
pub(crate) fn biquad4_impl() -> Biquad4Fn {
    *BIQUAD4.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2() {
                return crate::kernels::x86::avx2::biquad_process4;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if has_neon() {
                return crate::kernels::arm::neon::biquad_process4;
            }
        }
        scalar::biquad_process4
    })
}

/// Cached implementation for [`crate::fir_process`].
pub(crate) fn fir_impl() -> FirFn {
    *FIR.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2() {
                return crate::kernels::x86::avx2::fir_process;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if has_neon() {
                return crate::kernels::arm::neon::fir_process;
            }
        }
        scalar::fir_process
    })
}

/// Cached implementation for [`crate::conv_into`].
pub(crate) fn conv_impl() -> ConvFn {
    *CONV.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2() {
                return crate::kernels::x86::avx2::conv_into;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if has_neon() {
                return crate::kernels::arm::neon::conv_into;
            }
        }
        scalar::conv_into
    })
}
