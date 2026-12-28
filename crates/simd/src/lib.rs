//! # `fs-simd` — the DAW's hot-path kernel library
//!
//! Every buffer operation the audio engine performs per block lives here in two
//! shapes: a portable scalar reference that defines the *semantics*, and one or
//! more hand-tuned SIMD implementations that define the *speed*. Which one runs
//! is decided once, at first call, from the CPU feature bits — never from a
//! compile-time `cfg`, so a single binary ships everywhere and still uses AVX2
//! on the machine that has it.
//!
//! ## Layout
//!
//! * [`kernels`] — the public API plus the `scalar`, `x86` and `arm`
//!   implementation modules.
//! * [`dispatch`] — [`SimdLevel`], runtime feature detection, and the
//!   `OnceLock`-cached function-pointer table every kernel routes through.
//! * [`bench`] — median-of-15 timing harness that compares the scalar reference
//!   against the dispatched path and formats the result table.
//!
//! ## Unsafety policy
//!
//! `#![deny(unsafe_op_in_unsafe_fn)]` is on. Every SIMD intrinsic lives inside a
//! `#[target_feature]` function that carries a `// SAFETY:` comment explaining
//! why the pointers and the feature set are valid. The public API in
//! [`kernels`] is completely safe: the only `unsafe` block in it is the call
//! through the function pointer that [`dispatch`] selected *after* verifying
//! the CPU supports it.
//!
//! ## Aliasing
//!
//! All kernels are written so that an exact `dst == src` overlap is well
//! defined: each element (or SIMD lane group) is loaded before the matching
//! store, and no kernel reads an element it has already overwritten. In-place
//! use is therefore safe through the raw-pointer route; the safe `&mut`/`&`
//! signatures simply make it impossible to express by accident.

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
#![warn(rust_2018_idioms)]

pub mod bench;
pub mod dispatch;
pub mod kernels;

pub use dispatch::{describe, detected, SimdLevel};
pub use kernels::{
    add_into, biquad_process, biquad_process4, conv_into, deinterleave, fir_process,
    gain_pan_into, interleave_into, mix_into, peak, rms, scale_into, soft_clip_into, BiquadCoeffs,
    BiquadState,
};
