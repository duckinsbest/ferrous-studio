//! The VST 3 COM layer, implemented by hand from the interface specification.
//!
//! # What VST 3 actually is at the ABI level
//!
//! A VST 3 plug-in is a shared library exporting exactly one C symbol,
//! `GetPluginFactory`, which returns a pointer to an `IPluginFactory`. Every
//! "interface" in VST 3 is a COM-style object: a pointer to a struct whose
//! **first member is a pointer to a vtable**, and that vtable is an array of
//! function pointers laid out in a fixed order. There is no RTTI, no mangled
//! names, no C++ objects crossing the boundary that we cannot model with
//! `#[repr(C)]`.
//!
//! ## Vtable layout rules
//!
//! 1. Every vtable starts with the three `FUnknown` slots, in this order:
//!    `queryInterface`, `addRef`, `release`.
//! 2. An interface that *derives* from another interface **repeats** the base
//!    slots first, then appends its own in declaration order. This is C++
//!    single inheritance: the derived vtable is a prefix-extension of the base.
//! 3. `IPluginBase` derives from `FUnknown` (slots 3–4: `initialize`,
//!    `terminate`). `IComponent` derives from `IPluginBase` (slots 5–13).
//!    `IAudioProcessor` derives from `FUnknown` directly (slots 3–10), **not**
//!    from `IComponent` — the two are siblings obtained by `queryInterface`.
//! 4. The calling convention is `PLUGIN_API`, which is `__stdcall` on Windows
//!    and the platform default everywhere else. Rust's `extern "system"` is
//!    exactly that, so every function pointer here is `extern "system"`.
//! 5. `tresult` is `i32`. `0` (`kResultOk`) means success. Everything else is
//!    either `1` (`kResultFalse`, still not an error) or a negative/error code.
//!
//! ## Strings
//!
//! VST 3 uses **UTF-16 on every platform** (`TChar` is `char16_t`), 16-bit
//! little-endian on all targets we support. `String128` is `[u16; 128]`.
//! Human-readable *ASCII* fields (`PClassInfo::category`, `::name`,
//! `PFactoryInfo::vendor`) are `char8` — plain bytes, **not** UTF-16. Getting
//! those two confused is the classic way to read garbage out of a factory.
//!
//! ## Identifiers
//!
//! `FUID`/`TUID` is 16 raw bytes. The SDK's `DECLARE_CLASS_IID` macro packs
//! four `u32` "longs" big-endian into those 16 bytes, so `0x22888DDB` becomes
//! `22 88 8D DB`. Identifiers are passed across the boundary as
//! `const char8*` pointing at those 16 bytes (`FIDString` in the headers), which
//! is why [`FUID`] is `#[repr(C)]` over `[u8; 16]` and every call site passes a
//! `*const FUID`.
//!
//! ## Why this module is `unsafe`
//!
//! Calling a function pointer that came out of a third-party binary is
//! inherently unsafe: the compiler cannot verify the signature, the lifetime,
//! or that the object is still alive. Every `unsafe` block in this file carries
//! a `// SAFETY:` note naming the invariant it relies on. Nothing outside
//! `com.rs` and `module.rs` needs `unsafe`.

// The COM boundary is pointer-based by construction. Every method below
// checks its vtable slot and null before the call, and every unsafe block
// names the invariant it relies on. Marking these `unsafe fn` would push the
// burden onto callers who already hold a validated interface wrapper.
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(non_snake_case)]

use std::ffi::c_void;
use std::fmt;
use std::sync::atomic::{AtomicI32, Ordering};

/* ════════════════════════════════ scalars ════════════════════════════════ */

/// VST 3 result code (`Steinberg::tresult`).
pub type TResult = i32;
/// VST 3 boolean: a byte, `0` or `1` (`Steinberg::TBool`).
pub type TBool = u8;
/// VST 3 character: UTF-16 code unit on every platform.
pub type TChar = u16;
/// Fixed 128-character UTF-16 string buffer.
pub type String128 = [u16; 128];
/// `FIDString` — a NUL-terminated ASCII C string, or a pointer to 16 raw UID
/// bytes when used as a class/interface id.
pub type FIDString = *const u8;
/// 32-bit audio sample.
pub type Sample32 = f32;
/// 64-bit audio sample.
pub type Sample64 = f64;
/// Sample rate in Hz.
pub type SampleRate = f64;
/// Parameter identifier.
pub type ParamId = u32;
/// Normalised parameter value in `[0.0, 1.0]`.
pub type ParamValue = f64;
/// Bitset of speakers (`uint64`).
pub type SpeakerArrangement = u64;
/// Audio (`0`) or event (`1`) bus media type.
pub type MediaType = i32;
/// Input (`0`) or output (`1`).
pub type BusDirection = i32;
/// Main (`0`) or auxiliary (`1`).
pub type BusType = i32;
/// Component I/O mode.
pub type IoMode = i32;
/// Parameter unit identifier.
pub type UnitId = i32;
/// Time in audio samples.
pub type TSamples = i64;
/// Time in quarter notes.
pub type TQuarterNotes = f64;

/// `kResultOk` / `kResultTrue` — success.
pub const K_RESULT_OK: TResult = 0;
/// `kResultTrue` is the same value as `kResultOk`.
pub const K_RESULT_TRUE: TResult = 0;
/// `kResultFalse` — the call worked but the answer is "no".
pub const K_RESULT_FALSE: TResult = 1;
/// `kNoInterface` — the object does not implement the requested interface.
#[cfg(not(target_os = "windows"))]
pub const K_NO_INTERFACE: TResult = 0x8000_0004u32 as i32;
/// `kNoInterface` — the object does not implement the requested interface.
#[cfg(target_os = "windows")]
pub const K_NO_INTERFACE: TResult = 0x8000_4002u32 as i32;
/// `kInvalidArgument`.
#[cfg(not(target_os = "windows"))]
pub const K_INVALID_ARGUMENT: TResult = 0x8000_0003u32 as i32;
/// `kInvalidArgument`.
#[cfg(target_os = "windows")]
pub const K_INVALID_ARGUMENT: TResult = 0x8007_0057u32 as i32;
/// `kNotImplemented`.
#[cfg(not(target_os = "windows"))]
pub const K_NOT_IMPLEMENTED: TResult = 0x8000_0001u32 as i32;
/// `kNotImplemented`.
#[cfg(target_os = "windows")]
pub const K_NOT_IMPLEMENTED: TResult = 0x8000_4001u32 as i32;
/// `kInternalError`.
#[cfg(not(target_os = "windows"))]
pub const K_INTERNAL_ERROR: TResult = 0x8000_0008u32 as i32;
/// `kInternalError`.
#[cfg(target_os = "windows")]
pub const K_INTERNAL_ERROR: TResult = 0x8000_4005u32 as i32;
/// `kNotInitialized`.
pub const K_NOT_INITIALIZED: TResult = 0x8000_FFFFu32 as i32;
/// `kOutOfMemory`.
#[cfg(not(target_os = "windows"))]
pub const K_OUT_OF_MEMORY: TResult = 0x8000_0002u32 as i32;
/// `kOutOfMemory`.
#[cfg(target_os = "windows")]
pub const K_OUT_OF_MEMORY: TResult = 0x8007_000Eu32 as i32;

/// Returns `true` when a `tresult` represents success.
#[inline]
pub fn succeeded(r: TResult) -> bool {
    r == K_RESULT_OK
}

/* ═══════════════════════════════ enums ══════════════════════════════════ */

/// `Vst::kAudio`.
pub const K_AUDIO: MediaType = 0;
/// `Vst::kEvent`.
pub const K_EVENT: MediaType = 1;
/// `Vst::kInput`.
pub const K_INPUT: BusDirection = 0;
/// `Vst::kOutput`.
pub const K_OUTPUT: BusDirection = 1;
/// `Vst::kMain`.
pub const K_MAIN: BusType = 0;
/// `Vst::kAux`.
pub const K_AUX: BusType = 1;
/// `BusInfo::kDefaultActive`.
pub const BUS_FLAG_DEFAULT_ACTIVE: u32 = 1 << 0;
/// `SymbolicSampleSizes::kSample32`.
pub const K_SAMPLE_32: i32 = 0;
/// `SymbolicSampleSizes::kSample64`.
pub const K_SAMPLE_64: i32 = 1;
/// `ProcessModes::kRealtime`.
pub const K_REALTIME: i32 = 0;
/// `ProcessModes::kPrefetch`.
pub const K_PREFETCH: i32 = 1;
/// `ProcessModes::kOffline`.
pub const K_OFFLINE: i32 = 2;
/// `IoModes::kSimple`.
pub const K_SIMPLE: IoMode = 0;
/// `IoModes::kAdvanced`.
pub const K_ADVANCED: IoMode = 1;
/// `ProcessContext::kPlaying`.
pub const K_PLAYING: u32 = 1 << 1;
/// `ProcessContext::kTempoValid`.
pub const K_TEMPO_VALID: u32 = 1 << 10;
/// `ProcessContext::kProjectTimeMusicValid`.
pub const K_PROJECT_TIME_MUSIC_VALID: u32 = 1 << 9;
/// `ProcessContext::kTimeSigValid`.
pub const K_TIME_SIG_VALID: u32 = 1 << 13;
/// `ProcessContext::kBarPositionValid`.
pub const K_BAR_POSITION_VALID: u32 = 1 << 11;
/// `ParameterInfo::kCanAutomate`.
pub const PARAM_FLAG_CAN_AUTOMATE: i32 = 1 << 0;
/// `ParameterInfo::kIsReadOnly`.
pub const PARAM_FLAG_READ_ONLY: i32 = 1 << 1;
/// `ParameterInfo::kIsList`.
pub const PARAM_FLAG_IS_LIST: i32 = 1 << 3;
/// `ParameterInfo::kIsBypass`.
pub const PARAM_FLAG_IS_BYPASS: i32 = 1 << 16;
/// `PClassInfo::kManyInstances`.
pub const K_MANY_INSTANCES: i32 = 0x7FFF_FFFF;
/// The class category every audio effect / instrument must declare.
pub const K_AUDIO_EFFECT_CLASS: &str = "Audio Module Class";
/// The class category of a component controller.
pub const K_COMPONENT_CONTROLLER_CLASS: &str = "Component Controller Class";
/// `kNoParamId`.
pub const K_NO_PARAM_ID: ParamId = 0xFFFF_FFFF;
/// `kRootUnitId`.
pub const K_ROOT_UNIT_ID: UnitId = 0;
/// `IBStream::kIBSeekSet`.
pub const K_IB_SEEK_SET: i32 = 0;
/// `IBStream::kIBSeekCur`.
pub const K_IB_SEEK_CUR: i32 = 1;
/// `IBStream::kIBSeekEnd`.
pub const K_IB_SEEK_END: i32 = 2;
/// `kVstVersionString` of the SDK generation this ABI was transcribed from.
pub const K_VST_VERSION_STRING: &str = "VST 3.8.1";

/* ════════════════════════════════ FUID ══════════════════════════════════ */

/// A 16-byte VST 3 unique identifier (`FUID` / `TUID`).
///
/// Stored as raw bytes in wire order. The SDK's `DECLARE_CLASS_IID(a, b, c, d)`
/// macro writes each `u32` big-endian, which is what [`FUID::from_4_long`]
/// reproduces.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FUID(pub [u8; 16]);

impl FUID {
    /// The all-zero identifier.
    pub const NIL: FUID = FUID([0; 16]);

    /// Builds an identifier from four `u32` longs, big-endian each — the same
    /// packing the SDK's `INLINE_UID` / `DECLARE_CLASS_IID` macros produce.
    pub const fn from_4_long(l1: u32, l2: u32, l3: u32, l4: u32) -> Self {
        let a = l1.to_be_bytes();
        let b = l2.to_be_bytes();
        let c = l3.to_be_bytes();
        let d = l4.to_be_bytes();
        FUID([
            a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], c[0], c[1], c[2], c[3], d[0], d[1],
            d[2], d[3],
        ])
    }

    /// Builds an identifier from 16 raw bytes.
    pub const fn from_bytes(b: [u8; 16]) -> Self {
        FUID(b)
    }

    /// The raw bytes, in wire order.
    pub const fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }

    /// Recovers the four longs, big-endian, matching [`FUID::from_4_long`].
    pub fn to_4_long(&self) -> (u32, u32, u32, u32) {
        let b = &self.0;
        let rd = |o: usize| u32::from_be_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        (rd(0), rd(4), rd(8), rd(12))
    }

    /// `true` when the identifier is not all zeros.
    pub fn is_valid(&self) -> bool {
        self.0.iter().any(|&x| x != 0)
    }

    /// The 32-character uppercase hex form the SDK prints
    /// (`"9127BE30160E4BB69966670AA6087880"`).
    pub fn to_hex(&self) -> String {
        let mut s = String::with_capacity(32);
        for b in self.0 {
            s.push_str(&format!("{b:02X}"));
        }
        s
    }

    /// Parses the 32-character hex form. Accepts lowercase, and an optional
    /// leading `0x`. Returns `None` on any other shape.
    pub fn from_hex(s: &str) -> Option<Self> {
        let s = s
            .strip_prefix("0x")
            .or_else(|| s.strip_prefix("0X"))
            .unwrap_or(s);
        if s.len() != 32 {
            return None;
        }
        let mut out = [0u8; 16];
        for (i, chunk) in s.as_bytes().chunks_exact(2).enumerate() {
            let hi = hex_val(chunk[0])?;
            let lo = hex_val(chunk[1])?;
            out[i] = (hi << 4) | lo;
        }
        Some(FUID(out))
    }

    /// Renders the Microsoft OLE/registry form,
    /// `{c200e360-38c5-11ce-ae62-08002b2b79ef}`.
    pub fn to_guid(&self) -> String {
        let b = &self.0;
        format!(
            "{{{:02X}{:02X}{:02X}{:02X}-{:02X}{:02X}-{:02X}{:02X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}",
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12],
            b[13], b[14], b[15]
        )
    }

    /// Parses the Microsoft OLE/registry form produced by [`FUID::to_guid`].
    pub fn from_guid(s: &str) -> Option<Self> {
        let t: String = s
            .chars()
            .filter(|c| *c != '{' && *c != '}' && *c != '-')
            .collect();
        FUID::from_hex(&t)
    }
}

fn hex_val(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

impl fmt::Debug for FUID {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FUID({})", self.to_hex())
    }
}

impl fmt::Display for FUID {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// Every interface identifier this host needs, transcribed from
/// `pluginterfaces/**` (`DECLARE_CLASS_IID` lines).
pub mod iid {
    use super::FUID;

    /// `FUnknown` — `00000000-0000-0000-C000-000000000046`.
    pub const FUNKNOWN: FUID =
        FUID::from_4_long(0x0000_0000, 0x0000_0000, 0xC000_0000, 0x0000_0046);
    /// `IPluginBase`.
    pub const IPLUGINBASE: FUID =
        FUID::from_4_long(0x2288_8DDB, 0x156E_45AE, 0x8358_B348, 0x0819_0625);
    /// `IPluginFactory`.
    pub const IPLUGINFACTORY: FUID =
        FUID::from_4_long(0x7A4D_811C, 0x5211_4A1F, 0xAED9_D2EE, 0x0B43_BF9F);
    /// `IPluginFactory2`.
    pub const IPLUGINFACTORY2: FUID =
        FUID::from_4_long(0x0007_B650, 0xF24B_4C0B, 0xA464_EDB9, 0xF00B_2ABB);
    /// `IPluginFactory3`.
    pub const IPLUGINFACTORY3: FUID =
        FUID::from_4_long(0x4555_A2AB, 0xC123_4E57, 0x9B12_2910, 0x3687_8931);
    /// `IBStream`.
    pub const IBSTREAM: FUID =
        FUID::from_4_long(0xC3BF_6EA2, 0x3099_4752, 0x9B6B_F990, 0x1EE3_3E9B);
    /// `Vst::IComponent`.
    pub const ICOMPONENT: FUID =
        FUID::from_4_long(0xE831_FF31, 0xF2D5_4301, 0x928E_BBEE, 0x2569_7802);
    /// `Vst::IAudioProcessor`.
    pub const IAUDIOPROCESSOR: FUID =
        FUID::from_4_long(0x4204_3F99, 0xB7DA_453C, 0xA569_E79D, 0x9AAE_C33D);
    /// `Vst::IEditController`.
    pub const IEDITCONTROLLER: FUID =
        FUID::from_4_long(0xDCD7_BBE3, 0x7742_448D, 0xA874_AACC, 0x979C_759E);
    /// `Vst::IComponentHandler`.
    pub const ICOMPONENTHANDLER: FUID =
        FUID::from_4_long(0x93A0_BEA3, 0x0BD0_45DB, 0x8E89_0B0C, 0xC1E4_6AC6);
    /// `Vst::IHostApplication`.
    pub const IHOSTAPPLICATION: FUID =
        FUID::from_4_long(0x58E5_95CC, 0xDB2D_4969, 0x8B6A_AF8C, 0x36A6_64E5);
    /// `Vst::IParameterChanges`.
    pub const IPARAMETERCHANGES: FUID =
        FUID::from_4_long(0xA477_9663, 0x0BB6_4A56, 0xB443_84A8, 0x466F_EB9D);
    /// `Vst::IParamValueQueue`.
    pub const IPARAMVALUEQUEUE: FUID =
        FUID::from_4_long(0x0126_3A18, 0xED07_4F6F, 0x98C9_D356, 0x4686_F9BA);
}

/* ═════════════════════════════ structs ══════════════════════════════════ */

/// `Steinberg::PFactoryInfo` — 452 bytes. All `char8`, not UTF-16.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PFactoryInfo {
    /// Vendor name, `char8[64]`.
    pub vendor: [u8; 64],
    /// Vendor URL, `char8[256]`.
    pub url: [u8; 256],
    /// Vendor e-mail, `char8[128]`.
    pub email: [u8; 128],
    /// Combination of `PFactoryInfo::FactoryFlags`.
    pub flags: i32,
}

impl Default for PFactoryInfo {
    fn default() -> Self {
        PFactoryInfo {
            vendor: [0; 64],
            url: [0; 256],
            email: [0; 128],
            flags: 0,
        }
    }
}

/// `Steinberg::PClassInfo` — 116 bytes. `category` and `name` are `char8`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PClassInfo {
    /// Class identifier.
    pub cid: FUID,
    /// `kManyInstances` for ordinary plug-ins.
    pub cardinality: i32,
    /// Category, `char8[32]`, e.g. `"Audio Module Class"`.
    pub category: [u8; 32],
    /// Class name, `char8[64]`.
    pub name: [u8; 64],
}

impl Default for PClassInfo {
    fn default() -> Self {
        PClassInfo {
            cid: FUID::NIL,
            cardinality: 0,
            category: [0; 32],
            name: [0; 64],
        }
    }
}

/// `Steinberg::PClassInfo2` — 440 bytes. All `char8`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PClassInfo2 {
    /// Class identifier.
    pub cid: FUID,
    /// Class cardinality.
    pub cardinality: i32,
    /// Category, `char8[32]`.
    pub category: [u8; 32],
    /// Class name, `char8[64]`.
    pub name: [u8; 64],
    /// Category-specific flags.
    pub class_flags: u32,
    /// Pipe-separated sub-categories, `char8[128]`.
    pub sub_categories: [u8; 128],
    /// Vendor override, `char8[64]`.
    pub vendor: [u8; 64],
    /// Version string, `char8[64]`.
    pub version: [u8; 64],
    /// SDK version string, `char8[64]`.
    pub sdk_version: [u8; 64],
}

impl Default for PClassInfo2 {
    fn default() -> Self {
        PClassInfo2 {
            cid: FUID::NIL,
            cardinality: 0,
            category: [0; 32],
            name: [0; 64],
            class_flags: 0,
            sub_categories: [0; 128],
            vendor: [0; 64],
            version: [0; 64],
            sdk_version: [0; 64],
        }
    }
}

/// `Steinberg::PClassInfoW` — 696 bytes. The human-readable strings are UTF-16.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PClassInfoW {
    /// Class identifier.
    pub cid: FUID,
    /// Class cardinality.
    pub cardinality: i32,
    /// Category, `char8[32]`.
    pub category: [u8; 32],
    /// Class name, `char16[64]`.
    pub name: [u16; 64],
    /// Category-specific flags.
    pub class_flags: u32,
    /// Pipe-separated sub-categories, `char8[128]`.
    pub sub_categories: [u8; 128],
    /// Vendor, `char16[64]`.
    pub vendor: [u16; 64],
    /// Version, `char16[64]`.
    pub version: [u16; 64],
    /// SDK version, `char16[64]`.
    pub sdk_version: [u16; 64],
}

impl Default for PClassInfoW {
    fn default() -> Self {
        PClassInfoW {
            cid: FUID::NIL,
            cardinality: 0,
            category: [0; 32],
            name: [0; 64],
            class_flags: 0,
            sub_categories: [0; 128],
            vendor: [0; 64],
            version: [0; 64],
            sdk_version: [0; 64],
        }
    }
}

/// `Vst::BusInfo` — 276 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BusInfo {
    /// `kAudio` or `kEvent`.
    pub media_type: MediaType,
    /// `kInput` or `kOutput`.
    pub direction: BusDirection,
    /// Channel count (or MIDI channel count for event buses).
    pub channel_count: i32,
    /// Bus name, UTF-16, `String128`.
    pub name: String128,
    /// `kMain` or `kAux`.
    pub bus_type: BusType,
    /// Combination of `BusInfo::BusFlags`.
    pub flags: u32,
}

impl Default for BusInfo {
    fn default() -> Self {
        BusInfo {
            media_type: K_AUDIO,
            direction: K_INPUT,
            channel_count: 0,
            name: [0; 128],
            bus_type: K_MAIN,
            flags: 0,
        }
    }
}

/// `Vst::RoutingInfo` — 12 bytes.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RoutingInfo {
    /// Media type.
    pub media_type: MediaType,
    /// Bus index.
    pub bus_index: i32,
    /// Channel, or `-1` for all channels.
    pub channel: i32,
}

/// `Vst::ParameterInfo` — 792 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ParameterInfo {
    /// Parameter identifier.
    pub id: ParamId,
    /// Title, UTF-16.
    pub title: String128,
    /// Short title, UTF-16.
    pub short_title: String128,
    /// Unit suffix, UTF-16.
    pub units: String128,
    /// Discrete step count; `0` means continuous.
    pub step_count: i32,
    /// Default normalised value in `[0, 1]`.
    pub default_normalized_value: ParamValue,
    /// Owning unit id.
    pub unit_id: UnitId,
    /// Combination of `ParameterInfo::ParameterFlags`.
    pub flags: i32,
}

impl Default for ParameterInfo {
    fn default() -> Self {
        ParameterInfo {
            id: K_NO_PARAM_ID,
            title: [0; 128],
            short_title: [0; 128],
            units: [0; 128],
            step_count: 0,
            default_normalized_value: 0.0,
            unit_id: K_ROOT_UNIT_ID,
            flags: 0,
        }
    }
}

/// `Vst::ProcessSetup` — 24 bytes.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ProcessSetup {
    /// `K_REALTIME`, `K_PREFETCH` or `K_OFFLINE`.
    pub process_mode: i32,
    /// `K_SAMPLE_32` or `K_SAMPLE_64`.
    pub symbolic_sample_size: i32,
    /// Upper bound on frames per `process` call.
    pub max_samples_per_block: i32,
    /// Sample rate in Hz.
    pub sample_rate: SampleRate,
}

/// `Vst::AudioBusBuffers` — 24 bytes.
///
/// In the SDK the last member is an anonymous union of
/// `Sample32** channelBuffers32` and `Sample64** channelBuffers64`. Both arms
/// are pointer-sized, so a single pointer field reproduces the layout exactly;
/// this host only ever requests 32-bit processing.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AudioBusBuffers {
    /// Number of channels in this bus.
    pub num_channels: i32,
    /// One bit per channel; set when that channel is entirely silent.
    pub silence_flags: u64,
    /// `Sample32**` — an array of `num_channels` channel pointers.
    pub channel_buffers: *mut *mut f32,
}

impl Default for AudioBusBuffers {
    fn default() -> Self {
        AudioBusBuffers {
            num_channels: 0,
            silence_flags: 0,
            channel_buffers: std::ptr::null_mut(),
        }
    }
}

/// `Vst::ProcessContext` — 112 bytes.
///
/// Note the field order: `state` comes **first**, then `sampleRate`. The SDK
/// header is unusual here and it is easy to transcribe wrong.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ProcessContext {
    /// Combination of `ProcessContext::StatesAndFlags`.
    pub state: u32,
    /// Sample rate in Hz. Always valid.
    pub sample_rate: f64,
    /// Project time in samples. Always valid.
    pub project_time_samples: TSamples,
    /// System time in nanoseconds. Valid when `kSystemTimeValid` is set.
    pub system_time: i64,
    /// Project time without loop. Valid when `kContTimeValid` is set.
    pub continous_time_samples: TSamples,
    /// Musical position in quarter notes.
    pub project_time_music: TQuarterNotes,
    /// Last bar start, in quarter notes.
    pub bar_position_music: TQuarterNotes,
    /// Cycle start, in quarter notes.
    pub cycle_start_music: TQuarterNotes,
    /// Cycle end, in quarter notes.
    pub cycle_end_music: TQuarterNotes,
    /// Tempo in BPM.
    pub tempo: f64,
    /// Time signature numerator.
    pub time_sig_numerator: i32,
    /// Time signature denominator.
    pub time_sig_denominator: i32,
    /// Chord description (`Vst::Chord`, 4 bytes).
    pub chord: Chord,
    /// SMPTE offset in subframes.
    pub smpte_offset_subframes: i32,
    /// Frame rate (`Vst::FrameRate`, 8 bytes).
    pub frame_rate: FrameRate,
    /// MIDI clock resolution; may be negative.
    pub samples_to_next_clock: i32,
}

impl Default for ProcessContext {
    fn default() -> Self {
        ProcessContext {
            state: 0,
            sample_rate: 44100.0,
            project_time_samples: 0,
            system_time: 0,
            continous_time_samples: 0,
            project_time_music: 0.0,
            bar_position_music: 0.0,
            cycle_start_music: 0.0,
            cycle_end_music: 0.0,
            tempo: 120.0,
            time_sig_numerator: 4,
            time_sig_denominator: 4,
            chord: Chord::default(),
            smpte_offset_subframes: 0,
            frame_rate: FrameRate::default(),
            samples_to_next_clock: 0,
        }
    }
}

/// `Vst::Chord` — 4 bytes.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Chord {
    /// Key note of the chord.
    pub key_note: u8,
    /// Lowest note of the chord.
    pub root_note: u8,
    /// Bitmask of the intervals above the root.
    pub chord_mask: i16,
}

/// `Vst::FrameRate` — 8 bytes.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct FrameRate {
    /// Frames per second.
    pub frames_per_second: u32,
    /// Combination of `FrameRate::FrameRateFlags`.
    pub flags: u32,
}

/// `Vst::ProcessData` — 80 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ProcessData {
    /// `K_REALTIME`, `K_PREFETCH` or `K_OFFLINE`.
    pub process_mode: i32,
    /// `K_SAMPLE_32` or `K_SAMPLE_64`.
    pub symbolic_sample_size: i32,
    /// Frames to process this block.
    pub num_samples: i32,
    /// Number of audio input buses.
    pub num_inputs: i32,
    /// Number of audio output buses.
    pub num_outputs: i32,
    /// Array of `num_inputs` [`AudioBusBuffers`].
    pub inputs: *mut AudioBusBuffers,
    /// Array of `num_outputs` [`AudioBusBuffers`].
    pub outputs: *mut AudioBusBuffers,
    /// Incoming parameter changes, or null.
    pub input_parameter_changes: *mut c_void,
    /// Outgoing parameter changes, or null.
    pub output_parameter_changes: *mut c_void,
    /// Incoming events, or null.
    pub input_events: *mut c_void,
    /// Outgoing events, or null.
    pub output_events: *mut c_void,
    /// Timing and transport information, or null.
    pub process_context: *mut ProcessContext,
}

impl Default for ProcessData {
    fn default() -> Self {
        ProcessData {
            process_mode: K_REALTIME,
            symbolic_sample_size: K_SAMPLE_32,
            num_samples: 0,
            num_inputs: 0,
            num_outputs: 0,
            inputs: std::ptr::null_mut(),
            outputs: std::ptr::null_mut(),
            input_parameter_changes: std::ptr::null_mut(),
            output_parameter_changes: std::ptr::null_mut(),
            input_events: std::ptr::null_mut(),
            output_events: std::ptr::null_mut(),
            process_context: std::ptr::null_mut(),
        }
    }
}

/* ═══════════════════════════ string helpers ═════════════════════════════ */

/// Reads a NUL-terminated `char8` buffer into a `String`, lossily.
pub fn read_char8(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).trim().to_string()
}

/// Reads a NUL-terminated UTF-16 buffer into a `String`, lossily.
pub fn read_char16(buf: &[u16]) -> String {
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..end]).trim().to_string()
}

/// Writes `s` into a fixed-size UTF-16 buffer as NUL-terminated text,
/// truncating on a code-point boundary so no half surrogate is emitted.
pub fn write_char16(dst: &mut [u16], s: &str) {
    for c in dst.iter_mut() {
        *c = 0;
    }
    if dst.is_empty() {
        return;
    }
    let mut i = 0;
    for ch in s.encode_utf16() {
        if i + 1 >= dst.len() {
            break;
        }
        dst[i] = ch;
        i += 1;
    }
}

/* ═══════════════════════════ vtables: core ══════════════════════════════ */

/// The `FUnknown` vtable — slots 0..2 of every VST 3 interface.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IUnknownVTable {
    /// `tresult queryInterface(const TUID iid, void** obj)`
    pub query_interface:
        Option<unsafe extern "system" fn(*mut c_void, *const FUID, *mut *mut c_void) -> TResult>,
    /// `uint32 addRef()`
    pub add_ref: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `uint32 release()`
    pub release: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
}

/// `IPluginBase` vtable — slots 3..4 on top of `FUnknown`.
///
/// VST 3.0 also declared `getPluginCID` and `getPluginInfo` here; both were
/// removed before 3.6 and are **not** part of any vtable a modern plug-in
/// publishes. See [`LegacyPluginBaseVTable`].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IPluginBaseVTable {
    /// `tresult queryInterface(const TUID iid, void** obj)`
    pub query_interface:
        Option<unsafe extern "system" fn(*mut c_void, *const FUID, *mut *mut c_void) -> TResult>,
    /// `uint32 addRef()`
    pub add_ref: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `uint32 release()`
    pub release: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `tresult initialize(FUnknown* context)`
    pub initialize: Option<unsafe extern "system" fn(*mut c_void, *mut c_void) -> TResult>,
    /// `tresult terminate()`
    pub terminate: Option<unsafe extern "system" fn(*mut c_void) -> TResult>,
}

/// The VST 3.0-era `IPluginBase` shape, kept only as documentation of a layout
/// this host must never call. `getPluginCID` returns `FUID` **by value**, which
/// is a different ABI from every other method and a common source of crashes
/// when a host written against 3.0 meets a 3.6+ plug-in.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LegacyPluginBaseVTable {
    /// `tresult queryInterface(const TUID iid, void** obj)`
    pub query_interface:
        Option<unsafe extern "system" fn(*mut c_void, *const FUID, *mut *mut c_void) -> TResult>,
    /// `uint32 addRef()`
    pub add_ref: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `uint32 release()`
    pub release: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `tresult initialize(FUnknown* context)`
    pub initialize: Option<unsafe extern "system" fn(*mut c_void, *mut c_void) -> TResult>,
    /// `tresult terminate()`
    pub terminate: Option<unsafe extern "system" fn(*mut c_void) -> TResult>,
    /// `FUID getPluginCID()` — VST 3.0 only, returns by value.
    pub get_plugin_cid: Option<unsafe extern "system" fn(*mut c_void) -> FUID>,
    /// `tresult getPluginInfo(PClassInfo* info)` — VST 3.0 only.
    pub get_plugin_info: Option<unsafe extern "system" fn(*mut c_void, *mut PClassInfo) -> TResult>,
}

/// `Vst::IComponent` vtable — 14 slots.
///
/// Slots 0–4 are `FUnknown` + `IPluginBase`; 5–13 are the component methods.
/// `queryInterface` is inherited, not re-declared — duplicating it here would
/// shift every subsequent slot and break the ABI.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IComponentVTable {
    /// `tresult queryInterface(const TUID iid, void** obj)`
    pub query_interface:
        Option<unsafe extern "system" fn(*mut c_void, *const FUID, *mut *mut c_void) -> TResult>,
    /// `uint32 addRef()`
    pub add_ref: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `uint32 release()`
    pub release: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `tresult initialize(FUnknown* context)`
    pub initialize: Option<unsafe extern "system" fn(*mut c_void, *mut c_void) -> TResult>,
    /// `tresult terminate()`
    pub terminate: Option<unsafe extern "system" fn(*mut c_void) -> TResult>,
    /// `tresult getControllerClassId(TUID classId)`
    pub get_controller_class_id:
        Option<unsafe extern "system" fn(*mut c_void, *mut FUID) -> TResult>,
    /// `tresult setIoMode(IoMode mode)`
    pub set_io_mode: Option<unsafe extern "system" fn(*mut c_void, IoMode) -> TResult>,
    /// `int32 getBusCount(MediaType type, BusDirection dir)`
    pub get_bus_count:
        Option<unsafe extern "system" fn(*mut c_void, MediaType, BusDirection) -> i32>,
    /// `tresult getBusInfo(MediaType type, BusDirection dir, int32 index, BusInfo* bus)`
    pub get_bus_info: Option<
        unsafe extern "system" fn(
            *mut c_void,
            MediaType,
            BusDirection,
            i32,
            *mut BusInfo,
        ) -> TResult,
    >,
    /// `tresult getRoutingInfo(RoutingInfo* in, RoutingInfo* out)`
    pub get_routing_info: Option<
        unsafe extern "system" fn(*mut c_void, *mut RoutingInfo, *mut RoutingInfo) -> TResult,
    >,
    /// `tresult activateBus(MediaType type, BusDirection dir, int32 index, TBool state)`
    pub activate_bus: Option<
        unsafe extern "system" fn(*mut c_void, MediaType, BusDirection, i32, TBool) -> TResult,
    >,
    /// `tresult setActive(TBool state)`
    pub set_active: Option<unsafe extern "system" fn(*mut c_void, TBool) -> TResult>,
    /// `tresult setState(IBStream* state)`
    pub set_state: Option<unsafe extern "system" fn(*mut c_void, *mut c_void) -> TResult>,
    /// `tresult getState(IBStream* state)`
    pub get_state: Option<unsafe extern "system" fn(*mut c_void, *mut c_void) -> TResult>,
}

/// `Vst::IAudioProcessor` vtable — 11 slots.
///
/// Derives from `FUnknown` directly. Note that `getTailSamples` comes **after**
/// `process`, not before it.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IAudioProcessorVTable {
    /// `tresult queryInterface(const TUID iid, void** obj)`
    pub query_interface:
        Option<unsafe extern "system" fn(*mut c_void, *const FUID, *mut *mut c_void) -> TResult>,
    /// `uint32 addRef()`
    pub add_ref: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `uint32 release()`
    pub release: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `tresult setBusArrangements(SpeakerArrangement* in, int32 nIn, SpeakerArrangement* out, int32 nOut)`
    pub set_bus_arrangements: Option<
        unsafe extern "system" fn(
            *mut c_void,
            *mut SpeakerArrangement,
            i32,
            *mut SpeakerArrangement,
            i32,
        ) -> TResult,
    >,
    /// `tresult getBusArrangement(BusDirection dir, int32 index, SpeakerArrangement* arr)`
    pub get_bus_arrangement: Option<
        unsafe extern "system" fn(
            *mut c_void,
            BusDirection,
            i32,
            *mut SpeakerArrangement,
        ) -> TResult,
    >,
    /// `tresult canProcessSampleSize(int32 symbolicSampleSize)`
    pub can_process_sample_size: Option<unsafe extern "system" fn(*mut c_void, i32) -> TResult>,
    /// `uint32 getLatencySamples()`
    pub get_latency_samples: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `tresult setupProcessing(ProcessSetup* setup)`
    pub setup_processing:
        Option<unsafe extern "system" fn(*mut c_void, *mut ProcessSetup) -> TResult>,
    /// `tresult setProcessing(TBool state)`
    pub set_processing: Option<unsafe extern "system" fn(*mut c_void, TBool) -> TResult>,
    /// `tresult process(ProcessData* data)`
    pub process: Option<unsafe extern "system" fn(*mut c_void, *mut ProcessData) -> TResult>,
    /// `uint32 getTailSamples()`
    pub get_tail_samples: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
}

/// `Vst::IEditController` vtable — 18 slots.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IEditControllerVTable {
    /// `tresult queryInterface(const TUID iid, void** obj)`
    pub query_interface:
        Option<unsafe extern "system" fn(*mut c_void, *const FUID, *mut *mut c_void) -> TResult>,
    /// `uint32 addRef()`
    pub add_ref: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `uint32 release()`
    pub release: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `tresult initialize(FUnknown* context)`
    pub initialize: Option<unsafe extern "system" fn(*mut c_void, *mut c_void) -> TResult>,
    /// `tresult terminate()`
    pub terminate: Option<unsafe extern "system" fn(*mut c_void) -> TResult>,
    /// `tresult setComponentState(IBStream* state)`
    pub set_component_state: Option<unsafe extern "system" fn(*mut c_void, *mut c_void) -> TResult>,
    /// `tresult setState(IBStream* state)`
    pub set_state: Option<unsafe extern "system" fn(*mut c_void, *mut c_void) -> TResult>,
    /// `tresult getState(IBStream* state)`
    pub get_state: Option<unsafe extern "system" fn(*mut c_void, *mut c_void) -> TResult>,
    /// `int32 getParameterCount()`
    pub get_parameter_count: Option<unsafe extern "system" fn(*mut c_void) -> i32>,
    /// `tresult getParameterInfo(int32 index, ParameterInfo* info)`
    pub get_parameter_info:
        Option<unsafe extern "system" fn(*mut c_void, i32, *mut ParameterInfo) -> TResult>,
    /// `tresult getParamStringByValue(ParamID id, ParamValue v, String128 out)`
    pub get_param_string_by_value: Option<
        unsafe extern "system" fn(*mut c_void, ParamId, ParamValue, *mut String128) -> TResult,
    >,
    /// `tresult getParamValueByString(ParamID id, TChar* s, ParamValue* v)`
    pub get_param_value_by_string: Option<
        unsafe extern "system" fn(*mut c_void, ParamId, *const TChar, *mut ParamValue) -> TResult,
    >,
    /// `ParamValue normalizedParamToPlain(ParamID id, ParamValue v)`
    pub normalized_param_to_plain:
        Option<unsafe extern "system" fn(*mut c_void, ParamId, ParamValue) -> ParamValue>,
    /// `ParamValue plainParamToNormalized(ParamID id, ParamValue v)`
    pub plain_param_to_normalized:
        Option<unsafe extern "system" fn(*mut c_void, ParamId, ParamValue) -> ParamValue>,
    /// `ParamValue getParamNormalized(ParamID id)`
    pub get_param_normalized: Option<unsafe extern "system" fn(*mut c_void, ParamId) -> ParamValue>,
    /// `tresult setParamNormalized(ParamID id, ParamValue v)`
    pub set_param_normalized:
        Option<unsafe extern "system" fn(*mut c_void, ParamId, ParamValue) -> TResult>,
    /// `tresult setComponentHandler(IComponentHandler* handler)`
    pub set_component_handler:
        Option<unsafe extern "system" fn(*mut c_void, *mut c_void) -> TResult>,
    /// `IPlugView* createView(FIDString name)`
    pub create_view: Option<unsafe extern "system" fn(*mut c_void, FIDString) -> *mut c_void>,
}

/// `IPluginFactory` vtable — 7 slots.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IPluginFactoryVTable {
    /// `tresult queryInterface(const TUID iid, void** obj)`
    pub query_interface:
        Option<unsafe extern "system" fn(*mut c_void, *const FUID, *mut *mut c_void) -> TResult>,
    /// `uint32 addRef()`
    pub add_ref: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `uint32 release()`
    pub release: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `tresult getFactoryInfo(PFactoryInfo* info)`
    pub get_factory_info:
        Option<unsafe extern "system" fn(*mut c_void, *mut PFactoryInfo) -> TResult>,
    /// `int32 countClasses()`
    pub count_classes: Option<unsafe extern "system" fn(*mut c_void) -> i32>,
    /// `tresult getClassInfo(int32 index, PClassInfo* info)`
    pub get_class_info:
        Option<unsafe extern "system" fn(*mut c_void, i32, *mut PClassInfo) -> TResult>,
    /// `tresult createInstance(FIDString cid, FIDString iid, void** obj)`
    pub create_instance: Option<
        unsafe extern "system" fn(*mut c_void, *const u8, *const u8, *mut *mut c_void) -> TResult,
    >,
}

/// `IPluginFactory2` vtable — 8 slots (`IPluginFactory` + `getClassInfo2`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IPluginFactory2VTable {
    /// `tresult queryInterface(const TUID iid, void** obj)`
    pub query_interface:
        Option<unsafe extern "system" fn(*mut c_void, *const FUID, *mut *mut c_void) -> TResult>,
    /// `uint32 addRef()`
    pub add_ref: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `uint32 release()`
    pub release: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `tresult getFactoryInfo(PFactoryInfo* info)`
    pub get_factory_info:
        Option<unsafe extern "system" fn(*mut c_void, *mut PFactoryInfo) -> TResult>,
    /// `int32 countClasses()`
    pub count_classes: Option<unsafe extern "system" fn(*mut c_void) -> i32>,
    /// `tresult getClassInfo(int32 index, PClassInfo* info)`
    pub get_class_info:
        Option<unsafe extern "system" fn(*mut c_void, i32, *mut PClassInfo) -> TResult>,
    /// `tresult createInstance(FIDString cid, FIDString iid, void** obj)`
    pub create_instance: Option<
        unsafe extern "system" fn(*mut c_void, *const u8, *const u8, *mut *mut c_void) -> TResult,
    >,
    /// `tresult getClassInfo2(int32 index, PClassInfo2* info)`
    pub get_class_info2:
        Option<unsafe extern "system" fn(*mut c_void, i32, *mut PClassInfo2) -> TResult>,
}

/// `IPluginFactory3` vtable — 10 slots.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IPluginFactory3VTable {
    /// `tresult queryInterface(const TUID iid, void** obj)`
    pub query_interface:
        Option<unsafe extern "system" fn(*mut c_void, *const FUID, *mut *mut c_void) -> TResult>,
    /// `uint32 addRef()`
    pub add_ref: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `uint32 release()`
    pub release: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `tresult getFactoryInfo(PFactoryInfo* info)`
    pub get_factory_info:
        Option<unsafe extern "system" fn(*mut c_void, *mut PFactoryInfo) -> TResult>,
    /// `int32 countClasses()`
    pub count_classes: Option<unsafe extern "system" fn(*mut c_void) -> i32>,
    /// `tresult getClassInfo(int32 index, PClassInfo* info)`
    pub get_class_info:
        Option<unsafe extern "system" fn(*mut c_void, i32, *mut PClassInfo) -> TResult>,
    /// `tresult createInstance(FIDString cid, FIDString iid, void** obj)`
    pub create_instance: Option<
        unsafe extern "system" fn(*mut c_void, *const u8, *const u8, *mut *mut c_void) -> TResult,
    >,
    /// `tresult getClassInfo2(int32 index, PClassInfo2* info)`
    pub get_class_info2:
        Option<unsafe extern "system" fn(*mut c_void, i32, *mut PClassInfo2) -> TResult>,
    /// `tresult getClassInfoUnicode(int32 index, PClassInfoW* info)`
    pub get_class_info_unicode:
        Option<unsafe extern "system" fn(*mut c_void, i32, *mut PClassInfoW) -> TResult>,
    /// `tresult setHostContext(FUnknown* context)`
    pub set_host_context: Option<unsafe extern "system" fn(*mut c_void, *mut c_void) -> TResult>,
}

/// `IBStream` vtable — 7 slots.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IBStreamVTable {
    /// `tresult queryInterface(const TUID iid, void** obj)`
    pub query_interface:
        Option<unsafe extern "system" fn(*mut c_void, *const FUID, *mut *mut c_void) -> TResult>,
    /// `uint32 addRef()`
    pub add_ref: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `uint32 release()`
    pub release: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `tresult read(void* buffer, int32 numBytes, int32* numBytesRead)`
    pub read: Option<unsafe extern "system" fn(*mut c_void, *mut c_void, i32, *mut i32) -> TResult>,
    /// `tresult write(void* buffer, int32 numBytes, int32* numBytesWritten)`
    pub write:
        Option<unsafe extern "system" fn(*mut c_void, *const c_void, i32, *mut i32) -> TResult>,
    /// `tresult seek(int64 pos, int32 mode, int64* result)`
    pub seek: Option<unsafe extern "system" fn(*mut c_void, i64, i32, *mut i64) -> TResult>,
    /// `tresult tell(int64* pos)`
    pub tell: Option<unsafe extern "system" fn(*mut c_void, *mut i64) -> TResult>,
}

/// `Vst::IHostApplication` vtable — 5 slots.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IHostApplicationVTable {
    /// `tresult queryInterface(const TUID iid, void** obj)`
    pub query_interface:
        Option<unsafe extern "system" fn(*mut c_void, *const FUID, *mut *mut c_void) -> TResult>,
    /// `uint32 addRef()`
    pub add_ref: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `uint32 release()`
    pub release: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `tresult getName(String128 name)`
    pub get_name: Option<unsafe extern "system" fn(*mut c_void, *mut String128) -> TResult>,
    /// `tresult createInstance(TUID cid, TUID iid, void** obj)`
    pub create_instance: Option<
        unsafe extern "system" fn(*mut c_void, *const u8, *const u8, *mut *mut c_void) -> TResult,
    >,
}

/// `Vst::IComponentHandler` vtable — 7 slots.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IComponentHandlerVTable {
    /// `tresult queryInterface(const TUID iid, void** obj)`
    pub query_interface:
        Option<unsafe extern "system" fn(*mut c_void, *const FUID, *mut *mut c_void) -> TResult>,
    /// `uint32 addRef()`
    pub add_ref: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `uint32 release()`
    pub release: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `tresult beginEdit(ParamID id)`
    pub begin_edit: Option<unsafe extern "system" fn(*mut c_void, ParamId) -> TResult>,
    /// `tresult performEdit(ParamID id, ParamValue value)`
    pub perform_edit:
        Option<unsafe extern "system" fn(*mut c_void, ParamId, ParamValue) -> TResult>,
    /// `tresult endEdit(ParamID id)`
    pub end_edit: Option<unsafe extern "system" fn(*mut c_void, ParamId) -> TResult>,
    /// `tresult restartComponent(int32 flags)`
    pub restart_component: Option<unsafe extern "system" fn(*mut c_void, i32) -> TResult>,
}

/// `Vst::IParamValueQueue` vtable — 7 slots.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IParamValueQueueVTable {
    /// `tresult queryInterface(const TUID iid, void** obj)`
    pub query_interface:
        Option<unsafe extern "system" fn(*mut c_void, *const FUID, *mut *mut c_void) -> TResult>,
    /// `uint32 addRef()`
    pub add_ref: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `uint32 release()`
    pub release: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `ParamID getParameterId()`
    pub get_parameter_id: Option<unsafe extern "system" fn(*mut c_void) -> ParamId>,
    /// `int32 getPointCount()`
    pub get_point_count: Option<unsafe extern "system" fn(*mut c_void) -> i32>,
    /// `tresult getPoint(int32 index, int32* offset, ParamValue* value)`
    pub get_point:
        Option<unsafe extern "system" fn(*mut c_void, i32, *mut i32, *mut ParamValue) -> TResult>,
    /// `tresult addPoint(int32 offset, ParamValue value, int32* index)`
    pub add_point:
        Option<unsafe extern "system" fn(*mut c_void, i32, ParamValue, *mut i32) -> TResult>,
}

/// `Vst::IParameterChanges` vtable — 6 slots.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IParameterChangesVTable {
    /// `tresult queryInterface(const TUID iid, void** obj)`
    pub query_interface:
        Option<unsafe extern "system" fn(*mut c_void, *const FUID, *mut *mut c_void) -> TResult>,
    /// `uint32 addRef()`
    pub add_ref: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `uint32 release()`
    pub release: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    /// `int32 getParameterCount()`
    pub get_parameter_count: Option<unsafe extern "system" fn(*mut c_void) -> i32>,
    /// `IParamValueQueue* getParameterData(int32 index)`
    pub get_parameter_data: Option<unsafe extern "system" fn(*mut c_void, i32) -> *mut c_void>,
    /// `IParamValueQueue* addParameterData(const ParamID* id, int32* index)`
    pub add_parameter_data:
        Option<unsafe extern "system" fn(*mut c_void, *const ParamId, *mut i32) -> *mut c_void>,
}

/* ══════════════════════════════ FUnknown ════════════════════════════════ */

/// An owned reference to any VST 3 object.
///
/// The wrapper calls `release()` on drop, so a `FUnknown` is the RAII handle
/// for a reference-counted plug-in object. It is deliberately neither `Clone`
/// nor `Copy`: duplicating it would double-release. Use
/// [`FUnknown::query_interface`] or [`FUnknown::add_ref`] to obtain a second
/// reference.
pub struct FUnknown {
    ptr: *mut c_void,
}

impl FUnknown {
    /// Adopts a raw object pointer, taking ownership of the reference the
    /// caller already holds. Returns `None` for a null pointer.
    ///
    /// # Safety
    ///
    /// `ptr` must be null, or a live VST 3 object whose first word is a valid
    /// vtable pointer, and the caller must transfer one reference to this
    /// wrapper (i.e. must not release it afterwards).
    pub unsafe fn from_owned_raw(ptr: *mut c_void) -> Option<Self> {
        if ptr.is_null() {
            None
        } else {
            Some(FUnknown { ptr })
        }
    }

    /// The underlying object pointer, for passing back into the ABI.
    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }

    /// `true` when this handle wraps no object.
    pub fn is_null(&self) -> bool {
        self.ptr.is_null()
    }

    /// Reads the object's `FUnknown` vtable.
    fn vtable(&self) -> Option<&'static IUnknownVTable> {
        // SAFETY: `self.ptr` was validated as non-null in `from_owned_raw` and
        // is a live VST 3 object for the lifetime of this handle (we hold a
        // reference). The ABI guarantees its first word is a pointer to a
        // vtable of at least the FUnknown shape.
        let vtp = unsafe { *(self.ptr as *const *const IUnknownVTable) };
        if vtp.is_null() {
            return None;
        }
        // SAFETY: `vtp` is a non-null pointer to a vtable published by the
        // plug-in module, which outlives every object it creates.
        Some(unsafe { &*vtp })
    }

    /// `queryInterface` — returns a new owned reference, or `None` when the
    /// object does not implement `iid`.
    pub fn query_interface(&self, iid: &FUID) -> Option<FUnknown> {
        let vt = self.vtable()?;
        let f = vt.query_interface?;
        let mut out: *mut c_void = std::ptr::null_mut();
        // SAFETY: `self.ptr` is a live object, `iid` points at 16 valid bytes,
        // and `out` is a valid writable slot for the out-parameter. The
        // callee addRefs whatever it returns, so we adopt that reference.
        let r = unsafe { f(self.ptr, iid as *const FUID, &mut out) };
        if succeeded(r) && !out.is_null() {
            // SAFETY: the callee returned a non-null pointer it has addRef'd.
            unsafe { FUnknown::from_owned_raw(out) }
        } else {
            None
        }
    }

    /// `addRef` — returns a second owned handle to the same object.
    pub fn add_ref(&self) -> Option<FUnknown> {
        let vt = self.vtable()?;
        let f = vt.add_ref?;
        // SAFETY: `self.ptr` is a live object; `addRef` only bumps a counter.
        unsafe { f(self.ptr) };
        Some(FUnknown { ptr: self.ptr })
    }

    /// The current reference count as reported by `addRef`, or `None` if the
    /// object has no usable vtable.
    ///
    /// Used only for diagnostics — it intentionally leaves the count unchanged
    /// by pairing the increment with an immediate `release`.
    pub fn ref_count_probe(&self) -> Option<u32> {
        let vt = self.vtable()?;
        let add = vt.add_ref?;
        let rel = vt.release?;
        // SAFETY: both calls go to the same live object; they are balanced.
        unsafe {
            let n = add(self.ptr);
            rel(self.ptr);
            Some(n)
        }
    }
}

impl Drop for FUnknown {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        if let Some(vt) = self.vtable() {
            if let Some(f) = vt.release {
                // SAFETY: we hold exactly one reference and are giving it up.
                // The object stays alive if anyone else still holds one.
                unsafe {
                    f(self.ptr);
                }
            }
        }
    }
}

impl fmt::Debug for FUnknown {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FUnknown({:p})", self.ptr)
    }
}

/// Builds a typed interface handle by querying `base` for `iid`.
fn query_typed<T>(base: &FUnknown, iid: &FUID, wrap: fn(FUnknown) -> T) -> Option<T> {
    base.query_interface(iid).map(wrap)
}

macro_rules! interface_wrapper {
    (
        $(#[$meta:meta])*
        $name:ident, $vt:ty, $iid:expr
    ) => {
        $(#[$meta])*
        pub struct $name {
            unk: FUnknown,
        }

        impl $name {
            /// Wraps an already-owned reference, without a `queryInterface`.
            fn from_owned(unk: FUnknown) -> Self {
                $name { unk }
            }

            /// Queries `base` for this interface, returning a new reference.
            pub fn from_unknown(base: &FUnknown) -> Option<Self> {
                query_typed(base, &$iid, $name::from_owned)
            }

            /// The object as a plain `FUnknown`.
            pub fn as_unknown(&self) -> &FUnknown {
                &self.unk
            }

            /// The raw object pointer.
            pub fn as_ptr(&self) -> *mut c_void {
                self.unk.as_ptr()
            }

            fn vtable(&self) -> Option<&'static $vt> {
                let raw = self.unk.as_ptr();
                if raw.is_null() {
                    return None;
                }
                // SAFETY: the handle was produced by `queryInterface` for this
                // exact interface id, so the object's vtable really is a `$vt`.
                let vtp = unsafe { *(raw as *const *const $vt) };
                if vtp.is_null() {
                    return None;
                }
                // SAFETY: the vtable lives in the plug-in module, which outlives
                // every object it produced.
                Some(unsafe { &*vtp })
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, concat!(stringify!($name), "({:p})"), self.as_ptr())
            }
        }
    };
}

interface_wrapper!(
    /// `Steinberg::IPluginBase` — the base every component and controller has.
    IPluginBase,
    IPluginBaseVTable,
    iid::IPLUGINBASE
);

interface_wrapper!(
    /// `Vst::IComponent` — bus configuration and object state.
    IComponent,
    IComponentVTable,
    iid::ICOMPONENT
);

interface_wrapper!(
    /// `Vst::IAudioProcessor` — the DSP entry points.
    IAudioProcessor,
    IAudioProcessorVTable,
    iid::IAUDIOPROCESSOR
);

interface_wrapper!(
    /// `Vst::IEditController` — parameters and the editor side.
    IEditController,
    IEditControllerVTable,
    iid::IEDITCONTROLLER
);

interface_wrapper!(
    /// `Steinberg::IPluginFactory` — the module's class registry.
    IPluginFactory,
    IPluginFactoryVTable,
    iid::IPLUGINFACTORY
);

/* ═══════════════════════ method bodies: IPluginBase ═════════════════════ */

impl IPluginBase {
    /// `tresult initialize(FUnknown* context)`
    pub fn initialize(&self, context: *mut c_void) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.initialize {
                // SAFETY: `this` is a live object of this interface; `context`
                // is either null or an object we keep alive across the call.
                Some(f) => unsafe { f(this, context) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `tresult terminate()`
    pub fn terminate(&self) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.terminate {
                // SAFETY: `this` is a live object of this interface.
                Some(f) => unsafe { f(this) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }
}

/* ═══════════════════════ method bodies: IComponent ══════════════════════ */

impl IComponent {
    /// `tresult initialize(FUnknown* context)`
    pub fn initialize(&self, context: *mut c_void) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.initialize {
                // SAFETY: `this` is live; `context` is kept alive by the caller.
                Some(f) => unsafe { f(this, context) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `tresult terminate()`
    pub fn terminate(&self) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.terminate {
                // SAFETY: `this` is a live object of this interface.
                Some(f) => unsafe { f(this) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `tresult getControllerClassId(TUID classId)`
    pub fn get_controller_class_id(&self, out: &mut FUID) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.get_controller_class_id {
                // SAFETY: `this` is live and `out` is a valid writable 16-byte slot.
                Some(f) => unsafe { f(this, out as *mut FUID) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `tresult setIoMode(IoMode mode)`
    pub fn set_io_mode(&self, mode: IoMode) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.set_io_mode {
                // SAFETY: `this` is live and `mode` is a plain integer.
                Some(f) => unsafe { f(this, mode) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `int32 getBusCount(MediaType type, BusDirection dir)`
    pub fn get_bus_count(&self, media: MediaType, dir: BusDirection) -> i32 {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.get_bus_count {
                // SAFETY: `this` is live and both arguments are plain integers.
                Some(f) => unsafe { f(this, media, dir) },
                None => 0,
            },
            _ => 0,
        }
    }

    /// `tresult getBusInfo(MediaType type, BusDirection dir, int32 index, BusInfo* bus)`
    pub fn get_bus_info(
        &self,
        media: MediaType,
        dir: BusDirection,
        index: i32,
        out: &mut BusInfo,
    ) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.get_bus_info {
                // SAFETY: `this` is live and `out` is a correctly-sized,
                // correctly-aligned `BusInfo` owned by the caller.
                Some(f) => unsafe { f(this, media, dir, index, out as *mut BusInfo) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `tresult getRoutingInfo(RoutingInfo* in, RoutingInfo* out)`
    pub fn get_routing_info(&self, input: &RoutingInfo, out: &mut RoutingInfo) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.get_routing_info {
                // SAFETY: both arguments point at valid `RoutingInfo` values.
                Some(f) => unsafe {
                    f(
                        this,
                        input as *const RoutingInfo as *mut RoutingInfo,
                        out as *mut RoutingInfo,
                    )
                },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `tresult activateBus(MediaType type, BusDirection dir, int32 index, TBool state)`
    pub fn activate_bus(
        &self,
        media: MediaType,
        dir: BusDirection,
        index: i32,
        state: bool,
    ) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.activate_bus {
                // SAFETY: `this` is live; the remaining arguments are scalars.
                Some(f) => unsafe { f(this, media, dir, index, u8::from(state)) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `tresult setActive(TBool state)`
    pub fn set_active(&self, state: bool) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.set_active {
                // SAFETY: `this` is live and `state` is a byte.
                Some(f) => unsafe { f(this, u8::from(state)) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `tresult setState(IBStream* state)`
    pub fn set_state(&self, stream: *mut c_void) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.set_state {
                // SAFETY: `this` is live; `stream` is either null or a live
                // `IBStream` the caller keeps alive across this call.
                Some(f) => unsafe { f(this, stream) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `tresult getState(IBStream* state)`
    pub fn get_state(&self, stream: *mut c_void) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.get_state {
                // SAFETY: `this` is live; `stream` is null or a live `IBStream`.
                Some(f) => unsafe { f(this, stream) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }
}

/* ═══════════════════ method bodies: IAudioProcessor ═════════════════════ */

impl IAudioProcessor {
    /// `tresult setBusArrangements(...)`
    pub fn set_bus_arrangements(
        &self,
        inputs: &mut [SpeakerArrangement],
        outputs: &mut [SpeakerArrangement],
    ) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.set_bus_arrangements {
                // SAFETY: both slices are valid for their stated lengths, which
                // is exactly the contract the callee expects.
                Some(f) => unsafe {
                    f(
                        this,
                        inputs.as_mut_ptr(),
                        inputs.len() as i32,
                        outputs.as_mut_ptr(),
                        outputs.len() as i32,
                    )
                },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `tresult getBusArrangement(BusDirection dir, int32 index, SpeakerArrangement* arr)`
    pub fn get_bus_arrangement(
        &self,
        dir: BusDirection,
        index: i32,
        out: &mut SpeakerArrangement,
    ) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.get_bus_arrangement {
                // SAFETY: `out` is a valid writable `u64`.
                Some(f) => unsafe { f(this, dir, index, out as *mut SpeakerArrangement) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `tresult canProcessSampleSize(int32 symbolicSampleSize)`
    pub fn can_process_sample_size(&self, size: i32) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.can_process_sample_size {
                // SAFETY: `this` is live and `size` is a scalar.
                Some(f) => unsafe { f(this, size) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `uint32 getLatencySamples()`
    pub fn get_latency_samples(&self) -> u32 {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.get_latency_samples {
                // SAFETY: `this` is live.
                Some(f) => unsafe { f(this) },
                None => 0,
            },
            _ => 0,
        }
    }

    /// `uint32 getTailSamples()`
    pub fn get_tail_samples(&self) -> u32 {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.get_tail_samples {
                // SAFETY: `this` is live.
                Some(f) => unsafe { f(this) },
                None => 0,
            },
            _ => 0,
        }
    }

    /// `tresult setupProcessing(ProcessSetup* setup)`
    pub fn setup_processing(&self, setup: &mut ProcessSetup) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.setup_processing {
                // SAFETY: `setup` is a valid, correctly-aligned `ProcessSetup`.
                Some(f) => unsafe { f(this, setup as *mut ProcessSetup) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `tresult setProcessing(TBool state)`
    pub fn set_processing(&self, state: bool) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.set_processing {
                // SAFETY: `this` is live and `state` is a byte.
                Some(f) => unsafe { f(this, u8::from(state)) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `tresult process(ProcessData* data)`
    ///
    /// The caller owns every buffer `data` points at and must keep them alive
    /// for the duration of the call. This is the hot path: it allocates nothing.
    pub fn process(&self, data: &mut ProcessData) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.process {
                // SAFETY: `data` is a valid `ProcessData` whose pointers the
                // caller guarantees are live for the duration of this call.
                Some(f) => unsafe { f(this, data as *mut ProcessData) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }
}

/* ═══════════════════ method bodies: IEditController ═════════════════════ */

impl IEditController {
    /// `tresult initialize(FUnknown* context)`
    pub fn initialize(&self, context: *mut c_void) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.initialize {
                // SAFETY: `this` is live; `context` is kept alive by the caller.
                Some(f) => unsafe { f(this, context) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `tresult terminate()`
    pub fn terminate(&self) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.terminate {
                // SAFETY: `this` is live.
                Some(f) => unsafe { f(this) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `tresult setComponentState(IBStream* state)`
    pub fn set_component_state(&self, stream: *mut c_void) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.set_component_state {
                // SAFETY: `stream` is null or a live `IBStream`.
                Some(f) => unsafe { f(this, stream) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `tresult setState(IBStream* state)`
    pub fn set_state(&self, stream: *mut c_void) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.set_state {
                // SAFETY: `stream` is null or a live `IBStream`.
                Some(f) => unsafe { f(this, stream) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `tresult getState(IBStream* state)`
    pub fn get_state(&self, stream: *mut c_void) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.get_state {
                // SAFETY: `stream` is null or a live `IBStream`.
                Some(f) => unsafe { f(this, stream) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `int32 getParameterCount()`
    pub fn get_parameter_count(&self) -> i32 {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.get_parameter_count {
                // SAFETY: `this` is live.
                Some(f) => unsafe { f(this) }.max(0),
                None => 0,
            },
            _ => 0,
        }
    }

    /// `tresult getParameterInfo(int32 index, ParameterInfo* info)`
    pub fn get_parameter_info(&self, index: i32, out: &mut ParameterInfo) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.get_parameter_info {
                // SAFETY: `out` is a valid, correctly-aligned `ParameterInfo`.
                Some(f) => unsafe { f(this, index, out as *mut ParameterInfo) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `tresult getParamStringByValue(ParamID id, ParamValue v, String128 out)`
    pub fn get_param_string_by_value(
        &self,
        id: ParamId,
        value: ParamValue,
        out: &mut String128,
    ) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.get_param_string_by_value {
                // SAFETY: `out` is exactly a `String128`.
                Some(f) => unsafe { f(this, id, value, out as *mut String128) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `tresult getParamValueByString(ParamID id, TChar* s, ParamValue* v)`
    pub fn get_param_value_by_string(
        &self,
        id: ParamId,
        text: &[TChar],
        out: &mut ParamValue,
    ) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.get_param_value_by_string {
                // SAFETY: `text` is a valid NUL-terminated UTF-16 slice and `out`
                // is a valid writable `f64`.
                Some(f) => unsafe { f(this, id, text.as_ptr(), out as *mut ParamValue) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `ParamValue normalizedParamToPlain(ParamID id, ParamValue v)`
    pub fn normalized_param_to_plain(&self, id: ParamId, value: ParamValue) -> ParamValue {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.normalized_param_to_plain {
                // SAFETY: `this` is live; both arguments are scalars.
                Some(f) => unsafe { f(this, id, value) },
                None => value,
            },
            _ => value,
        }
    }

    /// `ParamValue plainParamToNormalized(ParamID id, ParamValue v)`
    pub fn plain_param_to_normalized(&self, id: ParamId, value: ParamValue) -> ParamValue {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.plain_param_to_normalized {
                // SAFETY: `this` is live; both arguments are scalars.
                Some(f) => unsafe { f(this, id, value) },
                None => value,
            },
            _ => value,
        }
    }

    /// `ParamValue getParamNormalized(ParamID id)`
    pub fn get_param_normalized(&self, id: ParamId) -> ParamValue {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.get_param_normalized {
                // SAFETY: `this` is live and `id` is a scalar.
                Some(f) => unsafe { f(this, id) },
                None => 0.0,
            },
            _ => 0.0,
        }
    }

    /// `tresult setParamNormalized(ParamID id, ParamValue v)`
    pub fn set_param_normalized(&self, id: ParamId, value: ParamValue) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.set_param_normalized {
                // SAFETY: `this` is live; both arguments are scalars.
                Some(f) => unsafe { f(this, id, value) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `tresult setComponentHandler(IComponentHandler* handler)`
    pub fn set_component_handler(&self, handler: *mut c_void) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.set_component_handler {
                // SAFETY: `handler` is null or an object that outlives the
                // controller; the plug-in addRefs it if it wants to keep it.
                Some(f) => unsafe { f(this, handler) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }
}

/* ═══════════════════ method bodies: IPluginFactory ══════════════════════ */

impl IPluginFactory {
    /// `tresult getFactoryInfo(PFactoryInfo* info)`
    pub fn get_factory_info(&self, out: &mut PFactoryInfo) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.get_factory_info {
                // SAFETY: `out` is a valid, correctly-aligned `PFactoryInfo`.
                Some(f) => unsafe { f(this, out as *mut PFactoryInfo) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `int32 countClasses()`
    pub fn count_classes(&self) -> i32 {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.count_classes {
                // SAFETY: `this` is live.
                Some(f) => unsafe { f(this) }.max(0),
                None => 0,
            },
            _ => 0,
        }
    }

    /// `tresult getClassInfo(int32 index, PClassInfo* info)`
    pub fn get_class_info(&self, index: i32, out: &mut PClassInfo) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.get_class_info {
                // SAFETY: `out` is a valid, correctly-aligned `PClassInfo`.
                Some(f) => unsafe { f(this, index, out as *mut PClassInfo) },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }

    /// `tresult createInstance(FIDString cid, FIDString iid, void** obj)`
    pub fn create_instance(&self, cid: &FUID, interface: &FUID, out: &mut *mut c_void) -> TResult {
        match (self.vtable(), self.as_ptr()) {
            (Some(vt), this) => match vt.create_instance {
                // SAFETY: both identifiers point at 16 valid bytes; `out` is a
                // valid writable pointer slot. The callee addRefs on success.
                Some(f) => unsafe {
                    f(
                        this,
                        cid.as_bytes().as_ptr(),
                        interface.as_bytes().as_ptr(),
                        out as *mut *mut c_void,
                    )
                },
                None => K_NOT_IMPLEMENTED,
            },
            _ => K_NOT_INITIALIZED,
        }
    }
}

/* ═══════════════════════ host-side objects we publish ═══════════════════ */

/// An owned handle to an object **this host** implements and hands to a plug-in.
///
/// Refcounting is shared with the plug-in: the handle starts at 1, the plug-in
/// may `addRef` it, and dropping the handle releases our reference. The object
/// is freed only when the count reaches zero.
pub struct Owned<T> {
    ptr: *mut T,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

impl<T> Owned<T> {
    /// The object as a raw pointer, for passing into the ABI.
    pub fn as_void(&self) -> *mut c_void {
        self.ptr as *mut c_void
    }

    /// The typed object pointer.
    pub fn as_ptr(&self) -> *mut T {
        self.ptr
    }

    /// `true` when this handle owns nothing.
    pub fn is_null(&self) -> bool {
        self.ptr.is_null()
    }
}

impl<T> Drop for Owned<T> {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        // SAFETY: the release function was supplied by the constructor that
        // allocated this object with `Box::into_raw`, and the handle owns
        // exactly one reference to it.
        unsafe {
            (self.release)(self.ptr as *mut c_void);
        }
    }
}

impl<T> fmt::Debug for Owned<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Owned({:p})", self.ptr)
    }
}

/// Shared refcount bump used by every host-side object.
unsafe fn host_add_ref(counter: &AtomicI32) -> u32 {
    // SAFETY: pure atomic arithmetic, no memory is dereferenced beyond `counter`
    // which the caller proved valid by obtaining it from a live object.
    counter.fetch_add(1, Ordering::AcqRel) as u32 + 1
}

/// Shared refcount drop used by every host-side object. Returns the new count.
///
/// # Safety
///
/// `counter` must point into a live heap allocation that is only freed by the
/// caller when this returns `0`.
unsafe fn host_release(counter: &AtomicI32) -> u32 {
    // SAFETY: atomic arithmetic on a live counter.
    let prev = counter.fetch_sub(1, Ordering::AcqRel);
    if prev <= 1 {
        0
    } else {
        (prev - 1) as u32
    }
}

/* ─────────────────────────── IHostApplication ─────────────────────────── */

/// The host application object handed to `IPluginBase::initialize`.
#[repr(C)]
pub struct HostApplication {
    vtbl: *const IHostApplicationVTable,
    refs: AtomicI32,
    name: Vec<u16>,
}

static HOST_APP_VTBL: IHostApplicationVTable = IHostApplicationVTable {
    query_interface: Some(host_app_query_interface),
    add_ref: Some(host_app_add_ref),
    release: Some(host_app_release),
    get_name: Some(host_app_get_name),
    create_instance: Some(host_app_create_instance),
};

unsafe extern "system" fn host_app_query_interface(
    this: *mut c_void,
    iid: *const FUID,
    obj: *mut *mut c_void,
) -> TResult {
    if this.is_null() || iid.is_null() || obj.is_null() {
        return K_INVALID_ARGUMENT;
    }
    // SAFETY: `this` came from a `HostApplication` we allocated; `iid` and `obj`
    // were checked non-null above.
    unsafe {
        let me = &*(this as *const HostApplication);
        let id = &*iid;
        if *id == iid::FUNKNOWN || *id == iid::IHOSTAPPLICATION {
            host_add_ref(&me.refs);
            *obj = this;
            K_RESULT_OK
        } else {
            *obj = std::ptr::null_mut();
            K_NO_INTERFACE
        }
    }
}

unsafe extern "system" fn host_app_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` is a live `HostApplication`.
    unsafe { host_add_ref(&(*(this as *const HostApplication)).refs) }
}

unsafe extern "system" fn host_app_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` is a live `HostApplication`; we only free it when the count
    // reaches zero, at which point nobody holds a reference.
    unsafe {
        let me = &*(this as *const HostApplication);
        let remaining = host_release(&me.refs);
        if remaining == 0 {
            drop(Box::from_raw(this as *mut HostApplication));
        }
        remaining
    }
}

unsafe extern "system" fn host_app_get_name(this: *mut c_void, name: *mut String128) -> TResult {
    if this.is_null() || name.is_null() {
        return K_INVALID_ARGUMENT;
    }
    // SAFETY: both pointers were checked; `name` is a `String128` buffer owned
    // by the caller and `this` is a live `HostApplication`.
    unsafe {
        let me = &*(this as *const HostApplication);
        write_char16(&mut *name, &String::from_utf16_lossy(&me.name));
        K_RESULT_OK
    }
}

unsafe extern "system" fn host_app_create_instance(
    _this: *mut c_void,
    _cid: *const u8,
    _iid: *const u8,
    obj: *mut *mut c_void,
) -> TResult {
    if !obj.is_null() {
        // SAFETY: `obj` was checked non-null.
        unsafe { *obj = std::ptr::null_mut() };
    }
    K_NOT_IMPLEMENTED
}

impl HostApplication {
    /// Allocates a host application object named `name`.
    pub fn new(name: &str) -> Owned<HostApplication> {
        let boxed = Box::new(HostApplication {
            vtbl: &HOST_APP_VTBL,
            refs: AtomicI32::new(1),
            name: name.encode_utf16().collect(),
        });
        Owned {
            ptr: Box::into_raw(boxed),
            release: host_app_release,
        }
    }
}

/* ─────────────────────────── IComponentHandler ────────────────────────── */

/// The component handler the controller uses to report edits back to the host.
///
/// This implementation is deliberately passive: it accepts and records nothing.
/// A production host would route `performEdit` into its automation system and
/// honour `restartComponent` by re-querying latency and bus layout.
#[repr(C)]
pub struct ComponentHandler {
    vtbl: *const IComponentHandlerVTable,
    refs: AtomicI32,
    restart_count: AtomicI32,
}

static COMPONENT_HANDLER_VTBL: IComponentHandlerVTable = IComponentHandlerVTable {
    query_interface: Some(handler_query_interface),
    add_ref: Some(handler_add_ref),
    release: Some(handler_release),
    begin_edit: Some(handler_begin_edit),
    perform_edit: Some(handler_perform_edit),
    end_edit: Some(handler_end_edit),
    restart_component: Some(handler_restart_component),
};

unsafe extern "system" fn handler_query_interface(
    this: *mut c_void,
    iid: *const FUID,
    obj: *mut *mut c_void,
) -> TResult {
    if this.is_null() || iid.is_null() || obj.is_null() {
        return K_INVALID_ARGUMENT;
    }
    // SAFETY: all three pointers were checked non-null; `this` is a live
    // `ComponentHandler`.
    unsafe {
        let me = &*(this as *const ComponentHandler);
        let id = &*iid;
        if *id == iid::FUNKNOWN || *id == iid::ICOMPONENTHANDLER {
            host_add_ref(&me.refs);
            *obj = this;
            K_RESULT_OK
        } else {
            *obj = std::ptr::null_mut();
            K_NO_INTERFACE
        }
    }
}

unsafe extern "system" fn handler_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` is a live `ComponentHandler`.
    unsafe { host_add_ref(&(*(this as *const ComponentHandler)).refs) }
}

unsafe extern "system" fn handler_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: as for `host_app_release`.
    unsafe {
        let me = &*(this as *const ComponentHandler);
        let remaining = host_release(&me.refs);
        if remaining == 0 {
            drop(Box::from_raw(this as *mut ComponentHandler));
        }
        remaining
    }
}

unsafe extern "system" fn handler_begin_edit(_this: *mut c_void, _id: ParamId) -> TResult {
    K_RESULT_OK
}

unsafe extern "system" fn handler_perform_edit(
    _this: *mut c_void,
    _id: ParamId,
    _value: ParamValue,
) -> TResult {
    K_RESULT_OK
}

unsafe extern "system" fn handler_end_edit(_this: *mut c_void, _id: ParamId) -> TResult {
    K_RESULT_OK
}

unsafe extern "system" fn handler_restart_component(this: *mut c_void, _flags: i32) -> TResult {
    if this.is_null() {
        return K_INVALID_ARGUMENT;
    }
    // SAFETY: `this` is a live `ComponentHandler`.
    unsafe {
        (*(this as *const ComponentHandler))
            .restart_count
            .fetch_add(1, Ordering::Relaxed);
    }
    K_RESULT_OK
}

impl ComponentHandler {
    /// Allocates a component handler object.
    pub fn new() -> Owned<ComponentHandler> {
        let boxed = Box::new(ComponentHandler {
            vtbl: &COMPONENT_HANDLER_VTBL,
            refs: AtomicI32::new(1),
            restart_count: AtomicI32::new(0),
        });
        Owned {
            ptr: Box::into_raw(boxed),
            release: handler_release,
        }
    }

    /// How many times the plug-in asked the host to restart it.
    pub fn restart_count(handle: &Owned<ComponentHandler>) -> i32 {
        if handle.is_null() {
            return 0;
        }
        // SAFETY: the handle owns a live `ComponentHandler`.
        unsafe {
            (*(handle.as_ptr() as *const ComponentHandler))
                .restart_count
                .load(Ordering::Relaxed)
        }
    }
}

/* ────────────────────────────── IBStream ──────────────────────────────── */

/// An in-memory `IBStream` used for `getState` / `setState`.
///
/// `write` appends at the cursor, growing the buffer; `read` copies out of it.
/// The seek modes are the three `IBStream::IStreamSeekMode` values.
#[repr(C)]
pub struct MemoryStream {
    vtbl: *const IBStreamVTable,
    refs: AtomicI32,
    data: Vec<u8>,
    pos: usize,
    writable: bool,
}

static MEMORY_STREAM_VTBL: IBStreamVTable = IBStreamVTable {
    query_interface: Some(stream_query_interface),
    add_ref: Some(stream_add_ref),
    release: Some(stream_release),
    read: Some(stream_read),
    write: Some(stream_write),
    seek: Some(stream_seek),
    tell: Some(stream_tell),
};

unsafe extern "system" fn stream_query_interface(
    this: *mut c_void,
    iid: *const FUID,
    obj: *mut *mut c_void,
) -> TResult {
    if this.is_null() || iid.is_null() || obj.is_null() {
        return K_INVALID_ARGUMENT;
    }
    // SAFETY: all pointers checked; `this` is a live `MemoryStream`.
    unsafe {
        let me = &*(this as *const MemoryStream);
        let id = &*iid;
        if *id == iid::FUNKNOWN || *id == iid::IBSTREAM {
            host_add_ref(&me.refs);
            *obj = this;
            K_RESULT_OK
        } else {
            *obj = std::ptr::null_mut();
            K_NO_INTERFACE
        }
    }
}

unsafe extern "system" fn stream_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` is a live `MemoryStream`.
    unsafe { host_add_ref(&(*(this as *const MemoryStream)).refs) }
}

unsafe extern "system" fn stream_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: as for `host_app_release`.
    unsafe {
        let me = &*(this as *const MemoryStream);
        let remaining = host_release(&me.refs);
        if remaining == 0 {
            drop(Box::from_raw(this as *mut MemoryStream));
        }
        remaining
    }
}

unsafe extern "system" fn stream_read(
    this: *mut c_void,
    buffer: *mut c_void,
    num_bytes: i32,
    num_read: *mut i32,
) -> TResult {
    if this.is_null() || (buffer.is_null() && num_bytes > 0) {
        return K_INVALID_ARGUMENT;
    }
    // SAFETY: `this` is a live `MemoryStream`; `buffer` is checked non-null for
    // any positive byte count and is assumed writable for `num_bytes` bytes,
    // which is the IBStream contract.
    unsafe {
        let me = &mut *(this as *mut MemoryStream);
        let want = num_bytes.max(0) as usize;
        let avail = me.data.len().saturating_sub(me.pos);
        let n = want.min(avail);
        if n > 0 {
            std::ptr::copy_nonoverlapping(me.data.as_ptr().add(me.pos), buffer as *mut u8, n);
            me.pos += n;
        }
        if !num_read.is_null() {
            *num_read = n as i32;
        }
        if n == want {
            K_RESULT_OK
        } else {
            K_RESULT_FALSE
        }
    }
}

unsafe extern "system" fn stream_write(
    this: *mut c_void,
    buffer: *const c_void,
    num_bytes: i32,
    num_written: *mut i32,
) -> TResult {
    if this.is_null() || (buffer.is_null() && num_bytes > 0) {
        return K_INVALID_ARGUMENT;
    }
    // SAFETY: `this` is a live `MemoryStream`; `buffer` is readable for
    // `num_bytes` bytes per the IBStream contract.
    unsafe {
        let me = &mut *(this as *mut MemoryStream);
        if !me.writable {
            if !num_written.is_null() {
                *num_written = 0;
            }
            return K_RESULT_FALSE;
        }
        let n = num_bytes.max(0) as usize;
        let end = me.pos + n;
        if end > me.data.len() {
            me.data.resize(end, 0);
        }
        if n > 0 {
            std::ptr::copy_nonoverlapping(buffer as *const u8, me.data.as_mut_ptr().add(me.pos), n);
            me.pos = end;
        }
        if !num_written.is_null() {
            *num_written = n as i32;
        }
        K_RESULT_OK
    }
}

unsafe extern "system" fn stream_seek(
    this: *mut c_void,
    pos: i64,
    mode: i32,
    result: *mut i64,
) -> TResult {
    if this.is_null() {
        return K_INVALID_ARGUMENT;
    }
    // SAFETY: `this` is a live `MemoryStream`.
    unsafe {
        let me = &mut *(this as *mut MemoryStream);
        let base = match mode {
            K_IB_SEEK_SET => 0i64,
            K_IB_SEEK_CUR => me.pos as i64,
            K_IB_SEEK_END => me.data.len() as i64,
            _ => return K_INVALID_ARGUMENT,
        };
        let target = base.saturating_add(pos);
        if target < 0 {
            return K_INVALID_ARGUMENT;
        }
        me.pos = target as usize;
        if !result.is_null() {
            *result = me.pos as i64;
        }
        K_RESULT_OK
    }
}

unsafe extern "system" fn stream_tell(this: *mut c_void, pos: *mut i64) -> TResult {
    if this.is_null() || pos.is_null() {
        return K_INVALID_ARGUMENT;
    }
    // SAFETY: both pointers were checked non-null.
    unsafe {
        let me = &*(this as *const MemoryStream);
        *pos = me.pos as i64;
        K_RESULT_OK
    }
}

impl MemoryStream {
    /// Allocates an empty writable stream.
    pub fn new_writable() -> Owned<MemoryStream> {
        let boxed = Box::new(MemoryStream {
            vtbl: &MEMORY_STREAM_VTBL,
            refs: AtomicI32::new(1),
            data: Vec::new(),
            pos: 0,
            writable: true,
        });
        Owned {
            ptr: Box::into_raw(boxed),
            release: stream_release,
        }
    }

    /// Allocates a read-only stream positioned at the start of `data`.
    pub fn from_bytes(data: &[u8]) -> Owned<MemoryStream> {
        let boxed = Box::new(MemoryStream {
            vtbl: &MEMORY_STREAM_VTBL,
            refs: AtomicI32::new(1),
            data: data.to_vec(),
            pos: 0,
            writable: false,
        });
        Owned {
            ptr: Box::into_raw(boxed),
            release: stream_release,
        }
    }

    /// A snapshot of everything written to the stream.
    pub fn contents(handle: &Owned<MemoryStream>) -> Vec<u8> {
        if handle.is_null() {
            return Vec::new();
        }
        // SAFETY: the handle owns a live `MemoryStream` for the duration of the
        // call; the returned `Vec` is a copy, so no borrow escapes.
        unsafe { (*(handle.as_ptr() as *const MemoryStream)).data.clone() }
    }
}

/* ───────────────────── IParamValueQueue / IParameterChanges ───────────── */

/// One parameter's automation points for a single process block.
#[repr(C)]
pub struct ParamValueQueue {
    vtbl: *const IParamValueQueueVTable,
    refs: AtomicI32,
    id: ParamId,
    points: Vec<(i32, ParamValue)>,
}

static PARAM_QUEUE_VTBL: IParamValueQueueVTable = IParamValueQueueVTable {
    query_interface: Some(queue_query_interface),
    add_ref: Some(queue_add_ref),
    release: Some(queue_release),
    get_parameter_id: Some(queue_get_parameter_id),
    get_point_count: Some(queue_get_point_count),
    get_point: Some(queue_get_point),
    add_point: Some(queue_add_point),
};

unsafe extern "system" fn queue_query_interface(
    this: *mut c_void,
    iid: *const FUID,
    obj: *mut *mut c_void,
) -> TResult {
    if this.is_null() || iid.is_null() || obj.is_null() {
        return K_INVALID_ARGUMENT;
    }
    // SAFETY: all pointers checked; `this` is a live `ParamValueQueue`.
    unsafe {
        let me = &*(this as *const ParamValueQueue);
        let id = &*iid;
        if *id == iid::FUNKNOWN || *id == iid::IPARAMVALUEQUEUE {
            host_add_ref(&me.refs);
            *obj = this;
            K_RESULT_OK
        } else {
            *obj = std::ptr::null_mut();
            K_NO_INTERFACE
        }
    }
}

unsafe extern "system" fn queue_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` is a live `ParamValueQueue`.
    unsafe { host_add_ref(&(*(this as *const ParamValueQueue)).refs) }
}

unsafe extern "system" fn queue_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: as for `host_app_release`.
    unsafe {
        let me = &*(this as *const ParamValueQueue);
        let remaining = host_release(&me.refs);
        if remaining == 0 {
            drop(Box::from_raw(this as *mut ParamValueQueue));
        }
        remaining
    }
}

unsafe extern "system" fn queue_get_parameter_id(this: *mut c_void) -> ParamId {
    if this.is_null() {
        return K_NO_PARAM_ID;
    }
    // SAFETY: `this` is a live `ParamValueQueue`.
    unsafe { (*(this as *const ParamValueQueue)).id }
}

unsafe extern "system" fn queue_get_point_count(this: *mut c_void) -> i32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` is a live `ParamValueQueue`.
    unsafe { (*(this as *const ParamValueQueue)).points.len() as i32 }
}

unsafe extern "system" fn queue_get_point(
    this: *mut c_void,
    index: i32,
    offset: *mut i32,
    value: *mut ParamValue,
) -> TResult {
    if this.is_null() || offset.is_null() || value.is_null() {
        return K_INVALID_ARGUMENT;
    }
    // SAFETY: pointers checked; the index is bounds-checked against the live Vec.
    unsafe {
        let me = &*(this as *const ParamValueQueue);
        match me.points.get(index.max(0) as usize) {
            Some(&(o, v)) => {
                *offset = o;
                *value = v;
                K_RESULT_OK
            }
            None => K_INVALID_ARGUMENT,
        }
    }
}

unsafe extern "system" fn queue_add_point(
    _this: *mut c_void,
    _offset: i32,
    _value: ParamValue,
    index: *mut i32,
) -> TResult {
    // This host only ever fills queues before handing them to the plug-in, so
    // the plug-in-side `addPoint` is not supported.
    if !index.is_null() {
        // SAFETY: `index` was checked non-null.
        unsafe { *index = -1 };
    }
    K_NOT_IMPLEMENTED
}

/// The `IParameterChanges` object handed to the processor for one block.
#[repr(C)]
pub struct ParamChanges {
    vtbl: *const IParameterChangesVTable,
    refs: AtomicI32,
    queues: Vec<*mut ParamValueQueue>,
}

static PARAM_CHANGES_VTBL: IParameterChangesVTable = IParameterChangesVTable {
    query_interface: Some(changes_query_interface),
    add_ref: Some(changes_add_ref),
    release: Some(changes_release),
    get_parameter_count: Some(changes_get_parameter_count),
    get_parameter_data: Some(changes_get_parameter_data),
    add_parameter_data: Some(changes_add_parameter_data),
};

unsafe extern "system" fn changes_query_interface(
    this: *mut c_void,
    iid: *const FUID,
    obj: *mut *mut c_void,
) -> TResult {
    if this.is_null() || iid.is_null() || obj.is_null() {
        return K_INVALID_ARGUMENT;
    }
    // SAFETY: all pointers checked; `this` is a live `ParamChanges`.
    unsafe {
        let me = &*(this as *const ParamChanges);
        let id = &*iid;
        if *id == iid::FUNKNOWN || *id == iid::IPARAMETERCHANGES {
            host_add_ref(&me.refs);
            *obj = this;
            K_RESULT_OK
        } else {
            *obj = std::ptr::null_mut();
            K_NO_INTERFACE
        }
    }
}

unsafe extern "system" fn changes_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` is a live `ParamChanges`.
    unsafe { host_add_ref(&(*(this as *const ParamChanges)).refs) }
}

unsafe extern "system" fn changes_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` is a live `ParamChanges`; its queues are released with it.
    unsafe {
        let me = &*(this as *const ParamChanges);
        let remaining = host_release(&me.refs);
        if remaining == 0 {
            let boxed = Box::from_raw(this as *mut ParamChanges);
            for &q in &boxed.queues {
                // SAFETY: each queue was allocated by `ParamChanges::from_pairs`
                // and is still owned by this object, so it holds exactly one
                // reference that this release gives up.
                if q.is_null() {
                    continue;
                }
                let vtbl = (*q).vtbl;
                if vtbl.is_null() {
                    continue;
                }
                if let Some(release) = (*vtbl).release {
                    release(q as *mut c_void);
                }
            }
            drop(boxed);
        }
        remaining
    }
}

unsafe extern "system" fn changes_get_parameter_count(this: *mut c_void) -> i32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` is a live `ParamChanges`.
    unsafe { (*(this as *const ParamChanges)).queues.len() as i32 }
}

unsafe extern "system" fn changes_get_parameter_data(this: *mut c_void, index: i32) -> *mut c_void {
    if this.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: `this` is live and the index is bounds-checked.
    unsafe {
        let me = &*(this as *const ParamChanges);
        match me.queues.get(index.max(0) as usize) {
            Some(&q) if !q.is_null() => {
                // Hand out an addRef'd reference, as the ABI requires.
                host_add_ref(&(*q).refs);
                q as *mut c_void
            }
            _ => std::ptr::null_mut(),
        }
    }
}

unsafe extern "system" fn changes_add_parameter_data(
    this: *mut c_void,
    _id: *const ParamId,
    _index: *mut i32,
) -> *mut c_void {
    // The host fills queues up front; plug-in-side creation is not supported.
    let _ = this;
    std::ptr::null_mut()
}

impl ParamChanges {
    /// Builds a change set from `(id, normalized)` pairs, all at sample offset 0.
    ///
    /// Returns `None` when there is nothing to send, so the hot path can pass a
    /// null pointer to the plug-in and allocate nothing.
    pub fn from_pairs(pairs: &[(u32, f32)]) -> Option<Owned<ParamChanges>> {
        if pairs.is_empty() {
            return None;
        }
        let mut queues: Vec<*mut ParamValueQueue> = Vec::with_capacity(pairs.len());
        for &(id, v) in pairs {
            let q = Box::new(ParamValueQueue {
                vtbl: &PARAM_QUEUE_VTBL,
                refs: AtomicI32::new(1),
                id,
                points: vec![(0, v as f64)],
            });
            queues.push(Box::into_raw(q));
        }
        let boxed = Box::new(ParamChanges {
            vtbl: &PARAM_CHANGES_VTBL,
            refs: AtomicI32::new(1),
            queues,
        });
        Some(Owned {
            ptr: Box::into_raw(boxed),
            release: changes_release,
        })
    }
}

/* ════════════════════════════════ tests ═════════════════════════════════ */

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuid_round_trips_through_hex() {
        let id = FUID::from_4_long(0x2288_8DDB, 0x156E_45AE, 0x8358_B348, 0x0819_0625);
        assert_eq!(id.to_hex(), "22888DDB156E45AE8358B34808190625");
        let back = FUID::from_hex(&id.to_hex()).expect("hex must parse");
        assert_eq!(id, back);
        assert_eq!(FUID::from_hex("22888ddb156e45ae8358b34808190625"), Some(id));
        assert_eq!(
            FUID::from_hex("0x22888DDB156E45AE8358B34808190625"),
            Some(id)
        );
    }

    #[test]
    fn fuid_round_trips_through_4_long_and_guid() {
        let id = FUID::from_4_long(0xE831_FF31, 0xF2D5_4301, 0x928E_BBEE, 0x2569_7802);
        assert_eq!(
            id.to_4_long(),
            (0xE831_FF31, 0xF2D5_4301, 0x928E_BBEE, 0x2569_7802)
        );

        let g = id.to_guid();
        assert!(g.starts_with('{') && g.ends_with('}'), "got {g}");
        assert_eq!(FUID::from_guid(&g), Some(id));

        // The well-known FUnknown iid, rendered the way the SDK does.
        assert_eq!(iid::FUNKNOWN.to_hex(), "0000000000000000C000000000000046");
        assert!(iid::FUNKNOWN.is_valid());
        assert!(!FUID::NIL.is_valid());
    }

    #[test]
    fn fuid_rejects_bad_input() {
        assert_eq!(FUID::from_hex("too short"), None);
        assert_eq!(FUID::from_hex("ZZ88DDB156E45AE8358B34808190625A"), None);
        assert_eq!(FUID::from_guid("not-a-guid"), None);
    }

    #[test]
    fn pclassinfo_layout_matches_abi() {
        // TUID(16) + int32(4) + char8[32] + char8[64]
        assert_eq!(std::mem::size_of::<PClassInfo>(), 116);
        assert_eq!(std::mem::align_of::<PClassInfo>(), 4);
    }

    #[test]
    fn pfactoryinfo_layout_matches_abi() {
        // char8[64] + char8[256] + char8[128] + int32
        assert_eq!(std::mem::size_of::<PFactoryInfo>(), 452);
        assert_eq!(std::mem::align_of::<PFactoryInfo>(), 4);
    }

    #[test]
    fn remaining_struct_layouts_match_abi() {
        assert_eq!(std::mem::size_of::<PClassInfo2>(), 440);
        assert_eq!(std::mem::size_of::<PClassInfoW>(), 696);
        assert_eq!(std::mem::size_of::<BusInfo>(), 276);
        assert_eq!(std::mem::size_of::<ParameterInfo>(), 792);
        assert_eq!(std::mem::size_of::<ProcessSetup>(), 24);
        assert_eq!(std::mem::size_of::<AudioBusBuffers>(), 24);
        assert_eq!(std::mem::size_of::<ProcessData>(), 80);
        assert_eq!(std::mem::size_of::<ProcessContext>(), 112);
        assert_eq!(std::mem::size_of::<RoutingInfo>(), 12);
        assert_eq!(std::mem::size_of::<Chord>(), 4);
        assert_eq!(std::mem::size_of::<FrameRate>(), 8);
        assert_eq!(std::mem::size_of::<FUID>(), 16);
    }

    #[test]
    fn process_context_field_offsets() {
        // `state` is first, then `sampleRate` — the order is easy to get wrong.
        let base = std::mem::MaybeUninit::<ProcessContext>::uninit();
        let p = base.as_ptr();
        // SAFETY: `addr_of!` on an uninitialised value never reads memory; it
        // only computes an address, which is always sound.
        unsafe {
            assert_eq!(std::ptr::addr_of!((*p).state) as usize - p as usize, 0);
            assert_eq!(
                std::ptr::addr_of!((*p).sample_rate) as usize - p as usize,
                8
            );
            assert_eq!(
                std::ptr::addr_of!((*p).project_time_samples) as usize - p as usize,
                16
            );
            assert_eq!(std::ptr::addr_of!((*p).tempo) as usize - p as usize, 72);
            assert_eq!(std::ptr::addr_of!((*p).chord) as usize - p as usize, 88);
            assert_eq!(
                std::ptr::addr_of!((*p).samples_to_next_clock) as usize - p as usize,
                104
            );
        }
    }

    #[test]
    fn process_data_field_offsets() {
        let base = std::mem::MaybeUninit::<ProcessData>::uninit();
        let p = base.as_ptr();
        // SAFETY: address computation only, no memory is read.
        unsafe {
            assert_eq!(
                std::ptr::addr_of!((*p).num_inputs) as usize - p as usize,
                12
            );
            assert_eq!(std::ptr::addr_of!((*p).inputs) as usize - p as usize, 24);
            assert_eq!(
                std::ptr::addr_of!((*p).process_context) as usize - p as usize,
                72
            );
        }
    }

    #[test]
    fn string_helpers_round_trip() {
        let mut buf = [0u16; 128];
        write_char16(&mut buf, "Ferrous Studio");
        assert_eq!(read_char16(&buf), "Ferrous Studio");
        assert_eq!(read_char8(b"Audio Module Class\0\0"), "Audio Module Class");
        // Truncation must not split a surrogate pair.
        let mut small = [0u16; 2];
        write_char16(&mut small, "ab");
        assert_eq!(read_char16(&small), "a");
    }

    #[test]
    fn null_handles_are_inert() {
        // SAFETY: null is explicitly allowed by the contract.
        let none = unsafe { FUnknown::from_owned_raw(std::ptr::null_mut()) };
        assert!(none.is_none());

        let app = HostApplication::new("Ferrous Studio");
        assert!(!app.is_null());
        let handler = ComponentHandler::new();
        assert_eq!(ComponentHandler::restart_count(&handler), 0);

        let stream = MemoryStream::new_writable();
        assert!(MemoryStream::contents(&stream).is_empty());
    }

    #[test]
    fn memory_stream_writes_and_reads_back() {
        let w = MemoryStream::new_writable();
        let data = [1u8, 2, 3, 4, 5, 6, 7, 8];
        // Drive the vtable directly, exactly as a plug-in would.
        // SAFETY: `w` owns a live MemoryStream and `data` is a valid buffer.
        unsafe {
            let mut written = 0i32;
            let r = (MEMORY_STREAM_VTBL.write.unwrap())(
                w.as_void(),
                data.as_ptr() as *const c_void,
                data.len() as i32,
                &mut written,
            );
            assert_eq!(r, K_RESULT_OK);
            assert_eq!(written, 8);
        }
        assert_eq!(MemoryStream::contents(&w), data.to_vec());

        let r = MemoryStream::from_bytes(&data);
        // SAFETY: `r` owns a live MemoryStream.
        unsafe {
            let mut out = [0u8; 8];
            let mut read = 0i32;
            let res = (MEMORY_STREAM_VTBL.read.unwrap())(
                r.as_void(),
                out.as_mut_ptr() as *mut c_void,
                8,
                &mut read,
            );
            assert_eq!(res, K_RESULT_OK);
            assert_eq!(read, 8);
            assert_eq!(out, data);
        }
    }

    #[test]
    fn host_objects_answer_query_interface() {
        let app = HostApplication::new("Ferrous Studio");
        // SAFETY: `app` owns a live HostApplication; `out` is a valid slot.
        unsafe {
            let mut out: *mut c_void = std::ptr::null_mut();
            let r = (HOST_APP_VTBL.query_interface.unwrap())(
                app.as_void(),
                &iid::IHOSTAPPLICATION as *const FUID,
                &mut out,
            );
            assert_eq!(r, K_RESULT_OK);
            assert_eq!(out, app.as_void());
            // Give back the reference the query handed out.
            (HOST_APP_VTBL.release.unwrap())(out);

            let mut out2: *mut c_void = std::ptr::null_mut();
            let r2 = (HOST_APP_VTBL.query_interface.unwrap())(
                app.as_void(),
                &iid::IEDITCONTROLLER as *const FUID,
                &mut out2,
            );
            assert_eq!(r2, K_NO_INTERFACE);
            assert!(out2.is_null());
        }
    }

    #[test]
    fn param_changes_builds_one_queue_per_pair() {
        assert!(ParamChanges::from_pairs(&[]).is_none());
        let changes = ParamChanges::from_pairs(&[(1, 0.25), (2, 0.75)]).expect("non-empty");
        // SAFETY: `changes` owns a live ParamChanges.
        unsafe {
            assert_eq!(
                (PARAM_CHANGES_VTBL.get_parameter_count.unwrap())(changes.as_void()),
                2
            );
            let q = (PARAM_CHANGES_VTBL.get_parameter_data.unwrap())(changes.as_void(), 0);
            assert!(!q.is_null());
            assert_eq!((PARAM_QUEUE_VTBL.get_parameter_id.unwrap())(q), 1);
            assert_eq!((PARAM_QUEUE_VTBL.get_point_count.unwrap())(q), 1);
            let mut off = -1i32;
            let mut val = 0.0f64;
            assert_eq!(
                (PARAM_QUEUE_VTBL.get_point.unwrap())(q, 0, &mut off, &mut val),
                K_RESULT_OK
            );
            assert_eq!((off, val), (0, 0.25));
            // Balance the reference `get_parameter_data` handed out.
            (PARAM_QUEUE_VTBL.release.unwrap())(q);
            // Out-of-range index must not read out of bounds.
            assert!(
                PARAM_CHANGES_VTBL.get_parameter_data.unwrap()(changes.as_void(), 99).is_null()
            );
        }
    }
}
