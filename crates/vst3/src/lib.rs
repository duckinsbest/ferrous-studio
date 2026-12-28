//! `fs-vst3` — a pure-Rust VST 3 host.
//!
//! No C++ SDK, no `bindgen`, no generated bindings. The COM-style ABI is
//! implemented by hand from the interface specification, transcribed against
//! `steinbergmedia/vst3_pluginterfaces` (`base/funknown.h`,
//! `base/ipluginbase.h`, `vst/ivstcomponent.h`, `vst/ivstaudioprocessor.h`,
//! `vst/ivsteditcontroller.h`, `vst/ivstprocesscontext.h`).
//!
//! # Crate layout
//!
//! | module | safety | purpose |
//! |---|---|---|
//! | [`com`] | `unsafe`, isolated | vtable types, `FUID`, `#[repr(C)]` structs, host-side objects |
//! | [`module`] | `unsafe`, isolated | `dlopen`, `GetPluginFactory`, bundle resolution |
//! | [`host`] | **safe** | [`Vst3Host`], [`Vst3Plugin`], parameters, state, processing |
//! | [`sandbox`] | **safe** | crash-isolation protocol and the in-process fallback |
//!
//! This crate is the single exception to the project's `#![forbid(unsafe_code)]`
//! rule: the COM boundary cannot be crossed without it. Everything a caller
//! touches — [`host`] and [`sandbox`] — is safe code, and `unsafe` appears in
//! exactly two files, each block annotated with the invariant it relies on.
//!
//! # Example
//!
//! ```no_run
//! use fs_vst3::{Vst3Host, Vst3Plugin};
//! use std::path::Path;
//!
//! let entries = Vst3Host::scan(Path::new("/usr/lib/vst3"));
//! for entry in &entries {
//!     if entry.classes.is_empty() {
//!         continue; // broken or unloadable bundle; it is still listed
//!     }
//!     if let Ok(mut plugin) = Vst3Plugin::instantiate(entry, 0, 48_000.0, 512) {
//!         println!("{} by {}", plugin.name(), plugin.vendor());
//!         let mut l = vec![0.0f32; 512];
//!         let mut r = vec![0.0f32; 512];
//!         plugin.process(&mut l, &mut r, 0.0, 120.0);
//!     }
//! }
//! ```
//!
//! # What is verified, and what is not
//!
//! The unit tests cover identifier parsing, struct layout against the ABI,
//! bundle discovery, and every error path. They do **not** load a real plug-in —
//! none is installed in CI — so the vtable call sequences themselves are
//! verified by construction (against the transcribed headers), not by execution.

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

pub mod com;
pub mod host;
pub mod module;
pub mod sandbox;

#[cfg(test)]
pub(crate) mod testutil;

pub use com::FUID;
pub use host::{Vst3Entry, Vst3Error, Vst3Host, Vst3Parameter, Vst3Plugin};
pub use module::{ClassInfo, Factory, Vst3Module};
pub use sandbox::{
    backend_for, InProcessBackend, OutOfProcessBackend, PluginBackend, SandboxConfig,
};

/// Scratch directories for tests that must touch the file system.
///
/// Every test gets a uniquely named directory under the system temp dir, removed
/// on drop. No external `tempfile` dependency, because this crate's dependency
/// list is fixed by the workspace contract.
#[cfg(test)]
pub(crate) mod testutil {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    /// A temporary directory that deletes itself.
    pub struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        /// Creates a fresh directory tagged with `tag`, the process id and a
        /// monotonic counter, so parallel test threads never collide.
        pub fn new(tag: &str) -> Self {
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "fs-vst3-{tag}-{}-{n}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("create temp dir");
            TempDir { path }
        }

        /// The directory path.
        pub fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    /// Creates a `.vst3` bundle skeleton with the correct platform directory
    /// but **no** shared library inside, and returns the bundle path.
    ///
    /// This is the shape of a real bundle minus the binary, which is exactly
    /// what a scan has to tolerate.
    pub fn fake_bundle(parent: &Path, name: &str) -> PathBuf {
        let bundle = parent.join(format!("{name}.vst3"));
        #[cfg(target_os = "linux")]
        let inner = bundle.join("Contents").join("x86_64-linux");
        #[cfg(target_os = "macos")]
        let inner = bundle.join("Contents").join("MacOS");
        #[cfg(target_os = "windows")]
        let inner = bundle.join("Contents").join("x86_64-win");
        #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
        let inner = bundle.join("Contents");

        std::fs::create_dir_all(&inner).expect("create bundle dirs");
        bundle
    }
}
