//! Dynamic loading of `.vst3` bundles.
//!
//! A `.vst3` bundle is a **directory**, not a file. Its layout is fixed:
//!
//! | platform | binary inside the bundle                              |
//! |----------|-------------------------------------------------------|
//! | Linux    | `<Name>.vst3/Contents/x86_64-linux/<Name>.so`          |
//! | macOS    | `<Name>.vst3/Contents/MacOS/<Name>`                    |
//! | Windows  | `<Name>.vst3/Contents/x86_64-win/<Name>.vst3`          |
//!
//! The module exports exactly one symbol the host cares about:
//!
//! ```c
//! extern "C" IPluginFactory* PLUGIN_API GetPluginFactory();
//! ```
//!
//! Windows plug-ins additionally export `InitDll`/`ExitDll`, which must be
//! called around use. Linux and macOS plug-ins rely on ELF/Mach-O static
//! initialisers instead, but exporting those entry points is allowed and this
//! loader calls them when present.
//!
//! Everything `unsafe` about talking to a foreign binary is concentrated here
//! and in [`crate::com`]. The public surface — [`Vst3Module::open`],
//! [`Vst3Module::factory`], [`Vst3Module::classes`] — is safe to call.

// Raw pointers cross this boundary because that is what the VST 3 entry
// point returns. Every use checks the pointer and the vtable slot first.
#![allow(clippy::not_unsafe_ptr_arg_deref)]
use std::ffi::c_void;
use std::path::{Path, PathBuf};

use libloading::Library;

use crate::com::{
    self, read_char16, read_char8, FUnknown, IPluginFactory, IPluginFactory3VTable, PClassInfo,
    PClassInfo2, PFactoryInfo, FUID, K_AUDIO_EFFECT_CLASS, K_RESULT_OK,
};
use crate::host::Vst3Error;

/// The signature of the `GetPluginFactory` entry point.
type GetPluginFactoryFn = unsafe extern "system" fn() -> *mut c_void;
/// The signature of the optional `InitDll` entry point.
type InitDllFn = unsafe extern "system" fn() -> bool;
/// The signature of the optional `ExitDll` entry point.
type ExitDllFn = unsafe extern "system" fn() -> bool;

/// A loaded VST 3 bundle.
///
/// Dropping the module unloads the shared library, which invalidates every
/// object it ever created. [`crate::host::Vst3Plugin`] keeps its module alive
/// for exactly this reason.
pub struct Vst3Module {
    /// Kept alive for the lifetime of every object the module produced.
    lib: Library,
    /// The bundle path as given, for diagnostics.
    path: PathBuf,
    /// `true` when `InitDll` succeeded and `ExitDll` must be called on drop.
    dll_initialised: bool,
}

/// Metadata for one class exported by a factory.
///
/// Populated from `PClassInfo` and, when the plug-in supports it, enriched from
/// `PClassInfo2`/`PClassInfoW` with vendor, version and sub-categories.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassInfo {
    /// The class identifier to pass to `IPluginFactory::createInstance`.
    pub cid: FUID,
    /// Human-readable class name.
    pub name: String,
    /// Vendor name, empty when the factory only implements `PClassInfo`.
    pub vendor: String,
    /// Version string, empty when the factory only implements `PClassInfo`.
    pub version: String,
    /// Class category, e.g. `"Audio Module Class"`.
    pub category: String,
    /// Pipe-separated sub-categories, e.g. `"Fx|Reverb"`.
    pub subcategories: String,
    /// `kManyInstances` for ordinary plug-ins.
    pub cardinality: i32,
}

impl ClassInfo {
    /// `true` when this class is a processing component rather than, say, a
    /// controller-only class.
    pub fn is_audio_effect(&self) -> bool {
        self.category == K_AUDIO_EFFECT_CLASS
    }
}

/// An owned `IPluginFactory` plus, when available, its version-3 extension.
///
/// Holding the factory is what keeps the module's class registry alive; the
/// `Library` itself is owned by [`Vst3Module`].
pub struct Factory {
    factory: IPluginFactory,
    factory3: Option<FUnknown>,
}

impl Factory {
    /// The base factory interface.
    pub fn base(&self) -> &IPluginFactory {
        &self.factory
    }

    /// `true` when the module implements `IPluginFactory3`, meaning
    /// `setHostContext` and Unicode class info are available.
    pub fn has_v3(&self) -> bool {
        self.factory3.is_some()
    }

    /// `getFactoryInfo` — vendor, URL, e-mail and flags.
    pub fn info(&self) -> PFactoryInfo {
        let mut info = PFactoryInfo::default();
        let r = self.factory.get_factory_info(&mut info);
        if r != K_RESULT_OK {
            return PFactoryInfo::default();
        }
        info
    }

    /// `countClasses()`.
    pub fn count_classes(&self) -> i32 {
        self.factory.count_classes()
    }

    /// Reads `PClassInfo` for one index.
    pub fn class_info(&self, index: i32) -> Option<PClassInfo> {
        let mut info = PClassInfo::default();
        if self.factory.get_class_info(index, &mut info) != K_RESULT_OK {
            return None;
        }
        Some(info)
    }

    /// Reads `PClassInfo2` for one index, when the module implements
    /// `IPluginFactory2` or newer.
    pub fn class_info2(&self, index: i32) -> Option<PClassInfo2> {
        let unk = self.factory3.as_ref()?;
        let raw = unk.as_ptr();
        if raw.is_null() {
            return None;
        }
        // SAFETY: `factory3` was produced by querying the module's factory for
        // `IPluginFactory3`, so its vtable really is an `IPluginFactory3VTable`.
        // `raw` is a live object for as long as `self` is alive.
        unsafe {
            let vtp = *(raw as *const *const IPluginFactory3VTable);
            if vtp.is_null() {
                return None;
            }
            let vt = &*vtp;
            let f = vt.get_class_info2?;
            let mut out = PClassInfo2::default();
            if f(raw, index, &mut out as *mut PClassInfo2) != K_RESULT_OK {
                return None;
            }
            Some(out)
        }
    }

    /// Hands the plug-in a reference to the host application object.
    ///
    /// Optional: many plug-ins never call `setHostContext`, and a factory that
    /// does not implement `IPluginFactory3` simply has nothing to set.
    pub fn set_host_context(&self, context: *mut c_void) -> bool {
        let Some(unk) = self.factory3.as_ref() else {
            return false;
        };
        let raw = unk.as_ptr();
        if raw.is_null() {
            return false;
        }
        // SAFETY: as in `class_info2` — the vtable is an `IPluginFactory3VTable`.
        unsafe {
            let vtp = *(raw as *const *const IPluginFactory3VTable);
            if vtp.is_null() {
                return false;
            }
            match (*vtp).set_host_context {
                Some(f) => f(raw, context) == K_RESULT_OK,
                None => false,
            }
        }
    }

    /// Enumerates every class the factory exports, enriched with version-2
    /// metadata where the plug-in provides it.
    pub fn classes(&self) -> Vec<ClassInfo> {
        let count = self.count_classes();
        let mut out = Vec::with_capacity(count.max(0) as usize);
        for index in 0..count {
            let Some(ci) = self.class_info(index) else {
                continue;
            };
            let mut info = ClassInfo {
                cid: ci.cid,
                name: read_char8(&ci.name),
                vendor: String::new(),
                version: String::new(),
                category: read_char8(&ci.category),
                subcategories: String::new(),
                cardinality: ci.cardinality,
            };
            if let Some(ci2) = self.class_info2(index) {
                // PClassInfo2 overrides the vendor and adds version info. The
                // name is still char8, so `read_char8` is correct here — using
                // `read_char16` on it would produce mojibake.
                let v = read_char8(&ci2.vendor);
                if !v.is_empty() {
                    info.vendor = v;
                }
                info.version = read_char8(&ci2.version);
                info.subcategories = read_char8(&ci2.sub_categories);
                if info.name.is_empty() {
                    info.name = read_char8(&ci2.name);
                }
            }
            out.push(info);
        }
        out
    }

    /// Enumerates only `kVstAudioEffectClass` entries.
    pub fn audio_effect_classes(&self) -> Vec<ClassInfo> {
        self.classes()
            .into_iter()
            .filter(|c| c.is_audio_effect())
            .collect()
    }

    /// Creates a component instance for `cid`.
    pub(crate) fn create_component(&self, cid: &FUID) -> Result<com::IComponent, Vst3Error> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        let r = self
            .factory
            .create_instance(cid, &com::iid::ICOMPONENT, &mut raw);
        if r != K_RESULT_OK || raw.is_null() {
            return Err(Vst3Error::Instantiate(format!(
                "factory refused IComponent for {cid} (tresult {r:#x})"
            )));
        }
        // SAFETY: `create_instance` returned a non-null object and addRef'd it,
        // transferring that reference to us.
        let unk = unsafe { FUnknown::from_owned_raw(raw) }
            .ok_or_else(|| Vst3Error::Instantiate("null component".into()))?;
        com::IComponent::from_unknown(&unk)
            .ok_or_else(|| Vst3Error::Instantiate("component is not an IComponent".into()))
    }

    /// Creates an edit controller instance for `cid`.
    pub(crate) fn create_controller(&self, cid: &FUID) -> Result<com::IEditController, Vst3Error> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        let r = self
            .factory
            .create_instance(cid, &com::iid::IEDITCONTROLLER, &mut raw);
        if r != K_RESULT_OK || raw.is_null() {
            return Err(Vst3Error::Instantiate(format!(
                "factory refused IEditController for {cid} (tresult {r:#x})"
            )));
        }
        // SAFETY: as above — the factory handed us one reference.
        let unk = unsafe { FUnknown::from_owned_raw(raw) }
            .ok_or_else(|| Vst3Error::Instantiate("null controller".into()))?;
        com::IEditController::from_unknown(&unk)
            .ok_or_else(|| Vst3Error::Instantiate("object is not an IEditController".into()))
    }
}

impl Vst3Module {
    /// Opens a bundle and resolves its shared library.
    ///
    /// `path` may be the `.vst3` bundle directory or the shared library inside
    /// it. A path that exists but is neither is attempted as a library directly,
    /// which is what makes "point it at a `.so`" work.
    pub fn open(path: &Path) -> Result<Self, Vst3Error> {
        let library_path = resolve_binary(path)?;
        // SAFETY: loading an arbitrary shared object runs its static
        // initialisers, which is unavoidable for any plug-in host. We accept
        // that risk explicitly here and nowhere else; the library stays loaded
        // for as long as this struct lives.
        let lib = unsafe { Library::new(&library_path) }
            .map_err(|e| Vst3Error::Load(format!("{}: {e}", library_path.display())))?;

        let mut module = Vst3Module {
            lib,
            path: path.to_path_buf(),
            dll_initialised: false,
        };

        // Windows plug-ins want InitDll called once before use. Others may
        // export it too; if it is absent that is not an error.
        // SAFETY: we only read the symbol and call it if it exists with the
        // documented signature. A missing symbol is handled as `None`.
        unsafe {
            if let Ok(init) = module.lib.get::<InitDllFn>(b"InitDll\0") {
                let init = *init;
                module.dll_initialised = init();
            }
        }

        // Fail fast on a library that is not a VST 3 plug-in at all, so `open`
        // reports the problem instead of `factory` doing it later.
        // SAFETY: symbol lookup only; the pointer is not called here.
        let has_entry = unsafe {
            module
                .lib
                .get::<GetPluginFactoryFn>(b"GetPluginFactory\0")
                .is_ok()
        };
        if !has_entry {
            return Err(Vst3Error::NoFactory);
        }

        Ok(module)
    }

    /// The path this module was opened from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Calls `GetPluginFactory` and wraps the result.
    pub fn factory(&self) -> Result<Factory, Vst3Error> {
        // SAFETY: the symbol was verified to exist in `open`. The function
        // takes no arguments and returns an addRef'd `IPluginFactory*`.
        let raw = unsafe {
            let get = self
                .lib
                .get::<GetPluginFactoryFn>(b"GetPluginFactory\0")
                .map_err(|_| Vst3Error::NoFactory)?;
            get()
        };
        if raw.is_null() {
            return Err(Vst3Error::NoFactory);
        }

        // SAFETY: the entry point returned a non-null object it has addRef'd.
        let unk = unsafe { FUnknown::from_owned_raw(raw) }.ok_or(Vst3Error::NoFactory)?;

        let factory = IPluginFactory::from_unknown(&unk).ok_or(Vst3Error::NoFactory)?;
        let factory3 = unk.query_interface(&com::iid::IPLUGINFACTORY3);
        Ok(Factory { factory, factory3 })
    }

    /// Enumerates the `kVstAudioEffectClass` entries exported by this bundle.
    ///
    /// Returns an empty vector if the factory cannot be obtained, so scanning a
    /// directory full of broken bundles stays panic-free.
    pub fn classes(&self) -> Vec<ClassInfo> {
        match self.factory() {
            Ok(f) => f.audio_effect_classes(),
            Err(_) => Vec::new(),
        }
    }

    /// Reads the vendor block, or a zeroed one if the factory refuses.
    pub fn factory_info(&self) -> PFactoryInfo {
        match self.factory() {
            Ok(f) => f.info(),
            Err(_) => PFactoryInfo::default(),
        }
    }
}

impl Drop for Vst3Module {
    fn drop(&mut self) {
        if self.dll_initialised {
            // SAFETY: `InitDll` succeeded on this module, so `ExitDll` exists
            // with the documented signature and is being called exactly once.
            unsafe {
                if let Ok(exit) = self.lib.get::<ExitDllFn>(b"ExitDll\0") {
                    exit();
                }
            }
        }
        // `lib` is dropped after this, unloading the module. Every object the
        // module created must already be gone by then.
    }
}

impl std::fmt::Debug for Vst3Module {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Vst3Module")
            .field("path", &self.path)
            .finish()
    }
}

/// Resolves the shared library path for a `.vst3` bundle, or passes a plain
/// library path through unchanged.
fn resolve_binary(path: &Path) -> Result<PathBuf, Vst3Error> {
    if path.is_dir() {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| Vst3Error::Load(format!("bundle has no name: {}", path.display())))?;

        let candidate = bundle_binary(path, stem);
        if candidate.is_file() {
            return Ok(candidate);
        }

        // Some bundles are named differently from the binary inside them. Fall
        // back to the first shared object found in the platform directory.
        if let Some(found) = first_library_in(bundle_platform_dir(path)) {
            return Ok(found);
        }
        return Err(Vst3Error::Load(format!(
            "no plug-in binary inside {} (expected {})",
            path.display(),
            candidate.display()
        )));
    }

    if path.exists() {
        return Ok(path.to_path_buf());
    }

    Err(Vst3Error::Load(format!(
        "no such file or directory: {}",
        path.display()
    )))
}

/// `<bundle>/Contents/<platform-arch-dir>`.
fn bundle_platform_dir(bundle: &Path) -> PathBuf {
    #[cfg(target_os = "linux")]
    {
        bundle.join("Contents").join("x86_64-linux")
    }
    #[cfg(target_os = "macos")]
    {
        bundle.join("Contents").join("MacOS")
    }
    #[cfg(target_os = "windows")]
    {
        bundle.join("Contents").join("x86_64-win")
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        bundle.join("Contents")
    }
}

/// The canonical binary path inside a bundle for `stem`.
fn bundle_binary(bundle: &Path, stem: &str) -> PathBuf {
    #[cfg(target_os = "linux")]
    {
        bundle
            .join("Contents")
            .join("x86_64-linux")
            .join(format!("{stem}.so"))
    }
    #[cfg(target_os = "macos")]
    {
        bundle.join("Contents").join("MacOS").join(stem)
    }
    #[cfg(target_os = "windows")]
    {
        bundle
            .join("Contents")
            .join("x86_64-win")
            .join(format!("{stem}.vst3"))
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        bundle.join("Contents").join(stem)
    }
}

/// Returns the first loadable-looking file in `dir`, if the directory exists.
fn first_library_in(dir: PathBuf) -> Option<PathBuf> {
    let entries = std::fs::read_dir(&dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
        #[cfg(target_os = "linux")]
        if ext == "so" {
            return Some(p);
        }
        #[cfg(target_os = "macos")]
        if ext == "dylib" || ext.is_empty() {
            return Some(p);
        }
        #[cfg(target_os = "windows")]
        if ext.eq_ignore_ascii_case("vst3") || ext.eq_ignore_ascii_case("dll") {
            return Some(p);
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
        {
            let _ = ext;
            return Some(p);
        }
    }
    None
}

/// Reads a Unicode class name, preferring `PClassInfoW` when available.
///
/// Exposed for hosts that want the UTF-16 name instead of the lossy `char8` one.
pub fn class_name_unicode(info: &com::PClassInfoW) -> String {
    read_char16(&info.name)
}

/* ════════════════════════════════ tests ═════════════════════════════════ */

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::TempDir;
    use std::fs;

    #[test]
    fn open_on_a_garbage_file_returns_load_error() {
        let dir = TempDir::new("garbage");
        let bogus = dir.path().join("garbage.so");
        fs::write(&bogus, b"this is definitely not an ELF or Mach-O image").unwrap();

        let err = Vst3Module::open(&bogus).expect_err("garbage must not load");
        assert!(
            matches!(err, Vst3Error::Load(_)),
            "expected Load, got {err:?}"
        );
    }

    #[test]
    fn open_on_a_missing_path_returns_load_error() {
        let dir = TempDir::new("missing");
        let nope = dir.path().join("nope.vst3");
        let err = Vst3Module::open(&nope).expect_err("missing path must fail");
        assert!(matches!(err, Vst3Error::Load(_)));
    }

    #[test]
    fn open_on_an_empty_bundle_returns_load_error() {
        // A bundle directory with no binary inside: the resolver must say so
        // rather than trying to dlopen a directory.
        let dir = TempDir::new("empty-bundle");
        let bundle = dir.path().join("Empty.vst3");
        fs::create_dir_all(bundle.join("Contents").join("x86_64-linux")).unwrap();

        let err = Vst3Module::open(&bundle).expect_err("empty bundle must fail");
        assert!(matches!(err, Vst3Error::Load(_)), "got {err:?}");
    }

    #[test]
    fn bundle_binary_path_matches_the_spec() {
        let b = Path::new("/tmp/Foo.vst3");
        let p = bundle_binary(b, "Foo");
        #[cfg(target_os = "linux")]
        assert_eq!(p, Path::new("/tmp/Foo.vst3/Contents/x86_64-linux/Foo.so"));
        #[cfg(target_os = "macos")]
        assert_eq!(p, Path::new("/tmp/Foo.vst3/Contents/MacOS/Foo"));
        #[cfg(target_os = "windows")]
        assert_eq!(p, Path::new("/tmp/Foo.vst3/Contents/x86_64-win/Foo.vst3"));
    }

    #[test]
    fn factory_info_defaults_are_zeroed() {
        let info = PFactoryInfo::default();
        assert_eq!(info.flags, 0);
        assert!(info.vendor.iter().all(|&b| b == 0));
    }
}
