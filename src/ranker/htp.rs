//! The NPU path's bridge to QNN (Cargo feature `htp`, aarch64 Android only): a safe wrapper over the C core in
//! `htp/bridge.c`, which runs v3's encoder branches on the Hexagon HTP with the residual stream on the CPU, as phase 2's
//! fix 1 was measured. `build.rs` compiles the core against a QAIRT SDK's headers (`QNN_SDK_ROOT`); QAIRT's libraries
//! are loaded at run time from the paths given, and never unloaded.

use std::ffi::{c_char, c_int, CStr, CString};
use std::path::Path;

#[repr(C)]
struct RawConfig {
    qnn_htp: *const c_char,
    qnn_system: *const c_char,
    manifest: *const c_char,
    emb: *const c_char,
    norms: *const c_char,
    shared_spill: c_int,
}

/// Milliseconds of one `encode`: the embedding and its norm, the HTP calls, the CPU work between them.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Times {
    pub embed_ms: f64,
    pub htp_ms: f64,
    pub cpu_ms: f64,
}

#[repr(C)]
struct Raw {
    _private: [u8; 0],
}

extern "C" {
    fn wb_htp_open(
        cfg: *const RawConfig,
        out: *mut *mut Raw,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    fn wb_htp_build_id(h: *const Raw) -> *const c_char;
    fn wb_htp_api_version(h: *const Raw, version: *mut u32);
    fn wb_htp_arch(h: *const Raw) -> c_int;
    fn wb_htp_hidden(h: *const Raw) -> c_int;
    fn wb_htp_bucket_for(h: *const Raw, n: c_int) -> c_int;
    fn wb_htp_stage(h: *mut Raw, t: c_int, paths: *const *const c_char, nparts: c_int) -> c_int;
    fn wb_htp_create(h: *mut Raw) -> c_int;
    fn wb_htp_resident(h: *const Raw, t: c_int) -> c_int;
    fn wb_htp_unload(h: *mut Raw);
    fn wb_htp_encode(
        h: *mut Raw,
        ids: *const i64,
        n: c_int,
        out: *mut f32,
        times: *mut Times,
    ) -> c_int;
    fn wb_htp_vote(h: *mut Raw, burst: c_int) -> c_int;
    fn wb_htp_error(h: *const Raw) -> *const c_char;
    fn wb_htp_close(h: *mut Raw);
}

/// The C core's error codes (`bridge.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Library,
    Unsupported,
    Model,
    Memory,
    Qnn,
    State,
    Input,
    Other(i32),
}

impl Kind {
    fn of(code: c_int) -> Self {
        match code {
            1 => Kind::Library,
            2 => Kind::Unsupported,
            3 => Kind::Model,
            4 => Kind::Memory,
            5 => Kind::Qnn,
            6 => Kind::State,
            7 => Kind::Input,
            c => Kind::Other(c),
        }
    }
}

#[derive(Clone, Debug)]
pub struct BridgeError {
    pub kind: Kind,
    pub message: String,
}

impl std::fmt::Display for BridgeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.message)
    }
}

impl std::error::Error for BridgeError {}

fn c_path(p: &Path) -> Result<CString, BridgeError> {
    CString::new(p.as_os_str().as_encoded_bytes()).map_err(|_| BridgeError {
        kind: Kind::Input,
        message: format!("{}: a path with a NUL byte", p.display()),
    })
}

/// The files the bridge opens: QAIRT's two host libraries, and the model's manifest and CPU weights.
pub struct Config<'a> {
    pub qnn_htp: &'a Path,
    pub qnn_system: &'a Path,
    pub manifest: &'a Path,
    pub emb: &'a Path,
    pub norms: &'a Path,
    /// The resident contexts form one spill-fill group (phase 2's default; it halves the 1,536 bucket's memory).
    pub shared_spill: bool,
}

/// One QNN backend and device with the model's CPU weights mapped; buckets are staged, created and unloaded on it.
pub struct Bridge {
    raw: *mut Raw,
}

// The handle is only used through `&mut self` or read-only accessors; QNN's calls are not tied to a thread.
unsafe impl Send for Bridge {}

impl Bridge {
    pub fn open(cfg: &Config) -> Result<Self, BridgeError> {
        let paths = [
            c_path(cfg.qnn_htp)?,
            c_path(cfg.qnn_system)?,
            c_path(cfg.manifest)?,
            c_path(cfg.emb)?,
            c_path(cfg.norms)?,
        ];
        let raw_cfg = RawConfig {
            qnn_htp: paths[0].as_ptr(),
            qnn_system: paths[1].as_ptr(),
            manifest: paths[2].as_ptr(),
            emb: paths[3].as_ptr(),
            norms: paths[4].as_ptr(),
            shared_spill: c_int::from(cfg.shared_spill),
        };
        let mut raw = std::ptr::null_mut();
        let mut err = [0 as c_char; 512];
        let rc = unsafe { wb_htp_open(&raw_cfg, &mut raw, err.as_mut_ptr(), err.len()) };
        if rc != 0 {
            let message = unsafe { CStr::from_ptr(err.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            return Err(BridgeError {
                kind: Kind::of(rc),
                message,
            });
        }
        Ok(Bridge { raw })
    }

    fn check(&self, rc: c_int) -> Result<(), BridgeError> {
        if rc == 0 {
            return Ok(());
        }
        let message = unsafe { CStr::from_ptr(wb_htp_error(self.raw)) }
            .to_string_lossy()
            .into_owned();
        Err(BridgeError {
            kind: Kind::of(rc),
            message,
        })
    }

    /// QNN's backend build id, such as "v2.44.0.260225…".
    pub fn build_id(&self) -> String {
        unsafe { CStr::from_ptr(wb_htp_build_id(self.raw)) }
            .to_string_lossy()
            .into_owned()
    }

    /// The QNN core API version of the loaded library: major, minor, patch.
    pub fn api_version(&self) -> [u32; 3] {
        let mut v = [0u32; 3];
        unsafe { wb_htp_api_version(self.raw, v.as_mut_ptr()) };
        v
    }

    /// The HTP architecture QNN reports (73 for v73), 0 if none.
    pub fn arch(&self) -> i32 {
        unsafe { wb_htp_arch(self.raw) }
    }

    /// Floats per token in `encode`'s output.
    pub fn hidden(&self) -> usize {
        usize::try_from(unsafe { wb_htp_hidden(self.raw) }).unwrap_or(0)
    }

    /// The smallest bucket holding `n` tokens.
    pub fn bucket_for(&self, n: usize) -> Option<usize> {
        let n = c_int::try_from(n).ok()?;
        match unsafe { wb_htp_bucket_for(self.raw, n) } {
            t if t > 0 => usize::try_from(t).ok(),
            _ => None,
        }
    }

    /// Maps bucket `t`'s context binaries (in part order) and reads their graphs. Nothing may be resident.
    pub fn stage(&mut self, t: usize, parts: &[&Path]) -> Result<(), BridgeError> {
        let t = c_int::try_from(t).map_err(|_| BridgeError {
            kind: Kind::Input,
            message: format!("bucket {t} out of c_int range"),
        })?;
        let owned = parts
            .iter()
            .map(|p| c_path(p))
            .collect::<Result<Vec<_>, _>>()?;
        let ptrs: Vec<*const c_char> = owned.iter().map(|p| p.as_ptr()).collect();
        let nparts = c_int::try_from(ptrs.len()).map_err(|_| BridgeError {
            kind: Kind::Input,
            message: format!("{} parts out of c_int range", ptrs.len()),
        })?;
        let rc = unsafe { wb_htp_stage(self.raw, t, ptrs.as_ptr(), nparts) };
        self.check(rc)
    }

    /// Creates every staged bucket's contexts; they become resident. On failure everything is unloaded.
    pub fn create(&mut self) -> Result<(), BridgeError> {
        let rc = unsafe { wb_htp_create(self.raw) };
        self.check(rc)
    }

    pub fn resident(&self, t: usize) -> bool {
        let Ok(t) = c_int::try_from(t) else {
            return false;
        };
        unsafe { wb_htp_resident(self.raw, t) != 0 }
    }

    /// Frees every resident and staged bucket.
    pub fn unload(&mut self) {
        unsafe { wb_htp_unload(self.raw) }
    }

    /// The residual stream after the last layer for `ids`, `ids.len() x hidden` floats into `out`.
    pub fn encode(&mut self, ids: &[i64], out: &mut [f32]) -> Result<Times, BridgeError> {
        let n = ids.len();
        let n_c = c_int::try_from(n).map_err(|_| BridgeError {
            kind: Kind::Input,
            message: format!("{n} tokens out of c_int range"),
        })?;
        let hidden = self.hidden();
        let expected = n.checked_mul(hidden).ok_or_else(|| BridgeError {
            kind: Kind::Input,
            message: format!("{n} tokens of {hidden} overflows buffer size"),
        })?;
        if out.len() != expected {
            return Err(BridgeError {
                kind: Kind::Input,
                message: format!("{} floats for {n} tokens of {hidden}", out.len()),
            });
        }
        let mut times = Times::default();
        let rc =
            unsafe { wb_htp_encode(self.raw, ids.as_ptr(), n_c, out.as_mut_ptr(), &mut times) };
        self.check(rc).map(|()| times)
    }

    /// `true`: phase 2's burst vote; `false`: releases it.
    pub fn vote(&mut self, burst: bool) -> Result<(), BridgeError> {
        let rc = unsafe { wb_htp_vote(self.raw, c_int::from(burst)) };
        self.check(rc)
    }
}

impl Drop for Bridge {
    fn drop(&mut self) {
        unsafe { wb_htp_close(self.raw) }
    }
}
