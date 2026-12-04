//! The GPU path's bridge to QNN (Cargo feature `gpu`, aarch64 Android only): a safe wrapper over the C core in
//! `adreno/bridge.c`, which composes the GPU pack's DLC on the Adreno GPU through QNN's GPU backend and runs one graph
//! per scene, as whisperbook-speaker-model's bench/gpu/ measured it with qnn-net-run. `build.rs` compiles the core
//! against a QAIRT SDK's headers (`QNN_SDK_ROOT`); QAIRT's libraries are loaded at run time from the paths given, and
//! never unloaded.

use std::ffi::{c_char, c_int, CStr, CString};
use std::path::Path;

#[repr(C)]
struct RawConfig {
    qnn_gpu: *const c_char,
    qnn_system: *const c_char,
    kernel_dir: *const c_char,
}

#[repr(C)]
struct Raw {
    _private: [u8; 0],
}

extern "C" {
    fn wb_gpu_open(
        cfg: *const RawConfig,
        out: *mut *mut Raw,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    fn wb_gpu_build_id(h: *const Raw) -> *const c_char;
    fn wb_gpu_api_version(h: *const Raw, version: *mut u32);
    fn wb_gpu_system_api_version(h: *const Raw, version: *mut u32);
    fn wb_gpu_adreno_tier(h: *const Raw) -> *const c_char;
    fn wb_gpu_load(
        h: *mut Raw,
        dlc: *const c_char,
        buckets: *const c_int,
        nbuckets: c_int,
        hidden: c_int,
        precision: c_int,
        ms: *mut f64,
    ) -> c_int;
    fn wb_gpu_loaded(h: *const Raw) -> c_int;
    fn wb_gpu_unload(h: *mut Raw);
    fn wb_gpu_bucket_for(h: *const Raw, n: c_int) -> c_int;
    fn wb_gpu_execute(
        h: *mut Raw,
        t: c_int,
        ids: *const i32,
        bias: *const f32,
        out: *mut f32,
        ms: *mut f64,
    ) -> c_int;
    fn wb_gpu_error(h: *const Raw) -> *const c_char;
    fn wb_gpu_close(h: *mut Raw);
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

/// The precision the GPU computes in (`QnnGpu_Precision_t`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Fp32 = 0,
    Fp16 = 1,
    Hybrid = 2,
    /// The DLC's own data types (`QNN_GPU_PRECISION_USER_PROVIDED`).
    Stored = 3,
}

/// The files the bridge opens: QAIRT's two libraries, and the folder QNN keeps the built GPU kernels in.
pub struct Config<'a> {
    pub qnn_gpu: &'a Path,
    pub qnn_system: &'a Path,
    pub kernel_dir: Option<&'a Path>,
}

/// One QNN GPU backend; a DLC's graphs are loaded on it, run, and unloaded.
pub struct Bridge {
    raw: *mut Raw,
}

// The handle is only used through `&mut self` or read-only accessors; QNN's calls are not tied to a thread.
unsafe impl Send for Bridge {}

fn string(p: *const c_char) -> String {
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

impl Bridge {
    pub fn open(cfg: &Config) -> Result<Self, BridgeError> {
        let gpu = c_path(cfg.qnn_gpu)?;
        let system = c_path(cfg.qnn_system)?;
        let kernels = cfg.kernel_dir.map(c_path).transpose()?;
        let raw_cfg = RawConfig {
            qnn_gpu: gpu.as_ptr(),
            qnn_system: system.as_ptr(),
            kernel_dir: kernels.as_ref().map_or(std::ptr::null(), |k| k.as_ptr()),
        };
        let mut raw = std::ptr::null_mut();
        let mut err = [0 as c_char; 512];
        let rc = unsafe { wb_gpu_open(&raw_cfg, &mut raw, err.as_mut_ptr(), err.len()) };
        if rc != 0 {
            return Err(BridgeError {
                kind: Kind::of(rc),
                message: string(err.as_ptr()),
            });
        }
        Ok(Bridge { raw })
    }

    fn check(&self, rc: c_int) -> Result<(), BridgeError> {
        if rc == 0 {
            return Ok(());
        }
        Err(BridgeError {
            kind: Kind::of(rc),
            message: string(unsafe { wb_gpu_error(self.raw) }),
        })
    }

    /// QNN's backend build id, such as "v2.52.0.261104…".
    pub fn build_id(&self) -> String {
        string(unsafe { wb_gpu_build_id(self.raw) })
    }

    /// The QNN core API version of the GPU library: major, minor, patch.
    pub fn api_version(&self) -> [u32; 3] {
        let mut v = [0u32; 3];
        unsafe { wb_gpu_api_version(self.raw, v.as_mut_ptr()) };
        v
    }

    /// The QNN System API version of the System library: major, minor, patch.
    pub fn system_api_version(&self) -> [u32; 3] {
        let mut v = [0u32; 3];
        unsafe { wb_gpu_system_api_version(self.raw, v.as_mut_ptr()) };
        v
    }

    /// The Adreno tier QNN reports, "" if none.
    pub fn adreno_tier(&self) -> String {
        string(unsafe { wb_gpu_adreno_tier(self.raw) })
    }

    /// Composes the DLC's graphs (`encoder_T<t>` for each bucket, ascending) at `precision` and finalizes them, which
    /// builds the GPU kernels; returns the milliseconds spent. Nothing may be loaded.
    pub fn load(
        &mut self,
        dlc: &Path,
        buckets: &[usize],
        hidden: usize,
        precision: Precision,
    ) -> Result<f64, BridgeError> {
        let path = c_path(dlc)?;
        let b: Vec<c_int> = buckets
            .iter()
            .map(|&t| {
                c_int::try_from(t).map_err(|_| BridgeError {
                    kind: Kind::Input,
                    message: format!("bucket {t} out of c_int range"),
                })
            })
            .collect::<Result<_, _>>()?;
        let nbuckets = c_int::try_from(b.len()).map_err(|_| BridgeError {
            kind: Kind::Input,
            message: format!("{} buckets out of c_int range", b.len()),
        })?;
        let hidden_c = c_int::try_from(hidden).map_err(|_| BridgeError {
            kind: Kind::Input,
            message: format!("hidden size {hidden} out of c_int range"),
        })?;
        let mut ms = 0.0;
        let rc = unsafe {
            wb_gpu_load(
                self.raw,
                path.as_ptr(),
                b.as_ptr(),
                nbuckets,
                hidden_c,
                precision as c_int,
                &mut ms,
            )
        };
        self.check(rc).map(|()| ms)
    }

    pub fn loaded(&self) -> bool {
        unsafe { wb_gpu_loaded(self.raw) != 0 }
    }

    /// Frees the graphs; QNN writes the kernel repository then, when the bridge has a kernel folder.
    pub fn unload(&mut self) {
        unsafe { wb_gpu_unload(self.raw) }
    }

    /// The smallest loaded bucket holding `n` tokens.
    pub fn bucket_for(&self, n: usize) -> Option<usize> {
        let n = c_int::try_from(n).ok()?;
        match unsafe { wb_gpu_bucket_for(self.raw, n) } {
            t if t > 0 => usize::try_from(t).ok(),
            _ => None,
        }
    }

    /// Runs bucket `t`'s graph on `ids` and `bias` (`t` each), writing `t x hidden` floats into `out`; returns the
    /// milliseconds of QNN's execute.
    pub fn execute(
        &mut self,
        t: usize,
        ids: &[i32],
        bias: &[f32],
        out: &mut [f32],
        hidden: usize,
    ) -> Result<f64, BridgeError> {
        let t_c = c_int::try_from(t).map_err(|_| BridgeError {
            kind: Kind::Input,
            message: format!("bucket {t} out of c_int range"),
        })?;
        let expected = t.checked_mul(hidden).ok_or_else(|| BridgeError {
            kind: Kind::Input,
            message: format!("bucket {t} of {hidden} overflows buffer size"),
        })?;
        if ids.len() != t || bias.len() != t || out.len() != expected {
            return Err(BridgeError {
                kind: Kind::Input,
                message: format!(
                    "buffers of {}, {} and {} values for bucket {t}",
                    ids.len(),
                    bias.len(),
                    out.len()
                ),
            });
        }
        let mut ms = 0.0;
        let rc = unsafe {
            wb_gpu_execute(
                self.raw,
                t_c,
                ids.as_ptr(),
                bias.as_ptr(),
                out.as_mut_ptr(),
                &mut ms,
            )
        };
        self.check(rc).map(|()| ms)
    }
}

impl Drop for Bridge {
    fn drop(&mut self) {
        unsafe { wb_gpu_close(self.raw) }
    }
}
