//! The quick estimate's probes (benchmark part 2, rune `docs/plan/2026-11-27-quick-estimate-design.md`): times a
//! one-layer slice of the English speaker ranker through the code the ranker packs use, so the app can estimate a
//! pack's speed on this phone before it is downloaded.
//!
//! Two probes, both whisperbook-speaker-model `compress/probe.py` (v3's static encoder cut to layer 0, a bucket of
//! 1,024 tokens, 256 embedding rows), each pinned by hash:
//! - **CPU:** `probe-cpu.onnx`, 26.6 kB, with its weights as graph inputs. Run through the CPU pack's session options
//!   (`ranker::cpu_session_builder`); the weights are filled from a fixed-seed generator, since the CPU's speed does
//!   not depend on their values.
//! - **GPU** (feature `gpu`): `encoder_T1024.dlc`, 10.7 MB, fp16, graph `encoder_T1024`. Run through the GPU pack's
//!   bridge (`ranker::adreno`) at fp16, on QAIRT 2.52's two libraries checked against the GPU pack's pins.
//!
//! Nothing is read from or written to a store; a probe needs no model pack. What a time predicts is the app's
//! calibration table's business, not Cast's.

use crate::Error;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// whisperbook-speaker-model `work/probe/probe-cpu.onnx` (feature/probe `cd04e79`).
pub const CPU_SHA: &str = "8129ab08db26728abfaed97061fddb6020e43ecca89b36e57e23bb771e9226f9";
pub const CPU_BYTES: u64 = 26_555;
/// whisperbook-speaker-model `work/gpu/probe/encoder_T1024.dlc` (feature/probe `cd04e79`).
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub const GPU_SHA: &str = "795de494349fc497b2a1f0060f977b4641c8512e5fc2b654799d88cd1a4925da";
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub const GPU_BYTES: u64 = 10_725_768;
pub const BUCKET: usize = 1024;
pub const HIDDEN: usize = 768;
/// The probe's embedding rows: token ids are drawn below this.
pub const VOCAB: u64 = 256;
/// The spread of the CPU probe's random weights, about that of v3's own.
pub const SIGMA: f64 = 0.02;
pub const MAX_RUNS: usize = 50;
pub const MAX_WARMUPS: usize = 10;

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Target {
    Cpu,
    Gpu,
}

/// QAIRT's two libraries for the GPU probe, and where QNN may keep the kernels it builds (none: built every time).
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub struct GpuLibraries {
    pub qnn_gpu: PathBuf,
    pub qnn_system: PathBuf,
    #[serde(default)]
    pub kernel_dir: Option<PathBuf>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub path: Target,
    /// The probe file, an absolute path; its bytes must be the pinned probe's.
    pub graph: PathBuf,
    pub seed: u64,
    #[serde(default = "default_warmups")]
    pub warmups: usize,
    #[serde(default = "default_runs")]
    pub runs: usize,
    #[serde(default)]
    pub gpu: Option<GpuLibraries>,
    /// Adds the sum of the first run's output, to show that a seed gives the same inputs.
    #[serde(default)]
    pub debug_checksum: bool,
}

fn default_warmups() -> usize {
    2
}

fn default_runs() -> usize {
    5
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Report {
    pub path: Target,
    /// Building the session (CPU) or composing the graph and building its kernels (GPU).
    pub load_ms: f64,
    /// The first run, which pays for lazy allocation.
    pub first_ms: f64,
    pub median_ms: f64,
    pub runs_ms: Vec<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checksum: Option<f64>,
    /// The Adreno tier QNN reports (GPU only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adreno_tier: Option<String>,
}

fn invalid(message: impl Into<String>) -> Error {
    Error::new("invalid_request", message)
}

fn model_error(e: impl std::fmt::Display) -> Error {
    Error::new("model_inference", format!("probe: {e}"))
}

/// Times the probe `request` names.
pub fn run(request: &Request) -> Result<Report, Error> {
    if !(1..=MAX_RUNS).contains(&request.runs) {
        return Err(invalid(format!("runs must be 1 to {MAX_RUNS}")));
    }
    if request.warmups > MAX_WARMUPS {
        return Err(invalid(format!("warmups must be at most {MAX_WARMUPS}")));
    }
    if !request.graph.is_absolute() {
        return Err(invalid("graph must be an absolute path"));
    }
    match request.path {
        Target::Cpu => {
            if request.gpu.is_some() {
                return Err(invalid("the CPU probe takes no GPU libraries"));
            }
            pinned(&request.graph, CPU_SHA, CPU_BYTES, "the CPU probe")?;
            cpu(request)
        }
        Target::Gpu => gpu(request),
    }
}

/// A regular file whose bytes are `sha`'s.
pub(crate) fn pinned(path: &Path, sha: &str, bytes: u64, what: &str) -> Result<(), Error> {
    let md = std::fs::symlink_metadata(path).map_err(Error::io)?;
    if !md.is_file() {
        return Err(Error::new(
            "integrity_failure",
            format!("{}: not a regular file", path.display()),
        ));
    }
    match crate::ranker::file_sha(path, bytes)? {
        Some(s) if s == sha => Ok(()),
        _ => Err(Error::new(
            "integrity_failure",
            format!("{}: not {what} this Cast pins", path.display()),
        )),
    }
}

/// SplitMix64, and normals from it by Box–Muller: the same numbers on every platform, with no dependency.
pub(crate) struct Numbers(u64);

impl Numbers {
    pub(crate) fn new(seed: u64) -> Self {
        Numbers(seed)
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub(crate) fn normal(&mut self) -> f64 {
        let u1 = 1.0 - self.unit(); // (0, 1]: ln is finite
        let u2 = self.unit();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    pub(crate) fn ids(&mut self, n: usize) -> Vec<i32> {
        (0..n).map(|_| (self.next_u64() % VOCAB) as i32).collect()
    }
}

fn median(ms: &[f64]) -> f64 {
    let mut v = ms.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

fn elapsed(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn cpu(request: &Request) -> Result<Report, Error> {
    use ort::value::{DynValue, Tensor, TensorElementType, ValueType};
    crate::ranker::runtime()?;
    let started = Instant::now();
    let mut session = crate::ranker::cpu_session_builder(crate::ranker::THREADS)?
        .commit_from_file(&request.graph)
        .map_err(model_error)?;
    let load_ms = elapsed(started);
    let mut numbers = Numbers::new(request.seed);
    let mut values: Vec<(String, DynValue)> = Vec::new();
    for input in session.inputs() {
        let name = input.name().to_string();
        let ValueType::Tensor { ty, shape, .. } = input.dtype() else {
            return Err(model_error(format!("input {name} is not a tensor")));
        };
        let dims: Vec<i64> = shape.iter().copied().collect();
        if dims.iter().any(|&d| d <= 0) {
            return Err(model_error(format!(
                "input {name} has a dynamic shape {dims:?}"
            )));
        }
        let n = dims.iter().product::<i64>() as usize;
        let value = match (name.as_str(), ty) {
            ("input_ids", TensorElementType::Int32) if n == BUCKET => {
                Tensor::from_array((dims, numbers.ids(n)))
                    .map_err(model_error)?
                    .into_dyn()
            }
            // Every token real: the probe's arithmetic does not depend on the mask.
            ("key_bias", TensorElementType::Float32) if n == BUCKET => {
                Tensor::from_array((dims, vec![0f32; n]))
                    .map_err(model_error)?
                    .into_dyn()
            }
            (_, TensorElementType::Float32) => {
                let w: Vec<f32> = (0..n).map(|_| (numbers.normal() * SIGMA) as f32).collect();
                Tensor::from_array((dims, w))
                    .map_err(model_error)?
                    .into_dyn()
            }
            _ => {
                return Err(model_error(format!(
                    "input {name} of type {ty:?} is not the probe's"
                )))
            }
        };
        values.push((name, value));
    }
    let mut once = |checksum: bool| -> Result<(f64, Option<f64>), Error> {
        let feed: Vec<(&str, &DynValue)> = values.iter().map(|(n, v)| (n.as_str(), v)).collect();
        let t = Instant::now();
        let out = session.run(feed).map_err(model_error)?;
        let ms = elapsed(t);
        let sum = if checksum {
            let (shape, hidden) = out["hidden"]
                .try_extract_tensor::<f32>()
                .map_err(model_error)?;
            if shape.iter().product::<i64>() as usize != BUCKET * HIDDEN {
                return Err(model_error(format!("hidden has shape {shape:?}")));
            }
            Some(hidden.iter().map(|&x| f64::from(x)).sum())
        } else {
            None
        };
        Ok((ms, sum))
    };
    let (first_ms, checksum) = once(request.debug_checksum)?;
    for _ in 0..request.warmups {
        once(false)?;
    }
    let mut runs_ms = Vec::with_capacity(request.runs);
    for _ in 0..request.runs {
        runs_ms.push(once(false)?.0);
    }
    Ok(Report {
        path: Target::Cpu,
        load_ms,
        first_ms,
        median_ms: median(&runs_ms),
        runs_ms,
        checksum,
        adreno_tier: None,
    })
}

#[cfg(not(feature = "gpu"))]
fn gpu(_: &Request) -> Result<Report, Error> {
    Err(Error::new(
        "unsupported",
        "this build of Cast has no GPU path",
    ))
}

#[cfg(feature = "gpu")]
fn gpu(request: &Request) -> Result<Report, Error> {
    use crate::ranker::adreno::{Bridge, Config, Kind, Precision};
    let Some(libs) = &request.gpu else {
        return Err(invalid("the GPU probe needs qnn_gpu and qnn_system"));
    };
    pinned(&request.graph, GPU_SHA, GPU_BYTES, "the GPU probe")?;
    let build = crate::ranker::gpu::pinned_libraries(&libs.qnn_gpu, &libs.qnn_system)?;
    let bridge_error = |e: crate::ranker::adreno::BridgeError| match e.kind {
        Kind::Unsupported => Error::new("unsupported", format!("probe GPU: {}", e.message)),
        Kind::Memory => Error {
            code: "resource_exhausted".into(),
            message: format!("probe GPU: {}", e.message),
            retryable: true,
        },
        _ => model_error(format!("GPU: {e}")),
    };
    if let Some(dir) = &libs.kernel_dir {
        std::fs::create_dir_all(dir).map_err(Error::io)?;
    }
    let mut bridge = Bridge::open(&Config {
        qnn_gpu: &libs.qnn_gpu,
        qnn_system: &libs.qnn_system,
        kernel_dir: libs.kernel_dir.as_deref(),
    })
    .map_err(bridge_error)?;
    let id = bridge.build_id();
    if !id.starts_with(&format!("v{build}")) {
        return Err(Error::new(
            "integrity_failure",
            format!("probe GPU: QNN reports build {id}, not {build}"),
        ));
    }
    let started = Instant::now();
    bridge
        .load(&request.graph, &[BUCKET], HIDDEN, Precision::Fp16)
        .map_err(bridge_error)?;
    let load_ms = elapsed(started);
    let ids = Numbers::new(request.seed).ids(BUCKET);
    let bias = vec![0f32; BUCKET];
    let mut out = vec![0f32; BUCKET * HIDDEN];
    let mut once = |out: &mut [f32]| -> Result<f64, Error> {
        let t = Instant::now();
        bridge
            .execute(BUCKET, &ids, &bias, out, HIDDEN)
            .map_err(bridge_error)?;
        Ok(elapsed(t))
    };
    let first_ms = once(&mut out)?;
    let checksum = request
        .debug_checksum
        .then(|| out.iter().map(|&x| f64::from(x)).sum());
    for _ in 0..request.warmups {
        once(&mut out)?;
    }
    let mut runs_ms = Vec::with_capacity(request.runs);
    for _ in 0..request.runs {
        runs_ms.push(once(&mut out)?);
    }
    let tier = bridge.adreno_tier();
    bridge.unload();
    Ok(Report {
        path: Target::Gpu,
        load_ms,
        first_ms,
        median_ms: median(&runs_ms),
        runs_ms,
        checksum,
        adreno_tier: Some(tier),
    })
}

/// `wb_cast_probe`'s answer for a request's JSON text: `{"ok":true,...report}` or `{"ok":false,"error":{...}}`.
pub(crate) fn answer(input: &str) -> serde_json::Value {
    let result = if input.len() > 64 * 1024 {
        Err(Error::new("limit_exceeded", "probe request too large"))
    } else {
        serde_json::from_str::<Request>(input)
            .map_err(|e| invalid(e.to_string()))
            .and_then(|r| run(&r))
    };
    match result {
        Ok(report) => {
            let mut v = serde_json::to_value(report).unwrap_or_default();
            v["ok"] = true.into();
            v
        }
        Err(error) => serde_json::json!({"ok": false, "error": error}),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::ffi::{CStr, CString};

    fn fixture() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/probe/probe-cpu.onnx")
    }

    fn ask(request: serde_json::Value) -> serde_json::Value {
        let c = CString::new(request.to_string()).unwrap();
        let raw = unsafe { crate::ffi::wb_cast_probe(c.as_ptr()) };
        assert!(!raw.is_null());
        let text = unsafe { CStr::from_ptr(raw) }.to_str().unwrap().to_string();
        unsafe { crate::ffi::wb_cast_free(raw) };
        serde_json::from_str(&text).unwrap()
    }

    fn code(v: &serde_json::Value) -> &str {
        assert_eq!(v["ok"], false, "{v}");
        v["error"]["code"].as_str().unwrap()
    }

    #[test]
    fn the_fixture_is_the_pinned_cpu_probe() {
        pinned(&fixture(), CPU_SHA, CPU_BYTES, "the CPU probe").unwrap();
    }

    #[test]
    fn numbers_repeat_per_seed_and_normals_have_unit_spread() {
        let (mut a, mut b, mut c) = (Numbers::new(7), Numbers::new(7), Numbers::new(8));
        let x: Vec<u64> = (0..8).map(|_| a.next_u64()).collect();
        assert_eq!(x, (0..8).map(|_| b.next_u64()).collect::<Vec<_>>());
        assert_ne!(x, (0..8).map(|_| c.next_u64()).collect::<Vec<_>>());
        let mut g = Numbers::new(20261127);
        let n = 200_000;
        let v: Vec<f64> = (0..n).map(|_| g.normal()).collect();
        let mean = v.iter().sum::<f64>() / n as f64;
        let sd = (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
        assert!(mean.abs() < 0.01, "mean {mean}");
        assert!((sd - 1.0).abs() < 0.01, "sd {sd}");
        assert!(v.iter().all(|x| x.is_finite()));
        assert!(Numbers::new(1)
            .ids(10_000)
            .iter()
            .all(|&i| (0..VOCAB as i32).contains(&i)));
    }

    #[test]
    fn median_of_odd_and_even() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), 2.5);
    }

    #[test]
    fn bad_requests_are_refused_before_any_runtime() {
        let g = fixture();
        let base = json!({"path": "cpu", "graph": g, "seed": 1});
        let with = |k: &str, v: serde_json::Value| {
            let mut r = base.clone();
            r[k] = v;
            r
        };
        assert_eq!(code(&ask(with("runs", json!(0)))), "invalid_request");
        assert_eq!(
            code(&ask(with("runs", json!(MAX_RUNS + 1)))),
            "invalid_request"
        );
        assert_eq!(
            code(&ask(with("warmups", json!(MAX_WARMUPS + 1)))),
            "invalid_request"
        );
        assert_eq!(
            code(&ask(with("graph", json!("probe-cpu.onnx")))),
            "invalid_request"
        );
        assert_eq!(code(&ask(with("path", json!("npu")))), "invalid_request");
        assert_eq!(code(&ask(with("extra", json!(1)))), "invalid_request");
        assert_eq!(
            code(&ask(json!({"path": "cpu", "graph": g}))),
            "invalid_request"
        );
        let libs = json!({"qnn_gpu": "/a/libQnnGpu.so", "qnn_system": "/a/libQnnSystem.so"});
        assert_eq!(code(&ask(with("gpu", libs))), "invalid_request");
        assert_eq!(
            code(&ask(with("graph", json!("/nonexistent/probe-cpu.onnx")))),
            "artifact_io"
        );
        let dir = tempfile::tempdir().unwrap();
        let other = dir.path().join("probe-cpu.onnx");
        std::fs::write(&other, vec![0u8; CPU_BYTES as usize]).unwrap();
        assert_eq!(code(&ask(with("graph", json!(other)))), "integrity_failure");
        assert_eq!(
            code(&ask(with("graph", json!(dir.path())))),
            "integrity_failure"
        );
    }

    #[cfg(not(feature = "gpu"))]
    #[test]
    fn the_gpu_probe_needs_the_gpu_build() {
        let r = json!({"path": "gpu", "graph": "/a/encoder_T1024.dlc", "seed": 1});
        assert_eq!(code(&ask(r)), "unsupported");
    }

    #[test]
    fn the_entry_point_refuses_null_and_non_utf8() {
        assert!(unsafe { crate::ffi::wb_cast_probe(std::ptr::null()) }.is_null());
        let bad = [0xffu8, 0xfe, 0];
        assert!(unsafe { crate::ffi::wb_cast_probe(bad.as_ptr().cast()) }.is_null());
        let v = ask(json!("not an object"));
        assert_eq!(code(&v), "invalid_request");
        let big = "x".repeat(65 * 1024);
        assert_eq!(code(&ask(json!({ "path": big }))), "limit_exceeded");
    }

    #[test]
    #[ignore = "needs ORT_DYLIB_PATH, an ONNX Runtime library of C API 28 or later"]
    fn the_cpu_probe_times_its_runs() {
        let v = ask(
            json!({"path": "cpu", "graph": fixture(), "seed": 20261127, "warmups": 1, "runs": 5}),
        );
        assert_eq!(v["ok"], true, "{v}");
        assert_eq!(v["path"], "cpu");
        let runs = v["runs_ms"].as_array().unwrap();
        assert_eq!(runs.len(), 5);
        assert!(runs.iter().all(|x| x.as_f64().unwrap() > 0.0));
        assert!(v["median_ms"].as_f64().unwrap() > 0.0);
        assert!(v["load_ms"].as_f64().unwrap() > 0.0);
        assert!(v.get("checksum").is_none());
        eprintln!("CPU probe: {v}");
    }

    #[test]
    #[ignore = "needs ORT_DYLIB_PATH, an ONNX Runtime library of C API 28 or later"]
    fn the_same_seed_gives_the_same_inputs() {
        let probe = |seed: u64| {
            let v = ask(
                json!({"path": "cpu", "graph": fixture(), "seed": seed, "warmups": 0, "runs": 1,
                               "debug_checksum": true}),
            );
            assert_eq!(v["ok"], true, "{v}");
            v["checksum"].as_f64().unwrap()
        };
        let (a, b, c) = (probe(3), probe(3), probe(4));
        assert!(a.is_finite());
        assert_eq!(a, b);
        assert_ne!(a, c);
    }
}
