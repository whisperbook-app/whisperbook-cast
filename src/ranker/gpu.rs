//! `en-speaker-ranker-v2-gpu`: the same ranker, rules first, with the model's encoder on the Adreno GPU (the C core in
//! `adreno/bridge.c`, Cargo feature `gpu`) and its heads (`heads.onnx`, the NPU pack's) on ONNX Runtime.
//!
//! The encoder is v3's, unquantised: one DLC holds a graph per bucket (1,024, 1,536 and 2,048 tokens) with fp16 weights
//! shared between them, and QNN's GPU backend runs it in fp16 (whisperbook-speaker-model's bench/gpu/pack.sh). Its
//! key bias and output are fp16 too, converted on the CPU by the bridge. The graphs stop before the final norm, so
//! heads.onnx applies it in fp32, as on the NPU path. Measured with qnn-net-run before this profile existed, fp16 on
//! the GPU kept the CPU path's answers on 99.88% of the test novels' lines, at the CPU path's threshold.
//!
//! The profile is listed on every build. Without the `gpu` feature it is `unsupported`; Cast never falls back to
//! another path on its own, the host chooses the path.
//!
//! **The runtime** is QAIRT 2.52.0.261104's `libQnnGpu.so` and `libQnnSystem.so`, which composes the DLC, which the
//! host ships and names in `<store>/profiles/en-speaker-ranker-v2-gpu.json`, in the shape Voice reads
//! (`runtime_version`, `library`, `runtime_files[{path, sha256}]`). Cast checks both against its pins, then QNN's build
//! id. QAIRT 2.44's System library cannot read a DLC written by 2.52 (QNN error 1002 on the phone); the NPU path pins
//! the same 2.52 System library, so a host ships one.
//!
//! **Kernels:** the GPU builds its kernels when the graphs are finalized. QNN keeps them in
//! `<store>/cache/en-speaker-ranker-v2-gpu/kernels/` when the graphs are freed and reads them back the next time; on a
//! first load, with no kernels kept yet, Cast frees the graphs and loads them again at once, so later processes start
//! from the kept kernels.
//!
//! **Memory:** the three buckets' graphs are resident together while the path is warm.

// Without the bridge, the runtime checks are compiled and unit-tested but have no caller.
#![cfg_attr(not(feature = "gpu"), allow(dead_code))]

use super::npu::{file_sha, unsupported, RuntimeConfig};
use crate::{ArtifactRef, Error};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

pub const PROFILE: &str = "en-speaker-ranker-v2-gpu";
/// This path's threshold, the CPU path's: fp16 on the GPU kept its answers (to be confirmed on this pack's phone run).
pub const THRESHOLD: f64 = 0.977;
/// The QAIRT runtime of the GPU backend the pack was converted with and measured on.
pub const QNN_BUILD: &str = "2.52.0.261104";
/// The DLC's buckets, ascending: one graph `encoder_T<t>` each.
pub const BUCKETS: [usize; 3] = [1024, 1536, 2048];
/// Floats per token in the graphs' output.
pub const HIDDEN: usize = 768;
/// Ettin's pad id and the key bias on padding, as the export padded its inputs (compress/htp_encoder.py).
pub const PAD_ID: i32 = 50283;
pub const MASK: f32 = -40.0;

/// The GPU pack: the NPU pack's heads.onnx, Ettin's tokenizer shared with the CPU path, and the merged DLC. In this
/// order.
const ASSETS: [(&str, &str, &str, u64); 3] = [
    (
        "heads.onnx",
        "e2f5a8a104be6d653bba6e9c9cc629a8b9d6e5f39fccf8a629fe95ca85a0c3fd",
        "application/vnd.onnx",
        6_589_713,
    ),
    (
        "tokenizer.json",
        super::TOKENIZER_SHA,
        "application/json",
        super::TOKENIZER_BYTES,
    ),
    (
        "encoder.dlc",
        "831cfb87821c831357028453aa6cfc8930a03a951f1c8e507252fab34500879c",
        "application/octet-stream",
        316_589_248,
    ),
];

/// QAIRT 2.52.0.261104's GPU backend for Android arm64: name, SHA-256, bytes.
const GPU_LIBRARY: (&str, &str, u64) = (
    "libQnnGpu.so",
    "9fa4e72580d73f5c4a46d8f021f68b752d784524c335832edcece6439e22903c",
    13_124_424,
);

/// The System libraries that may compose the DLC: QAIRT version, SHA-256, bytes. Only 2.52's reads it.
pub(super) const SYSTEM_LIBRARIES: [(&str, &str, u64); 1] = [(
    "2.52.0.261104",
    "a727710c45e3c8d92e555475c2476a7d68c5470a06103a2a32971632c2b88dff",
    4_225_544,
)];

pub fn model_refs() -> Vec<ArtifactRef> {
    ASSETS
        .iter()
        .map(|(_, sha, media, bytes)| ArtifactRef {
            schema_id: "whisperbook.model_asset".into(),
            schema_version: whisperbook_wire::ARTIFACT_SCHEMA_VERSION,
            sha256: (*sha).into(),
            media_type: (*media).into(),
            byte_length: *bytes,
        })
        .collect()
}

/// The QAIRT libraries the host configured, each checked against its pin.
#[derive(Debug)]
pub(crate) struct Runtime {
    pub qnn_gpu: PathBuf,
    pub qnn_system: PathBuf,
    /// The QAIRT version of the System library.
    pub system_build: &'static str,
}

/// Reads `<store>/profiles/en-speaker-ranker-v2-gpu.json` and checks the runtime it names: QAIRT 2.52.0.261104's
/// `libQnnGpu.so` and one of the pinned `libQnnSystem.so`, absolute paths, regular files, each hashed against Cast's pin.
pub(crate) fn runtime(
    store: &Path,
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<Runtime, Error> {
    let file = store.join("profiles").join(format!("{PROFILE}.json"));
    let bytes = match std::fs::read(&file) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(unsupported(format!(
                "{PROFILE}: the GPU runtime is not configured; the host writes profiles/{PROFILE}.json naming QAIRT {QNN_BUILD}'s libQnnGpu.so and libQnnSystem.so"
            )))
        }
        Err(e) => return Err(Error::io(e)),
    };
    let cfg: RuntimeConfig = serde_json::from_slice(&bytes)
        .map_err(|e| unsupported(format!("{PROFILE}: runtime config: {e}")))?;
    if cfg.runtime_version != QNN_BUILD {
        return Err(unsupported(format!(
            "{PROFILE}: runtime {} configured; the pack was converted for and measured on QAIRT {QNN_BUILD}",
            cfg.runtime_version
        )));
    }
    if !cfg.library.is_absolute()
        || cfg.library.file_name() != Some(GPU_LIBRARY.0.as_ref())
        || !cfg.runtime_files.iter().any(|f| f.path == cfg.library)
    {
        return Err(unsupported(format!(
            "{PROFILE}: runtime config: the library must be the absolute path of libQnnGpu.so, listed in runtime_files"
        )));
    }
    if cfg.runtime_files.len() != 2 {
        return Err(unsupported(format!(
            "{PROFILE}: runtime config: runtime_files must hold exactly libQnnGpu.so and libQnnSystem.so"
        )));
    }
    let mut names = HashSet::new();
    for f in &cfg.runtime_files {
        let name = f.path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if !f.path.is_absolute() || !names.insert(name) {
            return Err(unsupported(format!(
                "{PROFILE}: runtime config: runtime files must be distinct absolute paths"
            )));
        }
        if name != "libQnnGpu.so" && name != "libQnnSystem.so" {
            return Err(unsupported(format!(
                "{PROFILE}: runtime config: {} is neither libQnnGpu.so nor libQnnSystem.so",
                f.path.display()
            )));
        }
    }
    // Every configured pin first, then the files: a config that pins other bytes is refused before any hashing.
    let mut pinned = Vec::with_capacity(cfg.runtime_files.len());
    for f in &cfg.runtime_files {
        let name = f.path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let (sha, len, build) = if name == GPU_LIBRARY.0 {
            (GPU_LIBRARY.1, GPU_LIBRARY.2, QNN_BUILD)
        } else {
            match SYSTEM_LIBRARIES.iter().find(|(_, s, _)| *s == f.sha256) {
                Some(&(build, sha, len)) => (sha, len, build),
                None => {
                    return Err(Error::new(
                        "integrity_failure",
                        format!(
                        "{PROFILE}: runtime config pins libQnnSystem.so at {}, not one of Cast's",
                        f.sha256
                    ),
                    ))
                }
            }
        };
        if f.sha256 != sha {
            return Err(Error::new(
                "integrity_failure",
                format!(
                    "{PROFILE}: runtime config pins {name} at {}, not QAIRT {build}'s",
                    f.sha256
                ),
            ));
        }
        pinned.push((f, name, sha, len, build));
    }
    let (mut qnn_gpu, mut qnn_system, mut system_build) = (None, None, None);
    for (f, name, sha, len, build) in pinned {
        let md = std::fs::symlink_metadata(&f.path).map_err(Error::io)?;
        if !md.is_file() || md.file_type().is_symlink() {
            return Err(Error::new(
                "integrity_failure",
                format!("{}: not a regular file", f.path.display()),
            ));
        }
        if file_sha(&f.path, len, check)?.as_deref() != Some(sha) {
            return Err(Error::new(
                "integrity_failure",
                format!("{}: not QAIRT {build}'s {name}", f.path.display()),
            ));
        }
        if name == GPU_LIBRARY.0 {
            qnn_gpu = Some(f.path.clone());
        } else {
            qnn_system = Some(f.path.clone());
            system_build = Some(build);
        }
    }
    match (qnn_gpu, qnn_system, system_build) {
        (Some(qnn_gpu), Some(qnn_system), Some(system_build)) => Ok(Runtime {
            qnn_gpu,
            qnn_system,
            system_build,
        }),
        _ => Err(unsupported(format!(
            "{PROFILE}: runtime config: runtime_files must hold exactly libQnnGpu.so and libQnnSystem.so"
        ))),
    }
}

/// The quick estimate's GPU probe (`crate::probe`): `qnn_gpu` and `qnn_system` must be regular files with the GPU
/// pack's pinned bytes, as `runtime` checks them from a profile; returns the System library's QAIRT build.
pub(crate) fn pinned_libraries(qnn_gpu: &Path, qnn_system: &Path) -> Result<&'static str, Error> {
    let regular = |p: &Path| -> Result<(), Error> {
        let md = std::fs::symlink_metadata(p).map_err(Error::io)?;
        if !p.is_absolute() || !md.is_file() {
            return Err(Error::new(
                "integrity_failure",
                format!("{}: not an absolute path to a regular file", p.display()),
            ));
        }
        Ok(())
    };
    regular(qnn_gpu)?;
    regular(qnn_system)?;
    if qnn_gpu.file_name() != Some(GPU_LIBRARY.0.as_ref()) {
        return Err(unsupported(format!(
            "{}: not libQnnGpu.so",
            qnn_gpu.display()
        )));
    }
    if file_sha(qnn_gpu, GPU_LIBRARY.2, &|| Ok(()))?.as_deref() != Some(GPU_LIBRARY.1) {
        return Err(Error::new(
            "integrity_failure",
            format!(
                "{}: not QAIRT {QNN_BUILD}'s libQnnGpu.so",
                qnn_gpu.display()
            ),
        ));
    }
    for &(build, sha, len) in &SYSTEM_LIBRARIES {
        if file_sha(qnn_system, len, &|| Ok(()))?.as_deref() == Some(sha) {
            return Ok(build);
        }
    }
    Err(Error::new(
        "integrity_failure",
        format!(
            "{}: not one of Cast's pinned libQnnSystem.so",
            qnn_system.display()
        ),
    ))
}

/// Where QNN keeps this path's built GPU kernels.
pub(crate) fn kernel_dir(store: &Path) -> PathBuf {
    store.join("cache").join(PROFILE).join("kernels")
}

/// Whether QNN has kept kernels in `dir` (its files are named `gpukernelcache.<op package>`).
fn kernels_kept(dir: &Path) -> bool {
    std::fs::read_dir(dir).is_ok_and(|entries| {
        entries.flatten().any(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|n| n.starts_with("gpukernelcache"))
        })
    })
}

/// The bucket's padded inputs for `ids`: the token ids then the pad id, and a key bias of 0 on tokens and the mask on
/// padding. `None` when an id does not fit int32.
fn padded(ids: &[i64], t: usize) -> Option<(Vec<i32>, Vec<f32>)> {
    let mut x = vec![PAD_ID; t];
    for (slot, &id) in x.iter_mut().zip(ids) {
        *slot = i32::try_from(id).ok()?;
    }
    let mut bias = vec![MASK; t];
    bias[..ids.len().min(t)].fill(0.0);
    Some((x, bias))
}

#[cfg(feature = "gpu")]
pub(crate) use warm::{Tally, Warm};

#[cfg(feature = "gpu")]
mod warm {
    use super::super::adreno::{Bridge, BridgeError, Config, Kind, Precision};
    use super::super::scenes::{Scene, NFACTS};
    use super::super::{
        encode, model_error, softmax, tokenizer::Tokenizer, Answers, MAX_TOKENS, THREADS,
    };
    use super::{
        kernel_dir, kernels_kept, model_refs, padded, runtime, BUCKETS, HIDDEN, QNN_BUILD,
    };
    use crate::{Error, ExecutionContext};
    use std::collections::HashMap;

    fn bridge_error(e: BridgeError) -> Error {
        match e.kind {
            Kind::Memory => Error {
                code: "resource_exhausted".into(),
                message: format!("GPU: {}", e.message),
                retryable: true,
            },
            Kind::Unsupported => Error::new("unsupported", format!("GPU: {}", e.message)),
            _ => Error::new("model_inference", format!("GPU: {e}")),
        }
    }

    /// The process-warm GPU path: QNN's GPU backend with the DLC's three graphs resident, `heads.onnx` and the
    /// tokenizer.
    pub(crate) struct Warm {
        bridge: Bridge,
        heads: ort::session::Session,
        pub(crate) tokenizer: Tokenizer,
        /// The load's milliseconds, and the first one's when the kernels were built and kept by it; reported once.
        loads: Option<(f64, Option<f64>)>,
        pub(crate) tier: String,
        pub(crate) system_build: &'static str,
    }

    /// One call's GPU work, for its observation.
    #[derive(Default)]
    pub(crate) struct Tally {
        pub scenes: [usize; 3],
        pub gpu_ms: f64,
        pub loads: Option<(f64, Option<f64>)>,
    }

    impl Warm {
        /// The runtime config and the two libraries; QNN, which must be the pinned build; the DLC's graphs; then the
        /// heads and the tokenizer. Every asset is hashed once per process.
        pub(crate) fn load(ctx: &ExecutionContext) -> Result<Self, Error> {
            let rt = runtime(ctx.root(), &|| ctx.check())?;
            let refs = model_refs();
            let path = |i: usize| ctx.verified_model_path(&refs[i]);
            let (heads_path, tok_path, dlc) = (path(0)?, path(1)?, path(2)?);
            let kernels = kernel_dir(ctx.root());
            std::fs::create_dir_all(&kernels).map_err(Error::io)?;
            let mut bridge = Bridge::open(&Config {
                qnn_gpu: &rt.qnn_gpu,
                qnn_system: &rt.qnn_system,
                kernel_dir: Some(&kernels),
            })
            .map_err(bridge_error)?;
            let build = bridge.build_id();
            if !build.starts_with(&format!("v{QNN_BUILD}")) {
                return Err(Error::new(
                    "integrity_failure",
                    format!("GPU: QNN reports build {build}, not {QNN_BUILD}"),
                ));
            }
            ctx.check()?;
            let first = if kernels_kept(&kernels) {
                None
            } else {
                // Built here; QNN keeps them when the graphs are freed, so free them once and load again from them.
                let ms = bridge
                    .load(&dlc, &BUCKETS, HIDDEN, Precision::Fp16)
                    .map_err(bridge_error)?;
                bridge.unload();
                ctx.check()?;
                Some(ms)
            };
            let ms = bridge
                .load(&dlc, &BUCKETS, HIDDEN, Precision::Fp16)
                .map_err(bridge_error)?;
            let tok_bytes = std::fs::read(tok_path).map_err(Error::io)?;
            let tokenizer = Tokenizer::from_json(&tok_bytes).map_err(model_error)?;
            super::super::runtime()?;
            let heads = ort::session::Session::builder()
                .map_err(model_error)?
                .with_auto_device(ort::session::builder::AutoDevicePolicy::PreferCPU)
                .map_err(model_error)?
                .with_optimization_level(ort::session::builder::GraphOptimizationLevel::All)
                .map_err(model_error)?
                .with_intra_threads(THREADS)
                .map_err(model_error)?
                .with_inter_threads(1)
                .map_err(model_error)?
                .commit_from_file(&heads_path)
                .map_err(model_error)?;
            let tier = bridge.adreno_tier();
            Ok(Warm {
                bridge,
                heads,
                tokenizer,
                loads: Some((ms, first)),
                tier,
                system_build: rt.system_build,
            })
        }

        /// Each scene's best roster name and probability per kept span, in the order given.
        pub(crate) fn score(
            &mut self,
            ctx: &ExecutionContext,
            scenes: &[&Scene],
            tally: &mut Tally,
        ) -> Result<Vec<Answers>, Error> {
            use ort::value::Tensor;
            tally.loads = self.loads.take();
            let mut out = vec![HashMap::new(); scenes.len()];
            for (i, scene) in scenes.iter().enumerate() {
                ctx.check()?;
                let x = encode::encode(scene, &self.tokenizer, MAX_TOKENS).map_err(model_error)?;
                if x.spans == 0 || x.names == 0 {
                    continue;
                }
                let (n, s, r) = (x.tokens, x.spans, x.names);
                let t = self
                    .bridge
                    .bucket_for(n)
                    .ok_or_else(|| model_error(format!("GPU: {n} tokens, more than any bucket")))?;
                let (ids, bias) =
                    padded(&x.ids, t).ok_or_else(|| model_error("GPU: a token id beyond int32"))?;
                let mut h = vec![0f32; t * HIDDEN];
                tally.gpu_ms += self
                    .bridge
                    .execute(t, &ids, &bias, &mut h, HIDDEN)
                    .map_err(bridge_error)?;
                tally.scenes[BUCKETS.iter().position(|&b| b == t).unwrap_or(2)] += 1;
                h.truncate(n * HIDDEN);
                if let Some(k) = h.iter().position(|v| !v.is_finite()) {
                    // fp16 overflowed in the residual stream: the scene's answers would be meaningless.
                    return Err(Error::new(
                        "invalid_model_output",
                        format!(
                            "GPU: a non-finite hidden state at token {} of {n} (fp16 range exceeded)",
                            k / HIDDEN
                        ),
                    ));
                }
                let inputs = ort::inputs![
                    "hidden" => Tensor::from_array(([n, HIDDEN], h)).map_err(model_error)?,
                    "span_pool" => Tensor::from_array(([s, n], x.span_pool)).map_err(model_error)?,
                    "para_pool" => Tensor::from_array(([s, n], x.para_pool)).map_err(model_error)?,
                    "name_pool" => Tensor::from_array(([r, n], x.name_pool)).map_err(model_error)?,
                    "mention_pool" => Tensor::from_array(([r, n], x.mention_pool)).map_err(model_error)?,
                    "facts" => Tensor::from_array(([s, r, NFACTS], x.facts)).map_err(model_error)?,
                    "has_mention" => Tensor::from_array(([s, r, 1usize], x.has_mention)).map_err(model_error)?,
                ];
                let outputs = self.heads.run(inputs).map_err(model_error)?;
                let (shape, logits) = outputs["logits"]
                    .try_extract_tensor::<f32>()
                    .map_err(model_error)?;
                if shape.len() != 2 || shape[0] as usize != s || shape[1] as usize != r + 1 {
                    return Err(Error::new(
                        "invalid_model_output",
                        format!("logits shape {shape:?}, expected [{s}, {}]", r + 1),
                    ));
                }
                for (row, &j) in x.kept.iter().enumerate() {
                    out[i].insert(j, softmax(&logits[row * (r + 1)..(row + 1) * (r + 1)]));
                }
            }
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_config(dir: &Path, version: &str, files: &[(PathBuf, String)], library: &Path) {
        let files: Vec<serde_json::Value> = files
            .iter()
            .map(|(p, s)| serde_json::json!({"path": p, "sha256": s}))
            .collect();
        std::fs::create_dir_all(dir.join("profiles")).unwrap();
        std::fs::write(
            dir.join("profiles").join(format!("{PROFILE}.json")),
            serde_json::json!({"runtime_version": version, "library": library, "runtime_files": files}).to_string(),
        )
        .unwrap();
    }

    /// Files of the pinned lengths that are not QAIRT's (zeros), so only a failing hash check can be tested here.
    fn libs(dir: &Path, system: usize) -> (PathBuf, PathBuf) {
        let lib = dir.join("lib");
        std::fs::create_dir_all(&lib).unwrap();
        let gpu = lib.join("libQnnGpu.so");
        let sys = lib.join("libQnnSystem.so");
        std::fs::write(&gpu, vec![0u8; GPU_LIBRARY.2 as usize]).unwrap();
        std::fs::write(&sys, vec![0u8; SYSTEM_LIBRARIES[system].2 as usize]).unwrap();
        (gpu, sys)
    }

    fn code(r: Result<Runtime, Error>) -> String {
        r.unwrap_err().code
    }

    #[test]
    fn three_assets_sharing_the_heads_and_tokenizer() {
        let refs = model_refs();
        assert_eq!(refs.len(), 3);
        assert_eq!(refs[0], super::super::npu::model_refs()[0]);
        assert_eq!(refs[1], super::super::model_refs()[1]);
        assert_eq!(refs.iter().map(|r| r.byte_length).sum::<u64>(), 325_311_928);
    }

    #[test]
    fn the_manifest_states_the_code_pins() {
        let m: serde_json::Value =
            serde_json::from_str(include_str!("../../models/en-speaker-ranker-v2.json")).unwrap();
        let gpu = &m["paths"]["gpu"];
        assert_eq!(gpu["profile_id"], PROFILE);
        assert_eq!(gpu["threshold"], THRESHOLD);
        let assets: Vec<ArtifactRef> = gpu["model_assets"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| {
                let mut a = a.clone();
                a.as_object_mut().unwrap().remove("name");
                serde_json::from_value(a).unwrap()
            })
            .collect();
        assert_eq!(assets, model_refs());
        let libs: Vec<(String, String, u64)> = gpu["runtime"]["libraries"]
            .as_array()
            .unwrap()
            .iter()
            .map(|l| {
                (
                    l["name"].as_str().unwrap().into(),
                    l["sha256"].as_str().unwrap().into(),
                    l["byte_length"].as_u64().unwrap(),
                )
            })
            .collect();
        let mut pinned = vec![(
            GPU_LIBRARY.0.to_string(),
            GPU_LIBRARY.1.to_string(),
            GPU_LIBRARY.2,
        )];
        pinned.extend(
            SYSTEM_LIBRARIES
                .iter()
                .map(|(_, s, b)| ("libQnnSystem.so".to_string(), (*s).to_string(), *b)),
        );
        assert_eq!(libs, pinned);
    }

    #[test]
    fn runtime_config_is_required_and_checked() {
        let dir = tempfile::tempdir().unwrap();
        let ok = || Ok(());
        assert_eq!(code(runtime(dir.path(), &ok)), "unsupported");
        let (gpu, sys) = libs(dir.path(), 0);
        let both =
            |g: &str, s: &str| vec![(gpu.clone(), g.to_string()), (sys.clone(), s.to_string())];
        // Another QAIRT version: unsupported.
        write_config(
            dir.path(),
            "2.44.0.260225",
            &both(GPU_LIBRARY.1, SYSTEM_LIBRARIES[0].1),
            &gpu,
        );
        assert_eq!(code(runtime(dir.path(), &ok)), "unsupported");
        // The GPU library's pin differs from Cast's: integrity_failure.
        write_config(
            dir.path(),
            QNN_BUILD,
            &both(&"0".repeat(64), SYSTEM_LIBRARIES[0].1),
            &gpu,
        );
        assert_eq!(code(runtime(dir.path(), &ok)), "integrity_failure");
        // A System library Cast does not pin: integrity_failure.
        write_config(
            dir.path(),
            QNN_BUILD,
            &both(GPU_LIBRARY.1, &"1".repeat(64)),
            &gpu,
        );
        assert_eq!(code(runtime(dir.path(), &ok)), "integrity_failure");
        // Cast's pins, but files that are not QAIRT's: integrity_failure, from the hash.
        write_config(
            dir.path(),
            QNN_BUILD,
            &both(GPU_LIBRARY.1, SYSTEM_LIBRARIES[0].1),
            &gpu,
        );
        let err = runtime(dir.path(), &ok).unwrap_err();
        assert_eq!(err.code, "integrity_failure");
        assert!(err.message.contains("not QAIRT"), "{}", err.message);
        // The NPU path's System library (QAIRT 2.44) is not one of this path's: integrity_failure.
        write_config(
            dir.path(),
            QNN_BUILD,
            &both(
                GPU_LIBRARY.1,
                "7e69258e1278cc9b2bb62dbc6e2a52c227a100d6505a13fd6324a87993d0bba8",
            ),
            &gpu,
        );
        let err = runtime(dir.path(), &ok).unwrap_err();
        assert_eq!(err.code, "integrity_failure");
        assert!(err.message.contains("not one of Cast's"), "{}", err.message);
        // The library must be libQnnGpu.so: unsupported.
        write_config(
            dir.path(),
            QNN_BUILD,
            &both(GPU_LIBRARY.1, SYSTEM_LIBRARIES[0].1),
            &sys,
        );
        assert_eq!(code(runtime(dir.path(), &ok)), "unsupported");
        // Only one file, or an unknown one: unsupported.
        write_config(
            dir.path(),
            QNN_BUILD,
            &[(gpu.clone(), GPU_LIBRARY.1.into())],
            &gpu,
        );
        assert_eq!(code(runtime(dir.path(), &ok)), "unsupported");
        let foo = dir.path().join("lib/libfoo.so");
        write_config(
            dir.path(),
            QNN_BUILD,
            &[(gpu.clone(), GPU_LIBRARY.1.into()), (foo, "0".repeat(64))],
            &gpu,
        );
        assert_eq!(code(runtime(dir.path(), &ok)), "unsupported");
        // Cancellation reaches the hashing.
        write_config(
            dir.path(),
            QNN_BUILD,
            &both(GPU_LIBRARY.1, SYSTEM_LIBRARIES[0].1),
            &gpu,
        );
        let cancelled = || Err(Error::new("cancelled", "cancelled"));
        assert_eq!(code(runtime(dir.path(), &cancelled)), "cancelled");
        // A malformed config: unsupported.
        std::fs::write(
            dir.path().join("profiles").join(format!("{PROFILE}.json")),
            b"{}",
        )
        .unwrap();
        assert_eq!(code(runtime(dir.path(), &ok)), "unsupported");
    }

    #[test]
    fn inputs_are_padded_to_the_bucket() {
        let (ids, bias) = padded(&[5, 6, 7], 8).unwrap();
        assert_eq!(ids, vec![5, 6, 7, PAD_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID]);
        assert_eq!(bias, vec![0.0, 0.0, 0.0, MASK, MASK, MASK, MASK, MASK]);
        assert!(padded(&[i64::from(i32::MAX) + 1], 4).is_none());
    }

    #[test]
    fn kept_kernels_are_found_by_name() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!kernels_kept(dir.path()));
        assert!(!kernels_kept(&dir.path().join("missing")));
        std::fs::write(dir.path().join("other"), b"x").unwrap();
        assert!(!kernels_kept(dir.path()));
        std::fs::write(dir.path().join("gpukernelcache.qti.aisw"), b"x").unwrap();
        assert!(kernels_kept(dir.path()));
        assert_eq!(
            kernel_dir(Path::new("/s")),
            Path::new("/s/cache/en-speaker-ranker-v2-gpu/kernels")
        );
    }
}
