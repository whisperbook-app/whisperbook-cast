//! `en-speaker-ranker-v1-htp`: the same ranker, rules first, with the model's encoder on the Hexagon v73 HTP (the C
//! core in `htp/bridge.c`, Cargo feature `htp`) and its heads (`heads.onnx`) on ONNX Runtime. It is
//! whisperbook-speaker-model's phase-2 fix 1: W8A16 branch graphs in three buckets (1,024, 1,536 and 2,048 tokens),
//! the residual stream in fp32 on the CPU. Its answers differ from the CPU path's on about 1% of lines, so it has its
//! own profile and its own threshold, 0.974, set on The Age of Innocence for that build.
//!
//! The profile is listed on every build. Without the `htp` feature it is `unsupported`; Cast never falls back to the
//! CPU path on its own, the host chooses the path.
//!
//! **The runtime** is four libraries, which the host ships and names in `<store>/profiles/en-speaker-ranker-v1-htp.json`,
//! in the shape Voice reads (`runtime_version`, `library`, `runtime_files[{path, sha256}]`): QAIRT 2.44.0.260225's HTP
//! backend, stub and skel, because the context binaries run only on that exact runtime, and QAIRT 2.52.0.261104's
//! `libQnnSystem.so`, which only reads the binaries' graph descriptions and is the one the GPU path needs, so that a
//! host ships a single System library (it gave 2.44's logits on the phone). Cast checks each against its own pin, then
//! QNN's build id and the HTP architecture, and that `ADSP_LIBRARY_PATH` lists the folder of the DSP-side library
//! (`libQnnHtpV73Skel.so`), which the DSP loads through it.
//!
//! **Memory:** the HTP does not hold the three buckets at once (QNN refuses with its out-of-memory error), so the
//! resident set is {1,024, 1,536} or {2,048}. Within a call the scenes run grouped, the 2,048 ones last; the set is
//! swapped back lazily, when a later scene needs it. The burst power vote is held only during a call.

// Without the bridge, the runtime checks are compiled and unit-tested but have no caller.
#![cfg_attr(not(feature = "htp"), allow(dead_code))]

use crate::{ArtifactRef, Error};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::io::Read;
use std::path::{Path, PathBuf};

pub const PROFILE: &str = "en-speaker-ranker-v1-htp";
/// This path's threshold, set on The Age of Innocence for fix 1's phone build; never the CPU path's 0.977.
pub const THRESHOLD: f64 = 0.974;
/// The QAIRT runtime the context binaries were built for and run on.
pub const QNN_BUILD: &str = "2.44.0.260225";
/// The HTP architecture the context binaries were built for.
pub const HTP_ARCH: i32 = 73;

/// The NPU pack: whisperbook-speaker-model's `runs/v3/htp/branches/` (heads and CPU weights) and fix 1's context
/// binaries, with Ettin's tokenizer shared with the CPU path. In this order.
const ASSETS: [(&str, &str, &str, u64); 11] = [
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
        "manifest.txt",
        "a727af52b1d3405d5c86bb9edbc6e25ec2e6c368f6908e6b3d71d13283e8c2e3",
        "text/plain",
        257,
    ),
    (
        "emb.f32",
        "2a3da5b03931c97120fe331c0d027f860a35a5a8538e3dc7b10d927931d96a20",
        "application/octet-stream",
        154_730_496,
    ),
    (
        "norms.f32",
        "41d04d22d3c57cc246caa50bacefcef85c5d6867757531b5b2a5e68dd1084704",
        "application/octet-stream",
        138_240,
    ),
    (
        "branches_T1024.bin",
        "3bc9fbe80b7d90e6b2a93deb7104e0ae523042179617a7579c4cf5c0bf47d8f7",
        "application/octet-stream",
        127_102_976,
    ),
    (
        "branches_T1536.bin",
        "984a3b3016ed5df62ce36f879f87553b0086ec736e4a064884230ef4a699bcdc",
        "application/octet-stream",
        147_107_840,
    ),
    (
        "branches_T2048_p0.bin",
        "1bb56258f409f541e04cfe68cd8b266e2ec00ac081a3d180131255f6ca3fc5d4",
        "application/octet-stream",
        34_373_632,
    ),
    (
        "branches_T2048_p1.bin",
        "796af37f695cc4bdf80cbe260c5a92b8c80808b7989bc2c86bc5920f5e697de9",
        "application/octet-stream",
        41_271_296,
    ),
    (
        "branches_T2048_p2.bin",
        "f77f2fc2fca131b5b6fed1a17262e0df7ba00aa6e4eaa243d7c6e2a36773a7f9",
        "application/octet-stream",
        34_476_032,
    ),
    (
        "branches_T2048_p3.bin",
        "baafbff528126e7593ed35ecdcedacef98dfecb95808d9b48b5b292d1351489e",
        "application/octet-stream",
        41_197_568,
    ),
];

/// The QAIRT build of the System library, which differs from the HTP libraries' (see the module's header).
pub const SYSTEM_BUILD: &str = "2.52.0.261104";

/// The QAIRT build a pinned library comes from.
fn build_of(name: &str) -> &'static str {
    if name == "libQnnSystem.so" {
        SYSTEM_BUILD
    } else {
        QNN_BUILD
    }
}

/// The runtime libraries for Android arm64 and the v73 HTP: name, SHA-256, bytes. QAIRT 2.44.0.260225's, but for
/// 2.52.0.261104's `libQnnSystem.so`.
const LIBRARIES: [(&str, &str, u64); 4] = [
    (
        "libQnnHtp.so",
        "090e993822564851eab1405aff171643b21e644e3f696c95c96f2732aaed813a",
        2_778_176,
    ),
    (
        "libQnnSystem.so",
        "a727710c45e3c8d92e555475c2476a7d68c5470a06103a2a32971632c2b88dff",
        4_225_544,
    ),
    (
        "libQnnHtpV73Stub.so",
        "ef0d0cbbdd423a81c19fb0f60d1451b602bcd60c08b3564f1c82e632fb59f157",
        679_168,
    ),
    (
        "libQnnHtpV73Skel.so",
        "11c76e1d9bcc8a3168e47f73e48baba0da8e1ca03b7c429e4a5777eab5d20c5a",
        10_761_464,
    ),
];

pub fn model_refs() -> Vec<ArtifactRef> {
    ASSETS
        .iter()
        .map(|(_, sha, media, bytes)| ArtifactRef {
            schema_id: "whisperbook.model_asset".into(),
            schema_version: 1,
            sha256: (*sha).into(),
            media_type: (*media).into(),
            byte_length: *bytes,
        })
        .collect()
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RuntimeFile {
    pub(super) path: PathBuf,
    pub(super) sha256: String,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RuntimeConfig {
    pub(super) runtime_version: String,
    pub(super) library: PathBuf,
    pub(super) runtime_files: Vec<RuntimeFile>,
}

/// The QAIRT libraries the host configured, each checked against its pin.
#[derive(Debug)]
pub(crate) struct Runtime {
    pub qnn_htp: PathBuf,
    pub qnn_system: PathBuf,
}

pub(super) fn unsupported(message: impl Into<String>) -> Error {
    Error::new("unsupported", message)
}

/// SHA-256 of a regular file of `bytes` bytes; `None` when its length differs.
pub(super) fn file_sha(
    path: &Path,
    bytes: u64,
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<Option<String>, Error> {
    let mut file = std::fs::File::open(path).map_err(Error::io)?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0u8; 256 * 1024];
    let mut total = 0u64;
    loop {
        check()?;
        let n = file.read(&mut buffer).map_err(Error::io)?;
        if n == 0 {
            break;
        }
        total += n as u64;
        if total > bytes {
            return Ok(None);
        }
        hash.update(&buffer[..n]);
    }
    Ok((total == bytes).then(|| format!("{:x}", hash.finalize())))
}

/// Reads `<store>/profiles/en-speaker-ranker-v1-htp.json` and checks the runtime it names: the four pinned libraries
/// (`runtime_version` 2.44.0.260225, the HTP's), absolute paths, regular files, each hashed against Cast's pin; and `adsp`, the process's
/// `ADSP_LIBRARY_PATH`, must list the folder of the DSP-side library.
pub(crate) fn runtime(
    store: &Path,
    adsp: Option<&str>,
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<Runtime, Error> {
    let file = store.join("profiles").join(format!("{PROFILE}.json"));
    let bytes = match std::fs::read(&file) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(unsupported(format!(
                "{PROFILE}: the NPU runtime is not configured; the host writes profiles/{PROFILE}.json naming its four QAIRT libraries"
            )))
        }
        Err(e) => return Err(Error::io(e)),
    };
    let cfg: RuntimeConfig = serde_json::from_slice(&bytes)
        .map_err(|e| unsupported(format!("{PROFILE}: runtime config: {e}")))?;
    if cfg.runtime_version != QNN_BUILD {
        return Err(unsupported(format!(
            "{PROFILE}: runtime {} configured; the context binaries run on QAIRT {QNN_BUILD} only",
            cfg.runtime_version
        )));
    }
    if !cfg.library.is_absolute() || !cfg.runtime_files.iter().any(|f| f.path == cfg.library) {
        return Err(unsupported(format!(
            "{PROFILE}: runtime config: the library must be an absolute path listed in runtime_files"
        )));
    }
    let mut names = HashSet::new();
    let (mut qnn_htp, mut qnn_system, mut skel) = (None, None, None);
    for f in &cfg.runtime_files {
        let name = f.path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let Some(&(_, sha, len)) = LIBRARIES.iter().find(|(n, _, _)| *n == name) else {
            return Err(unsupported(format!(
                "{PROFILE}: runtime config: {} is not one of the four QAIRT libraries",
                f.path.display()
            )));
        };
        if !f.path.is_absolute() || !names.insert(name) {
            return Err(unsupported(format!(
                "{PROFILE}: runtime config: runtime files must be distinct absolute paths"
            )));
        }
        if f.sha256 != sha {
            return Err(Error::new(
                "integrity_failure",
                format!(
                    "{PROFILE}: runtime config pins {name} at {}, not QAIRT {}'s",
                    f.sha256,
                    build_of(name)
                ),
            ));
        }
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
                format!(
                    "{}: not QAIRT {}'s {name}",
                    f.path.display(),
                    build_of(name)
                ),
            ));
        }
        match name {
            "libQnnHtp.so" => qnn_htp = Some(f.path.clone()),
            "libQnnSystem.so" => qnn_system = Some(f.path.clone()),
            "libQnnHtpV73Skel.so" => skel = Some(f.path.clone()),
            _ => {}
        }
    }
    if names.len() != LIBRARIES.len() || cfg.library.file_name() != Some("libQnnHtp.so".as_ref()) {
        return Err(unsupported(format!(
            "{PROFILE}: runtime config: runtime_files must hold exactly the four QAIRT libraries, with libQnnHtp.so as the library"
        )));
    }
    let folder = skel
        .as_deref()
        .and_then(Path::parent)
        .unwrap_or(Path::new(""));
    if !adsp_lists(adsp, folder) {
        return Err(unsupported(format!(
            "{PROFILE}: ADSP_LIBRARY_PATH does not list {}, where the DSP finds libQnnHtpV73Skel.so",
            folder.display()
        )));
    }
    Ok(Runtime {
        qnn_htp: qnn_htp.unwrap_or_default(),
        qnn_system: qnn_system.unwrap_or_default(),
    })
}

/// Whether `ADSP_LIBRARY_PATH` (`;`-separated) lists `folder`.
fn adsp_lists(adsp: Option<&str>, folder: &Path) -> bool {
    adsp.unwrap_or("")
        .split(';')
        .any(|p| !p.is_empty() && Path::new(p) == folder)
}

#[cfg(feature = "htp")]
pub(crate) use warm::{Tally, Warm};

#[cfg(feature = "htp")]
mod warm {
    use super::super::htp::{Bridge, BridgeError, Config, Kind};
    use super::super::scenes::{Scene, NFACTS};
    use super::super::{
        best_name, encode, model_error, tokenizer::Tokenizer, Answers, MAX_TOKENS, THREADS,
    };
    use super::{model_refs, runtime, HTP_ARCH, QNN_BUILD};
    use crate::{Error, ExecutionContext};
    use std::collections::HashMap;
    use std::path::PathBuf;

    fn bridge_error(e: BridgeError) -> Error {
        match e.kind {
            Kind::Memory => Error {
                code: "resource_exhausted".into(),
                message: format!("NPU: {}", e.message),
                retryable: true,
            },
            Kind::Unsupported => Error::new("unsupported", format!("NPU: {}", e.message)),
            _ => Error::new("model_inference", format!("NPU: {e}")),
        }
    }

    /// The buckets the HTP holds together with `t`.
    fn set_of(t: usize) -> &'static [usize] {
        if t < 2048 {
            &[1024, 1536]
        } else {
            &[2048]
        }
    }

    /// The process-warm NPU path: QNN's backend and device with the CPU weights mapped, one resident bucket set,
    /// `heads.onnx` and the tokenizer.
    pub(crate) struct Warm {
        bridge: Bridge,
        heads: ort::session::Session,
        pub(crate) tokenizer: Tokenizer,
        parts: HashMap<usize, Vec<PathBuf>>,
    }

    /// One call's NPU work, for its observation.
    #[derive(Default)]
    pub(crate) struct Tally {
        pub scenes: [usize; 3],
        pub loads: usize,
    }

    impl Warm {
        /// The runtime config and the four libraries; the CPU weights; QNN, which must be the pinned build on a v73
        /// HTP; then the heads, the tokenizer and the context binaries. Every asset is hashed once per process.
        pub(crate) fn load(ctx: &ExecutionContext) -> Result<Self, Error> {
            let rt = runtime(
                ctx.root(),
                std::env::var("ADSP_LIBRARY_PATH").ok().as_deref(),
                &|| ctx.check(),
            )?;
            let refs = model_refs();
            let path = |i: usize| ctx.verified_model_path(&refs[i]);
            let (manifest, emb, norms) = (path(2)?, path(3)?, path(4)?);
            let bridge = Bridge::open(&Config {
                qnn_htp: &rt.qnn_htp,
                qnn_system: &rt.qnn_system,
                manifest: &manifest,
                emb: &emb,
                norms: &norms,
                shared_spill: true,
            })
            .map_err(bridge_error)?;
            if bridge.arch() != HTP_ARCH {
                return Err(Error::new(
                    "unsupported",
                    format!(
                        "NPU: this device's HTP is v{}, the context binaries are for v{HTP_ARCH}",
                        bridge.arch()
                    ),
                ));
            }
            let build = bridge.build_id();
            if !build.starts_with(&format!("v{QNN_BUILD}")) {
                return Err(Error::new(
                    "integrity_failure",
                    format!("NPU: QNN reports build {build}, not {QNN_BUILD}"),
                ));
            }
            let heads_path = path(0)?;
            let tok_bytes = std::fs::read(path(1)?).map_err(Error::io)?;
            let tokenizer = Tokenizer::from_json(&tok_bytes).map_err(model_error)?;
            let mut parts = HashMap::new();
            parts.insert(1024, vec![path(5)?]);
            parts.insert(1536, vec![path(6)?]);
            parts.insert(2048, (7..11).map(path).collect::<Result<Vec<_>, _>>()?);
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
            Ok(Warm {
                bridge,
                heads,
                tokenizer,
                parts,
            })
        }

        fn make_resident(&mut self, t: usize, tally: &mut Tally) -> Result<(), Error> {
            if self.bridge.resident(t) {
                return Ok(());
            }
            self.bridge.unload();
            for &b in set_of(t) {
                let parts: Vec<&std::path::Path> =
                    self.parts[&b].iter().map(PathBuf::as_path).collect();
                self.bridge.stage(b, &parts).map_err(bridge_error)?;
            }
            self.bridge.create().map_err(bridge_error)?;
            tally.loads += 1;
            Ok(())
        }

        /// Each scene's best roster name and probability per kept span, in the order given. Scenes run grouped by
        /// bucket set, the 2,048 ones last; the burst vote is held while they run.
        pub(crate) fn score(
            &mut self,
            ctx: &ExecutionContext,
            scenes: &[&Scene],
            tally: &mut Tally,
        ) -> Result<Vec<Answers>, Error> {
            let mut out = vec![HashMap::new(); scenes.len()];
            let mut work = Vec::new();
            for (i, scene) in scenes.iter().enumerate() {
                let x = encode::encode(scene, &self.tokenizer, MAX_TOKENS).map_err(model_error)?;
                if x.spans == 0 || x.names == 0 {
                    continue;
                }
                let t = self.bridge.bucket_for(x.tokens).ok_or_else(|| {
                    model_error(format!("NPU: {} tokens, more than any bucket", x.tokens))
                })?;
                work.push((i, t, x));
            }
            if work.is_empty() {
                return Ok(out);
            }
            work.sort_by_key(|(i, t, _)| (*t >= 2048, *i));
            self.bridge.vote(true).map_err(bridge_error)?;
            let result = self.run(ctx, work, &mut out, tally);
            let _ = self.bridge.vote(false); // best effort: the results stand either way
            result.map(|()| out)
        }

        fn run(
            &mut self,
            ctx: &ExecutionContext,
            work: Vec<(usize, usize, encode::Inputs)>,
            out: &mut [Answers],
            tally: &mut Tally,
        ) -> Result<(), Error> {
            use ort::value::Tensor;
            let d = self.bridge.hidden();
            for (i, t, x) in work {
                ctx.check()?;
                self.make_resident(t, tally)?;
                tally.scenes[match t {
                    1024 => 0,
                    1536 => 1,
                    _ => 2,
                }] += 1;
                let (n, s, r) = (x.tokens, x.spans, x.names);
                let mut h = vec![0f32; n * d];
                self.bridge.encode(&x.ids, &mut h).map_err(bridge_error)?;
                let inputs = ort::inputs![
                    "hidden" => Tensor::from_array(([n, d], h)).map_err(model_error)?,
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
                    out[i].insert(j, best_name(&logits[row * (r + 1)..(row + 1) * (r + 1)], r));
                }
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Files of the pinned lengths that are not QAIRT's (zeros), so only a failing hash check can be tested here.
    fn lib_dir(dir: &Path) -> PathBuf {
        let libs = dir.join("lib");
        std::fs::create_dir_all(&libs).unwrap();
        for (name, _, len) in LIBRARIES {
            std::fs::write(libs.join(name), vec![0u8; len as usize]).unwrap();
        }
        libs
    }

    fn config(dir: &Path, libs: &Path, version: &str, sha_of: impl Fn(&str) -> String) {
        let files: Vec<serde_json::Value> = LIBRARIES
            .iter()
            .map(|(n, _, _)| serde_json::json!({"path": libs.join(n), "sha256": sha_of(n)}))
            .collect();
        std::fs::create_dir_all(dir.join("profiles")).unwrap();
        std::fs::write(
            dir.join("profiles").join(format!("{PROFILE}.json")),
            serde_json::json!({"runtime_version": version, "library": libs.join("libQnnHtp.so"), "runtime_files": files})
                .to_string(),
        )
        .unwrap();
    }

    fn pin(name: &str) -> String {
        LIBRARIES
            .iter()
            .find(|(n, _, _)| *n == name)
            .unwrap()
            .1
            .into()
    }

    fn code(r: Result<Runtime, Error>) -> String {
        r.unwrap_err().code
    }

    #[test]
    fn eleven_assets_with_the_shared_tokenizer() {
        let refs = model_refs();
        assert_eq!(refs.len(), 11);
        assert_eq!(refs[1], super::super::model_refs()[1]);
        // The NPU pack as designed: 589,121,017 bytes with the tokenizer.
        assert_eq!(refs.iter().map(|r| r.byte_length).sum::<u64>(), 589_121_017);
        assert_ne!(THRESHOLD, super::super::THRESHOLD);
    }

    #[test]
    fn the_manifest_states_the_code_pins() {
        let m: serde_json::Value =
            serde_json::from_str(include_str!("../../models/en-speaker-ranker-v1.json")).unwrap();
        let cpu: Vec<ArtifactRef> =
            serde_json::from_value(m["profile"]["model_assets"].clone()).unwrap();
        assert_eq!(cpu, super::super::model_refs());
        let htp = &m["paths"]["htp"];
        assert_eq!(htp["profile_id"], PROFILE);
        assert_eq!(htp["threshold"], THRESHOLD);
        let assets: Vec<ArtifactRef> = htp["model_assets"]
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
        let libs: Vec<(String, String, u64)> = htp["runtime"]["libraries"]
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
        let pinned: Vec<(String, String, u64)> = LIBRARIES
            .iter()
            .map(|(n, s, b)| ((*n).into(), (*s).into(), *b))
            .collect();
        assert_eq!(libs, pinned);
    }

    #[test]
    fn runtime_config_is_required_and_checked() {
        let dir = tempfile::tempdir().unwrap();
        let ok = || Ok(());
        // No config: unsupported.
        assert_eq!(code(runtime(dir.path(), None, &ok)), "unsupported");
        let libs = lib_dir(dir.path());
        // Another QAIRT version: unsupported.
        config(dir.path(), &libs, "2.52.0.261104", pin);
        assert_eq!(code(runtime(dir.path(), None, &ok)), "unsupported");
        // The config's own pin differs from Cast's: integrity_failure.
        config(dir.path(), &libs, QNN_BUILD, |_| "0".repeat(64));
        assert_eq!(code(runtime(dir.path(), None, &ok)), "integrity_failure");
        // Cast's pins, but files that are not QAIRT's: integrity_failure, from the hash.
        config(dir.path(), &libs, QNN_BUILD, pin);
        let err = runtime(dir.path(), Some(libs.to_str().unwrap()), &ok).unwrap_err();
        assert_eq!(err.code, "integrity_failure");
        assert!(err.message.contains("not QAIRT"), "{}", err.message);
        // A malformed config: unsupported.
        std::fs::write(
            dir.path().join("profiles").join(format!("{PROFILE}.json")),
            b"{}",
        )
        .unwrap();
        assert_eq!(code(runtime(dir.path(), None, &ok)), "unsupported");
    }

    #[test]
    fn runtime_files_must_be_the_four_libraries() {
        let dir = tempfile::tempdir().unwrap();
        let libs = lib_dir(dir.path());
        let ok = || Ok(());
        let write = |files: serde_json::Value, library: PathBuf| {
            std::fs::create_dir_all(dir.path().join("profiles")).unwrap();
            std::fs::write(
                dir.path().join("profiles").join(format!("{PROFILE}.json")),
                serde_json::json!({"runtime_version": QNN_BUILD, "library": library, "runtime_files": files}).to_string(),
            )
            .unwrap();
        };
        // An unknown library: unsupported.
        write(
            serde_json::json!([{"path": libs.join("libfoo.so"), "sha256": "0".repeat(64)}]),
            libs.join("libfoo.so"),
        );
        assert_eq!(code(runtime(dir.path(), None, &ok)), "unsupported");
        // A relative library path: unsupported.
        write(
            serde_json::json!([{"path": "libQnnHtp.so", "sha256": pin("libQnnHtp.so")}]),
            PathBuf::from("libQnnHtp.so"),
        );
        assert_eq!(code(runtime(dir.path(), None, &ok)), "unsupported");
        // Cancellation reaches the hashing.
        config(dir.path(), &libs, QNN_BUILD, pin);
        let cancelled = || Err(Error::new("cancelled", "cancelled"));
        assert_eq!(code(runtime(dir.path(), None, &cancelled)), "cancelled");
    }

    #[test]
    fn one_system_library_for_both_qnn_paths() {
        assert_eq!(
            (pin("libQnnSystem.so"), SYSTEM_BUILD),
            (
                super::super::gpu::SYSTEM_LIBRARIES[0].1.to_string(),
                super::super::gpu::SYSTEM_LIBRARIES[0].0
            )
        );
        assert_eq!(build_of("libQnnHtp.so"), QNN_BUILD);
    }

    #[test]
    fn adsp_library_path_must_list_the_skel_folder() {
        let folder = Path::new("/data/app/lib/arm64");
        assert!(adsp_lists(
            Some("/data/app/lib/arm64/;/vendor/dsp/cdsp"),
            folder
        ));
        assert!(adsp_lists(
            Some("/vendor/dsp/cdsp;/data/app/lib/arm64"),
            folder
        ));
        assert!(!adsp_lists(
            Some("/vendor/dsp/cdsp;/system/lib/rfsa/adsp"),
            folder
        ));
        assert!(!adsp_lists(Some(""), folder));
        assert!(!adsp_lists(None, folder));
    }
}
