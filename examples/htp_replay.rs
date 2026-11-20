//! Replays phase 2's scene files through the HTP bridge (feature `htp`) and `heads.onnx`, and writes the logits in
//! phase 2's runner format, to check the bridge against that run bit for bit.
//!
//!     htp_replay --qnn DIR --model DIR --ctx DIR --out FILE [--threads N] [--perf burst|none]
//!                [--no-shared-spill] [--all-buckets] SCENE...
//!
//! --qnn DIR    QAIRT's libQnnHtp.so and libQnnSystem.so (the skel is found through ADSP_LIBRARY_PATH)
//! --model DIR  manifest.txt, emb.f32, norms.f32, heads.onnx
//! --ctx DIR    branches_T<T>.bin, or its parts branches_T<T>_p<k>.bin
//! --threads N  ONNX Runtime's intra-op threads for heads.onnx (4, as phase 2's runner)
//! --all-buckets  first tries to make every bucket resident at once, and reports how QNN refuses
//!
//! Scenes run in the order given (whisperbook-speaker-model's bench/export_scenes.py format, `WBRS` 1). When a scene
//! needs a bucket that is not resident, the resident set is unloaded and the set holding it is loaded: {1024, 1536} or
//! {2048}, as the phone's HTP holds no more. ONNX Runtime is loaded from ORT_DYLIB_PATH.
//!
//! The process ends with `_exit`, as phase 2's runner did: QNN's own library teardown at exit crashed there.

use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use whisperbook_cast::ranker_htp::{Bridge, Config};

fn proc_kb(file: &str, key: &str) -> i64 {
    std::fs::read_to_string(file)
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with(key) && l[key.len()..].starts_with(':'))
                .and_then(|l| l[key.len() + 1..].split_whitespace().next()?.parse().ok())
        })
        .unwrap_or(-1)
}

fn mem_available() -> i64 {
    proc_kb("/proc/meminfo", "MemAvailable")
}

struct Tensor {
    name: String,
    kind: u32,
    dims: Vec<usize>,
    bytes: Vec<u8>,
}

struct Scene {
    lines: u32,
    tensors: Vec<Tensor>,
}

fn u32_at(r: &mut impl Read) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_scene(path: &Path) -> Result<Scene, String> {
    let mut f =
        std::io::BufReader::new(File::open(path).map_err(|e| format!("{}: {e}", path.display()))?);
    let io = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).map_err(io)?;
    if &magic != b"WBRS" || u32_at(&mut f).map_err(io)? != 1 {
        return Err(format!("{} is not a scene file", path.display()));
    }
    let lines = u32_at(&mut f).map_err(io)?;
    let count = u32_at(&mut f).map_err(io)?;
    let mut tensors = vec![];
    for _ in 0..count {
        let len = u32_at(&mut f).map_err(io)? as usize;
        let mut name = vec![0u8; len];
        f.read_exact(&mut name).map_err(io)?;
        let kind = u32_at(&mut f).map_err(io)?;
        let rank = u32_at(&mut f).map_err(io)? as usize;
        let mut dims = vec![];
        for _ in 0..rank {
            let mut b = [0u8; 8];
            f.read_exact(&mut b).map_err(io)?;
            dims.push(i64::from_le_bytes(b) as usize);
        }
        let elems: usize = dims.iter().product();
        let mut bytes = vec![0u8; elems * if kind == 7 { 8 } else { 4 }];
        f.read_exact(&mut bytes).map_err(io)?;
        tensors.push(Tensor {
            name: String::from_utf8_lossy(&name).into_owned(),
            kind,
            dims,
            bytes,
        });
    }
    Ok(Scene { lines, tensors })
}

impl Scene {
    fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensors.iter().find(|t| t.name == name)
    }
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// A bucket's context binaries in `ctx`: the whole one, or its parts in order.
fn parts(ctx: &Path, t: usize) -> Vec<PathBuf> {
    let whole = ctx.join(format!("branches_T{t}.bin"));
    if whole.is_file() {
        return vec![whole];
    }
    (0..)
        .map(|k| ctx.join(format!("branches_T{t}_p{k}.bin")))
        .take_while(|p| p.is_file())
        .collect()
}

/// The buckets loaded together with `t`: {1024, 1536} or {2048}.
fn set_of(t: usize) -> Vec<usize> {
    if t < 2048 {
        vec![1024, 1536]
    } else {
        vec![2048]
    }
}

fn load(bridge: &mut Bridge, ctx: &Path, set: &[usize]) -> Result<f64, String> {
    let t0 = Instant::now();
    bridge.unload();
    for &t in set {
        let p = parts(ctx, t);
        if p.is_empty() {
            return Err(format!(
                "{}: no context binary for bucket {t}",
                ctx.display()
            ));
        }
        let refs: Vec<&Path> = p.iter().map(PathBuf::as_path).collect();
        bridge.stage(t, &refs).map_err(|e| e.to_string())?;
    }
    bridge.create().map_err(|e| e.to_string())?;
    Ok(t0.elapsed().as_secs_f64() * 1e3)
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let (mut qnn, mut model, mut ctx, mut out) = (None, None, None, None);
    let (mut threads, mut burst, mut shared, mut all) = (4usize, true, true, false);
    let mut scenes = vec![];
    while let Some(a) = args.next() {
        match a.as_str() {
            "--qnn" => qnn = args.next().map(PathBuf::from),
            "--model" => model = args.next().map(PathBuf::from),
            "--ctx" => ctx = args.next().map(PathBuf::from),
            "--out" => out = args.next().map(PathBuf::from),
            "--threads" => threads = args.next().and_then(|s| s.parse().ok()).unwrap_or(4),
            "--perf" => burst = args.next().as_deref() != Some("none"),
            "--no-shared-spill" => shared = false,
            "--all-buckets" => all = true,
            s if s.starts_with('-') => return Err(format!("unknown option {s}")),
            _ => scenes.push(PathBuf::from(a)),
        }
    }
    let (Some(qnn), Some(model), Some(ctx), Some(out)) = (qnn, model, ctx, out) else {
        return Err(
            "usage: htp_replay --qnn DIR --model DIR --ctx DIR --out FILE [options] SCENE..."
                .into(),
        );
    };
    let avail0 = mem_available();
    let t0 = Instant::now();
    let mut bridge = Bridge::open(&Config {
        qnn_htp: &qnn.join("libQnnHtp.so"),
        qnn_system: &qnn.join("libQnnSystem.so"),
        manifest: &model.join("manifest.txt"),
        emb: &model.join("emb.f32"),
        norms: &model.join("norms.f32"),
        shared_spill: shared,
    })
    .map_err(|e| format!("open: {e}"))?;
    let v = bridge.api_version();
    println!(
        "QNN backend {} (API {}.{}.{}), HTP v{}, opened in {:.0} ms",
        bridge.build_id(),
        v[0],
        v[1],
        v[2],
        bridge.arch(),
        t0.elapsed().as_secs_f64() * 1e3
    );
    if burst {
        bridge.vote(true).map_err(|e| format!("vote: {e}"))?;
    }
    if all {
        match load(&mut bridge, &ctx, &[1024, 1536, 2048]) {
            Ok(ms) => println!("all buckets: resident at once, {ms:.0} ms (unexpected)"),
            Err(e) => println!("all buckets: refused: {e}"),
        }
        bridge.unload();
        println!("all buckets: unloaded; MemAvailable {} kB", mem_available());
    }

    let path = std::env::var("ORT_DYLIB_PATH").unwrap_or_else(|_| "libonnxruntime.so".into());
    let _ = ort::init_from(&path)
        .map_err(|e| format!("ONNX Runtime from {path}: {e}"))?
        .with_name("htp_replay")
        .commit();
    fn fail(e: impl std::fmt::Display) -> String {
        format!("heads.onnx: {e}")
    }
    let mut heads = ort::session::Session::builder()
        .map_err(fail)?
        .with_auto_device(ort::session::builder::AutoDevicePolicy::PreferCPU)
        .map_err(fail)?
        .with_optimization_level(ort::session::builder::GraphOptimizationLevel::All)
        .map_err(fail)?
        .with_intra_threads(threads)
        .map_err(fail)?
        .with_inter_threads(1)
        .map_err(fail)?
        .commit_from_file(model.join("heads.onnx"))
        .map_err(fail)?;

    let mut w = BufWriter::new(File::create(&out).map_err(|e| format!("{}: {e}", out.display()))?);
    let d = bridge.hidden();
    let (mut lines, mut total_ms, mut swaps, mut swap_ms) = (0u64, 0f64, 0u32, 0f64);
    let mut avail_loaded = -1;
    for sp in &scenes {
        let s = read_scene(sp)?;
        let ids_t = s
            .tensor("input_ids")
            .filter(|t| t.kind == 7 && t.dims.len() == 2);
        let Some(ids_t) = ids_t else {
            return Err(format!("{}: no int64 input_ids [1, n]", sp.display()));
        };
        let ids: Vec<i64> = ids_t
            .bytes
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let n = ids.len();
        let t = bridge
            .bucket_for(n)
            .ok_or_else(|| format!("{}: {n} tokens, more than the largest bucket", sp.display()))?;
        if !bridge.resident(t) {
            let before = mem_available();
            let set = set_of(t);
            let ms = load(&mut bridge, &ctx, &set)?;
            if avail_loaded < 0 {
                avail_loaded = mem_available();
            } else {
                swaps += 1;
                swap_ms += ms;
            }
            println!(
                "loaded {set:?} in {ms:.0} ms; MemAvailable {before} -> {} kB",
                mem_available()
            );
        }
        let ts = Instant::now();
        let mut h = vec![0f32; n * d];
        let times = bridge
            .encode(&ids, &mut h)
            .map_err(|e| format!("{}: {e}", sp.display()))?;
        let th = Instant::now();
        let get = |name: &str| -> Result<(Vec<usize>, Vec<f32>), String> {
            let x = s
                .tensor(name)
                .filter(|x| x.kind == 1)
                .ok_or_else(|| format!("{}: no float32 {name}", sp.display()))?;
            Ok((x.dims.clone(), f32s(&x.bytes)))
        };
        use ort::value::Tensor as OrtTensor;
        let e = |e: ort::Error| e.to_string();
        let input = |name: &str| -> Result<OrtTensor<f32>, String> {
            let (dims, data) = get(name)?;
            OrtTensor::from_array((dims, data)).map_err(e)
        };
        let inputs = ort::inputs![
            "hidden" => OrtTensor::from_array(([n, d], h)).map_err(e)?,
            "span_pool" => input("span_pool")?,
            "para_pool" => input("para_pool")?,
            "name_pool" => input("name_pool")?,
            "mention_pool" => input("mention_pool")?,
            "facts" => input("facts")?,
            "has_mention" => input("has_mention")?,
        ];
        let outputs = heads.run(inputs).map_err(e)?;
        let (shape, logits) = outputs["logits"].try_extract_tensor::<f32>().map_err(e)?;
        if shape.len() != 2 {
            return Err(format!("{}: logits of rank {}", sp.display(), shape.len()));
        }
        let heads_ms = th.elapsed().as_secs_f64() * 1e3;
        let ms = ts.elapsed().as_secs_f64() * 1e3;
        let base = sp
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let (rows, cols) = (shape[0] as u32, shape[1] as u32);
        w.write_all(&(base.len() as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(base.as_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&rows.to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&cols.to_le_bytes())
            .map_err(|e| e.to_string())?;
        for x in logits {
            w.write_all(&x.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        let lsum: f64 = logits.iter().map(|&x| f64::from(x)).sum();
        println!(
            "scene {base}: T {t}, {n} tokens, {} lines, {ms:.1} ms (embed {:.1}, HTP calls {:.1}, CPU {:.1}, heads {heads_ms:.1}), logit sum {lsum:.4}",
            s.lines, times.embed_ms, times.htp_ms, times.cpu_ms
        );
        lines += u64::from(s.lines);
        total_ms += ms;
    }
    w.flush().map_err(|e| e.to_string())?;
    let nscenes = scenes.len().max(1);
    println!(
        "summary: {} scenes, {lines} lines, {:.1} s in scenes; {:.1} ms per scene, {:.2} ms per line; {swaps} swaps, {swap_ms:.0} ms",
        scenes.len(),
        total_ms / 1e3,
        total_ms / nscenes as f64,
        total_ms / lines.max(1) as f64
    );
    let avail_end = mem_available();
    bridge.unload();
    let avail_unloaded = mem_available();
    bridge.vote(false).map_err(|e| format!("release: {e}"))?;
    drop(bridge); // wb_htp_close: the device and backend freed, as the app's unload would
    println!(
        "summary: VmHWM {} kB; MemAvailable at start {avail0}, after the first load {avail_loaded}, at the end {avail_end}, after unloading {avail_unloaded} kB; wall {:.1} s",
        proc_kb("/proc/self/status", "VmHWM"),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn main() {
    let code = match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    };
    let _ = std::io::stdout().flush();
    // QNN's own teardown at exit crashed phase 2's runner once its contexts were freed; skip it, as the runner did.
    unsafe { libc::_exit(code) }
}
