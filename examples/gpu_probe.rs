//! The GPU path's bridge on its own, for measuring `en-speaker-ranker-v1-gpu` on a phone (Cargo feature `gpu`).
//!
//!     gpu_probe LIBQNNGPU LIBQNNSYSTEM ENCODER.DLC KERNEL_DIR [fp16|fp32|hybrid|stored [IN_DIR OUT_DIR]]
//!
//! Opens QNN's GPU backend, loads the DLC's three graphs twice (the first load builds the kernels and, with
//! KERNEL_DIR, QNN keeps them when the graphs are freed; the second reads them back) and prints both times. With IN_DIR
//! (whisperbook-speaker-model's work/gpu/in: `list_T<T>.txt` naming each scene's `input_ids.raw` and `key_bias.raw`)
//! it runs every scene and writes `OUT_DIR/T<T>/Result_<k>/hidden.raw` (the real tokens' rows), in qnn-net-run's
//! layout, then prints
//! the execute times per bucket, the peak resident memory (`VmHWM`) and `MemAvailable`. It ends with `_exit`, as
//! ranker_replay does.

use std::time::Instant;
use whisperbook_cast::ranker_adreno::{Bridge, Config, Precision};

const BUCKETS: [usize; 3] = [1024, 1536, 2048];
const HIDDEN: usize = 768;

fn status(file: &str, key: &str) -> String {
    std::fs::read_to_string(file)
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with(key))
                .map(|l| l.split_whitespace().skip(1).collect::<Vec<_>>().join(" "))
        })
        .unwrap_or_else(|| "n/a".into())
}

fn read<T: Copy>(path: &str, n: usize, from: fn([u8; 4]) -> T) -> Vec<T> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    assert_eq!(
        bytes.len(),
        n * 4,
        "{path}: {} bytes, expected {}",
        bytes.len(),
        n * 4
    );
    bytes
        .chunks_exact(4)
        .map(|c| from([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn run(args: &[String]) -> Result<(), String> {
    let precision = match args.get(4).map(String::as_str).unwrap_or("fp16") {
        "fp16" => Precision::Fp16,
        "fp32" => Precision::Fp32,
        "hybrid" => Precision::Hybrid,
        "stored" => Precision::Stored,
        p => return Err(format!("precision {p}: fp16, fp32, hybrid or stored")),
    };
    let kernels = std::path::Path::new(&args[3]);
    std::fs::create_dir_all(kernels).map_err(|e| e.to_string())?;
    let t = Instant::now();
    let mut bridge = Bridge::open(&Config {
        qnn_gpu: args[0].as_ref(),
        qnn_system: args[1].as_ref(),
        kernel_dir: Some(kernels),
    })
    .map_err(|e| e.to_string())?;
    let [a, b, c] = bridge.api_version();
    let [d, e, f] = bridge.system_api_version();
    println!(
        "open\t{:.0} ms\tbuild {}\tQNN API {a}.{b}.{c}\tSystem API {d}.{e}.{f}\ttier {:?}",
        t.elapsed().as_secs_f64() * 1e3,
        bridge.build_id(),
        bridge.adreno_tier()
    );
    let dlc = std::path::Path::new(&args[2]);
    for pass in ["load 1", "load 2"] {
        let ms = bridge
            .load(dlc, &BUCKETS, HIDDEN, precision)
            .map_err(|e| e.to_string())?;
        let kept: Vec<String> = std::fs::read_dir(kernels)
            .map(|d| {
                d.flatten()
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .collect()
            })
            .unwrap_or_default();
        println!(
            "{pass}\t{ms:.0} ms\tVmRSS {}\tkernel dir {kept:?}",
            status("/proc/self/status", "VmRSS")
        );
        if pass == "load 1" {
            let t = Instant::now();
            bridge.unload();
            println!("unload\t{:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        }
    }
    if args.len() >= 7 {
        let (input, output) = (&args[5], &args[6]);
        for t in BUCKETS {
            let list = match std::fs::read_to_string(format!("{input}/list_T{t}.txt")) {
                Ok(l) => l,
                Err(_) => continue,
            };
            let (mut total, mut min, mut max, mut n) = (0f64, f64::MAX, 0f64, 0usize);
            let mut out = vec![0f32; t * HIDDEN];
            for (k, line) in list.lines().filter(|l| !l.is_empty()).enumerate() {
                let field = |name: &str| {
                    line.split_whitespace()
                        .find_map(|p| p.strip_prefix(name))
                        .ok_or_else(|| format!("list_T{t}.txt line {k}: no {name}"))
                };
                let ids = read(field("input_ids:=")?, t, i32::from_le_bytes);
                let bias = read(field("key_bias:=")?, t, f32::from_le_bytes);
                let ms = bridge
                    .execute(t, &ids, &bias, &mut out, HIDDEN)
                    .map_err(|e| e.to_string())?;
                (total, min, max, n) = (total + ms, min.min(ms), max.max(ms), n + 1);
                let dir = format!("{output}/T{t}/Result_{k}");
                std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
                // The real tokens' rows only (key bias 0), as Cast keeps them.
                let n = bias.iter().take_while(|&&b| b == 0.0).count();
                let bytes: Vec<u8> = out[..n * HIDDEN]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                std::fs::write(format!("{dir}/hidden.raw"), bytes).map_err(|e| e.to_string())?;
            }
            if n > 0 {
                println!(
                    "T{t}\t{n} scenes\texecute avg {:.1} ms\tmin {min:.1}\tmax {max:.1}",
                    total / n as f64
                );
            }
        }
    }
    println!(
        "VmHWM {}\tMemAvailable {}",
        status("/proc/self/status", "VmHWM"),
        status("/proc/meminfo", "MemAvailable")
    );
    let t = Instant::now();
    bridge.unload();
    println!("unload\t{:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 4 {
        eprintln!("usage: gpu_probe LIBQNNGPU LIBQNNSYSTEM ENCODER.DLC KERNEL_DIR [fp16|fp32|hybrid|stored [IN_DIR OUT_DIR]]");
        std::process::exit(2);
    }
    let code = match run(&args) {
        Ok(()) => 0,
        Err(e) => {
            println!("error\t{e}");
            1
        }
    };
    unsafe { libc::_exit(code) }
}
