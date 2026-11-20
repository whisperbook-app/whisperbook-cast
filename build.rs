//! With the `htp` feature, compiles the NPU path's C core (`src/ranker/htp/bridge.c`), and with the `gpu` feature the
//! GPU path's (`src/ranker/adreno/bridge.c`), against a QAIRT SDK's QNN headers, for aarch64 Android only. Nothing from
//! the SDK is linked or copied: its libraries are loaded at run time. Without either feature this does nothing, and no
//! SDK is needed.

use std::path::{Path, PathBuf};

fn qnn_include(feature: &str) -> PathBuf {
    let target = std::env::var("TARGET").unwrap_or_default();
    if target != "aarch64-linux-android" {
        panic!("the `{feature}` feature builds its bridge for aarch64-linux-android only, not {target}");
    }
    let sdk = std::env::var("QNN_SDK_ROOT").unwrap_or_else(|_| {
        panic!("the `{feature}` feature needs QNN_SDK_ROOT, a QAIRT SDK whose include/QNN headers the bridge compiles against")
    });
    let include = Path::new(&sdk).join("include").join("QNN");
    if !include.join("QnnInterface.h").is_file() {
        panic!("{}: no QnnInterface.h (QNN_SDK_ROOT)", include.display());
    }
    include
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    for f in [
        "src/ranker/htp/bridge.c",
        "src/ranker/htp/bridge.h",
        "src/ranker/adreno/bridge.c",
        "src/ranker/adreno/bridge.h",
    ] {
        println!("cargo:rerun-if-changed={f}");
    }
    println!("cargo:rerun-if-env-changed=QNN_SDK_ROOT");
    for (feature, var, file, lib) in [
        (
            "htp",
            "CARGO_FEATURE_HTP",
            "src/ranker/htp/bridge.c",
            "wb_htp_bridge",
        ),
        (
            "gpu",
            "CARGO_FEATURE_GPU",
            "src/ranker/adreno/bridge.c",
            "wb_gpu_bridge",
        ),
    ] {
        if std::env::var_os(var).is_none() {
            continue;
        }
        cc::Build::new()
            .file(file)
            .include(qnn_include(feature))
            .flag("-std=c11")
            .flag("-Wno-missing-field-initializers")
            .opt_level(3)
            .compile(lib);
    }
}
