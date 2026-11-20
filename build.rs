//! With the `htp` feature, compiles the NPU path's C core (`src/ranker/htp/bridge.c`) against a QAIRT SDK's QNN headers,
//! for aarch64 Android only. Nothing from the SDK is linked or copied: its libraries are loaded at run time. Without
//! the feature this does nothing, and no SDK is needed.

use std::path::Path;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/ranker/htp/bridge.c");
    println!("cargo:rerun-if-changed=src/ranker/htp/bridge.h");
    println!("cargo:rerun-if-env-changed=QNN_SDK_ROOT");
    if std::env::var_os("CARGO_FEATURE_HTP").is_none() {
        return;
    }
    let target = std::env::var("TARGET").unwrap_or_default();
    if target != "aarch64-linux-android" {
        panic!(
            "the `htp` feature builds the HTP bridge for aarch64-linux-android only, not {target}"
        );
    }
    let sdk = std::env::var("QNN_SDK_ROOT").unwrap_or_else(|_| {
        panic!("the `htp` feature needs QNN_SDK_ROOT, a QAIRT SDK whose include/QNN headers the bridge compiles against")
    });
    let include = Path::new(&sdk).join("include").join("QNN");
    if !include.join("QnnInterface.h").is_file() {
        panic!("{}: no QnnInterface.h (QNN_SDK_ROOT)", include.display());
    }
    cc::Build::new()
        .file("src/ranker/htp/bridge.c")
        .include(&include)
        .flag("-std=c11")
        .flag("-Wno-missing-field-initializers")
        .opt_level(3)
        .compile("wb_htp_bridge");
}
