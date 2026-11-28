//! The quick estimate's probe through Cast's C entry point, as the app calls it, for timing on a device.
//!
//!     probe '{"path":"cpu","graph":"/abs/probe-cpu.onnx","seed":20261127,"warmups":2,"runs":10}'
//!
//! Prints `wb_cast_probe`'s JSON answer. ONNX Runtime is loaded from ORT_DYLIB_PATH (the app's own
//! `libonnxruntime.so` on Android). Ends with `_exit`, as ranker_replay does.

extern crate whisperbook_cast; // links the library whose C entry points are declared below

use std::ffi::{c_char, CStr, CString};

extern "C" {
    fn wb_cast_probe(request_json: *const c_char) -> *mut c_char;
    fn wb_cast_free(value: *mut c_char);
}

fn main() {
    let Some(request) = std::env::args().nth(1) else {
        eprintln!("usage: probe REQUEST_JSON");
        std::process::exit(2);
    };
    let c = CString::new(request).expect("a request without NUL bytes");
    let raw = unsafe { wb_cast_probe(c.as_ptr()) };
    if raw.is_null() {
        eprintln!("wb_cast_probe returned null");
        std::process::exit(1);
    }
    println!("{}", unsafe { CStr::from_ptr(raw) }.to_string_lossy());
    unsafe { wb_cast_free(raw) };
    // As ranker_replay: ONNX Runtime's static teardown aborts on Android ("pthread_mutex_lock called on a destroyed
    // mutex"), so leave without it. The app's worker process is killed, never exits through it either.
    use std::io::Write;
    let _ = std::io::stdout().flush();
    unsafe { libc::_exit(0) }
}
