//! Minimal owned C ABI for independently linked hosts. All returned strings use wb_cast_free.
use crate::{execute, ExecutionContext, Invocation};
use std::ffi::{c_char, CStr, CString};
/// Executes an invocation and returns UTF-8 NDJSON, or null for invalid arguments/JSON/store.
///
/// # Safety
/// Inputs must be valid NUL-terminated UTF-8 strings, alive for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn wb_cast_call(
    store_path: *const c_char,
    invocation_json: *const c_char,
) -> *mut c_char {
    std::panic::catch_unwind(|| {
        if store_path.is_null() || invocation_json.is_null() {
            return std::ptr::null_mut();
        }
        let Ok(path) = CStr::from_ptr(store_path).to_str() else {
            return std::ptr::null_mut();
        };
        let Ok(input) = CStr::from_ptr(invocation_json).to_str() else {
            return std::ptr::null_mut();
        };
        if input.len() > 4 * 1024 * 1024 {
            return std::ptr::null_mut();
        }
        let Ok(inv): Result<Invocation, _> = serde_json::from_str(input) else {
            return std::ptr::null_mut();
        };
        let Ok(ctx) = ExecutionContext::new(path, inv.request.input_artifacts.clone()) else {
            return std::ptr::null_mut();
        };
        let mut output = String::new();
        for event in execute(&inv, &ctx) {
            let Ok(line) = serde_json::to_string(&event) else {
                return std::ptr::null_mut();
            };
            output.push_str(&line);
            output.push('\n');
        }
        CString::new(output).map_or(std::ptr::null_mut(), CString::into_raw)
    })
    .unwrap_or(std::ptr::null_mut())
}
/// Releases a string returned by wb_cast_call. Null is accepted.
///
/// # Safety
/// Pointer must be null or an unfreed allocation returned by wb_cast_call.
#[no_mangle]
pub unsafe extern "C" fn wb_cast_free(value: *mut c_char) {
    if !value.is_null() {
        drop(CString::from_raw(value));
    }
}

/// Releases the process-warm local model; waits for current inference to finish.
#[no_mangle]
pub extern "C" fn wb_cast_unload_model() {
    let _ = crate::unload_neural_model();
    let _ = crate::unload_ranker_model();
}
