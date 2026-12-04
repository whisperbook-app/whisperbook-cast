//! Uniform Contracts v2.0 C ABI for `whisperbook-cast` (ADR 0023).
//!
//! All returned strings are UTF-8 NUL-terminated allocations owned by the caller and freed via
//! `wb_cast_free`.
use std::ffi::{c_char, c_void, CStr, CString};
use whisperbook_wire::cabi::{
    free_c_string, into_c_string, run_cabi_call, run_cabi_call_with_events, WbCancelCallback,
    WbEventCallback,
};

/// Returns the canonical Contracts v2.0 Capabilities JSON for `whisperbook-cast`.
#[no_mangle]
pub extern "C" fn wb_cast_describe() -> *mut c_char {
    let caps = crate::describe();
    let serialized = serde_json::to_string(&caps).unwrap_or_else(|_| "{}".to_string());
    into_c_string(serialized)
}

/// Executes an invocation synchronously and returns a JSON array of emitted Contracts v2.0 events
/// ending with a terminal event (`completed`, `failed`, or `cancelled`).
///
/// # Safety
/// `invocation_json` and `store_path` must be valid NUL-terminated UTF-8 strings (or null).
#[no_mangle]
pub unsafe extern "C" fn wb_cast_call(
    invocation_json: *const c_char,
    store_path: *const c_char,
) -> *mut c_char {
    run_cabi_call(invocation_json, store_path, crate::handle_execution)
}

/// Executes an invocation with live event streaming (`event_cb`) and cooperative cancellation
/// (`cancel_cb`), returning the complete JSON array of emitted events.
///
/// # Safety
/// Pointers and callbacks must remain valid for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn wb_cast_call_with_events(
    invocation_json: *const c_char,
    store_path: *const c_char,
    event_cb: Option<WbEventCallback>,
    cancel_cb: Option<WbCancelCallback>,
    user_data: *mut c_void,
) -> *mut c_char {
    run_cabi_call_with_events(
        invocation_json,
        store_path,
        event_cb,
        cancel_cb,
        user_data,
        crate::handle_execution,
    )
}

/// Releases any string returned by `wb_cast_*`. Null is safely ignored.
///
/// # Safety
/// Pointer must be null or an unfreed allocation returned by `wb_cast_*`.
#[no_mangle]
pub unsafe extern "C" fn wb_cast_free(value: *mut c_char) {
    free_c_string(value);
}

/// Pre-warms process-local caches for a subsequent `cast.reconcile` invocation.
///
/// # Safety
/// Inputs must be valid NUL-terminated UTF-8 strings, alive for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn wb_cast_warm(
    store_path: *const c_char,
    request_json: *const c_char,
) -> *mut c_char {
    std::panic::catch_unwind(|| {
        if store_path.is_null() || request_json.is_null() {
            return std::ptr::null_mut();
        }
        let (Ok(path), Ok(input)) = (
            CStr::from_ptr(store_path).to_str(),
            CStr::from_ptr(request_json).to_str(),
        ) else {
            return std::ptr::null_mut();
        };
        let answer = if input.len() > 4 * 1024 * 1024 {
            Err(crate::Error::new(
                "limit_exceeded",
                "warm-up request too large",
            ))
        } else {
            serde_json::from_str::<crate::WarmRequest>(input)
                .map_err(|e| crate::Error::new("invalid_request", e.to_string()))
                .and_then(|request| crate::warm(path, &request))
        };
        let answer = match answer {
            Ok(report) => serde_json::json!({"ok": true, "mention_sets": report.mention_sets}),
            Err(error) => serde_json::json!({"ok": false, "error": error}),
        };
        CString::new(answer.to_string()).map_or(std::ptr::null_mut(), CString::into_raw)
    })
    .unwrap_or(std::ptr::null_mut())
}

/// Times a one-layer quick-estimate probe (`crate::probe`) without touching any store.
///
/// # Safety
/// `request_json` must be a valid NUL-terminated UTF-8 string alive for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn wb_cast_probe(request_json: *const c_char) -> *mut c_char {
    std::panic::catch_unwind(|| {
        if request_json.is_null() {
            return std::ptr::null_mut();
        }
        let Ok(input) = CStr::from_ptr(request_json).to_str() else {
            return std::ptr::null_mut();
        };
        let answer = crate::probe::answer(input);
        CString::new(answer.to_string()).map_or(std::ptr::null_mut(), CString::into_raw)
    })
    .unwrap_or(std::ptr::null_mut())
}

/// Releases process-warm local models after any active inference completes.
#[no_mangle]
pub extern "C" fn wb_cast_unload_model() {
    let _ = std::panic::catch_unwind(|| {
        let _ = crate::unload_neural_model();
    });
    let _ = std::panic::catch_unwind(|| {
        let _ = crate::unload_ranker_model();
    });
}
