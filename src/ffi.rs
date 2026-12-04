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

/// Fills this process's caches with what a later invocation will read (`crate::warm`), and
/// writes nothing. `request_json` is `{"operation_id":"cast.reconcile","payload":{...}}`, the
/// payload that operation will be sent. Returns UTF-8 JSON, `{"ok":true,"mention_sets":n}` or
/// `{"ok":false,"error":{...}}`, to release with wb_cast_free; null only for a null or non-UTF-8
/// argument.
///
/// # Safety
/// Inputs must be valid NUL-terminated strings, alive for the duration of this call.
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

/// Times one of the quick estimate's probes (`crate::probe`) and writes nothing. `request_json` is
/// `{"path":"cpu"|"gpu","graph":"<absolute path>","seed":n,"warmups":2,"runs":5,"gpu":{...}}`. Returns UTF-8 JSON,
/// `{"ok":true,"path":...,"load_ms":...,"first_ms":...,"median_ms":...,"runs_ms":[...]}` or
/// `{"ok":false,"error":{...}}`, to release with wb_cast_free; null only for a null or non-UTF-8 argument.
///
/// # Safety
/// The input must be a valid NUL-terminated string, alive for the duration of this call.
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

/// Releases the process-warm local model; waits for current inference to finish.
#[no_mangle]
pub extern "C" fn wb_cast_unload_model() {
    let _ = std::panic::catch_unwind(|| {
        let _ = crate::unload_neural_model();
    });
    let _ = std::panic::catch_unwind(|| {
        let _ = crate::unload_ranker_model();
    });
}
