//! Thin CAS & cancellation facade backed directly by `whisperbook-wire::Store` (ADR 0023).
//!
//! Eliminates Cast's legacy 1,024-grant `Vec` cap, adds strict RFC 8785 JCS + duplicate-key JSON
//! parsing, `O_NOFOLLOW`, atomic `renameat2`, short-circuit no-op writes, per-invocation read &
//! parsed caches, and O(1)-RAM settled-mtime binary stream verification for multi-GB model assets.
use crate::{ArtifactRef, Error};
use serde::{de::DeserializeOwned, Serialize};
use serde_json::Value;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use whisperbook_wire::{
    sha256_hex, ArtifactRef as WireArtifactRef, CancellationToken, Limits, Store, StoreLimits,
    WireError, ARTIFACT_SCHEMA_VERSION,
};

/// Default streaming binary verification limit (8 GiB so 2.5 GB Qwen3 GGUFs verify once cleanly).
const DEFAULT_MODEL_STREAM_LIMIT: u64 = 8 * 1024 * 1024 * 1024;
const DEFAULT_CAST_INPUT_LIMIT: u64 = 8 * 1024 * 1024 * 1024;

pub fn digest(bytes: &[u8]) -> String {
    sha256_hex(bytes)
}

pub(crate) fn from_wire_error(err: WireError) -> Error {
    Error {
        code: match err.code {
            whisperbook_wire::ErrorCode::Unsupported => "unsupported",
            whisperbook_wire::ErrorCode::InvalidInput => "invalid_input",
            whisperbook_wire::ErrorCode::Conflict => "conflict",
            whisperbook_wire::ErrorCode::ResourceExhausted => "resource_exhausted",
            whisperbook_wire::ErrorCode::Unavailable => "unavailable",
            whisperbook_wire::ErrorCode::IntegrityFailure => "integrity_failure",
            whisperbook_wire::ErrorCode::Cancelled => "cancelled",
        }
        .into(),
        message: err.message,
        retryable: err.retryable,
    }
}

pub(crate) fn to_wire_error(err: &Error) -> WireError {
    let code = match err.code.as_str() {
        "unsupported" => whisperbook_wire::ErrorCode::Unsupported,
        "cancelled" => whisperbook_wire::ErrorCode::Cancelled,
        "stale_input" | "conflict" => whisperbook_wire::ErrorCode::Conflict,
        "limit_exceeded" | "model_output_limit" | "resource_exhausted" => {
            whisperbook_wire::ErrorCode::ResourceExhausted
        }
        "artifact_integrity" | "invalid_store" | "integrity_failure" => {
            whisperbook_wire::ErrorCode::IntegrityFailure
        }
        "invalid_request"
        | "invalid_artifact"
        | "invalid_artifact_ref"
        | "incompatible_inputs"
        | "artifact_access_denied"
        | "invalid_input" => whisperbook_wire::ErrorCode::InvalidInput,
        _ => whisperbook_wire::ErrorCode::Unavailable,
    };
    WireError::new(code, err.message.clone()).with_retryable(err.retryable)
}

fn store_limits_for(limits: Option<&Limits>) -> StoreLimits {
    let mut sl = StoreLimits {
        max_stream_bytes: DEFAULT_MODEL_STREAM_LIMIT,
        max_input_bytes: DEFAULT_CAST_INPUT_LIMIT,
        ..StoreLimits::default()
    };
    if let Some(l) = limits {
        if let Some(max_in) = l.max_input_bytes {
            sl.max_input_bytes = max_in;
            sl.max_stream_bytes = sl.max_stream_bytes.min(max_in);
            sl.max_model_bytes = sl.max_model_bytes.min(max_in);
        }
        if let Some(max_out) = l.max_output_bytes {
            sl.max_output_bytes = max_out;
        }
    }
    sl
}

/// Execution context for one Cast invocation, delegating all CAS I/O and cancellation to
/// `whisperbook-wire`.
pub struct ExecutionContext {
    store: Store,
    grants_set: Option<HashSet<WireArtifactRef>>,
    cancel: CancellationToken,
    num_threads: usize,
}

impl ExecutionContext {
    /// Construct a grant-enforcing execution context with default limits.
    pub fn new(root: impl AsRef<Path>, grants: Vec<ArtifactRef>) -> Result<Self, Error> {
        Self::with_controls(root, grants, None, CancellationToken::new(), 4)
    }

    /// Construct a grant-enforcing execution context honoring `Invocation.limits`, cooperative
    /// cancellation, and advisory `runtime_hints.num_threads`.
    pub fn with_controls(
        root: impl AsRef<Path>,
        grants: Vec<ArtifactRef>,
        limits: Option<&Limits>,
        cancel: CancellationToken,
        num_threads: usize,
    ) -> Result<Self, Error> {
        let sl = store_limits_for(limits);
        let grants_set: HashSet<WireArtifactRef> = grants.iter().cloned().collect();
        let store = Store::granted(root, &grants, sl);
        Ok(Self {
            store,
            grants_set: Some(grants_set),
            cancel,
            num_threads: num_threads.clamp(1, 32),
        })
    }

    /// Unrestricted read-only context used by `wb_cast_warm`.
    pub(crate) fn for_warm(root: impl AsRef<Path>) -> Result<Self, Error> {
        let store = Store::unrestricted(root, store_limits_for(None));
        Ok(Self {
            store,
            grants_set: None,
            cancel: CancellationToken::new(),
            num_threads: 4,
        })
    }

    /// Construct directly from a `whisperbook_wire::cabi::ExecutionContext`.
    pub(crate) fn from_wire(
        root: &Path,
        grants: &[ArtifactRef],
        limits: Option<&Limits>,
        cancel: CancellationToken,
        num_threads: usize,
    ) -> Result<Self, Error> {
        Self::with_controls(root, grants.to_vec(), limits, cancel, num_threads)
    }

    pub fn store(&self) -> &Store {
        &self.store
    }

    pub fn root(&self) -> &Path {
        self.store.root()
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    pub fn check(&self) -> Result<(), Error> {
        self.cancel.check().map_err(from_wire_error)
    }

    pub fn is_granted(&self, r: &ArtifactRef) -> bool {
        match &self.grants_set {
            Some(set) => set.contains(r),
            None => true,
        }
    }

    pub fn authorize(&self, r: &ArtifactRef) -> Result<(), Error> {
        self.check()?;
        self.store.authorize(r).map_err(from_wire_error)
    }

    pub fn read_bytes(&self, r: &ArtifactRef) -> Result<Arc<Vec<u8>>, Error> {
        self.check()?;
        self.store.read_bytes(r).map_err(from_wire_error)
    }

    pub fn read_json_value(
        &self,
        r: &ArtifactRef,
        expected_schema_id: &str,
    ) -> Result<Arc<Value>, Error> {
        self.check()?;
        self.store
            .read_json_value(r, expected_schema_id, &[ARTIFACT_SCHEMA_VERSION])
            .map_err(from_wire_error)
    }

    pub fn read_json<T: DeserializeOwned>(
        &self,
        r: &ArtifactRef,
        expected_schema_id: &str,
    ) -> Result<T, Error> {
        self.check()?;
        self.store
            .read_json(r, expected_schema_id)
            .map_err(from_wire_error)
    }

    /// Verify a potentially multi-gigabyte model asset in O(1) RAM via `Store::verify_binary_stream`,
    /// reusing settled process-local verification fingerprints across calls.
    pub fn verified_model_path(&self, r: &ArtifactRef) -> Result<PathBuf, Error> {
        self.check()?;
        self.store.verify_binary_stream(r).map_err(from_wire_error)
    }

    /// Write a Contracts v2.0 canonical JSON artifact (`schema_version = 2`).
    pub fn write_json<T: Serialize>(
        &self,
        schema_id: &str,
        value: &T,
    ) -> Result<ArtifactRef, Error> {
        self.check()?;
        self.store
            .put_json(schema_id, value)
            .map_err(from_wire_error)
    }
}
