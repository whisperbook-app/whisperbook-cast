use crate::{ArtifactRef, Error};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
};

static TEMP: AtomicU64 = AtomicU64::new(0);

#[derive(Clone)]
pub struct ExecutionContext {
    root: PathBuf,
    grants: Vec<ArtifactRef>,
    pub cancelled: Arc<AtomicBool>,
    pub max_artifact_bytes: u64,
}

impl ExecutionContext {
    pub fn new(root: impl AsRef<Path>, grants: Vec<ArtifactRef>) -> Result<Self, Error> {
        if grants.len() > 1024 {
            return Err(Error::new("limit_exceeded", "too many input artifacts"));
        }
        fs::create_dir_all(root.as_ref().join("objects")).map_err(Error::io)?;
        let root = fs::canonicalize(root).map_err(Error::io)?;
        if fs::symlink_metadata(root.join("objects"))
            .map_err(Error::io)?
            .file_type()
            .is_symlink()
        {
            return Err(Error::new(
                "invalid_store",
                "objects directory must not be a symlink",
            ));
        }
        for r in &grants {
            validate_ref(r)?;
        }
        Ok(Self {
            root,
            grants,
            cancelled: Arc::new(AtomicBool::new(false)),
            max_artifact_bytes: 32 * 1024 * 1024,
        })
    }
    pub fn check(&self) -> Result<(), Error> {
        if self.cancelled.load(Ordering::Relaxed) {
            Err(Error::new("cancelled", "execution cancelled"))
        } else {
            Ok(())
        }
    }
    pub fn grants(&self) -> &[ArtifactRef] {
        &self.grants
    }
    pub fn read_json(&self, r: &ArtifactRef) -> Result<Value, Error> {
        self.read_recursive(r, &mut HashSet::new())
    }
    fn read_recursive(&self, r: &ArtifactRef, seen: &mut HashSet<String>) -> Result<Value, Error> {
        self.check()?;
        let bytes = self.read(r)?;
        if r.media_type != "application/json" {
            return Ok(Value::Null);
        }
        let v: Value = serde_json::from_slice(&bytes)
            .map_err(|e| Error::new("invalid_artifact", e.to_string()))?;
        if v.get("schema_id").and_then(Value::as_str) != Some(&r.schema_id)
            || v.get("schema_version").and_then(Value::as_u64) != Some(r.schema_version as u64)
        {
            return Err(Error::new(
                "invalid_artifact",
                "artifact envelope differs from reference",
            ));
        }
        if serde_jcs::to_vec(&v).map_err(|e| Error::new("invalid_artifact", e.to_string()))?
            != bytes
        {
            return Err(Error::new(
                "invalid_artifact",
                "JSON artifact is not RFC 8785 canonical JSON",
            ));
        }
        if seen.insert(r.sha256.clone()) {
            let mut refs = vec![];
            nested_refs(&v, &mut refs)?;
            for dep in refs {
                self.read_recursive(&dep, seen)?;
            }
        }
        Ok(v)
    }
    pub fn read(&self, r: &ArtifactRef) -> Result<Vec<u8>, Error> {
        self.check()?;
        validate_ref(r)?;
        if !self.grants.contains(r) {
            return Err(Error::new(
                "artifact_access_denied",
                "artifact is not explicitly granted",
            ));
        }
        if r.byte_length > self.max_artifact_bytes {
            return Err(Error::new("limit_exceeded", "artifact exceeds byte limit"));
        }
        let path = self.root.join("objects").join(&r.sha256);
        let md = fs::symlink_metadata(&path).map_err(Error::io)?;
        if !md.is_file() || md.file_type().is_symlink() {
            return Err(Error::new(
                "invalid_store",
                "artifact must be a regular file",
            ));
        }
        if md.len() > self.max_artifact_bytes || md.len() != r.byte_length {
            return Err(Error::new(
                "artifact_integrity",
                "artifact length differs from reference or exceeds limit",
            ));
        }
        let bytes = fs::read(path).map_err(Error::io)?;
        verify(r, &bytes)?;
        Ok(bytes)
    }
    /// Verifies a large pinned model without buffering it or lifting JSON limits.
    pub(crate) fn verified_model_path(&self, r: &ArtifactRef) -> Result<PathBuf, Error> {
        self.check()?;
        validate_ref(r)?;
        if !self.grants.contains(r) {
            return Err(Error::new(
                "artifact_access_denied",
                "model asset is not explicitly granted",
            ));
        }
        let path = self.root.join("objects").join(&r.sha256);
        let md = fs::symlink_metadata(&path).map_err(Error::io)?;
        if !md.is_file() || md.file_type().is_symlink() || md.len() != r.byte_length {
            return Err(Error::new(
                "artifact_integrity",
                "model must be a regular file with pinned byte length",
            ));
        }
        let mut file = fs::File::open(&path).map_err(Error::io)?;
        let mut hash = Sha256::new();
        let mut buffer = vec![0u8; 256 * 1024];
        let mut total = 0u64;
        let started = std::time::Instant::now();
        loop {
            self.check()?;
            if started.elapsed() > std::time::Duration::from_secs(600) {
                return Err(Error::new(
                    "model_timeout",
                    "model verification exceeded 600 seconds",
                ));
            }
            let n = file.read(&mut buffer).map_err(Error::io)?;
            if n == 0 {
                break;
            }
            total += n as u64;
            if total > r.byte_length {
                return Err(Error::new(
                    "artifact_integrity",
                    "model grew during verification",
                ));
            }
            hash.update(&buffer[..n]);
        }
        if total != r.byte_length || format!("{:x}", hash.finalize()) != r.sha256 {
            return Err(Error::new(
                "artifact_integrity",
                "model SHA-256 differs from pinned asset",
            ));
        }
        Ok(path)
    }
    pub fn write_json<T: serde::Serialize>(
        &self,
        schema: &str,
        value: &T,
    ) -> Result<ArtifactRef, Error> {
        self.check()?;
        let bytes =
            serde_jcs::to_vec(value).map_err(|e| Error::new("invalid_output", e.to_string()))?;
        if bytes.len() as u64 > self.max_artifact_bytes {
            return Err(Error::new("limit_exceeded", "output exceeds byte limit"));
        }
        // The envelope names its own version: 1, or 2 for the chapter-slice outputs.
        let schema_version = serde_json::from_slice::<Value>(&bytes)
            .ok()
            .and_then(|v| v.get("schema_version").and_then(Value::as_u64))
            .unwrap_or(1) as u32;
        let r = ArtifactRef {
            schema_id: schema.into(),
            schema_version,
            sha256: digest(&bytes),
            media_type: "application/json".into(),
            byte_length: bytes.len() as u64,
        };
        let dest = self.root.join("objects").join(&r.sha256);
        if let Ok(md) = fs::symlink_metadata(&dest) {
            if !md.is_file() || md.file_type().is_symlink() || md.len() != r.byte_length {
                return Err(Error::new(
                    "artifact_integrity",
                    "existing object is not the expected regular file",
                ));
            }
            verify(&r, &fs::read(&dest).map_err(Error::io)?)?;
            return Ok(r);
        }
        let tmp = self.root.join("objects").join(format!(
            ".{}-{}-{}.tmp",
            r.sha256,
            std::process::id(),
            TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        let result = (|| {
            let mut opts = fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let mut f = opts.open(&tmp).map_err(Error::io)?;
            f.write_all(&bytes).map_err(Error::io)?;
            f.sync_all().map_err(Error::io)?;
            match install_no_clobber(&tmp, &dest) {
                Ok(()) => (),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    verify(&r, &fs::read(&dest).map_err(Error::io)?)?
                }
                Err(e) => return Err(Error::io(e)),
            }
            fs::File::open(self.root.join("objects"))
                .and_then(|f| f.sync_all())
                .map_err(Error::io)?;
            Ok(r)
        })();
        let _ = fs::remove_file(tmp);
        result
    }
}
fn validate_ref(r: &ArtifactRef) -> Result<(), Error> {
    if r.sha256.len() != 64
        || !r
            .sha256
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        || r.schema_version == 0
        || r.schema_version > max_schema_version(&r.schema_id)
    {
        return Err(Error::new(
            "invalid_artifact_ref",
            "invalid sha256 or unsupported schema version",
        ));
    }
    Ok(())
}
/// Version 2 exists only for the chapter-slice analysis outputs (feature cast.chapter_slice.v1).
fn max_schema_version(schema_id: &str) -> u32 {
    match schema_id {
        "whisperbook.segmentation" | "whisperbook.mentions" | "whisperbook.attribution" => 2,
        _ => 1,
    }
}
pub fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn verify(r: &ArtifactRef, bytes: &[u8]) -> Result<(), Error> {
    if bytes.len() as u64 != r.byte_length || digest(bytes) != r.sha256 {
        return Err(Error::new(
            "artifact_integrity",
            "artifact length or digest mismatch",
        ));
    }
    Ok(())
}
fn nested_refs(v: &Value, out: &mut Vec<ArtifactRef>) -> Result<(), Error> {
    match v {
        Value::Object(m)
            if m.contains_key("sha256")
                && m.contains_key("media_type")
                && m.contains_key("byte_length") =>
        {
            out.push(
                serde_json::from_value(v.clone())
                    .map_err(|e| Error::new("invalid_artifact_ref", e.to_string()))?,
            );
        }
        Value::Object(m) => {
            for child in m.values() {
                nested_refs(child, out)?;
            }
        }
        Value::Array(a) => {
            for child in a {
                nested_refs(child, out)?;
            }
        }
        _ => (),
    }
    Ok(())
}

// Android app-data SELinux policy forbids hard links; renameat2 is atomic and
// preserves the same no-clobber collision behavior. No overwrite fallback.
#[cfg(target_os = "android")]
fn install_no_clobber(source: &Path, destination: &Path) -> std::io::Result<()> {
    use std::{ffi::CString, os::unix::ffi::OsStrExt};
    let source = CString::new(source.as_os_str().as_bytes())
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "path contains NUL"))?;
    let destination = CString::new(destination.as_os_str().as_bytes())
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "path contains NUL"))?;
    // SAFETY: both pointers reference valid NUL-terminated strings for the syscall.
    let result = unsafe {
        libc::syscall(
            libc::SYS_renameat2,
            libc::AT_FDCWD,
            source.as_ptr(),
            libc::AT_FDCWD,
            destination.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    };
    if result == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}
#[cfg(not(target_os = "android"))]
fn install_no_clobber(source: &Path, destination: &Path) -> std::io::Result<()> {
    fs::hard_link(source, destination)
}
