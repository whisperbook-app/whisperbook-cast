use crate::{ArtifactRef, Error};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
};

static TEMP: AtomicU64 = AtomicU64::new(0);

/// Test only: how many times this process read each artifact's bytes, per store root.
#[cfg(test)]
static TEST_READS: std::sync::Mutex<Option<HashMap<(PathBuf, String), usize>>> =
    std::sync::Mutex::new(None);
/// Test only: whether this process recorded `r`, read from the store at `root`, as verified.
#[cfg(test)]
pub(crate) fn test_recorded(root: &Path, r: &ArtifactRef) -> bool {
    process_verified(|p| p.entries.contains_key(&(root.to_path_buf(), r.clone())))
}
#[cfg(test)]
pub(crate) fn test_reads(root: &Path, sha256: &str) -> usize {
    TEST_READS
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|reads| {
            reads
                .get(&(root.to_path_buf(), sha256.to_string()))
                .copied()
        })
        .unwrap_or(0)
}

/// What an artifact's file was when its bytes were verified: device, inode, length and
/// modification and change times. A later invocation of this process trusts that
/// verification only while the file is still this file.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Fingerprint {
    dev: u64,
    ino: u64,
    len: u64,
    mtime: (i64, i64),
    ctime: (i64, i64),
}
/// How long a file must have been left unchanged before this process takes it as verified.
/// A filesystem stamps a file from a clock that ticks: on Linux two writes inside one tick
/// (1 to 10 ms) leave the same times. Two seconds also cover a filesystem that keeps whole
/// seconds. The Conductor and Voice apply the same rule.
pub(crate) const SETTLED: std::time::Duration = std::time::Duration::from_secs(2);
#[cfg(unix)]
fn fingerprint(md: &fs::Metadata) -> Option<Fingerprint> {
    use std::os::unix::fs::MetadataExt;
    Some(Fingerprint {
        dev: md.dev(),
        ino: md.ino(),
        len: md.size(),
        mtime: (md.mtime(), md.mtime_nsec()),
        ctime: (md.ctime(), md.ctime_nsec()),
    })
}
#[cfg(not(unix))]
fn fingerprint(_: &fs::Metadata) -> Option<Fingerprint> {
    None
}
impl Fingerprint {
    /// The file's last change, the later of its modification and change times, is at
    /// least [`SETTLED`] before `now` (a time since the epoch). A time in the future is not
    /// settled.
    fn settled(&self, now: std::time::Duration) -> bool {
        let at =
            |(seconds, nanos): (i64, i64)| i128::from(seconds) * 1_000_000_000 + i128::from(nanos);
        now.as_nanos() as i128 - at(self.mtime.max(self.ctime)) >= SETTLED.as_nanos() as i128
    }
}

/// Artifacts this process has verified completely (bytes, digest, envelope, canonical
/// JSON and, transitively, every reference inside), per store root, with the file each was
/// read from and its direct references. A book's chapter calls name the same 25 MB reading
/// book and its closure every time; without this, each call re-read and re-checked all of it.
struct ProcessVerified {
    entries: HashMap<(PathBuf, ArtifactRef), (Fingerprint, Vec<ArtifactRef>)>,
    order: VecDeque<(PathBuf, ArtifactRef)>,
}
const PROCESS_VERIFIED_ENTRIES: usize = 16 * 1024;
static PROCESS_VERIFIED: std::sync::Mutex<Option<ProcessVerified>> = std::sync::Mutex::new(None);
fn process_verified<T>(f: impl FnOnce(&mut ProcessVerified) -> T) -> T {
    let mut guard = PROCESS_VERIFIED.lock().unwrap_or_else(|e| e.into_inner());
    f(guard.get_or_insert_with(|| ProcessVerified {
        entries: HashMap::new(),
        order: VecDeque::new(),
    }))
}

/// Test only: forgets what this process verified for one store.
#[cfg(test)]
pub(crate) fn forget_process_verified(root: &Path) {
    process_verified(|p| {
        p.entries.retain(|(r, _), _| r != root);
        p.order.retain(|(r, _)| r != root);
    });
}

/// One invocation's immutable verified inputs. This is deliberately separate from
/// ExecutionContext: public reads always reverify. A later invocation of the same process
/// reverifies an artifact unless this process verified it, with its whole closure, from a
/// file that is unchanged since (`Fingerprint`); it still needs every grant of that closure.
pub(crate) struct VerifiedInputs<'a> {
    context: &'a ExecutionContext,
    completed: HashSet<ArtifactRef>,
    parsed: HashMap<ArtifactRef, Arc<Value>>,
    order: VecDeque<ArtifactRef>,
    cached_bytes: u64,
    cache_limit: u64,
    #[cfg(test)]
    pub(crate) reads: HashMap<ArtifactRef, usize>,
}

impl<'a> VerifiedInputs<'a> {
    pub(crate) fn new(context: &'a ExecutionContext) -> Self {
        Self {
            context,
            completed: HashSet::new(),
            parsed: HashMap::new(),
            order: VecDeque::new(),
            cached_bytes: 0,
            // Serialized input bytes; eviction is a performance fallback, not
            // an additional aggregate input limit.
            cache_limit: 32 * 1024 * 1024,
            #[cfg(test)]
            reads: HashMap::new(),
        }
    }

    pub(crate) fn json(&mut self, r: &ArtifactRef) -> Result<Arc<Value>, Error> {
        self.json_recursive(r, &mut HashSet::new())
    }
    fn json_recursive(
        &mut self,
        r: &ArtifactRef,
        visiting: &mut HashSet<ArtifactRef>,
    ) -> Result<Arc<Value>, Error> {
        self.context.authorize(r)?;
        if let Some(value) = self.parsed.get(r) {
            return Ok(value.clone());
        }
        let (bytes, file) = self.context.read_fingerprinted(r)?;
        #[cfg(test)]
        {
            *self.reads.entry(r.clone()).or_default() += 1;
        }
        let value = if r.media_type == "application/json" {
            let value: Value = serde_json::from_slice(&bytes)
                .map_err(|e| Error::new("invalid_artifact", e.to_string()))?;
            if value.get("schema_id").and_then(Value::as_str) != Some(&r.schema_id)
                || value.get("schema_version").and_then(Value::as_u64)
                    != Some(r.schema_version as u64)
            {
                return Err(Error::new(
                    "invalid_artifact",
                    "artifact envelope differs from reference",
                ));
            }
            if serde_jcs::to_vec(&value)
                .map_err(|e| Error::new("invalid_artifact", e.to_string()))?
                != bytes
            {
                return Err(Error::new(
                    "invalid_artifact",
                    "JSON artifact is not RFC 8785 canonical JSON",
                ));
            }
            value
        } else {
            Value::Null
        };
        if !self.completed.contains(r) {
            if !visiting.insert(r.clone()) {
                return Err(Error::new(
                    "invalid_artifact",
                    "cyclic artifact dependencies",
                ));
            }
            let mut refs = vec![];
            nested_refs(&value, &mut refs)?;
            for dep in &refs {
                self.context.authorize(dep)?;
                if !self.completed.contains(dep) && !self.trust_verified(dep)? {
                    self.json_recursive(dep, visiting)?;
                }
            }
            visiting.remove(r);
            self.context.check()?;
            if let Some(file) = file {
                let key = (self.context.root.clone(), r.clone());
                process_verified(|p| {
                    if p.entries.insert(key.clone(), (file, refs)).is_none() {
                        p.order.push_back(key);
                        while p.order.len() > PROCESS_VERIFIED_ENTRIES {
                            if let Some(old) = p.order.pop_front() {
                                p.entries.remove(&old);
                            }
                        }
                    }
                });
            }
        }
        self.context.check()?;
        self.completed.insert(r.clone());
        let value = Arc::new(value);
        if r.byte_length <= self.cache_limit {
            while self.cached_bytes + r.byte_length > self.cache_limit {
                let oldest = self.order.pop_front().expect("cached bytes have an entry");
                if self.parsed.remove(&oldest).is_some() {
                    self.cached_bytes -= oldest.byte_length;
                }
            }
            self.cached_bytes += r.byte_length;
            self.order.push_back(r.clone());
            self.parsed.insert(r.clone(), value.clone());
        }
        Ok(value)
    }

    /// Takes an artifact as verified, with its whole closure, when this process verified it
    /// from files that are still the same files: every member is authorised against this
    /// invocation's grants (an ungranted member fails as it would on a full read) and its
    /// file's fingerprint is checked, without reading it. False means verify it in full.
    pub(crate) fn trust_verified(&mut self, r: &ArtifactRef) -> Result<bool, Error> {
        let root = self.context.root.clone();
        let mut members = vec![];
        let complete = process_verified(|p| {
            let mut stack = vec![r.clone()];
            let mut seen = HashSet::new();
            while let Some(m) = stack.pop() {
                if !seen.insert(m.clone()) {
                    continue;
                }
                match p.entries.get(&(root.clone(), m.clone())) {
                    Some((file, deps)) => {
                        stack.extend(deps.iter().cloned());
                        members.push((m, *file));
                    }
                    None => return false,
                }
            }
            true
        });
        if !complete {
            return Ok(false);
        }
        for (m, _) in &members {
            self.context.authorize(m)?;
        }
        for (m, file) in &members {
            let unchanged = fs::symlink_metadata(root.join("objects").join(&m.sha256))
                .ok()
                .filter(|md| md.is_file() && !md.file_type().is_symlink())
                .and_then(|md| fingerprint(&md))
                == Some(*file);
            if !unchanged {
                process_verified(|p| p.entries.remove(&(root.clone(), m.clone())));
                return Ok(false);
            }
        }
        self.context.check()?;
        for (m, _) in members {
            self.completed.insert(m);
        }
        Ok(true)
    }

    /// Typed readings retain their own immutable data; release the large JSON
    /// tree once decoded instead of retaining two representations of the book.
    pub(crate) fn forget_parsed(&mut self, r: &ArtifactRef) {
        if self.parsed.remove(r).is_some() {
            self.cached_bytes -= r.byte_length;
            self.order.retain(|key| key != r);
        }
    }
}

#[derive(Clone)]
pub struct ExecutionContext {
    root: PathBuf,
    grants: Vec<ArtifactRef>,
    pub cancelled: Arc<AtomicBool>,
    pub max_artifact_bytes: u64,
    /// A warm-up's context (`crate::warm`): it reads what the roots it is given lead to, with no
    /// grant list, and writes nothing.
    warming: bool,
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
        // Only the shape of a grant is checked here. Whether the processor reads the
        // artifact version at all is decided from the reference when a request is run,
        // so an unreadable version is answered with an event instead of ending the process.
        for r in &grants {
            validate_ref_shape(r)?;
        }
        Ok(Self {
            root,
            grants,
            cancelled: Arc::new(AtomicBool::new(false)),
            max_artifact_bytes: 32 * 1024 * 1024,
            warming: false,
        })
    }
    /// The context of a warm-up (`crate::warm`). Every artifact counts as granted: a warm-up
    /// reads only what the roots it names lead to, writes nothing and answers nothing it read.
    /// What it leaves is this process's caches, which a later invocation uses only after its own
    /// grants and each file's fingerprint are checked (`VerifiedInputs::trust_verified`).
    pub(crate) fn for_warm(root: impl AsRef<Path>) -> Result<Self, Error> {
        Ok(Self {
            warming: true,
            ..Self::new(root, vec![])?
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
    /// The store's root, where the host also writes `profiles/<profile>.json` runtime configs.
    #[cfg_attr(not(any(feature = "htp", feature = "gpu")), allow(dead_code))]
    pub(crate) fn root(&self) -> &Path {
        &self.root
    }
    /// Reads one granted JSON artifact and checks its envelope. A reference nested inside
    /// it is neither read nor required to be granted: only the operation's dereferenced
    /// set is read (`grants.dereferenced.v1`).
    pub fn read_json(&self, r: &ArtifactRef) -> Result<Value, Error> {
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
        Ok(v)
    }
    /// Reads an artifact and, transitively, every reference it contains. This is the
    /// dereferenced set of the operations whose set is the closure (whole-book analysis,
    /// `cast.reconcile`, `cast.describe`); slice mode never calls it.
    pub fn read_closure(&self, r: &ArtifactRef) -> Result<Value, Error> {
        let mut seen = HashSet::new();
        self.read_recursive(r, &mut seen)
    }
    fn read_recursive(&self, r: &ArtifactRef, seen: &mut HashSet<String>) -> Result<Value, Error> {
        let v = self.read_json(r)?;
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
        self.read_fingerprinted(r).map(|(bytes, _)| bytes)
    }
    /// Reads and verifies an artifact, with its file's fingerprint when the file was the same
    /// before and after the read and has [`SETTLED`] (None otherwise, or where there are no
    /// fingerprints).
    pub(crate) fn read_fingerprinted(
        &self,
        r: &ArtifactRef,
    ) -> Result<(Vec<u8>, Option<Fingerprint>), Error> {
        self.authorize(r)?;
        // Read before the file is examined: a change made while it is examined carries a
        // later time, so it is never taken as settled.
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .ok();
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
        let mut file = open_nofollow(&path)?;
        let fd_md = file.metadata().map_err(Error::io)?;
        if !fd_md.is_file() {
            return Err(Error::new(
                "invalid_store",
                "artifact must be a regular file",
            ));
        }
        if fd_md.len() > self.max_artifact_bytes || fd_md.len() != r.byte_length {
            return Err(Error::new(
                "artifact_integrity",
                "artifact length differs from reference or exceeds limit",
            ));
        }
        let limit = self.max_artifact_bytes.min(r.byte_length);
        let bytes = read_bounded(&mut file, limit)?;
        #[cfg(test)]
        {
            *TEST_READS
                .lock()
                .unwrap()
                .get_or_insert_with(HashMap::new)
                .entry((self.root.clone(), r.sha256.clone()))
                .or_default() += 1;
        }
        verify(r, &bytes)?;
        let before = fingerprint(&fd_md);
        let after = fs::symlink_metadata(&path)
            .ok()
            .and_then(|md| fingerprint(&md));
        // Only a file that was the same before and after the read, and has settled, can be
        // taken as verified later.
        let settled = |file: &Fingerprint| now.is_some_and(|now| file.settled(now));
        Ok((
            bytes,
            before.filter(|file| before == after && settled(file)),
        ))
    }
    fn read_existing_object(&self, dest: &Path, expected_len: u64) -> Result<Vec<u8>, Error> {
        let pre = fs::symlink_metadata(dest).map_err(Error::io)?;
        if !pre.is_file() || pre.file_type().is_symlink() {
            return Err(Error::new(
                "artifact_integrity",
                "existing object is not the expected regular file",
            ));
        }
        let mut file = open_nofollow(dest).map_err(|e| {
            if e.code == "invalid_store" {
                Error::new(
                    "artifact_integrity",
                    "existing object is not the expected regular file",
                )
            } else {
                e
            }
        })?;
        let md = file.metadata().map_err(Error::io)?;
        if !md.is_file() || md.len() != expected_len {
            return Err(Error::new(
                "artifact_integrity",
                "existing object is not the expected regular file",
            ));
        }
        read_bounded(&mut file, self.max_artifact_bytes.min(expected_len))
    }
    pub(crate) fn authorize(&self, r: &ArtifactRef) -> Result<(), Error> {
        self.check()?;
        validate_ref(r)?;
        if !self.warming && !self.grants.contains(r) {
            return Err(Error::new(
                "artifact_access_denied",
                "artifact is not explicitly granted",
            ));
        }
        if r.byte_length > self.max_artifact_bytes {
            return Err(Error::new("limit_exceeded", "artifact exceeds byte limit"));
        }
        Ok(())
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
        let mut file = open_nofollow(&path).map_err(|e| {
            if e.code == "invalid_store" {
                Error::new(
                    "artifact_integrity",
                    "model must be a regular file with pinned byte length",
                )
            } else {
                e
            }
        })?;
        let fd_md = file.metadata().map_err(Error::io)?;
        if !fd_md.is_file() || fd_md.len() != r.byte_length {
            return Err(Error::new(
                "artifact_integrity",
                "model must be a regular file with pinned byte length",
            ));
        }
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
        if self.warming {
            return Err(Error::new("unsupported", "a warm-up writes nothing"));
        }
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
            verify(&r, &self.read_existing_object(&dest, r.byte_length)?)?;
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
                    verify(&r, &self.read_existing_object(&dest, r.byte_length)?)?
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
fn open_nofollow(path: &Path) -> Result<fs::File, Error> {
    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    opts.open(path).map_err(|e| {
        #[cfg(unix)]
        if e.raw_os_error() == Some(libc::ELOOP) {
            return Error::new("invalid_store", "artifact must be a regular file");
        }
        Error::io(e)
    })
}
fn read_bounded(file: &mut fs::File, max_bytes: u64) -> Result<Vec<u8>, Error> {
    let mut bytes = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(Error::io)?;
    if bytes.len() as u64 > max_bytes {
        return Err(Error::new(
            "artifact_integrity",
            "artifact length differs from reference or exceeds limit",
        ));
    }
    Ok(bytes)
}
fn validate_ref_shape(r: &ArtifactRef) -> Result<(), Error> {
    if r.sha256.len() != 64
        || !r
            .sha256
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        || r.schema_version == 0
    {
        return Err(Error::new(
            "invalid_artifact_ref",
            "invalid sha256 or schema version",
        ));
    }
    Ok(())
}
/// A reference is checked before its bytes are read: a version this processor does not
/// advertise is `unsupported`.
fn validate_ref(r: &ArtifactRef) -> Result<(), Error> {
    validate_ref_shape(r)?;
    if r.schema_version > max_schema_version(&r.schema_id) {
        return Err(Error::new(
            "unsupported",
            format!(
                "{} version {} is not an advertised artifact version",
                r.schema_id, r.schema_version
            ),
        ));
    }
    Ok(())
}
/// Version 2 exists only for the chapter-slice analysis outputs (feature cast.chapter_slice.v1)
/// and for candidates with genders (feature cast.candidate_gender.v1).
fn max_schema_version(schema_id: &str) -> u32 {
    match schema_id {
        "whisperbook.segmentation"
        | "whisperbook.mentions"
        | "whisperbook.attribution"
        | "whisperbook.cast_candidates" => 2,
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
pub(crate) fn nested_refs(v: &Value, out: &mut Vec<ArtifactRef>) -> Result<(), Error> {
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

#[cfg(test)]
mod verified_input_tests {
    use super::*;
    use serde_json::json;

    fn put(ctx: &ExecutionContext, name: &str, extra: Value) -> ArtifactRef {
        let mut value = json!({"schema_id":name,"schema_version":1});
        value
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        ctx.write_json(name, &value).unwrap()
    }

    #[test]
    fn verified_cache_checks_full_refs_grants_cancellation_and_new_sessions() {
        let dir = tempfile::tempdir().unwrap();
        let writer = ExecutionContext::new(dir.path(), vec![]).unwrap();
        let child = put(&writer, "whisperbook.source_snapshot", json!({}));
        let parent = put(
            &writer,
            "whisperbook.raw_book",
            json!({"source_snapshot":child}),
        );
        let mut alias = child.clone();
        alias.schema_id = "whisperbook.raw_book".into();
        let mut wrong_length = child.clone();
        wrong_length.byte_length += 1;
        let ctx = ExecutionContext::new(
            dir.path(),
            vec![
                child.clone(),
                parent.clone(),
                alias.clone(),
                wrong_length.clone(),
            ],
        )
        .unwrap();
        let mut inputs = VerifiedInputs::new(&ctx);
        let first = inputs.json(&parent).unwrap();
        assert!(Arc::ptr_eq(&first, &inputs.json(&parent).unwrap()));
        assert_eq!(inputs.reads[&child], 1);
        assert_eq!(inputs.json(&alias).unwrap_err().code, "invalid_artifact");
        assert_eq!(
            inputs.json(&wrong_length).unwrap_err().code,
            "artifact_integrity"
        );
        let mut ungranted = child.clone();
        ungranted.media_type = "application/octet-stream".into();
        assert_eq!(
            inputs.json(&ungranted).unwrap_err().code,
            "artifact_access_denied"
        );
        ctx.cancelled.store(true, Ordering::Relaxed);
        assert_eq!(inputs.json(&parent).unwrap_err().code, "cancelled");
        ctx.cancelled.store(false, Ordering::Relaxed);
        fs::write(dir.path().join("objects").join(&child.sha256), b"corrupt").unwrap();
        // Already verified immutable data is a snapshot only within this session.
        assert!(inputs.json(&parent).is_ok());
        assert_eq!(
            VerifiedInputs::new(&ctx).json(&parent).unwrap_err().code,
            "artifact_integrity"
        );
        // Public reads never inherit invocation cache receipts.
        assert_eq!(
            ctx.read_closure(&parent).unwrap_err().code,
            "artifact_integrity"
        );
    }

    #[test]
    fn incomplete_transitive_verification_is_never_cached() {
        let dir = tempfile::tempdir().unwrap();
        let writer = ExecutionContext::new(dir.path(), vec![]).unwrap();
        let child = put(&writer, "whisperbook.source_snapshot", json!({}));
        let parent = put(
            &writer,
            "whisperbook.raw_book",
            json!({"source_snapshot":child}),
        );
        let ctx = ExecutionContext::new(dir.path(), vec![parent.clone()]).unwrap();
        let mut inputs = VerifiedInputs::new(&ctx);
        for _ in 0..2 {
            assert_eq!(
                inputs.json(&parent).unwrap_err().code,
                "artifact_access_denied"
            );
            assert!(!inputs.completed.contains(&parent));
            assert!(!inputs.parsed.contains_key(&parent));
        }
    }

    #[test]
    fn valid_digest_does_not_excuse_noncanonical_json_and_corruption_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = br#"{ "schema_id":"whisperbook.source_snapshot", "schema_version":1 }"#;
        let r = ArtifactRef {
            schema_id: "whisperbook.source_snapshot".into(),
            schema_version: 1,
            sha256: digest(bytes),
            media_type: "application/json".into(),
            byte_length: bytes.len() as u64,
        };
        let ctx = ExecutionContext::new(dir.path(), vec![r.clone()]).unwrap();
        fs::write(dir.path().join("objects").join(&r.sha256), bytes).unwrap();
        assert_eq!(
            VerifiedInputs::new(&ctx).json(&r).unwrap_err().code,
            "invalid_artifact"
        );
        let mut corrupt = bytes.to_vec();
        corrupt[3] = b'X';
        fs::write(dir.path().join("objects").join(&r.sha256), corrupt).unwrap();
        assert_eq!(
            VerifiedInputs::new(&ctx).json(&r).unwrap_err().code,
            "artifact_integrity"
        );
    }

    #[test]
    fn cache_eviction_and_oversized_fallback_preserve_valid_inputs() {
        let dir = tempfile::tempdir().unwrap();
        let writer = ExecutionContext::new(dir.path(), vec![]).unwrap();
        let a = put(&writer, "whisperbook.source_snapshot", json!({"label":"a"}));
        let b = put(&writer, "whisperbook.source_snapshot", json!({"label":"b"}));
        let ctx = ExecutionContext::new(dir.path(), vec![a.clone(), b.clone()]).unwrap();
        let mut inputs = VerifiedInputs::new(&ctx);
        inputs.cache_limit = a.byte_length;
        let expected = inputs.json(&a).unwrap();
        inputs.json(&b).unwrap();
        assert!(!inputs.parsed.contains_key(&a));
        assert_eq!(inputs.json(&a).unwrap(), expected);
        assert_eq!(inputs.reads[&a], 2);
        inputs.cache_limit = 0;
        inputs.forget_parsed(&a);
        assert_eq!(inputs.json(&a).unwrap(), expected);
        assert!(!inputs.parsed.contains_key(&a));
    }

    #[cfg(unix)]
    #[test]
    fn unverified_symlink_input_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let writer = ExecutionContext::new(dir.path(), vec![]).unwrap();
        let r = put(&writer, "whisperbook.source_snapshot", json!({}));
        let object = dir.path().join("objects").join(&r.sha256);
        let moved = dir.path().join("moved");
        fs::rename(&object, &moved).unwrap();
        std::os::unix::fs::symlink(moved, object).unwrap();
        let ctx = ExecutionContext::new(dir.path(), vec![r.clone()]).unwrap();
        assert_eq!(
            VerifiedInputs::new(&ctx).json(&r).unwrap_err().code,
            "invalid_store"
        );
    }
}
