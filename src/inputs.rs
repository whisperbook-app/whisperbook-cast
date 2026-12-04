//! An explicit, short-lived snapshot of this invocation's verified inputs.
use crate::{rules, store::VerifiedInputs, *};
use std::{
    collections::{HashMap, VecDeque},
    ops::Deref,
    sync::{Arc, Weak},
};

/// Validated, indexed readings this process built, per store root, newest last. A book's
/// chapter calls all name the same reading book; each one used to decode, validate and index
/// all of it again. An entry is used only when `VerifiedInputs::trust_verified` accepts the
/// reading's closure for the invocation at hand (its grants, and files unchanged since).
pub(crate) type ProcessReadings = VecDeque<(
    (std::path::PathBuf, ArtifactRef),
    Arc<ValidatedReading>,
    usize,
)>;
// Two books at a time in a worker. Tests run in parallel in one process, each with its own
// store, so a test build keeps more entries; `admit` is tested with the real limits.
const PROCESS_READINGS: usize = if cfg!(test) { 1024 } else { 2 };
const PROCESS_READING_BYTES: usize = 512 * 1024 * 1024;
static PROCESS_READINGS_CACHE: std::sync::Mutex<ProcessReadings> =
    std::sync::Mutex::new(VecDeque::new());
fn process_readings<T>(f: impl FnOnce(&mut ProcessReadings) -> T) -> T {
    f(&mut PROCESS_READINGS_CACHE
        .lock()
        .unwrap_or_else(|e| e.into_inner()))
}

/// Test only: forgets what this process verified and decoded for one store.
#[cfg(test)]
pub(crate) fn forget_process_inputs(root: &std::path::Path) {
    process_readings(|p| p.retain(|((r, _), _, _)| r != root));
    crate::store::forget_process_verified(root);
}

pub(crate) struct ValidatedReading {
    book: ReadingBook,
    pub(crate) index: rules::BookIndex,
}
impl ValidatedReading {
    /// Indexes a book that `rules::validate_book` has accepted. A chapter slice enters
    /// here as its one-chapter view: it is held by the operation and never cached.
    pub(crate) fn new(book: ReadingBook) -> Self {
        let index = rules::BookIndex::new(&book);
        Self { book, index }
    }
}
impl Deref for ValidatedReading {
    type Target = ReadingBook;
    fn deref(&self) -> &Self::Target {
        &self.book
    }
}

pub(crate) struct InputSession<'a> {
    context: &'a ExecutionContext,
    pub(crate) verified: VerifiedInputs<'a>,
    typed: HashMap<ArtifactRef, CachedInput>,
    // Eviction must not duplicate immutable data still held by this operation
    // (e.g. attribute's outer book). Weak references retain no book contents.
    // Keys are bounded by the invocation's at most 1024 declared grants.
    active: HashMap<ArtifactRef, WeakInput>,
    order: VecDeque<ArtifactRef>,
    cached_bytes: usize,
    cache_limit: usize,
    // Whether `read` and `verify` take the transitive closure of an artifact (whole-book
    // analysis, cast.reconcile, cast.describe) or the one artifact named (chapter-slice
    // analysis, whose dereferenced set stops there). The typed readers below always take
    // the closure, so nothing verified less ever enters the caches.
    closure: bool,
}
impl<'a> InputSession<'a> {
    pub(crate) fn new(context: &'a ExecutionContext) -> Self {
        Self {
            context,
            verified: VerifiedInputs::new(context),
            typed: HashMap::new(),
            active: HashMap::new(),
            order: VecDeque::new(),
            cached_bytes: 0,
            cache_limit: 128 * 1024 * 1024,
            closure: true,
        }
    }
    /// Sets what the operation dereferences, once its payload is known. Without the
    /// closure a read is an uncached `ExecutionContext::read_json`: grant, cancellation,
    /// size, regular-file, SHA-256, envelope and canonical JSON checks of that artifact
    /// alone, and no reference inside it is read or required to be granted.
    pub(crate) fn dereference_closure(&mut self, closure: bool) {
        self.closure = closure;
    }
    fn cache(&mut self, r: &ArtifactRef, value: TypedInput, bytes: usize) {
        self.active.insert(r.clone(), value.downgrade());
        // Include both owned cache keys, Arc counters and conservative hash/
        // queue allocation overhead, in addition to typed data and indexes.
        let bytes = bytes + 2 * reference_bytes(r) + 1024;
        if bytes > self.cache_limit {
            return;
        }
        while self.cached_bytes + bytes > self.cache_limit {
            let oldest = self.order.pop_front().expect("typed cache has an entry");
            if let Some(entry) = self.typed.remove(&oldest) {
                self.cached_bytes -= entry.bytes;
            }
        }
        self.cached_bytes += bytes;
        self.order.push_back(r.clone());
        self.typed.insert(r.clone(), CachedInput { value, bytes });
    }
    #[cfg(test)]
    pub(crate) fn set_test_cache_limit(&mut self, bytes: usize) {
        self.cache_limit = bytes;
    }
    #[cfg(test)]
    pub(crate) fn test_cached_bytes(&self) -> usize {
        self.cached_bytes
    }
    pub(crate) fn read<T: serde::de::DeserializeOwned>(
        &mut self,
        r: &ArtifactRef,
        schema: &str,
    ) -> Result<T, Error> {
        if self.closure {
            return self.read_closure(r, schema);
        }
        expect_json(r, schema)?;
        serde_json::from_value(self.context.read_json(r)?)
            .map_err(|e| Error::new("invalid_request", e.to_string()))
    }
    /// Verifies a declared artifact that the operation does not decode.
    pub(crate) fn verify(&mut self, r: &ArtifactRef) -> Result<(), Error> {
        if self.closure {
            self.verified.json(r).map(drop)
        } else {
            self.context.read_json(r).map(drop)
        }
    }
    fn read_closure<T: serde::de::DeserializeOwned>(
        &mut self,
        r: &ArtifactRef,
        schema: &str,
    ) -> Result<T, Error> {
        expect_json(r, schema)?;
        let value = self.verified.json(r)?;
        T::deserialize(value.as_ref()).map_err(|e| Error::new("invalid_request", e.to_string()))
    }
    pub(crate) fn reading(&mut self, r: &ArtifactRef) -> Result<Arc<ValidatedReading>, Error> {
        self.context.authorize(r)?;
        if let Some(CachedInput {
            value: TypedInput::Reading(book),
            ..
        }) = self.typed.get(r)
        {
            return Ok(book.clone());
        }
        if let Some(WeakInput::Reading(book)) = self.active.get(r) {
            if let Some(book) = book.upgrade() {
                return Ok(book);
            }
        }
        expect_json(r, "whisperbook.reading_book")?;
        let key = (self.context.root().to_path_buf(), r.clone());
        let known = process_readings(|p| {
            p.iter()
                .find(|(k, _, _)| *k == key)
                .map(|(_, book, bytes)| (book.clone(), *bytes))
        });
        if let Some((book, bytes)) = known {
            if self.verified.trust_verified(r)? {
                self.cache(r, TypedInput::Reading(book.clone()), bytes);
                return Ok(book);
            }
            process_readings(|p| p.retain(|(k, _, _)| *k != key));
        }
        let book: ReadingBook = self.read_closure(r, "whisperbook.reading_book")?;
        rules::validate_book(&book)?;
        self.context.check()?;
        let book = Arc::new(ValidatedReading::new(book));
        self.verified.forget_parsed(r);
        let bytes = reading_bytes(&book) + book.index.retained_bytes();
        self.cache(r, TypedInput::Reading(book.clone()), bytes);
        process_readings(|p| {
            admit(
                p,
                (key, book.clone(), bytes),
                PROCESS_READINGS,
                PROCESS_READING_BYTES,
            )
        });
        Ok(book)
    }
    pub(crate) fn segmentation(
        &mut self,
        r: &ArtifactRef,
        reading: &ArtifactRef,
    ) -> Result<Arc<Segmentation>, Error> {
        self.context.authorize(r)?;
        if let Some(CachedInput {
            value: TypedInput::Segmentation(seg),
            ..
        }) = self.typed.get(r)
        {
            if &seg.reading_book != reading {
                return Err(Error::new(
                    "incompatible_inputs",
                    "segmentation belongs to another reading book",
                ));
            }
            return Ok(seg.clone());
        }
        if let Some(WeakInput::Segmentation(seg)) = self.active.get(r) {
            if let Some(seg) = seg.upgrade() {
                if &seg.reading_book != reading {
                    return Err(Error::new(
                        "incompatible_inputs",
                        "segmentation belongs to another reading book",
                    ));
                }
                return Ok(seg);
            }
        }
        let seg: Segmentation = self.read_closure(r, "whisperbook.segmentation")?;
        let book = self.reading(reading)?;
        rules::validate_segmentation_indexed(&book, &book.index, &seg, reading)?;
        self.context.check()?;
        let seg = Arc::new(seg);
        self.cache(
            r,
            TypedInput::Segmentation(seg.clone()),
            segmentation_bytes(&seg),
        );
        Ok(seg)
    }
    pub(crate) fn mentions(&mut self, r: &ArtifactRef) -> Result<Arc<Mentions>, Error> {
        self.context.authorize(r)?;
        if let Some(CachedInput {
            value: TypedInput::Mentions(mentions),
            ..
        }) = self.typed.get(r)
        {
            return Ok(mentions.clone());
        }
        if let Some(WeakInput::Mentions(mentions)) = self.active.get(r) {
            if let Some(mentions) = mentions.upgrade() {
                return Ok(mentions);
            }
        }
        let mentions: Mentions = self.read_closure(r, "whisperbook.mentions")?;
        let book = self.reading(&mentions.reading_book)?;
        let seg = self.segmentation(&mentions.segmentation, &mentions.reading_book)?;
        rules::validate_mentions(&book, &book.index, &seg, &mentions)?;
        self.context.check()?;
        let mentions = Arc::new(mentions);
        self.cache(
            r,
            TypedInput::Mentions(mentions.clone()),
            mentions_bytes(&mentions),
        );
        Ok(mentions)
    }
}

/// Keeps the newest `max_count` readings within `max_bytes`; a reading larger than that is
/// not kept at all.
pub(crate) fn admit(
    p: &mut ProcessReadings,
    entry: (
        (std::path::PathBuf, ArtifactRef),
        Arc<ValidatedReading>,
        usize,
    ),
    max_count: usize,
    max_bytes: usize,
) {
    p.retain(|(k, _, _)| *k != entry.0);
    if entry.2 > max_bytes {
        return;
    }
    p.push_back(entry);
    while p.len() > max_count || p.iter().map(|(_, _, b)| b).sum::<usize>() > max_bytes {
        p.pop_front();
    }
}

// Charges include Vec capacities and owned strings, not serialized byte lengths.
// Coverage remains a JSON value and therefore needs its own allocation charge.
enum TypedInput {
    Reading(Arc<ValidatedReading>),
    Segmentation(Arc<Segmentation>),
    Mentions(Arc<Mentions>),
}
impl TypedInput {
    fn downgrade(&self) -> WeakInput {
        match self {
            Self::Reading(book) => WeakInput::Reading(Arc::downgrade(book)),
            Self::Segmentation(seg) => WeakInput::Segmentation(Arc::downgrade(seg)),
            Self::Mentions(mentions) => WeakInput::Mentions(Arc::downgrade(mentions)),
        }
    }
}
enum WeakInput {
    Reading(Weak<ValidatedReading>),
    Segmentation(Weak<Segmentation>),
    Mentions(Weak<Mentions>),
}
struct CachedInput {
    value: TypedInput,
    bytes: usize,
}
fn expect_json(r: &ArtifactRef, schema: &str) -> Result<(), Error> {
    if r.schema_id != schema || r.media_type != "application/json" {
        return Err(Error::new(
            "invalid_artifact_ref",
            format!("expected {schema} application/json"),
        ));
    }
    Ok(())
}
fn reference_bytes(r: &ArtifactRef) -> usize {
    std::mem::size_of::<ArtifactRef>()
        + r.schema_id.capacity()
        + r.sha256.capacity()
        + r.media_type.capacity()
}
fn json_heap(value: &Value) -> usize {
    match value {
        Value::String(s) => s.capacity(),
        Value::Array(a) => {
            a.capacity() * std::mem::size_of::<Value>() + a.iter().map(json_heap).sum::<usize>()
        }
        // Even a singleton BTreeMap allocates a whole node. Charge a full
        // conservative node per entry, including unused slots and pointers.
        Value::Object(m) => m
            .iter()
            .map(|(k, v)| 1024 + k.capacity() + json_heap(v))
            .sum(),
        _ => 0,
    }
}
fn reading_bytes(book: &ValidatedReading) -> usize {
    std::mem::size_of::<ValidatedReading>()
        + book.schema_id.capacity()
        + book.language.capacity()
        + reference_bytes(&book.raw_book)
        + book.source_map.capacity() * std::mem::size_of::<SourceMapEntry>()
        + book
            .source_map
            .iter()
            .map(|s| s.block_id.capacity() + s.raw_block_id.capacity())
            .sum::<usize>()
        + book.chapters.capacity() * std::mem::size_of::<Chapter>()
        + book
            .chapters
            .iter()
            .map(|c| {
                c.chapter_id.capacity()
                    + c.title.capacity()
                    + c.block_ids.capacity() * std::mem::size_of::<String>()
                    + c.block_ids.iter().map(String::capacity).sum::<usize>()
            })
            .sum::<usize>()
        + book.blocks.capacity() * std::mem::size_of::<Block>()
        + book
            .blocks
            .iter()
            .map(|b| {
                b.block_id.capacity()
                    + b.text.capacity()
                    + b.role.capacity()
                    + b.source_ranges.capacity() * std::mem::size_of::<Range>()
            })
            .sum::<usize>()
        + json_heap(&book.coverage)
}
fn segmentation_bytes(seg: &Segmentation) -> usize {
    std::mem::size_of::<Segmentation>()
        + seg.schema_id.capacity()
        + seg.chapter_id.capacity()
        + reference_bytes(&seg.reading_book)
        + seg.spans.capacity() * std::mem::size_of::<Span>()
        + seg
            .spans
            .iter()
            .map(|s| s.span_id.capacity() + s.block_id.capacity() + s.kind.capacity())
            .sum::<usize>()
}
fn mentions_bytes(mentions: &Mentions) -> usize {
    std::mem::size_of::<Mentions>()
        + mentions.schema_id.capacity()
        + mentions.chapter_id.capacity()
        + reference_bytes(&mentions.reading_book)
        + reference_bytes(&mentions.segmentation)
        + mentions.mentions.capacity() * std::mem::size_of::<Mention>()
        + mentions
            .mentions
            .iter()
            .map(|m| {
                m.mention_id.capacity()
                    + m.block_id.capacity()
                    + m.text.capacity()
                    + m.kind.capacity()
            })
            .sum::<usize>()
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    #[test]
    fn reconciliation_across_distinct_books_evicts_typed_data_and_falls_back_without_rejection() {
        let dir = tempfile::tempdir().unwrap();
        let writer = ExecutionContext::new(dir.path(), vec![]).unwrap();
        let source = writer
            .write_json(
                "whisperbook.source_snapshot",
                &json!({"schema_id":"whisperbook.source_snapshot","schema_version":1}),
            )
            .unwrap();
        let raw = writer.write_json("whisperbook.raw_book", &json!({"schema_id":"whisperbook.raw_book","schema_version":1,"source_snapshot":source})).unwrap();
        let mut grants = vec![source, raw.clone()];
        let mut sets = vec![];
        for i in 0..12 {
            let book = ReadingBook {
                schema_id: "whisperbook.reading_book".into(),
                schema_version: 1,
                raw_book: raw.clone(),
                source_map: vec![],
                language: "en".into(),
                chapters: vec![Chapter {
                    chapter_id: format!("ch{i}"),
                    title: format!("Book {i}"),
                    block_ids: vec![format!("b{i}")],
                }],
                blocks: vec![Block {
                    block_id: format!("b{i}"),
                    text: format!("Alice {}", "narration ".repeat(512)),
                    role: "narration".into(),
                    source_ranges: vec![],
                }],
                coverage: json!({"status":"partial"}),
            };
            let reading = writer
                .write_json("whisperbook.reading_book", &book)
                .unwrap();
            let seg = Segmentation {
                schema_id: "whisperbook.segmentation".into(),
                schema_version: 1,
                reading_book: reading.clone(),
                chapter_id: format!("ch{i}"),
                spans: vec![Span {
                    span_id: format!("s{i}"),
                    block_id: format!("b{i}"),
                    range: Range { start: 0, end: 5 },
                    kind: "narration".into(),
                }],
            };
            let segmentation = writer.write_json("whisperbook.segmentation", &seg).unwrap();
            let mentions = Mentions {
                schema_id: "whisperbook.mentions".into(),
                schema_version: 1,
                reading_book: reading.clone(),
                segmentation: segmentation.clone(),
                chapter_id: format!("ch{i}"),
                mentions: vec![Mention {
                    mention_id: format!("m{i}"),
                    block_id: format!("b{i}"),
                    range: Range { start: 0, end: 5 },
                    text: "Alice".into(),
                    kind: "name".into(),
                }],
            };
            let reference = writer
                .write_json("whisperbook.mentions", &mentions)
                .unwrap();
            grants.extend([reading, segmentation, reference.clone()]);
            sets.push((reference, mentions));
        }
        let ctx = ExecutionContext::new(dir.path(), grants.clone()).unwrap();
        let request = Request {
            operation_id: "cast.reconcile".into(),
            operation_version: 1,
            payload: json!({"mention_sets":sets.iter().map(|(r,_)| r).collect::<Vec<_>>()}),
            input_artifacts: grants,
            required_features: vec![],
            execution_profile: ExecutionProfile {
                profile_id: "default".into(),
                adapter_id: "whisperbook-cast".into(),
                adapter_version: crate::ADAPTER_VERSION.into(),
                model_assets: vec![],
                settings: Default::default(),
            },
        };
        let expected = writer
            .write_json(
                "whisperbook.cast_candidates",
                &RuleEngine.reconcile(sets.clone()).unwrap(),
            )
            .unwrap();
        let mut inputs = InputSession::new(&ctx);
        inputs.cache_limit = 24 * 1024;
        assert_eq!(
            run_with_inputs(&request, &ctx, &mut inputs).unwrap().0,
            expected
        );
        assert!(inputs.cached_bytes <= inputs.cache_limit);
        assert!(inputs.typed.len() < sets.len());
        assert!(!inputs.typed.contains_key(&sets[0].1.reading_book));
        assert!(inputs
            .typed
            .values()
            .any(|entry| matches!(entry.value, TypedInput::Reading(_))));
        assert!(inputs
            .typed
            .values()
            .any(|entry| matches!(entry.value, TypedInput::Segmentation(_))));
        assert!(inputs
            .typed
            .values()
            .any(|entry| matches!(entry.value, TypedInput::Mentions(_))));
        assert_eq!(
            inputs.mentions(&sets[0].0).unwrap().mentions[0].text,
            "Alice"
        );
        assert!(inputs.cached_bytes <= inputs.cache_limit);
        // Every typed object is oversized for this budget: execution still
        // produces byte-identical candidates using transient validated data.
        let mut uncached = InputSession::new(&ctx);
        uncached.cache_limit = 1;
        assert_eq!(
            run_with_inputs(&request, &ctx, &mut uncached).unwrap().0,
            expected
        );
        assert_eq!(uncached.cached_bytes, 0);
        assert!(uncached.typed.is_empty());
    }
}

#[cfg(test)]
mod active_owner_tests {
    use super::*;

    #[test]
    fn active_validated_inputs_survive_cache_eviction_and_oversize_bypass() {
        let dir = tempfile::tempdir().unwrap();
        let writer = ExecutionContext::new(dir.path(), vec![]).unwrap();
        let source = writer
            .write_json(
                "whisperbook.source_snapshot",
                &json!({"schema_id":"whisperbook.source_snapshot","schema_version":1}),
            )
            .unwrap();
        let raw=writer.write_json("whisperbook.raw_book",&json!({"schema_id":"whisperbook.raw_book","schema_version":1,"source_snapshot":source})).unwrap();
        let book = ReadingBook {
            schema_id: "whisperbook.reading_book".into(),
            schema_version: 1,
            raw_book: raw.clone(),
            source_map: vec![],
            language: "en".into(),
            chapters: vec![Chapter {
                chapter_id: "ch".into(),
                title: "Synthetic".into(),
                block_ids: vec!["b".into()],
            }],
            blocks: vec![Block {
                block_id: "b".into(),
                text: format!("Alice {}", "narration ".repeat(1024)),
                role: "narration".into(),
                source_ranges: vec![],
            }],
            coverage: json!({"status":"partial"}),
        };
        let reading = writer
            .write_json("whisperbook.reading_book", &book)
            .unwrap();
        let segmentation = writer
            .write_json(
                "whisperbook.segmentation",
                &Segmentation {
                    schema_id: "whisperbook.segmentation".into(),
                    schema_version: 1,
                    reading_book: reading.clone(),
                    chapter_id: "ch".into(),
                    spans: vec![Span {
                        span_id: "s".into(),
                        block_id: "b".into(),
                        range: Range { start: 0, end: 5 },
                        kind: "narration".into(),
                    }],
                },
            )
            .unwrap();
        let mentions = writer
            .write_json(
                "whisperbook.mentions",
                &Mentions {
                    schema_id: "whisperbook.mentions".into(),
                    schema_version: 1,
                    reading_book: reading.clone(),
                    segmentation: segmentation.clone(),
                    chapter_id: "ch".into(),
                    mentions: vec![Mention {
                        mention_id: "m".into(),
                        block_id: "b".into(),
                        range: Range { start: 0, end: 5 },
                        text: "Alice".into(),
                        kind: "name".into(),
                    }],
                },
            )
            .unwrap();
        let mut other_book = book.clone();
        other_book.chapters[0].title = "Another synthetic reading".into();
        let other = writer
            .write_json("whisperbook.reading_book", &other_book)
            .unwrap();
        let ctx = ExecutionContext::new(
            dir.path(),
            vec![
                source,
                raw,
                reading.clone(),
                segmentation.clone(),
                mentions.clone(),
                other.clone(),
            ],
        )
        .unwrap();
        for oversized in [false, true] {
            forget_process_inputs(ctx.root());
            let mut inputs = InputSession::new(&ctx);
            let book = inputs.reading(&reading).unwrap();
            inputs.cache_limit = if oversized {
                1
            } else {
                inputs.typed[&reading].bytes + 64
            };
            if oversized {
                inputs.typed.clear();
                inputs.order.clear();
                inputs.cached_bytes = 0;
            }
            let seg = inputs.segmentation(&segmentation, &reading).unwrap();
            let mention_set = inputs.mentions(&mentions).unwrap();
            let pressure = inputs.reading(&other).unwrap();
            assert!(!inputs.typed.contains_key(&reading));
            assert!(Arc::ptr_eq(&book, &inputs.reading(&reading).unwrap()));
            assert!(Arc::ptr_eq(
                &seg,
                &inputs.segmentation(&segmentation, &reading).unwrap()
            ));
            assert!(Arc::ptr_eq(
                &mention_set,
                &inputs.mentions(&mentions).unwrap()
            ));
            assert_eq!(inputs.verified.reads[&reading], 1);
            assert!(inputs.cached_bytes <= inputs.cache_limit);
            ctx.cancelled
                .store(true, std::sync::atomic::Ordering::Relaxed);
            assert!(matches!(inputs.reading(&reading),Err(Error {code,..}) if code=="cancelled"));
            ctx.cancelled
                .store(false, std::sync::atomic::Ordering::Relaxed);
            drop((book, seg, mention_set, pressure));
            inputs.typed.clear();
            inputs.order.clear();
            inputs.cached_bytes = 0;
            // Weak receipts keep no contents alive. An ownerless miss takes this process's
            // verified reading while its files are unchanged, and verifies and decodes again
            // once the process has forgotten it.
            inputs.reading(&reading).unwrap();
            assert_eq!(inputs.verified.reads[&reading], 1);
            forget_process_inputs(ctx.root());
            inputs.typed.clear();
            inputs.order.clear();
            inputs.cached_bytes = 0;
            inputs.reading(&reading).unwrap();
            assert_eq!(inputs.verified.reads[&reading], 2);
        }
    }
}

#[cfg(test)]
mod dereference_tests {
    use super::*;

    #[test]
    fn a_named_only_read_stops_at_the_artifact_and_typed_readers_keep_the_closure() {
        let dir = tempfile::tempdir().unwrap();
        let writer = ExecutionContext::new(dir.path(), vec![]).unwrap();
        let source = writer
            .write_json(
                "whisperbook.source_snapshot",
                &json!({"schema_id":"whisperbook.source_snapshot","schema_version":1}),
            )
            .unwrap();
        let raw = writer.write_json("whisperbook.raw_book", &json!({"schema_id":"whisperbook.raw_book","schema_version":1,"source_snapshot":source})).unwrap();
        let reading = writer
            .write_json(
                "whisperbook.reading_book",
                &ReadingBook {
                    schema_id: "whisperbook.reading_book".into(),
                    schema_version: 1,
                    raw_book: raw.clone(),
                    source_map: vec![],
                    language: "en".into(),
                    chapters: vec![],
                    blocks: vec![],
                    coverage: json!({"status":"partial"}),
                },
            )
            .unwrap();
        // The source snapshot the raw book names is not granted.
        let ctx = ExecutionContext::new(dir.path(), vec![raw.clone(), reading.clone()]).unwrap();
        let mut inputs = InputSession::new(&ctx);
        let denied = |r: Result<Value, Error>| r.unwrap_err().code == "artifact_access_denied";
        assert!(denied(inputs.read(&raw, "whisperbook.raw_book")));
        assert_eq!(
            inputs.verify(&raw).unwrap_err().code,
            "artifact_access_denied"
        );
        let closure_reads = inputs.verified.reads[&raw];

        inputs.dereference_closure(false);
        let value: Value = inputs.read(&raw, "whisperbook.raw_book").unwrap();
        assert_eq!(value["source_snapshot"], json!(source));
        inputs.verify(&raw).unwrap();
        // Named-only reads leave no receipt and no cached tree behind.
        assert_eq!(inputs.verified.reads[&raw], closure_reads);
        assert!(inputs.typed.is_empty());
        // The typed readers and their caches take the closure whatever the mode.
        assert!(
            matches!(inputs.reading(&reading), Err(Error { code, .. }) if code == "artifact_access_denied")
        );
        assert!(inputs.typed.is_empty());

        // The checks of the one artifact still hold: kind, grant, cancellation, integrity.
        let code = |r: Result<Value, Error>| r.unwrap_err().code;
        assert_eq!(
            code(inputs.read(&raw, "whisperbook.reading_book")),
            "invalid_artifact_ref"
        );
        assert_eq!(
            code(inputs.read(&source, "whisperbook.source_snapshot")),
            "artifact_access_denied"
        );
        ctx.cancelled
            .store(true, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(code(inputs.read(&raw, "whisperbook.raw_book")), "cancelled");
        assert_eq!(inputs.verify(&raw).unwrap_err().code, "cancelled");
        ctx.cancelled
            .store(false, std::sync::atomic::Ordering::Relaxed);
        std::fs::write(dir.path().join("objects").join(&raw.sha256), b"corrupt").unwrap();
        assert_eq!(
            code(inputs.read(&raw, "whisperbook.raw_book")),
            "artifact_integrity"
        );
        assert_eq!(inputs.verify(&raw).unwrap_err().code, "artifact_integrity");
    }
}
