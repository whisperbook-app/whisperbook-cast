use super::*;
use std::sync::Arc;

struct BookFixture {
    dir: tempfile::TempDir,
    grants: Vec<ArtifactRef>,
    reading: ArtifactRef,
    book: ReadingBook,
    segments: Vec<(ArtifactRef, Segmentation)>,
    mentions: Vec<(ArtifactRef, Mentions)>,
    candidates: (ArtifactRef, Candidates),
}
impl BookFixture {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let writer = ExecutionContext::new(dir.path(), vec![]).unwrap();
        let source = writer
            .write_json(
                "whisperbook.source_snapshot",
                &json!({"schema_id":"whisperbook.source_snapshot","schema_version":1}),
            )
            .unwrap();
        let raw = writer.write_json("whisperbook.raw_book", &json!({"schema_id":"whisperbook.raw_book","schema_version":1,"source_snapshot":source})).unwrap();
        let book = ReadingBook {
            schema_id: "whisperbook.reading_book".into(),
            schema_version: 1,
            raw_book: raw.clone(),
            source_map: vec![],
            language: "en".into(),
            chapters: (0..36)
                .map(|i| Chapter {
                    chapter_id: format!("ch{i}"),
                    title: format!("Chapter {i}"),
                    block_ids: vec![format!("b{i}")],
                })
                .collect(),
            blocks: (0..36)
                .map(|i| Block {
                    block_id: format!("b{i}"),
                    text: "Alice said, \"Hi.\"".into(),
                    role: "narration".into(),
                    source_ranges: vec![Range { start: 0, end: 17 }],
                })
                .collect(),
            coverage: json!({"status":"complete"}),
        };
        let reading = writer
            .write_json("whisperbook.reading_book", &book)
            .unwrap();
        let mut grants = vec![source, raw, reading.clone()];
        let mut segments = vec![];
        let mut mentions = vec![];
        for i in 0..36 {
            let seg = Segmentation {
                schema_id: "whisperbook.segmentation".into(),
                schema_version: 1,
                reading_book: reading.clone(),
                chapter_id: format!("ch{i}"),
                spans: vec![
                    Span {
                        span_id: format!("s{i}n"),
                        block_id: format!("b{i}"),
                        range: Range { start: 0, end: 12 },
                        kind: "narration".into(),
                    },
                    Span {
                        span_id: format!("s{i}d"),
                        block_id: format!("b{i}"),
                        range: Range { start: 12, end: 17 },
                        kind: "dialogue".into(),
                    },
                ],
            };
            let seg_ref = writer.write_json("whisperbook.segmentation", &seg).unwrap();
            let m = Mentions {
                schema_id: "whisperbook.mentions".into(),
                schema_version: 1,
                reading_book: reading.clone(),
                segmentation: seg_ref.clone(),
                chapter_id: format!("ch{i}"),
                mentions: vec![Mention {
                    mention_id: format!("m{i}"),
                    block_id: format!("b{i}"),
                    range: Range { start: 0, end: 5 },
                    text: "Alice".into(),
                    kind: "name".into(),
                }],
            };
            let m_ref = writer.write_json("whisperbook.mentions", &m).unwrap();
            grants.extend([seg_ref.clone(), m_ref.clone()]);
            segments.push((seg_ref, seg));
            mentions.push((m_ref, m));
        }
        let cast = rules::reconcile(mentions.clone()).unwrap();
        let cast_ref = writer
            .write_json("whisperbook.cast_candidates", &cast)
            .unwrap();
        grants.push(cast_ref.clone());
        Self {
            dir,
            grants,
            reading,
            book,
            segments,
            mentions,
            candidates: (cast_ref, cast),
        }
    }
    fn request(&self, chapter: usize) -> Request {
        Request {
            operation_id: "cast.attribute".into(),
            operation_version: 1,
            payload: json!({"reading_book":self.reading,"segmentation":self.segments[chapter].0,"cast_candidates":self.candidates.0}),
            input_artifacts: self.grants.clone(),
            required_features: vec![],
            execution_profile: ExecutionProfile {
                profile_id: "default".into(),
                adapter_id: "whisperbook-cast".into(),
                adapter_version: crate::ADAPTER_VERSION.into(),
                model_assets: vec![],
                settings: Default::default(),
            },
        }
    }
    fn put<T: Serialize>(&mut self, schema: &str, value: &T) -> ArtifactRef {
        let ctx = ExecutionContext::new(self.dir.path(), vec![]).unwrap();
        let r = ctx.write_json(schema, value).unwrap();
        self.grants.push(r.clone());
        r
    }
}

#[test]
fn thirty_six_chapter_global_attribution_verifies_reading_once_and_preserves_outputs() {
    let f = BookFixture::new();
    // Only settled files are taken as verified by a later call (1.5.3); without this wait the
    // later chapters read the book again whenever they start within two seconds of its writing.
    settle();
    let ctx = ExecutionContext::new(f.dir.path(), f.grants.clone()).unwrap();
    for chapter in 0..36 {
        let mut inputs = InputSession::new(&ctx);
        let (output, _) = run_with_inputs(&f.request(chapter), &ctx, &mut inputs).unwrap();
        // This is the real invocation seam: global candidates recursively refer
        // to all 36 chapters, regardless of the selected chapter. The first call reads the
        // book once; later calls of this process reuse it (see the process-cache tests).
        assert_eq!(
            inputs.verified.reads.get(&f.reading).copied().unwrap_or(0),
            usize::from(chapter == 0)
        );
        assert!(inputs.verified.reads.values().all(|&reads| reads == 1));
        let first = inputs.reading(&f.reading).unwrap();
        assert!(Arc::ptr_eq(&first, &inputs.reading(&f.reading).unwrap()));
        let mut scoped = f.candidates.1.clone();
        scoped.candidates.retain(|c| {
            c.evidence
                .iter()
                .any(|e| e.mentions == f.mentions[chapter].0)
        });
        let decisions = RuleEngine
            .attribute(&f.book, &f.segments[chapter].1, &scoped)
            .unwrap();
        let expected = Attribution {
            schema_id: "whisperbook.attribution".into(),
            schema_version: 1,
            reading_book: f.reading.clone(),
            segmentation: f.segments[chapter].0.clone(),
            cast_candidates: f.candidates.0.clone(),
            decisions,
        };
        assert_eq!(
            output,
            ctx.write_json("whisperbook.attribution", &expected)
                .unwrap()
        );
        let mut output_grants = f.grants.clone();
        output_grants.push(output.clone());
        let value = ExecutionContext::new(f.dir.path(), output_grants)
            .unwrap()
            .read_json(&output)
            .unwrap();
        assert_eq!(value["cast_candidates"], json!(f.candidates.0));
        assert_eq!(value["decisions"][1]["speaker_kind"], "candidate");
    }
    // A subsequent execution using the same public context must read again.
    std::fs::write(
        f.dir.path().join("objects").join(&f.reading.sha256),
        b"corrupt",
    )
    .unwrap();
    assert_eq!(
        run(&f.request(0), &ctx).unwrap_err().code,
        "artifact_integrity"
    );
}

#[test]
fn unrelated_chapter_invalid_ranges_and_mention_text_are_still_rejected() {
    for bad_span in [true, false] {
        let mut f = BookFixture::new();
        let mut m = f.mentions[35].1.clone();
        if bad_span {
            let mut seg = f.segments[35].1.clone();
            seg.spans[1].range.end = 99;
            m.segmentation = f.put("whisperbook.segmentation", &seg);
        } else {
            m.mentions[0].text = "Other".into();
        }
        let mentions = f.put("whisperbook.mentions", &m);
        let cast = Candidates {
            schema_id: "whisperbook.cast_candidates".into(),
            schema_version: 1,
            mention_sets: vec![mentions],
            base_cast: None,
            candidates: vec![],
            storyteller_gender: None,
        };
        f.candidates.0 = f.put("whisperbook.cast_candidates", &cast);
        let ctx = ExecutionContext::new(f.dir.path(), f.grants.clone()).unwrap();
        let err = run(&f.request(0), &ctx).unwrap_err();
        assert_eq!(err.code, "invalid_artifact");
        assert!(err
            .message
            .contains(if bad_span { "span" } else { "mention evidence" }));
    }
}

/// Run explicitly when profiling large-book cache behavior; the normal suite
/// uses the small deterministic ownership/eviction regression in inputs.rs.
#[test]
#[ignore = "large synthetic cache diagnostic; run explicitly with --release"]
fn real_shape_global_evidence_reuses_one_actively_held_reading() {
    let mut f = BookFixture::new();
    f.book.blocks[0].text = format!("Alice {}", "narration ".repeat(2_500_000));
    f.reading = f.put("whisperbook.reading_book", &f.book.clone());
    let mut sets = vec![];
    for chapter in 0..36 {
        let mut seg = f.segments[chapter].1.clone();
        seg.reading_book = f.reading.clone();
        let seg_ref = f.put("whisperbook.segmentation", &seg);
        f.segments[chapter] = (seg_ref.clone(), seg);
        let count = if chapter == 0 {
            99_834
        } else {
            842 + usize::from(chapter <= 32)
        };
        let mentions = Mentions {
            schema_id: "whisperbook.mentions".into(),
            schema_version: 1,
            reading_book: f.reading.clone(),
            segmentation: seg_ref,
            chapter_id: format!("ch{chapter}"),
            mentions: (0..count)
                .map(|i| Mention {
                    mention_id: format!("m{chapter}-{i}"),
                    block_id: format!("b{chapter}"),
                    range: Range { start: 0, end: 5 },
                    text: "Alice".into(),
                    kind: "name".into(),
                })
                .collect(),
        };
        let r = f.put("whisperbook.mentions", &mentions);
        sets.push(r);
    }
    let mut cast = Candidates {
        schema_id: "whisperbook.cast_candidates".into(),
        schema_version: 1,
        mention_sets: sets.clone(),
        base_cast: None,
        candidates: (0..9_673)
            .map(|i| Candidate {
                candidate_id: format!("candidate-{i}"),
                labels: vec!["Alice".into()],
                evidence: vec![],
                gender: None,
            })
            .collect(),
        storyteller_gender: None,
    };
    for i in 0..51_536 {
        cast.candidates[i % 9_673].evidence.push(CandidateEvidence {
            mentions: sets[0].clone(),
            mention_id: format!("m0-{}", (i * 7919) % 99_834),
        });
    }
    f.candidates.0 = f.put("whisperbook.cast_candidates", &cast);
    let ctx = ExecutionContext::new(f.dir.path(), f.grants.clone()).unwrap();
    let mut inputs = InputSession::new(&ctx);
    inputs.set_test_cache_limit(1);
    let started = std::time::Instant::now();
    let (output, _) = run_with_inputs(&f.request(35), &ctx, &mut inputs).unwrap();
    assert_eq!(inputs.verified.reads[&f.reading], 1);
    assert_eq!(inputs.test_cached_bytes(), 0);
    assert_eq!(cast.mention_sets.len(), 36);
    println!("synthetic_shape reading_bytes={} mentions=129336 candidates=9673 evidence=51536 typed_cache_budget=1 reading_reads={} seconds={:.6} output_sha256={}",f.reading.byte_length,inputs.verified.reads[&f.reading],started.elapsed().as_secs_f64(),output.sha256);
}

/// Waits until every file written so far has settled.
fn settle() {
    std::thread::sleep(store::SETTLED + std::time::Duration::from_millis(150));
}

/// A file is taken as verified only once its last change is two seconds old: a filesystem
/// stamps files from a clock that ticks, and a rewrite inside the tick of the last change
/// would keep the same times. As the Conductor and Voice do.
#[test]
fn a_book_is_recorded_only_once_its_files_have_settled() {
    let f = BookFixture::new();
    let ctx = ExecutionContext::new(f.dir.path(), f.grants.clone()).unwrap();
    let root = ctx.root().to_path_buf();
    // The same bytes written again: the reading book's file has just changed.
    let path = root.join("objects").join(&f.reading.sha256);
    std::fs::write(&path, std::fs::read(&path).unwrap()).unwrap();
    run(&f.request(0), &ctx).unwrap();
    assert!(
        !store::test_recorded(&root, &f.reading),
        "a fresh file is not recorded"
    );
    settle();
    run(&f.request(1), &ctx).unwrap();
    assert!(
        store::test_recorded(&root, &f.reading),
        "a settled file is recorded"
    );
    let reads = store::test_reads(&root, &f.reading.sha256);
    run(&f.request(2), &ctx).unwrap();
    assert_eq!(
        store::test_reads(&root, &f.reading.sha256),
        reads,
        "and kept"
    );
}

#[test]
fn later_invocations_in_the_process_reuse_a_verified_unchanged_book() {
    let f = BookFixture::new();
    settle();
    let ctx = ExecutionContext::new(f.dir.path(), f.grants.clone()).unwrap();
    for chapter in 0..36 {
        run(&f.request(chapter), &ctx).unwrap();
    }
    // The reading book and its closure are read and checked once in this process, not
    // once per chapter call.
    let root = ctx.root().to_path_buf();
    assert_eq!(store::test_reads(&root, &f.reading.sha256), 1);
    assert_eq!(store::test_reads(&root, &f.book.raw_book.sha256), 1);
}

#[test]
fn a_reused_book_still_needs_every_grant_and_an_unchanged_file() {
    let f = BookFixture::new();
    settle();
    let ctx = ExecutionContext::new(f.dir.path(), f.grants.clone()).unwrap();
    run(&f.request(0), &ctx).unwrap();
    // Without the raw book's grant, the verified closure is refused as before.
    let partial: Vec<_> = f
        .grants
        .iter()
        .filter(|g| **g != f.book.raw_book)
        .cloned()
        .collect();
    let narrow = ExecutionContext::new(f.dir.path(), partial.clone()).unwrap();
    let mut request = f.request(1);
    request.input_artifacts = partial;
    assert_eq!(
        run(&request, &narrow).unwrap_err().code,
        "artifact_access_denied"
    );
    // A file rewritten in place, at the same length, is read and checked again.
    let path = f.dir.path().join("objects").join(&f.book.raw_book.sha256);
    let mut bytes = std::fs::read(&path).unwrap();
    let last = bytes.len() - 2;
    bytes[last] ^= 1;
    std::fs::write(&path, &bytes).unwrap();
    assert_eq!(
        run(&f.request(1), &ctx).unwrap_err().code,
        "artifact_integrity"
    );
}

#[test]
fn a_process_keeps_two_readings_within_its_byte_limit() {
    let f = BookFixture::new();
    let book = Arc::new(ValidatedReading::new(f.book.clone()));
    let key = |i: u8| {
        (
            std::path::PathBuf::from(format!("/store{i}")),
            f.reading.clone(),
        )
    };
    let mut p = std::collections::VecDeque::new();
    for i in 0..3 {
        inputs::admit(&mut p, (key(i), book.clone(), 10), 2, 25);
    }
    assert_eq!(
        p.iter().map(|(k, _, _)| k.clone()).collect::<Vec<_>>(),
        vec![key(1), key(2)]
    );
    inputs::admit(&mut p, (key(3), book.clone(), 20), 2, 25);
    assert_eq!(p.len(), 1);
    inputs::admit(&mut p, (key(4), book.clone(), 26), 2, 25);
    assert_eq!(p.len(), 1);
    assert_eq!(p[0].0, key(3));
}

impl BookFixture {
    /// The whole book's reconciliation, as a host sends it at a chapter start.
    fn reconcile_payload(&self) -> Value {
        json!({"mention_sets": self.mentions.iter().map(|(r, _)| r.clone()).collect::<Vec<_>>()})
    }
    fn reconcile_request(&self) -> Request {
        let mut request = self.request(0);
        request.operation_id = "cast.reconcile".into();
        request.payload = self.reconcile_payload();
        request
    }
    fn warm_request(&self) -> WarmRequest {
        WarmRequest {
            operation_id: "cast.reconcile".into(),
            payload: self.reconcile_payload(),
        }
    }
    fn objects(&self) -> usize {
        std::fs::read_dir(self.dir.path().join("objects"))
            .unwrap()
            .count()
    }
}

/// A host warms Cast while another worker attributes the next chapter: the reconciliation that
/// follows finds the reading book decoded and its closure verified, and reads none of it again
/// (whisperbook-speaker-model, phase 4, step 5).
#[test]
fn a_warmed_process_reads_the_reading_book_once_for_the_reconciliation_after() {
    let f = BookFixture::new();
    settle();
    let report = warm(f.dir.path(), &f.warm_request()).unwrap();
    assert_eq!(report.mention_sets, 36);
    let root = std::fs::canonicalize(f.dir.path()).unwrap();
    assert_eq!(store::test_reads(&root, &f.reading.sha256), 1);
    let ctx = ExecutionContext::new(f.dir.path(), f.grants.clone()).unwrap();
    let (output, _) = run(&f.reconcile_request(), &ctx).unwrap();
    assert_eq!(output.schema_id, "whisperbook.cast_candidates");
    assert_eq!(
        store::test_reads(&root, &f.reading.sha256),
        1,
        "the reading book is not read again"
    );
    assert_eq!(store::test_reads(&root, &f.book.raw_book.sha256), 1);
}

#[test]
fn a_warm_up_writes_nothing() {
    let f = BookFixture::new();
    let before = f.objects();
    warm(f.dir.path(), &f.warm_request()).unwrap();
    assert_eq!(f.objects(), before);
    let warming = ExecutionContext::for_warm(f.dir.path()).unwrap();
    assert_eq!(
        warming
            .write_json("whisperbook.mentions", &f.mentions[0].1)
            .unwrap_err()
            .code,
        "unsupported"
    );
}

/// The warm-up reads what the named roots lead to without a grant list (the owner's "Yes, build
/// it", 2026-11-22); the reconciliation after it still needs every grant.
#[test]
fn a_warmed_book_still_needs_every_grant_of_the_reconciliation() {
    let f = BookFixture::new();
    settle();
    warm(f.dir.path(), &f.warm_request()).unwrap();
    let partial: Vec<_> = f
        .grants
        .iter()
        .filter(|g| **g != f.book.raw_book)
        .cloned()
        .collect();
    let narrow = ExecutionContext::new(f.dir.path(), partial.clone()).unwrap();
    let mut request = f.reconcile_request();
    request.input_artifacts = partial;
    assert_eq!(
        run(&request, &narrow).unwrap_err().code,
        "artifact_access_denied"
    );
}

#[test]
fn only_a_reconciliation_can_be_warmed_and_a_missing_input_is_an_error() {
    let f = BookFixture::new();
    let mut request = f.warm_request();
    request.operation_id = "cast.attribute".into();
    assert_eq!(
        warm(f.dir.path(), &request).unwrap_err().code,
        "unsupported"
    );
    let mut missing = f.mentions[0].0.clone();
    missing.sha256 = "0".repeat(64);
    let request = WarmRequest {
        operation_id: "cast.reconcile".into(),
        payload: json!({"mention_sets": [missing]}),
    };
    assert!(warm(f.dir.path(), &request).is_err());
}

#[test]
fn the_c_warm_up_answers_in_json_and_never_with_a_panic() {
    use std::ffi::{CStr, CString};
    let f = BookFixture::new();
    let path = CString::new(f.dir.path().to_str().unwrap()).unwrap();
    let call = |request: &str| unsafe {
        let request = CString::new(request).unwrap();
        let answer = ffi::wb_cast_warm(path.as_ptr(), request.as_ptr());
        assert!(!answer.is_null());
        let value: Value = serde_json::from_str(CStr::from_ptr(answer).to_str().unwrap()).unwrap();
        ffi::wb_cast_free(answer);
        value
    };
    let ok = call(
        &serde_json::to_string(
            &json!({"operation_id":"cast.reconcile","payload":f.reconcile_payload()}),
        )
        .unwrap(),
    );
    assert_eq!(ok["ok"], true);
    assert_eq!(ok["mention_sets"], 36);
    let refused = call("{not json");
    assert_eq!(refused["ok"], false);
    assert_eq!(refused["error"]["code"], "invalid_request");
    assert!(unsafe { ffi::wb_cast_warm(std::ptr::null(), path.as_ptr()) }.is_null());
}
