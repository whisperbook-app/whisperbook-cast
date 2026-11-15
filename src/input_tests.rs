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
                adapter_version: "1.0.0".into(),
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
    let ctx = ExecutionContext::new(f.dir.path(), f.grants.clone()).unwrap();
    for chapter in 0..36 {
        let mut inputs = InputSession::new(&ctx);
        let (output, _) = run_with_inputs(&f.request(chapter), &ctx, &mut inputs).unwrap();
        // This is the real invocation seam: global candidates recursively refer
        // to all 36 chapters, regardless of the selected chapter.
        assert_eq!(inputs.verified.reads[&f.reading], 1);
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
