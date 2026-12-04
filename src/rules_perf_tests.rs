//! Scaling & determinism regression tests for the v2 chapter-slice rule engine.
use super::*;

fn reference() -> ArtifactRef {
    ArtifactRef {
        schema_id: "whisperbook.chapter_slice".into(),
        schema_version: ARTIFACT_SCHEMA_VERSION,
        sha256: "a".repeat(64),
        media_type: "application/json".into(),
        byte_length: 1,
    }
}

fn manual_fixture(parts: Vec<Vec<(String, &str)>>) -> (ChapterSlice, Segmentation) {
    let mut blocks = vec![];
    let mut spans = vec![];
    for (i, parts) in parts.into_iter().enumerate() {
        let block_id = format!("b{i}");
        let mut text = String::new();
        for (j, (part, kind)) in parts.into_iter().enumerate() {
            let start = text.len();
            text.push_str(&part);
            spans.push(Span {
                span_id: format!("s{i}-{j}"),
                block_id: block_id.clone(),
                range: Range {
                    start,
                    end: text.len(),
                },
                kind: kind.into(),
            });
        }
        blocks.push(SliceBlock {
            block_id,
            text,
            role: "narration".into(),
            language: None,
            language_ranges: None,
            style_ranges: None,
        });
    }
    let slice = ChapterSlice {
        schema_id: "whisperbook.chapter_slice".into(),
        schema_version: ARTIFACT_SCHEMA_VERSION,
        chapter_id: "ch".into(),
        title: "Synthetic".into(),
        language: "fr".into(),
        extent: "chapter".into(),
        blocks,
    };
    let seg = Segmentation {
        schema_id: "whisperbook.segmentation".into(),
        schema_version: ARTIFACT_SCHEMA_VERSION,
        chapter_slice: reference(),
        chapter_id: "ch".into(),
        spans,
    };
    (slice, seg)
}

#[test]
fn long_dialogue_run_preserves_every_span_and_boundary_evidence() {
    let run = 32768;
    let mut parts = vec![("Alice said, ".into(), "narration")];
    parts.extend((0..run).map(|_| ("“Hi.” ".into(), "dialogue")));
    let (slice, seg) = manual_fixture(vec![parts]);
    let cast = Candidates {
        schema_id: "whisperbook.cast_candidates".into(),
        schema_version: ARTIFACT_SCHEMA_VERSION,
        mention_sets: vec![],
        base_cast: None,
        candidates: vec![Candidate {
            candidate_id: "z-alice".into(),
            labels: vec!["Alice".into()],
            evidence: vec![],
            gender: Gender::Female,
        }],
        storyteller_gender: Gender::Unknown,
    };
    let actual = attribute(&slice, &seg, &cast).unwrap();
    assert_eq!(actual.len(), seg.spans.len());
    for (span, decision) in seg.spans.iter().zip(actual.iter()).skip(1) {
        assert_eq!(decision.span_id, span.span_id);
        assert_eq!(decision.speaker_kind, SpeakerKind::Candidate);
        assert_eq!(decision.candidate_id.as_deref(), Some("z-alice"));
        assert_eq!(decision.gender_hint, None);
        assert_eq!(decision.evidence.len(), 1);
        assert_eq!(decision.evidence[0].range, Range { start: 0, end: 10 });
    }
}

#[test]
fn non_prose_roles_never_emit_dialogue_spans() {
    let text = "Alice said, “One. Two!”";
    for role in ["heading", "note", "furniture", "table"] {
        let slice = ChapterSlice {
            schema_id: "whisperbook.chapter_slice".into(),
            schema_version: ARTIFACT_SCHEMA_VERSION,
            chapter_id: "ch".into(),
            title: "".into(),
            language: "en".into(),
            extent: "chapter".into(),
            blocks: vec![SliceBlock {
                block_id: "b0".into(),
                text: text.into(),
                role: role.into(),
                language: None,
                language_ranges: None,
                style_ranges: None,
            }],
        };
        let spans = segment(&slice, "ch").unwrap();
        assert!(
            spans.iter().all(|s| s.kind == "narration"),
            "role={role} emitted dialogue"
        );
    }
}
