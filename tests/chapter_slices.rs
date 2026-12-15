//! Chapter-slice isolation, cross-chapter reconciliation, and Contracts v2.0 invariants.
mod common;
use common::{fixture_book, Book, Store};
use serde_json::{json, Value};
use whisperbook_cast::*;

#[test]
fn editing_chapter_one_never_changes_chapter_two_artifacts() {
    let original = fixture_book();
    let edited = original.clone().edit("b1", "Le soleil brillait sur Rouen.");

    let run = |book: &Book| -> (ArtifactRef, ArtifactRef, ArtifactRef, ArtifactRef) {
        let mut store = Store::new();
        let s1 = store.put("whisperbook.chapter_slice", &book.slice("ch1"));
        let s2 = store.put("whisperbook.chapter_slice", &book.slice("ch2"));
        let (seg1, _) = store.call(
            "cast.segment",
            json!({"chapter_slice": s1, "chapter_id": "ch1"}),
            &[],
        );
        let (seg2, _) = store.call(
            "cast.segment",
            json!({"chapter_slice": s2, "chapter_id": "ch2"}),
            &[],
        );
        let (m1, _) = store.call(
            "cast.mentions",
            json!({"chapter_slice": s1, "segmentation": seg1}),
            &[],
        );
        let (m2, _) = store.call(
            "cast.mentions",
            json!({"chapter_slice": s2, "segmentation": seg2}),
            &[],
        );
        (seg1, seg2, m1, m2)
    };

    let (o_seg1, o_seg2, o_m1, o_m2) = run(&original);
    let (e_seg1, e_seg2, e_m1, e_m2) = run(&edited);
    assert_ne!(o_seg1, e_seg1);
    assert_ne!(o_m1, e_m1);
    assert_eq!(o_seg2, e_seg2);
    assert_eq!(o_m2, e_m2);
}

#[test]
fn cross_chapter_reconcile_merges_nfc_names_and_is_order_independent() {
    let book = Book::new("fr")
        .chapter(
            "ch1",
            "Un",
            &[(
                "b1",
                "« Bonjour, » dit Élodie. Puis Élodie partit.",
                "narration",
            )],
        )
        .chapter(
            "ch2",
            "Deux",
            &[(
                "b2",
                "« Encore, » répondit E\u{0301}lodie. On vit E\u{0301}lodie.",
                "narration",
            )],
        );
    let mut store = Store::new();
    let s1 = store.put("whisperbook.chapter_slice", &book.slice("ch1"));
    let s2 = store.put("whisperbook.chapter_slice", &book.slice("ch2"));
    let (seg1, _) = store.call(
        "cast.segment",
        json!({"chapter_slice": s1, "chapter_id": "ch1"}),
        &[],
    );
    let (seg2, _) = store.call(
        "cast.segment",
        json!({"chapter_slice": s2, "chapter_id": "ch2"}),
        &[],
    );
    let (m1, _) = store.call(
        "cast.mentions",
        json!({"chapter_slice": s1, "segmentation": seg1}),
        &[],
    );
    let (m2, _) = store.call(
        "cast.mentions",
        json!({"chapter_slice": s2, "segmentation": seg2}),
        &[],
    );
    let (c_fwd, cv) = store.call("cast.reconcile", json!({"mention_sets": [m1, m2]}), &[]);
    let (c_rev, _) = store.call("cast.reconcile", json!({"mention_sets": [m2, m1]}), &[]);
    assert_eq!(c_fwd, c_rev);
    let candidates = cv["candidates"].as_array().unwrap();
    assert_eq!(candidates.len(), 1, "{candidates:?}");
    assert_eq!(candidates[0]["evidence"].as_array().unwrap().len(), 4);
}

#[test]
fn context_excerpt_validation_and_block_overlap_rejection() {
    let book = fixture_book();
    let mut store = Store::new();
    let s2 = store.put("whisperbook.chapter_slice", &book.slice("ch2"));
    let prev_excerpt = store.put("whisperbook.chapter_slice", &book.excerpt("ch1", 0, 2));
    let overlap_excerpt = store.put("whisperbook.chapter_slice", &book.excerpt("ch2", 0, 1));

    // Disjoint context excerpt is accepted
    let (_, seg) = store.call(
        "cast.segment",
        json!({"chapter_slice": s2, "chapter_id": "ch2", "context": [prev_excerpt]}),
        &[],
    );
    assert!(!seg["spans"].as_array().unwrap().is_empty());

    // Overlapping context excerpt is rejected with invalid_input
    let out = store.try_call(
        "cast.segment",
        json!({"chapter_slice": s2, "chapter_id": "ch2", "context": [overlap_excerpt]}),
        &[],
    );
    assert_eq!(out.error_code().as_deref(), Some("invalid_input"));

    // Excerpt as primary analysed chapter_slice is rejected
    let out = store.try_call(
        "cast.segment",
        json!({"chapter_slice": prev_excerpt, "chapter_id": "ch1"}),
        &[],
    );
    assert_eq!(out.error_code().as_deref(), Some("invalid_input"));
}

#[test]
fn open_top_level_chapter_slice_metadata_and_v2_block_roles_and_styles() {
    let mut store = Store::new();
    let mut slice = json!({
        "schema_id": "whisperbook.chapter_slice",
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "chapter_id": "ch1",
        "title": "Chapter 1",
        "language": "en",
        "extent": "chapter",
        "blocks": [
            {
                "block_id": "b0",
                "text": "Chapter I",
                "role": "heading"
            },
            {
                "block_id": "b1",
                "text": "“Whispered,” she said.",
                "role": "blockquote",
                "style_ranges": [{"range": {"start": 0, "end": "“Whispered,”".len()}, "style": "italic"}]
            },
            {
                "block_id": "b2",
                "text": "Col1 | Col2",
                "role": "table"
            }
        ]
    });
    slice["producer_extension"] = json!({"v": 1});
    let s_ref = store.put("whisperbook.chapter_slice", &slice);
    let (_, seg) = store.call(
        "cast.segment",
        json!({"chapter_slice": s_ref, "chapter_id": "ch1"}),
        &[],
    );
    let spans: &Vec<Value> = seg["spans"].as_array().unwrap();
    // Heading and table blocks never emit dialogue; blockquote does!
    assert!(spans
        .iter()
        .filter(|s| s["block_id"] == "b0" || s["block_id"] == "b2")
        .all(|s| s["kind"] == "narration"));
    assert!(spans
        .iter()
        .any(|s| s["block_id"] == "b1" && s["kind"] == "dialogue"));
}

#[test]
fn version_1_operation_and_legacy_reading_book_are_rejected() {
    let book = fixture_book();
    let mut store = Store::new();
    let s1 = store.put("whisperbook.chapter_slice", &book.slice("ch1"));
    let mut inv = store.invocation(
        "cast.segment",
        json!({"chapter_slice": s1, "chapter_id": "ch1"}),
        &[],
    );
    inv.request.operation_version = 1;
    let out = store.execute(&inv);
    assert_eq!(out.error_code().as_deref(), Some("unsupported"));

    // Legacy v1 reading_book payload is rejected cleanly
    let bad = store.try_call(
        "cast.segment",
        json!({"reading_book": s1, "chapter_id": "ch1"}),
        &[],
    );
    assert_eq!(bad.error_code().as_deref(), Some("invalid_input"));
}
