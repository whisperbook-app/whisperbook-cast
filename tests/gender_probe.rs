//! Manual gender probe over an external reading-book JSON file (splits chapters into v2 slices).
//!
//! `WB_GENDER_PROBE=/path/reading_book.json cargo test --release --test gender_probe -- --ignored --nocapture`
use serde_json::{json, Value};
use std::time::Instant;
use whisperbook_cast::*;

fn call(
    dir: &std::path::Path,
    grants: &mut Vec<ArtifactRef>,
    op: &str,
    payload: Value,
) -> (ArtifactRef, Value) {
    let inv = Invocation {
        execution_id: "probe".into(),
        attempt_id: "a".into(),
        request: Request {
            operation_id: op.into(),
            operation_version: OPERATION_VERSION,
            payload,
            input_artifacts: grants.clone(),
            required_features: vec![],
            execution_profile: ExecutionProfile {
                profile_id: "default".into(),
                adapter_id: ADAPTER_ID.into(),
                adapter_version: ADAPTER_VERSION.into(),
                model_assets: vec![],
                semantic_settings: Default::default(),
                runtime_hints: None,
            },
        },
        limits: None,
    };
    let ctx = ExecutionContext::new(dir, grants.clone()).unwrap();
    let events = execute(&inv, &ctx);
    let last = serde_json::to_value(events.last().unwrap()).unwrap();
    assert_eq!(last["type"], "completed", "{op}: {last}");
    let r: ArtifactRef = serde_json::from_value(last["result"]["output_refs"][0].clone()).unwrap();
    grants.push(r.clone());
    let value = (*ExecutionContext::new(dir, grants.clone())
        .unwrap()
        .read_json_value(&r, &r.schema_id)
        .unwrap())
    .clone();
    (r, value)
}

#[test]
#[ignore = "needs WB_GENDER_PROBE, a reading book JSON outside the repository"]
fn gender_probe() {
    let path = std::path::PathBuf::from(std::env::var("WB_GENDER_PROBE").expect("WB_GENDER_PROBE"));
    let input: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let ctx = ExecutionContext::new(dir.path(), vec![]).unwrap();
    let blocks_by_id: std::collections::HashMap<&str, &Value> = input["blocks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| (b["block_id"].as_str().unwrap(), b))
        .collect();
    let mut grants = vec![];
    let mut sets = vec![];
    for chapter in input["chapters"].as_array().unwrap() {
        let chapter_id = chapter["chapter_id"].as_str().unwrap();
        let blocks: Vec<Value> = chapter["block_ids"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|bid| blocks_by_id.get(bid.as_str().unwrap()))
            .map(|b| {
                json!({
                    "block_id": b["block_id"],
                    "text": b["text"],
                    "role": b["role"]
                })
            })
            .collect();
        let slice = ctx
            .write_json(
                "whisperbook.chapter_slice",
                &json!({
                    "schema_id": "whisperbook.chapter_slice",
                    "schema_version": ARTIFACT_SCHEMA_VERSION,
                    "chapter_id": chapter_id,
                    "title": chapter["title"],
                    "language": input["language"],
                    "extent": "chapter",
                    "blocks": blocks
                }),
            )
            .unwrap();
        grants.push(slice.clone());
        let (seg, _) = call(
            dir.path(),
            &mut grants,
            "cast.segment",
            json!({"chapter_slice": slice, "chapter_id": chapter_id}),
        );
        let (m, _) = call(
            dir.path(),
            &mut grants,
            "cast.mentions",
            json!({"chapter_slice": slice, "segmentation": seg}),
        );
        sets.push(m);
    }
    let started = Instant::now();
    let (_, cast) = call(
        dir.path(),
        &mut grants,
        "cast.reconcile",
        json!({"mention_sets": sets}),
    );
    println!(
        "storyteller_gender={} candidates={} elapsed={:?}",
        cast["storyteller_gender"],
        cast["candidates"].as_array().unwrap().len(),
        started.elapsed()
    );
}
