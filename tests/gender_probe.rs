//! Runs a host's whole-book import path (segment and mentions per chapter, one reconcile)
//! over a reading book named by `WB_GENDER_PROBE`, with `cast.candidate_gender.v1`, and
//! prints the storyteller's gender and the most mentioned candidates' genders. The book is
//! read from outside the repository and nothing of its text is printed beyond labels.
//!
//! `WB_GENDER_PROBE=/path/reading_book.json cargo test --release --test gender_probe -- --ignored --nocapture`
//!
//! The file holds a reading_book's `language`, `chapters` and `blocks`; the envelope and
//! its raw book are made here.
use serde_json::{json, Value};
use std::time::Instant;
use whisperbook_cast::*;

fn call(
    dir: &std::path::Path,
    grants: &mut Vec<ArtifactRef>,
    op: &str,
    payload: Value,
    features: &[&str],
) -> (ArtifactRef, Value) {
    let inv = Invocation {
        execution_id: "probe".into(),
        attempt_id: "a".into(),
        request: Request {
            operation_id: op.into(),
            operation_version: 1,
            payload,
            input_artifacts: grants.clone(),
            required_features: features.iter().map(|f| f.to_string()).collect(),
            execution_profile: ExecutionProfile {
                profile_id: "default".into(),
                adapter_id: "whisperbook-cast".into(),
                adapter_version: ADAPTER_VERSION.into(),
                model_assets: vec![],
                settings: Default::default(),
            },
        },
    };
    let ctx = ExecutionContext::new(dir, grants.clone()).unwrap();
    let events = execute(&inv, &ctx);
    let last = serde_json::to_value(events.last().unwrap()).unwrap();
    assert_eq!(last["type"], "completed", "{op}: {last}");
    let r: ArtifactRef = serde_json::from_value(last["result"]["output_refs"][0].clone()).unwrap();
    grants.push(r.clone());
    let value = ExecutionContext::new(dir, grants.clone())
        .unwrap()
        .read_json(&r)
        .unwrap();
    (r, value)
}

#[test]
#[ignore = "needs WB_GENDER_PROBE, a reading book (or a folder of them) outside the repository"]
fn gender_probe() {
    let path = std::path::PathBuf::from(std::env::var("WB_GENDER_PROBE").expect("WB_GENDER_PROBE"));
    if path.is_dir() {
        // One line per book: its storyteller and how many candidates got each gender.
        let mut files: Vec<_> = std::fs::read_dir(&path)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|e| e == "json"))
            .collect();
        files.sort();
        for file in files {
            let (cast, _, _) = probe(&file);
            let count = |g: &str| {
                cast["candidates"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|c| c["gender"] == g)
                    .count()
            };
            println!(
                "{} | storyteller {} | female {} male {} unknown {}",
                file.file_stem().unwrap().to_string_lossy(),
                cast["storyteller_gender"],
                count("female"),
                count("male"),
                count("unknown")
            );
            let decided: Vec<String> = cast["candidates"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|c| c["gender"] != "unknown")
                .map(|c| {
                    format!(
                        "{}={}",
                        c["labels"][0].as_str().unwrap(),
                        &c["gender"].as_str().unwrap()[..1]
                    )
                })
                .collect();
            println!("    {}", decided.join(", "));
        }
        return;
    }
    let (cast, plain_time, gendered_time) = probe(&path);
    report(&cast, plain_time, gendered_time);
}

fn probe(path: &std::path::Path) -> (Value, std::time::Duration, std::time::Duration) {
    let input: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let ctx = ExecutionContext::new(dir.path(), vec![]).unwrap();
    let source = ctx
        .write_json(
            "whisperbook.source_snapshot",
            &json!({"schema_id":"whisperbook.source_snapshot","schema_version":1}),
        )
        .unwrap();
    let raw = ctx
        .write_json("whisperbook.raw_book", &json!({"schema_id":"whisperbook.raw_book","schema_version":1,"source_snapshot":source}))
        .unwrap();
    let reading = ctx
        .write_json(
            "whisperbook.reading_book",
            &json!({"schema_id":"whisperbook.reading_book","schema_version":1,"raw_book":raw,"source_map":[],
                "language":input["language"],"chapters":input["chapters"],"blocks":input["blocks"],"coverage":{"status":"complete"}}),
        )
        .unwrap();
    let mut grants = vec![source, raw, reading.clone()];
    let mut sets = vec![];
    for chapter in input["chapters"].as_array().unwrap() {
        let (seg, _) = call(
            dir.path(),
            &mut grants,
            "cast.segment",
            json!({"reading_book":reading,"chapter_id":chapter["chapter_id"]}),
            &[],
        );
        let (m, _) = call(
            dir.path(),
            &mut grants,
            "cast.mentions",
            json!({"reading_book":reading,"segmentation":seg}),
            &[],
        );
        sets.push(m);
    }
    let started = Instant::now();
    let (_, plain) = call(
        dir.path(),
        &mut grants,
        "cast.reconcile",
        json!({"mention_sets":sets}),
        &[],
    );
    let plain_time = started.elapsed();
    let started = Instant::now();
    let (_, cast) = call(
        dir.path(),
        &mut grants,
        "cast.reconcile",
        json!({"mention_sets":sets}),
        &[CANDIDATE_GENDER_FEATURE],
    );
    let gendered_time = started.elapsed();
    assert_eq!(
        plain["candidates"].as_array().unwrap().len(),
        cast["candidates"].as_array().unwrap().len()
    );
    (cast, plain_time, gendered_time)
}

fn report(cast: &Value, plain_time: std::time::Duration, gendered_time: std::time::Duration) {
    let mut by_label: std::collections::BTreeMap<String, (usize, [usize; 3])> = Default::default();
    let mut counts = [0usize; 3];
    for c in cast["candidates"].as_array().unwrap() {
        let g = match c["gender"].as_str().unwrap() {
            "female" => 0,
            "male" => 1,
            _ => 2,
        };
        counts[g] += 1;
        let entry = by_label
            .entry(c["labels"][0].as_str().unwrap().to_string())
            .or_default();
        entry.0 += c["evidence"].as_array().unwrap().len();
        entry.1[g] += 1;
    }
    let mut ranked: Vec<_> = by_label.into_iter().collect();
    ranked.sort_by(|a, b| b.1 .0.cmp(&a.1 .0).then(a.0.cmp(&b.0)));
    println!("storyteller_gender: {}", cast["storyteller_gender"]);
    println!(
        "candidates: {} female, {} male, {} unknown (one per chapter and name in whole-book mode)",
        counts[0], counts[1], counts[2]
    );
    println!("reconcile: {plain_time:?} without the feature, {gendered_time:?} with it");
    println!("label | mentions | chapters female/male/unknown");
    for (label, (mentions, g)) in ranked.iter().take(40) {
        println!("{label} | {mentions} | {}/{}/{}", g[0], g[1], g[2]);
    }
}
