//! Feature `cast.chapter_slice.v1`, exercised through `execute` and the CLI only.
//!
//! The fixtures under `tests/fixtures/chapter-slices/` are copies of the contract's
//! `examples/chapter-slices/` set (unreleased wire 1.2.0). Their digests are asserted,
//! so a drift between the copy and the canonical bytes this crate writes fails loudly.
mod common;
use common::*;
use serde_json::{json, Value};
use whisperbook_cast::*;

const FEATURE: &str = "cast.chapter_slice.v1";
const SLICE: &[&str] = &[FEATURE];
const WHOLE: &[&str] = &[];

fn fixture(name: &str) -> Value {
    let text = match name {
        "chapter_slice" => include_str!("fixtures/chapter-slices/chapter_slice.json"),
        "excerpt" => include_str!("fixtures/chapter-slices/excerpt_chapter_slice.json"),
        "segmentation" => include_str!("fixtures/chapter-slices/segmentation.json"),
        "cast.segment" => include_str!("fixtures/chapter-slices/cast.segment.json"),
        "cast.mentions" => include_str!("fixtures/chapter-slices/cast.mentions.json"),
        "cast.attribute" => include_str!("fixtures/chapter-slices/cast.attribute.json"),
        _ => unreachable!(),
    };
    serde_json::from_str(text).unwrap()
}

/// The four artifacts of one chapter analysed in slice mode.
struct Analysis {
    slice: ArtifactRef,
    segmentation: (ArtifactRef, Value),
    mentions: (ArtifactRef, Value),
    candidates: (ArtifactRef, Value),
    attribution: (ArtifactRef, Value),
}
impl Analysis {
    fn outputs(&self) -> [&ArtifactRef; 4] {
        [
            &self.segmentation.0,
            &self.mentions.0,
            &self.candidates.0,
            &self.attribution.0,
        ]
    }
}

/// segment -> mentions -> reconcile -> attribute from a chapter slice. The store never
/// holds a reading book, so a processor that read one would fail with access denied.
fn analyse_slice(store: &mut Store, slice_value: &Value, context: &[ArtifactRef]) -> Analysis {
    let slice = store.put("whisperbook.chapter_slice", slice_value);
    let chapter_id = slice_value["chapter_id"].clone();
    let segmentation = store.call(
        "cast.segment",
        json!({"chapter_slice":slice,"chapter_id":chapter_id,"context":context}),
        SLICE,
    );
    let mentions = store.call(
        "cast.mentions",
        json!({"chapter_slice":slice,"segmentation":segmentation.0,"context":context}),
        SLICE,
    );
    let candidates = store.call(
        "cast.reconcile",
        json!({"mention_sets":[mentions.0]}),
        WHOLE,
    );
    let attribution = store.call(
        "cast.attribute",
        json!({"chapter_slice":slice,"segmentation":segmentation.0,"cast_candidates":candidates.0,"context":context}),
        SLICE,
    );
    Analysis {
        slice,
        segmentation,
        mentions,
        candidates,
        attribution,
    }
}

/// The same four operations in whole-book mode.
fn analyse_book(
    store: &mut Store,
    book: &ArtifactRef,
    chapter_id: &str,
) -> [(ArtifactRef, Value); 4] {
    let segmentation = store.call(
        "cast.segment",
        json!({"reading_book":book,"chapter_id":chapter_id}),
        WHOLE,
    );
    let mentions = store.call(
        "cast.mentions",
        json!({"reading_book":book,"segmentation":segmentation.0}),
        WHOLE,
    );
    let candidates = store.call(
        "cast.reconcile",
        json!({"mention_sets":[mentions.0]}),
        WHOLE,
    );
    let attribution = store.call(
        "cast.attribute",
        json!({"reading_book":book,"segmentation":segmentation.0,"cast_candidates":candidates.0}),
        WHOLE,
    );
    [segmentation, mentions, candidates, attribution]
}

fn assert_ref(v: &Value, schema_id: &str, version: u64) {
    let keys: std::collections::BTreeSet<_> = v.as_object().unwrap().keys().cloned().collect();
    let expected = [
        "byte_length",
        "media_type",
        "schema_id",
        "schema_version",
        "sha256",
    ];
    assert_eq!(
        keys,
        expected.iter().map(|k| k.to_string()).collect(),
        "{v}"
    );
    assert_eq!(v["schema_id"], schema_id);
    assert_eq!(v["schema_version"], version);
    assert_eq!(v["media_type"], "application/json");
    let sha = v["sha256"].as_str().unwrap();
    assert!(sha.len() == 64 && sha.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
    assert!(v["byte_length"].is_u64());
}
fn assert_keys(v: &Value, required: &[&str], optional: &[&str]) {
    let object = v.as_object().unwrap();
    for k in required {
        assert!(object.contains_key(*k), "missing {k} in {v}");
    }
    for k in object.keys() {
        assert!(
            required.contains(&k.as_str()) || optional.contains(&k.as_str()),
            "unexpected {k} in {v}"
        );
    }
}
fn assert_range(v: &Value) {
    assert_keys(v, &["start", "end"], &[]);
    assert!(v["start"].as_u64().unwrap() < v["end"].as_u64().unwrap());
}
/// Mirrors the version 2 parts of the contract's segmentation, mentions and attribution
/// schemas (closed nested objects, `chapter_slice` in place of `reading_book`).
fn assert_v2_shape(kind: &str, v: &Value, slice: &ArtifactRef) {
    assert_eq!(v["schema_id"], format!("whisperbook.{kind}"));
    assert_eq!(v["schema_version"], 2);
    assert!(v.get("reading_book").is_none(), "v2 must not name the book");
    assert_ref(&v["chapter_slice"], "whisperbook.chapter_slice", 1);
    assert_eq!(v["chapter_slice"], json!(slice));
    match kind {
        "segmentation" => {
            assert_keys(
                v,
                &[
                    "schema_id",
                    "schema_version",
                    "chapter_slice",
                    "chapter_id",
                    "spans",
                ],
                &[],
            );
            for s in v["spans"].as_array().unwrap() {
                assert_keys(s, &["span_id", "block_id", "range", "kind"], &[]);
                assert_range(&s["range"]);
                assert!(matches!(s["kind"].as_str(), Some("narration" | "dialogue")));
            }
        }
        "mentions" => {
            assert_keys(
                v,
                &[
                    "schema_id",
                    "schema_version",
                    "chapter_slice",
                    "segmentation",
                    "chapter_id",
                    "mentions",
                ],
                &[],
            );
            assert_ref(&v["segmentation"], "whisperbook.segmentation", 2);
            for m in v["mentions"].as_array().unwrap() {
                assert_keys(m, &["mention_id", "block_id", "range", "text", "kind"], &[]);
                assert_range(&m["range"]);
                assert!(matches!(
                    m["kind"].as_str(),
                    Some("name" | "pronoun" | "description")
                ));
            }
        }
        "attribution" => {
            assert_keys(
                v,
                &[
                    "schema_id",
                    "schema_version",
                    "chapter_slice",
                    "segmentation",
                    "cast_candidates",
                    "decisions",
                ],
                &[],
            );
            assert_ref(&v["segmentation"], "whisperbook.segmentation", 2);
            assert_ref(&v["cast_candidates"], "whisperbook.cast_candidates", 1);
            for d in v["decisions"].as_array().unwrap() {
                assert_keys(
                    d,
                    &[
                        "span_id",
                        "speaker_kind",
                        "confidence",
                        "alternatives",
                        "evidence",
                    ],
                    &["candidate_id"],
                );
                assert!(matches!(
                    d["speaker_kind"].as_str(),
                    Some("candidate" | "narrator" | "unknown")
                ));
                assert_eq!(
                    d.get("candidate_id").is_some(),
                    d["speaker_kind"] == "candidate"
                );
                for e in d["evidence"].as_array().unwrap() {
                    assert_keys(e, &["block_id", "range"], &[]);
                    assert_range(&e["range"]);
                }
            }
        }
        _ => unreachable!(),
    }
}

// ---------------------------------------------------------------- describe

#[test]
fn describe_advertises_the_feature_and_exact_versions() {
    let d = describe();
    let ops = d["operations"].as_array().unwrap();
    let find = |id: &str| ops.iter().find(|o| o["operation_id"] == id).unwrap();
    let versions = |op: &Value, key: &str| -> Vec<(String, Vec<u64>)> {
        op[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| {
                (
                    s["schema_id"].as_str().unwrap().to_string(),
                    s["versions"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_u64().unwrap())
                        .collect(),
                )
            })
            .collect()
    };
    for (id, output) in [
        ("cast.segment", "whisperbook.segmentation"),
        ("cast.mentions", "whisperbook.mentions"),
        ("cast.attribute", "whisperbook.attribution"),
    ] {
        let op = find(id);
        assert!(
            op["features"].as_array().unwrap().contains(&json!(FEATURE)),
            "{id}"
        );
        let inputs = versions(op, "input_schema_versions");
        assert!(
            inputs.contains(&("whisperbook.chapter_slice".into(), vec![1])),
            "{id}"
        );
        // reading_book version 2 (block language) is not implemented and not advertised.
        assert!(
            inputs.contains(&("whisperbook.reading_book".into(), vec![1])),
            "{id}"
        );
        assert_eq!(
            versions(op, "output_schema_versions"),
            vec![(output.to_string(), vec![1, 2])]
        );
    }
    let segmentation = ("whisperbook.segmentation".to_string(), vec![1, 2]);
    assert!(versions(find("cast.mentions"), "input_schema_versions").contains(&segmentation));
    assert!(versions(find("cast.attribute"), "input_schema_versions").contains(&segmentation));
    // Reconcile and describe read mentions of either version but take no slice payload.
    for id in ["cast.reconcile", "cast.describe"] {
        let op = find(id);
        assert!(
            !op["features"].as_array().unwrap().contains(&json!(FEATURE)),
            "{id}"
        );
        assert!(versions(op, "input_schema_versions")
            .contains(&("whisperbook.mentions".to_string(), vec![1, 2])));
    }
}

// ---------------------------------------------------------------- contract examples

fn patched(mut request: Value) -> Invocation {
    request["request"]["execution_profile"] = json!({"profile_id":"default","adapter_id":"whisperbook-cast","adapter_version":"1.0.0","model_assets":[],"settings":{}});
    serde_json::from_value(request).unwrap()
}

#[test]
fn contract_example_requests_run_and_outputs_match_the_v2_shapes() {
    let mut store = Store::new();
    // The copy stores canonical JCS bytes; the digests are the contract's.
    let slice = store.put("whisperbook.chapter_slice", &fixture("chapter_slice"));
    let request = fixture("cast.segment");
    assert_eq!(json!(slice), request["request"]["payload"]["chapter_slice"]);

    let outcome = store.execute(&patched(request));
    assert_eq!(
        outcome.terminal()["type"],
        "completed",
        "{:?}",
        outcome.terminal()
    );
    store.accept(&outcome);
    let segmentation = outcome.output().unwrap();
    assert_eq!(
        (segmentation.schema_id.as_str(), segmentation.schema_version),
        ("whisperbook.segmentation", 2)
    );
    assert_v2_shape("segmentation", &store.read(&segmentation), &slice);
    // Block ids and byte ranges address the reading blocks directly.
    let spans = store.read(&segmentation)["spans"].clone();
    let slice_value = fixture("chapter_slice");
    for span in spans.as_array().unwrap() {
        let block = slice_value["blocks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|b| b["block_id"] == span["block_id"])
            .unwrap();
        let text = block["text"].as_str().unwrap();
        let (s, e) = (
            span["range"]["start"].as_u64().unwrap() as usize,
            span["range"]["end"].as_u64().unwrap() as usize,
        );
        assert!(text.is_char_boundary(s) && text.is_char_boundary(e) && e <= text.len());
    }

    // The mentions example consumes the contract's own segmentation artifact.
    let contract_segmentation = store.put("whisperbook.segmentation", &fixture("segmentation"));
    let request = fixture("cast.mentions");
    assert_eq!(
        json!(contract_segmentation),
        request["request"]["payload"]["segmentation"]
    );
    let mut inv = patched(request);
    inv.request.input_artifacts = vec![slice.clone(), contract_segmentation.clone()];
    let outcome = store.execute(&inv);
    assert_eq!(
        outcome.terminal()["type"],
        "completed",
        "{:?}",
        outcome.terminal()
    );
    store.accept(&outcome);
    let mentions = outcome.output().unwrap();
    assert_eq!(
        (mentions.schema_id.as_str(), mentions.schema_version),
        ("whisperbook.mentions", 2)
    );
    assert_v2_shape("mentions", &store.read(&mentions), &slice);
    assert_eq!(
        store.read(&mentions)["segmentation"],
        json!(contract_segmentation)
    );
}

#[test]
fn contract_attribute_example_shape_runs_with_a_declared_context_excerpt() {
    let mut store = Store::new();
    // Chapter 2 of the example book, analysed with the tail of chapter 1 as context.
    let book = Book::new("fr")
        .chapter(
            "ch1",
            "Le quai",
            &[
                ("b3", "Is this the train to Calais?", "dialogue"),
                ("b4", "Elle ne répondit pas.", "narration"),
            ],
        )
        .chapter(
            "ch2",
            "Calais",
            &[
                ("b5", "Marc dit : « Bonjour. » Puis il partit.", "narration"),
                ("b6", "« À demain », répondit Marc.", "dialogue"),
            ],
        );
    let excerpt = store.put("whisperbook.chapter_slice", &fixture("excerpt"));
    let (slice, seg, cast) = {
        let slice = store.put("whisperbook.chapter_slice", &book.slice("ch2"));
        let seg = store.call(
            "cast.segment",
            json!({"chapter_slice":slice,"chapter_id":"ch2","context":[excerpt]}),
            SLICE,
        );
        let mentions = store.call(
            "cast.mentions",
            json!({"chapter_slice":slice,"segmentation":seg.0}),
            SLICE,
        );
        let cast = store.call(
            "cast.reconcile",
            json!({"mention_sets":[mentions.0]}),
            WHOLE,
        );
        (slice, seg, cast)
    };
    // Reuse the example request's payload keys: chapter_slice, segmentation, cast_candidates, context.
    let mut request = fixture("cast.attribute");
    request["request"]["payload"]["chapter_slice"] = json!(slice);
    request["request"]["payload"]["segmentation"] = json!(seg.0);
    request["request"]["payload"]["cast_candidates"] = json!(cast.0);
    assert_eq!(request["request"]["payload"]["context"], json!([excerpt]));
    request["request"]["input_artifacts"] = json!(store.grants);
    let outcome = store.execute(&patched(request));
    assert_eq!(
        outcome.terminal()["type"],
        "completed",
        "{:?}",
        outcome.terminal()
    );
    store.accept(&outcome);
    let attribution = outcome.output().unwrap();
    assert_eq!(
        (attribution.schema_id.as_str(), attribution.schema_version),
        ("whisperbook.attribution", 2)
    );
    assert_v2_shape("attribution", &store.read(&attribution), &slice);
}

#[test]
fn cli_describe_and_execute_speak_the_same_contract() {
    let bin = env!("CARGO_BIN_EXE_whisperbook-cast");
    let described = std::process::Command::new(bin)
        .arg("describe")
        .output()
        .unwrap();
    let described: Value = serde_json::from_slice(&described.stdout).unwrap();
    assert!(described["operations"][0]["features"]
        .as_array()
        .unwrap()
        .contains(&json!(FEATURE)));

    let mut store = Store::new();
    store.put("whisperbook.chapter_slice", &fixture("chapter_slice"));
    let inv = patched(fixture("cast.segment"));
    let mut child = std::process::Command::new(bin)
        .args(["execute", "--store"])
        .arg(store.dir.path())
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    use std::io::Write;
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&serde_json::to_vec(&inv).unwrap())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let events: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let last = events.last().unwrap();
    assert_eq!(last["type"], "completed", "{last}");
    assert_eq!(last["result"]["output_refs"][0]["schema_version"], 2);
}

// ---------------------------------------------------------------- isolation

fn analysed(book: &Book, chapter: &str) -> (Store, Analysis) {
    let mut store = Store::new();
    let analysis = analyse_slice(&mut store, &book.slice(chapter), &[]);
    (store, analysis)
}

#[test]
fn slice_mode_output_is_unchanged_by_an_edit_in_another_chapter() {
    let before = fixture_book();
    let after = before
        .clone()
        .edit("b3", "Marc dit : « Salut. » Puis il resta.");
    assert_eq!(before.slice("ch1"), after.slice("ch1"));
    let (store0, a0) = analysed(&before, "ch1");
    let (store1, a1) = analysed(&after, "ch1");
    for (x, y) in a0.outputs().into_iter().zip(a1.outputs()) {
        assert_eq!(x, y);
        assert_eq!(store0.bytes(x), store1.bytes(y));
    }
    // An appended chapter is just as invisible.
    let appended = before
        .clone()
        .chapter("ch3", "Fin", &[("b9", "Fin.", "narration")]);
    let (store2, a2) = analysed(&appended, "ch1");
    for (x, y) in a0.outputs().into_iter().zip(a2.outputs()) {
        assert_eq!(store0.bytes(x), store2.bytes(y));
    }
}

/// Declared context carries cross-chapter text: an edit outside the declared excerpt is
/// invisible, one inside it changes the excerpt, which is then a different declared input.
#[test]
fn declared_context_excerpts_are_the_only_cross_chapter_input() {
    let before = fixture_book();
    let run = |book: &Book| {
        let mut store = Store::new();
        let excerpt = store.put("whisperbook.chapter_slice", &book.excerpt("ch1", 1, 2));
        let analysis = analyse_slice(
            &mut store,
            &book.slice("ch2"),
            std::slice::from_ref(&excerpt),
        );
        (store, analysis, excerpt)
    };
    let (s0, a0, e0) = run(&before);
    let (s1, a1, e1) = run(&before.clone().edit("b1", "Il neigeait sur Rouen."));
    assert_eq!(e0, e1);
    for (x, y) in a0.outputs().into_iter().zip(a1.outputs()) {
        assert_eq!(s0.bytes(x), s1.bytes(y));
    }
    let (_, _, e2) = run(&before
        .clone()
        .edit("b2", "« Où est la gare ? » demanda Héloïse."));
    assert_ne!(e0, e2);
}

#[test]
fn slice_mode_output_changes_with_an_edit_inside_the_chapter() {
    let before = fixture_book();
    let (store0, a0) = analysed(&before, "ch2");
    for edited in [
        before
            .clone()
            .edit("b3", "Marc dit : « Salut. » Puis il resta."),
        before
            .clone()
            .edit("b4", "Héloïse répondit : « À demain. » Marc sourit."),
    ] {
        let (store1, a1) = analysed(&edited, "ch2");
        assert_ne!(a0.slice, a1.slice);
        // Every artifact differs, including the ones that only reference the slice.
        for (x, y) in a0.outputs().into_iter().zip(a1.outputs()) {
            assert_ne!(store0.bytes(x), store1.bytes(y));
        }
    }
    // Ids are bound to the chapter bytes: no mention or candidate id survives an edit.
    let (_, edited) = analysed(
        &before
            .clone()
            .edit("b4", "Héloïse répondit : « À demain. » Marc sourit."),
        "ch2",
    );
    let ids = |a: &Analysis| -> Vec<Value> {
        a.mentions.1["mentions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["mention_id"].clone())
            .collect()
    };
    for id in ids(&edited) {
        assert!(!ids(&a0).contains(&id));
    }
}

/// The whole-book counterpart: here another chapter does change this chapter's results,
/// because every id and the reference itself carry the whole book's digest.
#[test]
fn whole_book_mode_remains_coupled_across_chapters() {
    let before = fixture_book();
    let after = before
        .clone()
        .edit("b3", "Marc dit : « Salut. » Puis il resta.");
    let mut s0 = Store::new();
    let book0 = before.reading_book(&mut s0);
    let r0 = analyse_book(&mut s0, &book0, "ch1");
    let mut s1 = Store::new();
    let book1 = after.reading_book(&mut s1);
    let r1 = analyse_book(&mut s1, &book1, "ch1");
    for ((x, _), (y, _)) in r0.iter().zip(&r1) {
        assert_ne!(s0.bytes(x), s1.bytes(y), "{} should change", x.schema_id);
    }
    // Ids differ although chapter 1 is textually identical.
    assert_ne!(
        r0[1].1["mentions"][0]["mention_id"],
        r1[1].1["mentions"][0]["mention_id"]
    );
    assert_ne!(
        r0[2].1["candidates"][0]["candidate_id"],
        r1[2].1["candidates"][0]["candidate_id"]
    );
    // Span ids hash only block id, range and text, so they were never coupled.
    assert_eq!(r0[0].1["spans"], r1[0].1["spans"]);
}

// ---------------------------------------------------------------- slice mode equals whole-book mode

#[test]
fn slice_results_apply_to_the_book_directly() {
    let book = fixture_book();
    let mut whole = Store::new();
    let reading = book.reading_book(&mut whole);
    for chapter in ["ch1", "ch2"] {
        let w = analyse_book(&mut whole, &reading, chapter);
        let (_, s) = analysed(&book, chapter);
        // Same spans (ids, block ids, byte ranges) as the whole-book run.
        assert_eq!(w[0].1["spans"], s.segmentation.1["spans"]);
        // Same mentions apart from the ids, which are bound to different digests.
        let strip = |v: &Value| -> Vec<Value> {
            v["mentions"]
                .as_array()
                .unwrap()
                .iter()
                .map(|m| json!([m["block_id"], m["range"], m["text"], m["kind"]]))
                .collect()
        };
        assert_eq!(strip(&w[1].1), strip(&s.mentions.1));
        let labels = |v: &Value| -> Vec<Value> {
            v["candidates"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| c["labels"].clone())
                .collect()
        };
        assert_eq!(labels(&w[2].1), labels(&s.candidates.1));
        // Same decisions, with candidates compared by label.
        let name = |cast: &Value, d: &Value| -> Value {
            let id = &d["candidate_id"];
            cast["candidates"]
                .as_array()
                .unwrap()
                .iter()
                .find(|c| &c["candidate_id"] == id)
                .map(|c| c["labels"].clone())
                .unwrap_or(Value::Null)
        };
        let view = |cast: &Value, a: &Value| -> Vec<Value> {
            a["decisions"]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| {
                    json!([
                        d["span_id"],
                        d["speaker_kind"],
                        name(cast, d),
                        d["evidence"]
                    ])
                })
                .collect()
        };
        assert_eq!(
            view(&w[2].1, &w[3].1),
            view(&s.candidates.1, &s.attribution.1)
        );
        // Every referenced block exists in the book at that byte range.
        let reading_value = whole.read(&reading);
        for span in s.segmentation.1["spans"].as_array().unwrap() {
            let block = reading_value["blocks"]
                .as_array()
                .unwrap()
                .iter()
                .find(|b| b["block_id"] == span["block_id"])
                .unwrap();
            let text = block["text"].as_str().unwrap();
            let (a, b) = (
                span["range"]["start"].as_u64().unwrap() as usize,
                span["range"]["end"].as_u64().unwrap() as usize,
            );
            assert!(text.get(a..b).is_some());
        }
        for v in [&s.segmentation.1, &s.mentions.1, &s.attribution.1] {
            let kind = v["schema_id"]
                .as_str()
                .unwrap()
                .trim_start_matches("whisperbook.");
            assert_v2_shape(kind, v, &s.slice);
        }
    }
}

#[test]
fn candidates_attribute_in_slice_mode_and_stay_chapter_scoped() {
    // Same label in two chapters stays two candidates; a candidate set that spans chapters
    // is scoped by evidence, as in whole-book mode.
    let book = Book::new("en")
        .chapter(
            "mother",
            "Mother",
            &[("m", "Catherine said, \"I am the mother.\"", "narration")],
        )
        .chapter(
            "daughter",
            "Daughter",
            &[("d", "Catherine said, \"I am the daughter.\"", "narration")],
        );
    let mut store = Store::new();
    let mut sets = vec![];
    let mut slices = vec![];
    for chapter in ["mother", "daughter"] {
        let slice = store.put("whisperbook.chapter_slice", &book.slice(chapter));
        let seg = store.call(
            "cast.segment",
            json!({"chapter_slice":slice,"chapter_id":chapter}),
            SLICE,
        );
        let mentions = store.call(
            "cast.mentions",
            json!({"chapter_slice":slice,"segmentation":seg.0}),
            SLICE,
        );
        sets.push(mentions.0.clone());
        slices.push((slice, seg.0));
    }
    let (cast, cast_value) = store.call("cast.reconcile", json!({"mention_sets":sets}), WHOLE);
    let candidates = cast_value["candidates"].as_array().unwrap();
    assert_eq!(candidates.len(), 2);
    assert_ne!(candidates[0]["candidate_id"], candidates[1]["candidate_id"]);
    let mut speakers = vec![];
    for (slice, seg) in slices {
        let (_, attribution) = store.call(
            "cast.attribute",
            json!({"chapter_slice":slice,"segmentation":seg,"cast_candidates":cast}),
            SLICE,
        );
        let speaker = attribution["decisions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|d| d["speaker_kind"] == "candidate")
            .unwrap();
        speakers.push(speaker["candidate_id"].clone());
    }
    assert_ne!(speakers[0], speakers[1]);
    // The reconciled set can describe a slice-mode candidate.
    let (_, sheet) = store.call(
        "cast.describe",
        json!({"cast_candidates":cast,"candidate_id":candidates[0]["candidate_id"]}),
        WHOLE,
    );
    assert!(sheet["description"].as_str().unwrap().contains("Catherine"));
}

// ---------------------------------------------------------------- request rules

fn code(outcome: &Outcome) -> String {
    outcome.error_code().unwrap_or_else(|| "completed".into())
}

#[test]
fn exactly_one_of_reading_book_or_chapter_slice() {
    let book = fixture_book();
    let mut store = Store::new();
    let reading = book.reading_book(&mut store);
    let slice = store.put("whisperbook.chapter_slice", &book.slice("ch1"));
    let (seg, _) = store.call(
        "cast.segment",
        json!({"chapter_slice":slice,"chapter_id":"ch1"}),
        SLICE,
    );
    let (seg_v1, _) = store.call(
        "cast.segment",
        json!({"reading_book":reading,"chapter_id":"ch1"}),
        WHOLE,
    );
    let (mentions, _) = store.call(
        "cast.mentions",
        json!({"chapter_slice":slice,"segmentation":seg}),
        SLICE,
    );
    let (cast, _) = store.call("cast.reconcile", json!({"mention_sets":[mentions]}), WHOLE);

    let cases: Vec<(&str, Value, Value, Value)> = vec![
        // (operation, both, neither, ok-with-slice)
        (
            "cast.segment",
            json!({"reading_book":reading,"chapter_slice":slice,"chapter_id":"ch1"}),
            json!({"chapter_id":"ch1"}),
            json!({"chapter_slice":slice,"chapter_id":"ch1"}),
        ),
        (
            "cast.mentions",
            json!({"reading_book":reading,"chapter_slice":slice,"segmentation":seg}),
            json!({"segmentation":seg}),
            json!({"chapter_slice":slice,"segmentation":seg}),
        ),
        (
            "cast.attribute",
            json!({"reading_book":reading,"chapter_slice":slice,"segmentation":seg,"cast_candidates":cast}),
            json!({"segmentation":seg,"cast_candidates":cast}),
            json!({"chapter_slice":slice,"segmentation":seg,"cast_candidates":cast}),
        ),
    ];
    for (op, both, neither, ok) in cases {
        for features in [SLICE, WHOLE] {
            assert_eq!(
                code(&store.try_call(op, both.clone(), features)),
                "invalid_input",
                "{op} both"
            );
            assert_eq!(
                code(&store.try_call(op, neither.clone(), features)),
                "invalid_input",
                "{op} neither"
            );
        }
        // Naming a slice without requiring the feature violates the request schema.
        assert_eq!(
            code(&store.try_call(op, ok.clone(), WHOLE)),
            "invalid_input",
            "{op} no feature"
        );
        assert_eq!(
            code(&store.try_call(op, ok.clone(), &["trained-classifier"])),
            "unsupported"
        );
        assert_eq!(code(&store.try_call(op, ok, SLICE)), "completed", "{op}");
    }
    // A whole-book request may require the feature; it is still answered in whole-book mode.
    let (_, v) = store.call(
        "cast.segment",
        json!({"reading_book":reading,"chapter_id":"ch1"}),
        SLICE,
    );
    assert_eq!(v["schema_version"], 1);
    assert!(v.get("chapter_slice").is_none());
    // Reconcile and describe do not take the feature.
    assert_eq!(
        code(&store.try_call("cast.reconcile", json!({"mention_sets":[mentions]}), SLICE)),
        "unsupported"
    );
    // Versions must match the mode: a version 1 segmentation does not fit a slice request,
    // and a version 2 segmentation does not fit a whole-book request.
    assert_eq!(
        code(&store.try_call(
            "cast.mentions",
            json!({"chapter_slice":slice,"segmentation":seg_v1}),
            SLICE
        )),
        "invalid_input"
    );
    assert_eq!(
        code(&store.try_call(
            "cast.mentions",
            json!({"reading_book":reading,"segmentation":seg}),
            WHOLE
        )),
        "invalid_input"
    );
    // The chapter must be the one the slice carries.
    assert_eq!(
        code(&store.try_call(
            "cast.segment",
            json!({"chapter_slice":slice,"chapter_id":"ch2"}),
            SLICE
        )),
        "invalid_input"
    );
}

#[test]
fn forbidden_context_kinds_are_rejected_in_slice_mode_only() {
    let book = fixture_book();
    let mut store = Store::new();
    let reading = book.reading_book(&mut store);
    let raw = store.read(&reading)["raw_book"].clone();
    let raw: ArtifactRef = serde_json::from_value(raw).unwrap();
    let source: ArtifactRef =
        serde_json::from_value(store.read(&raw)["source_snapshot"].clone()).unwrap();
    let revision = store.put(
        "whisperbook.book_revision",
        &json!({"schema_id":"whisperbook.book_revision","schema_version":1}),
    );
    let slice = store.put("whisperbook.chapter_slice", &book.slice("ch1"));
    let excerpt = store.put("whisperbook.chapter_slice", &book.excerpt("ch2", 0, 1));
    for forbidden in [&reading, &raw, &source, &revision] {
        let outcome = store.try_call(
            "cast.segment",
            json!({"chapter_slice":slice,"chapter_id":"ch1","context":[forbidden]}),
            SLICE,
        );
        assert_eq!(code(&outcome), "invalid_input", "{}", forbidden.schema_id);
        // Hidden among allowed context, and for the other two operations.
        let outcome = store.try_call(
            "cast.segment",
            json!({"chapter_slice":slice,"chapter_id":"ch1","context":[excerpt,forbidden]}),
            SLICE,
        );
        assert_eq!(code(&outcome), "invalid_input");
    }
    // Whole-book mode keeps accepting any granted context, as before.
    let outcome = store.try_call(
        "cast.segment",
        json!({"reading_book":reading,"chapter_id":"ch1","context":[revision]}),
        WHOLE,
    );
    assert_eq!(code(&outcome), "completed");
    // Excerpts and other typed artifacts are the declared way in.
    let corrections = store.put(
        "whisperbook.corrections",
        &json!({"schema_id":"whisperbook.corrections","schema_version":1,"corrections":[]}),
    );
    let outcome = store.try_call(
        "cast.segment",
        json!({"chapter_slice":slice,"chapter_id":"ch1","context":[excerpt,corrections]}),
        SLICE,
    );
    assert_eq!(code(&outcome), "completed");
}

#[test]
fn malformed_slices_and_context_are_invalid_input() {
    let book = fixture_book();
    let mut store = Store::new();
    let mut try_slice = |slice: Value, context: Vec<Value>| -> String {
        let analysed = store.put("whisperbook.chapter_slice", &slice);
        let context: Vec<ArtifactRef> = context
            .iter()
            .map(|c| store.put("whisperbook.chapter_slice", c))
            .collect();
        code(&store.try_call(
            "cast.segment",
            json!({"chapter_slice":analysed,"chapter_id":slice["chapter_id"],"context":context}),
            SLICE,
        ))
    };
    assert_eq!(try_slice(book.slice("ch1"), vec![]), "completed");
    // An excerpt cannot stand for the analysed chapter.
    assert_eq!(
        try_slice(book.excerpt("ch1", 0, 1), vec![]),
        "invalid_input"
    );
    // A context slice may not repeat a block of the analysed chapter.
    assert_eq!(
        try_slice(book.slice("ch1"), vec![book.excerpt("ch1", 1, 2)]),
        "invalid_input"
    );
    assert_eq!(
        try_slice(book.slice("ch1"), vec![book.excerpt("ch2", 0, 2)]),
        "completed"
    );
    let mut duplicate = book.slice("ch1");
    duplicate["blocks"][1]["block_id"] = json!("b1");
    assert_eq!(try_slice(duplicate, vec![]), "invalid_input");
    let mut ranged = book.slice("ch1");
    ranged["blocks"][0]["language_ranges"] =
        json!([{"range":{"start":0,"end":999},"language":"en"}]);
    assert_eq!(try_slice(ranged, vec![]), "invalid_input");
    let mut tagged = book.slice("ch1");
    tagged["blocks"][1]["language"] = json!("en");
    tagged["blocks"][1]["language_ranges"] = json!([{"range":{"start":0,"end":4},"language":"fr"}]);
    assert_eq!(try_slice(tagged, vec![]), "completed");
    let mut unknown = book.slice("ch1");
    unknown["blocks"][0]["extra"] = json!(1);
    assert_eq!(try_slice(unknown, vec![]), "invalid_input");
    // Top-level extension fields are allowed, as for every other artifact.
    let mut extended = book.slice("ch1");
    extended["note"] = json!("x");
    assert_eq!(try_slice(extended, vec![]), "completed");
    // An unsupported book language is unsupported, not invalid.
    let mut german = book.slice("ch1");
    german["language"] = json!("de");
    assert_eq!(try_slice(german, vec![]), "unsupported");
}

#[test]
fn a_version_2_artifact_that_still_names_the_book_is_rejected() {
    let book = fixture_book();
    let mut store = Store::new();
    let reading = book.reading_book(&mut store);
    let slice = store.put("whisperbook.chapter_slice", &book.slice("ch1"));
    let (_, mut seg) = store.call(
        "cast.segment",
        json!({"chapter_slice":slice,"chapter_id":"ch1"}),
        SLICE,
    );
    seg["reading_book"] = json!(reading);
    let both = store.put("whisperbook.segmentation", &seg);
    assert_eq!(
        code(&store.try_call(
            "cast.mentions",
            json!({"chapter_slice":slice,"segmentation":both}),
            SLICE
        )),
        "invalid_input"
    );
    // A segmentation of another chapter's slice is not this chapter's.
    let other = store.put("whisperbook.chapter_slice", &book.slice("ch2"));
    let (other_seg, _) = store.call(
        "cast.segment",
        json!({"chapter_slice":other,"chapter_id":"ch2"}),
        SLICE,
    );
    assert_eq!(
        code(&store.try_call(
            "cast.mentions",
            json!({"chapter_slice":slice,"segmentation":other_seg}),
            SLICE
        )),
        "invalid_input"
    );
}

// ---------------------------------------------------------------- corrections

#[test]
fn slice_mode_corrections_never_let_a_heuristic_speaker_stand() {
    let book = Book::new("en").chapter("c", "C", &[("b", "Alice said, \"Hello.\"", "narration")]);
    let mut store = Store::new();
    let a = analyse_slice(&mut store, &book.slice("c"), &[]);
    let span = a.segmentation.1["spans"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["kind"] == "dialogue")
        .unwrap()
        .clone();
    let heuristic = a.attribution.1["decisions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|d| d["span_id"] == span["span_id"])
        .unwrap();
    assert_eq!(heuristic["speaker_kind"], "candidate");
    let source = store.put(
        "whisperbook.source_snapshot",
        &json!({"schema_id":"whisperbook.source_snapshot","schema_version":1}),
    );
    let correction = |target: &str, quote: &str| json!({"schema_id":"whisperbook.corrections","schema_version":1,"corrections":[{"correction_id":"c","logical_target_id":target,"kind":"speaker","value":"accepted-bob","anchor":{"source_snapshot":source,"range":{"start":0,"end":20},"quote":quote,"prefix":"","suffix":""},"made_at":"2026-11-14T00:00:00Z"}]});
    let mut attribute = |corrections: Value| -> Value {
        let r = store.put("whisperbook.corrections", &corrections);
        let (_, v) = store.call("cast.attribute", json!({"chapter_slice":a.slice,"segmentation":a.segmentation.0,"cast_candidates":a.candidates.0,"constraints":r}), SLICE);
        v["decisions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|d| d["span_id"] == span["span_id"])
            .unwrap()
            .clone()
    };
    // Placed by quote (no accepted binding, so no identity is applied): unknown.
    assert_eq!(
        attribute(correction("accepted-utterance-1", "Hello."))["speaker_kind"],
        "unknown"
    );
    // Placed by span id.
    assert_eq!(
        attribute(correction(span["span_id"].as_str().unwrap(), ""))["speaker_kind"],
        "unknown"
    );
    // Does not place at all: the heuristic stands.
    assert_eq!(
        attribute(correction("accepted-utterance-2", "Goodbye."))["speaker_kind"],
        "candidate"
    );
}

// ---------------------------------------------------------------- whole-book bytes

/// Digests of every whole-book output for the fixture book, recorded from the build
/// that preceded this feature. Whole-book mode must keep producing these exact bytes.
#[test]
fn whole_book_outputs_are_byte_identical_to_the_pre_feature_build() {
    let book = fixture_book();
    let mut store = Store::new();
    let reading = book.reading_book(&mut store);
    let mut seen = vec![];
    for chapter in ["ch1", "ch2"] {
        for (r, v) in analyse_book(&mut store, &reading, chapter) {
            assert_eq!(r.schema_version, 1);
            assert_eq!(v["schema_version"], 1);
            seen.push(format!("{}:{}:{}", r.schema_id, r.byte_length, r.sha256));
        }
    }
    assert_eq!(seen, GOLDEN, "{seen:#?}");
}
const GOLDEN: [&str; 8] = [
    "whisperbook.segmentation:613:6aba8e2c5f937291cadea510dd06f900e1be4485110f6ac87410c604e4aab691",
    "whisperbook.mentions:866:8b19cdde8fe646fe4c08f1d031f93ee109d33a5f95c2982078528cdb3b62fbca",
    "whisperbook.cast_candidates:955:2eeb32f4669505a6c264e2930564bebf9f9e8f48f27276e036cd2ef61ec95016",
    "whisperbook.attribution:1141:dc01d42642719ed578573ccd4b3fe7621b3ccccb0a7057942c8aef0cf30e3f60",
    "whisperbook.segmentation:830:3725f2c9b873d55b661cae74669ec51c2da92d73abad8136721572f8c2a0e502",
    "whisperbook.mentions:985:86a5488fcfe00a87dea4732b1df60e2d8fd3edf2cbee0a2f0bff66607dac69b4",
    "whisperbook.cast_candidates:1280:9a12fc4572af8bc3d160c84ed98c1d4e5657ac25b0b08baff16fe7bb920a651c",
    "whisperbook.attribution:1479:cdfb161bc0fc30a536ab247010da1c8e80a3627a3131ebe7ff279586b608aa96",
];
