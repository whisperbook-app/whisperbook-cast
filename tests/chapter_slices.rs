//! Feature `cast.chapter_slice.v1`, exercised through `execute` and the CLI only.
//!
//! The fixtures under `tests/fixtures/chapter-slices/` are copies of the contract's
//! `examples/chapter-slices/` set (unreleased wire 1.2.0): chapter 1 (`chapter_slice`,
//! `segmentation`, `mentions`, `cast_candidates`, `attribution`), chapter 2 (`ch2_*`), the
//! context excerpt and the three request examples. The stored copy is pretty JSON; the
//! store writes canonical bytes, and the tests assert that their digests are the contract's,
//! so a drift between the copy and the canonical bytes fails loudly.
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
        "mentions" => include_str!("fixtures/chapter-slices/mentions.json"),
        "cast_candidates" => include_str!("fixtures/chapter-slices/cast_candidates.json"),
        "attribution" => include_str!("fixtures/chapter-slices/attribution.json"),
        "ch2_chapter_slice" => include_str!("fixtures/chapter-slices/ch2_chapter_slice.json"),
        "ch2_segmentation" => include_str!("fixtures/chapter-slices/ch2_segmentation.json"),
        "ch2_mentions" => include_str!("fixtures/chapter-slices/ch2_mentions.json"),
        "ch2_corrections" => include_str!("fixtures/chapter-slices/ch2_corrections.json"),
        "ch2_cast_snapshot" => include_str!("fixtures/chapter-slices/ch2_cast_snapshot.json"),
        "cast.segment" => include_str!("fixtures/chapter-slices/cast.segment.json"),
        "cast.mentions" => include_str!("fixtures/chapter-slices/cast.mentions.json"),
        "cast.attribute" => include_str!("fixtures/chapter-slices/cast.attribute.json"),
        _ => unreachable!(),
    };
    serde_json::from_str(text).unwrap()
}
/// Every fixture artifact with its schema id, in dependency order.
const ARTIFACTS: [(&str, &str); 10] = [
    ("chapter_slice", "whisperbook.chapter_slice"),
    ("segmentation", "whisperbook.segmentation"),
    ("mentions", "whisperbook.mentions"),
    ("ch2_chapter_slice", "whisperbook.chapter_slice"),
    ("ch2_segmentation", "whisperbook.segmentation"),
    ("ch2_mentions", "whisperbook.mentions"),
    ("cast_candidates", "whisperbook.cast_candidates"),
    ("ch2_cast_snapshot", "whisperbook.cast_snapshot"),
    ("excerpt", "whisperbook.chapter_slice"),
    ("ch2_corrections", "whisperbook.corrections"),
];
/// Stores the named fixture artifacts (canonical bytes, so the contract's digests).
fn put_fixtures(store: &mut Store, names: &[&str]) -> Vec<ArtifactRef> {
    names
        .iter()
        .map(|name| {
            let (_, schema) = ARTIFACTS.iter().find(|(n, _)| n == name).unwrap();
            store.put(schema, &fixture(name))
        })
        .collect()
}
fn on_disk(store: &Store, r: &ArtifactRef) -> bool {
    store.dir.path().join("objects").join(&r.sha256).exists()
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

fn schema_versions(op: &Value, key: &str) -> Vec<(String, Vec<u64>)> {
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
}
fn strings(v: &Value) -> Vec<String> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap().to_string())
        .collect()
}

#[test]
fn describe_advertises_the_feature_and_exact_versions() {
    let d = describe();
    let ops = d["operations"].as_array().unwrap();
    let find = |id: &str| ops.iter().find(|o| o["operation_id"] == id).unwrap();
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
        let inputs = schema_versions(op, "input_schema_versions");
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
            schema_versions(op, "output_schema_versions"),
            vec![(output.to_string(), vec![1, 2])]
        );
    }
    let segmentation = ("whisperbook.segmentation".to_string(), vec![1, 2]);
    let mentions = ("whisperbook.mentions".to_string(), vec![1, 2]);
    assert!(
        schema_versions(find("cast.mentions"), "input_schema_versions").contains(&segmentation)
    );
    // cast.attribute dereferences the candidates' mention sets, of either version.
    let attribute = schema_versions(find("cast.attribute"), "input_schema_versions");
    assert!(attribute.contains(&segmentation));
    assert!(attribute.contains(&mentions));
    // Reconcile and describe read mentions of either version but take no slice payload.
    for id in ["cast.reconcile", "cast.describe"] {
        let op = find(id);
        assert!(
            !op["features"].as_array().unwrap().contains(&json!(FEATURE)),
            "{id}"
        );
        assert!(schema_versions(op, "input_schema_versions").contains(&mentions));
    }
}

/// The capabilities schema and conformance/capability-profiles.json, restated: every
/// operation carries the capability token, every profile entry lists its own `languages`
/// and `features` (subsets of the operation's, unique), entries are identified by their
/// whole tuple, and neural attribution is a feature of the neural entry alone.
#[test]
fn describe_is_a_conforming_capability_document() {
    let d = describe();
    assert_eq!(d["wire_version"], "1.2.0");
    assert_eq!(d["diagnostic"], false);
    let mut keys: Vec<_> = d.as_object().unwrap().keys().cloned().collect();
    keys.sort();
    assert_eq!(
        keys,
        [
            "adapter_id",
            "adapter_version",
            "diagnostic",
            "operations",
            "wire_version"
        ]
    );
    let mut operations = vec![];
    for op in d["operations"].as_array().unwrap() {
        let id = op["operation_id"].as_str().unwrap();
        operations.push(id.to_string());
        assert_keys(
            op,
            &[
                "operation_id",
                "operation_versions",
                "input_schema_versions",
                "output_schema_versions",
                "features",
                "languages",
                "media_types",
                "profiles",
            ],
            &[],
        );
        let features = strings(&op["features"]);
        let languages = strings(&op["languages"]);
        // Capability only, never required, on every operation.
        assert!(
            features.contains(&"grants.dereferenced.v1".to_string()),
            "{id}"
        );
        assert_eq!(
            features.contains(&FEATURE.to_string()),
            matches!(id, "cast.segment" | "cast.mentions" | "cast.attribute"),
            "{id}"
        );
        assert_eq!(
            features.contains(&"offline-neural-attribution".to_string()),
            id == "cast.attribute",
            "{id}"
        );
        let mut identities = vec![];
        for entry in op["profiles"].as_array().unwrap() {
            assert_keys(
                entry,
                &[
                    "profile_id",
                    "adapter_id",
                    "adapter_version",
                    "model_assets",
                    "settings",
                ],
                &["languages", "features"],
            );
            let entry_features = strings(&entry["features"]);
            let entry_languages = strings(&entry["languages"]);
            assert!(!entry_languages.is_empty());
            for f in &entry_features {
                assert!(features.contains(f), "{id}: entry feature {f}");
            }
            for l in &entry_languages {
                assert!(languages.contains(l), "{id}: entry language {l}");
            }
            let unique =
                |v: &[String]| v.iter().collect::<std::collections::BTreeSet<_>>().len() == v.len();
            assert!(unique(&entry_features) && unique(&entry_languages));
            // Each entry honours the operation's features, except that the neural one is the
            // only entry that honours neural attribution, and speaker-ranker profiles read
            // whole books only (no chapter slices).
            let neural = entry["profile_id"] == "neural-qwen3-4b-instruct-q4-v3";
            let npu = entry["profile_id"] == "en-speaker-ranker-v1-htp";
            let gpu = entry["profile_id"] == "en-speaker-ranker-v1-gpu";
            let ranker = entry["profile_id"] == "en-speaker-ranker-v1" || npu || gpu;
            for f in &features {
                let expected =
                    (f != "offline-neural-attribution" || neural) && (f != FEATURE || !ranker);
                assert_eq!(
                    entry_features.contains(f),
                    expected,
                    "{id} {} {f}",
                    entry["profile_id"]
                );
            }
            // The English speaker ranker pins two assets (graph, tokenizer) on the CPU path,
            // eleven on the NPU path (heads, tokenizer, CPU weights, context binaries) and three
            // on the GPU path (heads, tokenizer, DLC); all read English only.
            let assets = if neural {
                1
            } else if npu {
                11
            } else if gpu {
                3
            } else if ranker {
                2
            } else {
                0
            };
            assert_eq!(entry["model_assets"].as_array().unwrap().len(), assets);
            if ranker {
                assert!(
                    entry_languages.iter().all(|l| l.starts_with("en")),
                    "{id}: ranker languages"
                );
            }
            identities.push(entry.to_string());
        }
        identities.sort();
        identities.dedup();
        let expected_profiles =
            4 + usize::from(cfg!(feature = "htp")) + usize::from(cfg!(feature = "gpu"));
        assert_eq!(
            identities.len(),
            expected_profiles,
            "{id}: entries are distinct tuples"
        );
    }
    assert_eq!(
        operations,
        [
            "cast.segment",
            "cast.mentions",
            "cast.reconcile",
            "cast.attribute",
            "cast.describe"
        ]
    );
}

/// A required feature is honoured only if the selected entry lists it, and tags compare
/// ASCII case-insensitively with no prefix or region fallback.
#[test]
fn entry_features_and_language_tags_are_enforced() {
    let mut store = Store::new();
    let book = Book::new("fr").chapter("c", "C", &[("b", "Marc dit : « Bonjour. »", "narration")]);
    let slice = store.put("whisperbook.chapter_slice", &book.slice("c"));
    let segment = |store: &mut Store, features: &[&str]| {
        code(&store.try_call(
            "cast.segment",
            json!({"chapter_slice":slice,"chapter_id":"c"}),
            features,
        ))
    };
    // Neural attribution is not a feature of the rule entry, and cast.segment has none.
    let mut inv = store.invocation(
        "cast.segment",
        json!({"chapter_slice":slice,"chapter_id":"c"}),
        &[FEATURE, "offline-neural-attribution"],
    );
    assert_eq!(code(&store.execute(&inv)), "unsupported");
    inv.request.required_features = vec![FEATURE.into(), "en-fr-rule-baseline".into()];
    assert_eq!(code(&store.execute(&inv)), "completed");
    assert_eq!(
        segment(&mut store, &["future.semantic_transform"]),
        "invalid_input"
    );
    for (tag, expected) in [
        ("fr", "completed"),
        ("FR", "completed"),
        ("fr-fr", "completed"),
        ("en-gb", "completed"),
        ("fr-CA", "unsupported"),
        ("zh-Hant", "unsupported"),
        ("de", "unsupported"),
    ] {
        let mut slice_value = book.slice("c");
        slice_value["language"] = json!(tag);
        let r = store.put("whisperbook.chapter_slice", &slice_value);
        assert_eq!(
            code(&store.try_call(
                "cast.segment",
                json!({"chapter_slice":r,"chapter_id":"c"}),
                SLICE
            )),
            expected,
            "{tag}"
        );
    }
    // The same on the other operation that names the book.
    let (seg, _) = store.call(
        "cast.segment",
        json!({"chapter_slice":slice,"chapter_id":"c"}),
        SLICE,
    );
    let (mentions, _) = store.call(
        "cast.mentions",
        json!({"chapter_slice":slice,"segmentation":seg}),
        SLICE,
    );
    let (cast, _) = store.call("cast.reconcile", json!({"mention_sets":[mentions]}), WHOLE);
    let attribute = json!({"chapter_slice":slice,"segmentation":seg,"cast_candidates":cast});
    assert_eq!(
        code(&store.try_call(
            "cast.attribute",
            attribute.clone(),
            &[FEATURE, "offline-neural-attribution"]
        )),
        "unsupported"
    );
    assert_eq!(
        code(&store.try_call("cast.attribute", attribute, SLICE)),
        "completed"
    );
}

// ---------------------------------------------------------------- contract examples

fn patched(mut request: Value) -> Invocation {
    request["request"]["execution_profile"] = json!({"profile_id":"default","adapter_id":"whisperbook-cast","adapter_version":ADAPTER_VERSION,"model_assets":[],"settings":{}});
    serde_json::from_value(request).unwrap()
}
#[test]
fn contract_example_requests_run_and_outputs_match_the_v2_shapes() {
    let mut store = Store::new();
    // The copy stores canonical JCS bytes; the digests are the contract's.
    let slice = put_fixtures(&mut store, &["chapter_slice"]).remove(0);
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
    // The example's own spans are hand-written (ids, and quote heuristics of the rule
    // engine differ), but they cover the same blocks.
    let blocks = |v: &Value| -> std::collections::BTreeSet<String> {
        v["spans"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s["block_id"].as_str().unwrap().to_string())
            .collect()
    };
    assert_eq!(
        blocks(&store.read(&segmentation)),
        blocks(&fixture("segmentation"))
    );

    // The mentions example consumes the contract's own segmentation artifact.
    let mut store = Store::new();
    let granted = put_fixtures(&mut store, &["chapter_slice", "segmentation"]);
    let request = fixture("cast.mentions");
    assert_eq!(
        json!(granted[1]),
        request["request"]["payload"]["segmentation"]
    );
    let outcome = store.execute(&patched(request));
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
    let produced = store.read(&mentions);
    assert_v2_shape("mentions", &produced, &slice);
    assert_eq!(produced["segmentation"], json!(granted[1]));
    // Every mention of the example (ids aside) is one this reader finds in the same place,
    // except "Mathilde": her only occurrence in the slice opens a sentence ("Mathilde ne
    // répondit pas."), and the slice name rule does not take such a word for a name.
    let shape = |m: &Value| json!([m["block_id"], m["range"], m["text"], m["kind"]]);
    let found: Vec<Value> = produced["mentions"]
        .as_array()
        .unwrap()
        .iter()
        .map(shape)
        .collect();
    let example: Vec<Value> = fixture("mentions")["mentions"]
        .as_array()
        .unwrap()
        .iter()
        .map(shape)
        .collect();
    for m in &example {
        assert_eq!(found.contains(m), m[2] != "Mathilde", "{m}");
    }
}

/// conformance/dereferenced-grants.json: a chapter-2 `cast.attribute` request whose grants
/// and store hold the ch2 slice, its segmentation, the candidates and their two mention
/// sets, the accepted cast, the context excerpt and the corrections, and nothing else:
/// no chapter-1 slice or segmentation (reachable through the chapter-1 mention set) and no
/// source snapshot (named by the correction anchor).
#[test]
fn slice_attribute_runs_without_other_chapters_or_the_source_snapshot() {
    let request = fixture("cast.attribute");
    let mut store = Store::new();
    let granted = put_fixtures(
        &mut store,
        &[
            "ch2_chapter_slice",
            "ch2_segmentation",
            "cast_candidates",
            "mentions",
            "ch2_mentions",
            "ch2_cast_snapshot",
            "excerpt",
            "ch2_corrections",
        ],
    );
    let example = patched(request.clone());
    assert_eq!(example.request.input_artifacts.len(), granted.len());
    for r in &granted {
        assert!(example.request.input_artifacts.contains(r), "{r:?}");
    }
    // What must stay out of the store: it is the point of the token.
    let mut scratch = Store::new();
    let absent = put_fixtures(&mut scratch, &["chapter_slice", "segmentation"]);
    for r in &absent {
        assert!(!on_disk(&store, r));
    }
    let snapshot: ArtifactRef = serde_json::from_value(
        fixture("ch2_corrections")["corrections"][0]["anchor"]["source_snapshot"].clone(),
    )
    .unwrap();
    assert!(!on_disk(&store, &snapshot));

    let outcome = store.execute(&example);
    assert_eq!(
        outcome.terminal()["type"],
        "completed",
        "{:?}",
        outcome.terminal()
    );
    store.accept(&outcome);
    let attribution = outcome.output().unwrap();
    let produced = store.read(&attribution);
    assert_v2_shape("attribution", &produced, &granted[0]);
    // The speaker correction targets span c2-s1 by id; the accepted cast binds lc-mathilde
    // to candidate c-mathilde of exactly these candidates, so that identity is applied.
    let decisions = produced["decisions"].as_array().unwrap();
    assert_eq!(decisions.len(), 1);
    assert_eq!(decisions[0]["span_id"], "c2-s1");
    assert_eq!(decisions[0]["speaker_kind"], "candidate");
    assert_eq!(decisions[0]["candidate_id"], "c-mathilde");

    // Grants are a superset rule: a host that still grants the whole closure gets
    // byte-identical output, so the extra objects are not semantic inputs.
    let mut wide = Store::new();
    put_fixtures(
        &mut wide,
        &[
            "chapter_slice",
            "segmentation",
            "ch2_chapter_slice",
            "ch2_segmentation",
            "cast_candidates",
            "mentions",
            "ch2_mentions",
            "ch2_cast_snapshot",
            "excerpt",
            "ch2_corrections",
        ],
    );
    let mut closure = example.clone();
    closure.request.input_artifacts = wide.grants.clone();
    let again = wide.execute(&closure);
    assert_eq!(again.output().unwrap(), attribution);
    assert_eq!(wide.bytes(&attribution), store.bytes(&attribution));

    // Every member of the dereferenced set is required: the mention sets, which the
    // candidates name, are dereferenced even though no other chapter's slice is.
    for missing in [&granted[3], &granted[4], &granted[0], &granted[2]] {
        let mut short = example.clone();
        short.request.input_artifacts.retain(|r| r != missing);
        assert_eq!(code(&store.execute(&short)), "invalid_input", "{missing:?}");
    }
}

#[test]
fn cli_describe_and_execute_speak_the_same_contract() {
    let bin = env!("CARGO_BIN_EXE_whisperbook-cast");
    let described = std::process::Command::new(bin)
        .arg("describe")
        .output()
        .unwrap();
    let described: Value = serde_json::from_slice(&described.stdout).unwrap();
    assert_eq!(described, describe());
    assert!(described["operations"][0]["features"]
        .as_array()
        .unwrap()
        .contains(&json!(FEATURE)));

    let mut store = Store::new();
    put_fixtures(&mut store, &["chapter_slice"]);
    let inv = patched(fixture("cast.segment"));
    let cli = run_cli(store.dir.path(), &serde_json::to_vec(&inv).unwrap());
    assert!(cli.success, "{}", cli.stderr);
    let last = cli.events.last().unwrap();
    assert_eq!(last["type"], "completed", "{last}");
    assert_eq!(last["result"]["output_refs"][0]["schema_version"], 2);

    // The dereferenced-grants request, through the binary, against a store that holds
    // exactly its eight objects.
    let mut store = Store::new();
    put_fixtures(
        &mut store,
        &[
            "ch2_chapter_slice",
            "ch2_segmentation",
            "cast_candidates",
            "mentions",
            "ch2_mentions",
            "ch2_cast_snapshot",
            "excerpt",
            "ch2_corrections",
        ],
    );
    let inv = patched(fixture("cast.attribute"));
    let cli = run_cli(store.dir.path(), &serde_json::to_vec(&inv).unwrap());
    assert!(cli.success, "{}", cli.stderr);
    assert_eq!(cli.events.last().unwrap()["type"], "completed");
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
        // The slice mentions are whole-book mentions at the same place (ids aside, which
        // are bound to different digests). The slice name rule leaves out a word whose only
        // occurrences in the chapter open a sentence: "Marc", "Héloïse" and "À" in ch2.
        let strip = |v: &Value| -> Vec<Value> {
            v["mentions"]
                .as_array()
                .unwrap()
                .iter()
                .map(|m| json!([m["block_id"], m["range"], m["text"], m["kind"]]))
                .collect()
        };
        let (from_book, from_slice) = (strip(&w[1].1), strip(&s.mentions.1));
        let left_out: Vec<&Value> = from_book
            .iter()
            .filter(|m| !from_slice.contains(m))
            .map(|m| &m[2])
            .collect();
        assert!(from_slice.iter().all(|m| from_book.contains(m)));
        let expected: &[&str] = if chapter == "ch2" {
            &["Marc", "Héloïse", "À"]
        } else {
            &[]
        };
        assert_eq!(left_out, expected);
        // Same decisions where the slice names a speaker, with candidates compared by label.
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
        let (book_view, slice_view) = (
            view(&w[2].1, &w[3].1),
            view(&s.candidates.1, &s.attribution.1),
        );
        assert_eq!(book_view.len(), slice_view.len());
        for (b, s) in book_view.iter().zip(&slice_view) {
            if s[1] == "candidate" {
                assert_eq!(b, s);
            }
        }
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

/// segment -> mentions for one chapter of `book`, in slice mode: (slice, segmentation, mentions).
fn mention_set(
    store: &mut Store,
    book: &Book,
    chapter: &str,
) -> (ArtifactRef, ArtifactRef, ArtifactRef) {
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
    (slice, seg.0, mentions.0)
}

fn reconcile(store: &mut Store, sets: &[&ArtifactRef]) -> (ArtifactRef, Value) {
    store.call("cast.reconcile", json!({"mention_sets":sets}), WHOLE)
}

fn candidate<'a>(cast: &'a Value, label: &str) -> &'a Value {
    cast["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["labels"].as_array().unwrap().iter().any(|l| l == label))
        .unwrap_or_else(|| panic!("no candidate labelled {label} in {cast}"))
}

/// The same name in two chapters is ONE candidate in slice mode: this operation groups by
/// name only; telling two people of one name apart is the conductor's and the listener's
/// job. The candidate attributes in both chapters and can be described.
#[test]
fn the_same_name_in_two_chapters_is_one_candidate_in_slice_mode() {
    let book = Book::new("en")
        .chapter(
            "mother",
            "Mother",
            &[("m", "\"i am the mother,\" said Catherine.", "narration")],
        )
        .chapter(
            "daughter",
            "Daughter",
            &[("d", "\"i am the daughter,\" said Catherine.", "narration")],
        );
    let mut store = Store::new();
    let mut sets = vec![];
    let mut slices = vec![];
    for chapter in ["mother", "daughter"] {
        let (slice, seg, mentions) = mention_set(&mut store, &book, chapter);
        sets.push(mentions);
        slices.push((slice, seg));
    }
    let (cast, cast_value) = reconcile(&mut store, &[&sets[0], &sets[1]]);
    let candidates = cast_value["candidates"].as_array().unwrap();
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0]["labels"], json!(["Catherine"]));
    let evidence = candidates[0]["evidence"].as_array().unwrap();
    assert_eq!(evidence.len(), 2);
    let covered: std::collections::BTreeSet<_> = evidence
        .iter()
        .map(|e| e["mentions"]["sha256"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(
        covered,
        sets.iter().map(|r| r.sha256.clone()).collect(),
        "the candidate lists its mentions from every chapter it covers"
    );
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
    assert_eq!(speakers[0], speakers[1]);
    assert_eq!(speakers[0], candidates[0]["candidate_id"]);
    let (_, sheet) = store.call(
        "cast.describe",
        json!({"cast_candidates":cast,"candidate_id":candidates[0]["candidate_id"]}),
        WHOLE,
    );
    assert!(sheet["description"].as_str().unwrap().contains("Catherine"));
    assert_eq!(sheet["evidence"].as_array().unwrap().len(), 2);
}

fn three_chapters() -> Book {
    Book::new("en")
        .chapter(
            "c1",
            "One",
            &[(
                "b1",
                "\"good morning,\" said Marie. Then Paul listened.",
                "narration",
            )],
        )
        .chapter(
            "c2",
            "Two",
            &[(
                "b2",
                "\"not again,\" said Marie. Then Anna waited.",
                "narration",
            )],
        )
        .chapter(
            "c3",
            "Three",
            &[(
                "b3",
                "\"at last,\" said Anna. Then Marie smiled.",
                "narration",
            )],
        )
}

/// What the conductor relies on: growing the prefix 1..N to 1..N+1 never alters the
/// evidence a candidate already had, it only adds the new chapter's mentions.
#[test]
fn growing_the_chapter_prefix_only_adds_evidence() {
    let book = three_chapters();
    let mut store = Store::new();
    let sets: Vec<_> = ["c1", "c2", "c3"]
        .iter()
        .map(|c| mention_set(&mut store, &book, c).2)
        .collect();
    // (mention id, block id, range) of every mention of every set, by (set digest, id).
    let mut located = std::collections::BTreeMap::new();
    for set in &sets {
        let value = store.read(set);
        for m in value["mentions"].as_array().unwrap() {
            located.insert(
                (
                    set.sha256.clone(),
                    m["mention_id"].as_str().unwrap().to_string(),
                ),
                (m["block_id"].clone(), m["range"].clone(), m["text"].clone()),
            );
        }
    }
    let evidence_of = |c: &Value| -> Vec<(String, String)> {
        c["evidence"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| {
                (
                    e["mentions"]["sha256"].as_str().unwrap().to_string(),
                    e["mention_id"].as_str().unwrap().to_string(),
                )
            })
            .collect()
    };
    let mut previous: Option<Value> = None;
    for n in 1..=3 {
        let prefix: Vec<&ArtifactRef> = sets[..n].iter().collect();
        let (_, cast) = reconcile(&mut store, &prefix);
        if let Some(before) = &previous {
            for old in before["candidates"].as_array().unwrap() {
                let label = old["labels"][0].as_str().unwrap();
                let grown = candidate(&cast, label);
                assert_eq!(grown["candidate_id"], old["candidate_id"], "{label}");
                let (old_ev, new_ev) = (evidence_of(old), evidence_of(grown));
                for e in &old_ev {
                    assert!(new_ev.contains(e), "{label} lost {e:?} growing to {n}");
                    assert!(located.contains_key(e));
                }
                // Everything added comes from the new chapter's mention set alone.
                for e in new_ev.iter().filter(|e| !old_ev.contains(e)) {
                    assert_eq!(e.0, sets[n - 1].sha256, "{label}");
                }
                // The added mention is a mention of that name, at a real block and range.
                for e in &new_ev {
                    let (block, range, text) = &located[e];
                    assert!(block.is_string() && range["start"].is_u64());
                    assert_eq!(text.as_str().unwrap().to_lowercase(), label.to_lowercase());
                }
            }
        }
        previous = Some(cast);
    }
    let last = previous.unwrap();
    let marie = candidate(&last, "Marie");
    assert_eq!(evidence_of(marie).len(), 3, "Marie speaks in all three");
    assert_eq!(evidence_of(candidate(&last, "Anna")).len(), 2);
    assert_eq!(evidence_of(candidate(&last, "Paul")).len(), 1);
    // The same set of chapters gives the same candidates whichever chapters came first.
    for order in [[0usize, 1, 2], [2, 1, 0], [1, 2, 0], [2, 0, 1]] {
        let shuffled: Vec<&ArtifactRef> = order.iter().map(|i| &sets[*i]).collect();
        let (_, cast) = reconcile(&mut store, &shuffled);
        assert_eq!(cast, last);
    }
}

/// An attribution for chapter N reads the mention sets its candidates name and nothing
/// else: a store holding only chapter 2's slice and segmentation plus the two mention sets
/// is enough, and the decision cites chapter 2's own blocks.
#[test]
fn slice_attribution_uses_a_candidate_that_spans_chapters_with_dereferenced_grants_only() {
    let book = three_chapters();
    let mut full = Store::new();
    let (_, _, m1) = mention_set(&mut full, &book, "c1");
    let (slice2, seg2, m2) = mention_set(&mut full, &book, "c2");
    let (cast, cast_value) = reconcile(&mut full, &[&m1, &m2]);
    let marie = candidate(&cast_value, "Marie")["candidate_id"].clone();
    assert_eq!(
        candidate(&cast_value, "Marie")["evidence"]
            .as_array()
            .unwrap()
            .len(),
        2
    );

    let mut lean = Store::new();
    let copy = |lean: &mut Store, r: &ArtifactRef| {
        let copied = lean.put(&r.schema_id, &full.read(r));
        assert_eq!(&copied, r);
    };
    for r in [&slice2, &seg2, &m1, &m2, &cast] {
        copy(&mut lean, r);
    }
    assert!(!lean.grants.is_empty());
    let (_, attribution) = lean.call(
        "cast.attribute",
        json!({"chapter_slice":slice2,"segmentation":seg2,"cast_candidates":cast}),
        SLICE,
    );
    let decision = attribution["decisions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|d| d["speaker_kind"] == "candidate")
        .unwrap();
    assert_eq!(decision["candidate_id"], marie);
    for e in decision["evidence"].as_array().unwrap() {
        assert_eq!(e["block_id"], "b2", "evidence stays in the analysed slice");
    }
    // Describing needs the closure of the proposal, which a host grants.
    let (_, sheet) = full.call(
        "cast.describe",
        json!({"cast_candidates":cast,"candidate_id":marie}),
        WHOLE,
    );
    assert_eq!(sheet["evidence"].as_array().unwrap().len(), 2);
}

/// Whichever order the mention sets arrive in, with repeats, the bytes are the same.
#[test]
fn slice_reconcile_is_independent_of_request_order() {
    let book = three_chapters();
    let mut store = Store::new();
    let sets: Vec<_> = ["c1", "c2", "c3"]
        .iter()
        .map(|c| mention_set(&mut store, &book, c).2)
        .collect();
    let mut seen = vec![];
    let orders: [&[usize]; 7] = [
        &[0, 1, 2],
        &[0, 2, 1],
        &[1, 0, 2],
        &[1, 2, 0],
        &[2, 0, 1],
        &[2, 1, 0],
        &[2, 0, 1, 2],
    ];
    for order in orders {
        let given: Vec<&ArtifactRef> = order.iter().map(|i| &sets[*i]).collect();
        let (r, _) = reconcile(&mut store, &given);
        seen.push((r.clone(), store.bytes(&r)));
    }
    assert!(seen.windows(2).all(|w| w[0] == w[1]));
}

/// Descriptions ("la jeune fille") never group across chapters, in either order; only
/// names do. A description candidate lives in one chapter's mention set.
#[test]
fn a_description_only_speaker_in_two_chapters_stays_two_candidates() {
    let book = Book::new("fr")
        .chapter(
            "a",
            "A",
            &[(
                "a1",
                "La jeune fille entra. Puis Marie sourit.",
                "narration",
            )],
        )
        .chapter(
            "b",
            "B",
            &[(
                "b1",
                "La jeune fille revint. Puis Marie partit.",
                "narration",
            )],
        );
    let mut store = Store::new();
    let mut sets = vec![];
    for chapter in ["a", "b"] {
        let (_, _, mentions) = mention_set(&mut store, &book, chapter);
        let mut value = store.read(&mentions);
        value["mentions"].as_array_mut().unwrap().push(json!({
            "mention_id":format!("description-{chapter}"),
            "block_id":format!("{chapter}1"),
            "range":{"start":0,"end":14},
            "text":"La jeune fille",
            "kind":"description"
        }));
        sets.push(store.put("whisperbook.mentions", &value));
    }
    let mut results = vec![];
    for order in [[0usize, 1], [1, 0]] {
        let given: Vec<&ArtifactRef> = order.iter().map(|i| &sets[*i]).collect();
        results.push(reconcile(&mut store, &given));
    }
    assert_eq!(results[0].0, results[1].0);
    let (cast, value) = &results[0];
    let described: Vec<_> = value["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["labels"] == json!(["La jeune fille"]))
        .collect();
    assert_eq!(described.len(), 2);
    assert_ne!(described[0]["candidate_id"], described[1]["candidate_id"]);
    for c in &described {
        let evidence = c["evidence"].as_array().unwrap();
        assert_eq!(evidence.len(), 1);
        assert!(evidence[0]["mention_id"]
            .as_str()
            .unwrap()
            .starts_with("description-"));
    }
    // The name beside it still groups across the two chapters.
    assert_eq!(
        candidate(value, "Marie")["evidence"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    let (_, sheet) = store.call(
        "cast.describe",
        json!({"cast_candidates":cast,"candidate_id":described[0]["candidate_id"]}),
        WHOLE,
    );
    assert!(sheet["description"]
        .as_str()
        .unwrap()
        .contains("La jeune fille"));
    // A proposal that spans chapters with a description is not accepted evidence.
    let mut forged = value.clone();
    let both: Vec<Value> = described.iter().map(|c| c["evidence"][0].clone()).collect();
    forged["candidates"] = json!([{
        "candidate_id":"forged",
        "labels":["La jeune fille"],
        "evidence":both
    }]);
    let forged = store.put("whisperbook.cast_candidates", &forged);
    assert_eq!(
        code(&store.try_call(
            "cast.describe",
            json!({"cast_candidates":forged,"candidate_id":"forged"}),
            WHOLE
        )),
        "invalid_input"
    );
}

/// Names differing in case are one candidate and keep every spelling as a label. A plain
/// masculine civil title is left out of the key ("Mr Bennet" = "Bennet"); every other title
/// stays in it ("Miss Bennet" is someone else).
#[test]
fn slice_grouping_follows_the_slice_name_key() {
    let book = Book::new("en")
        .chapter(
            "one",
            "One",
            &[(
                "x1",
                "Miss Bennet sat. Mr Bennet stood. Then Bennet left. Then Jane smiled.",
                "narration",
            )],
        )
        .chapter(
            "two",
            "Two",
            &[(
                "y1",
                "Miss Bennet stood. MISS BENNET sat. Then Jane left.",
                "narration",
            )],
        );
    let mut store = Store::new();
    let one = mention_set(&mut store, &book, "one").2;
    let two = mention_set(&mut store, &book, "two").2;
    let (_, cast) = reconcile(&mut store, &[&one, &two]);
    let labels: Vec<_> = cast["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["labels"].clone())
        .collect();
    assert_eq!(labels.len(), 3, "{labels:?}");
    assert!(
        labels.contains(&json!(["MISS BENNET", "Miss Bennet"])),
        "{labels:?}"
    );
    assert!(labels.contains(&json!(["Bennet", "Mr Bennet"])));
    assert!(labels.contains(&json!(["Jane"])));
    let evidence = |label: &str| {
        candidate(&cast, label)["evidence"]
            .as_array()
            .unwrap()
            .len()
    };
    assert_eq!(evidence("Miss Bennet"), 3);
    assert_eq!(evidence("Bennet"), 2);
    assert_eq!(evidence("Jane"), 2);
}

/// A title followed by a name is one mention and groups by its key across chapters: "M. de
/// Villefort" is "Villefort", "Mr. Darcy" is "Darcy", while "Mrs. Bennet", "Mr. Bennet",
/// "Miss Bennet", "Lady Catherine", "Catherine", "père Dantès" and "Dantès" are seven people.
/// A title, an initial or a form of address alone ("Monsieur,", "Sire", "M") is no
/// candidate at all, and "Et", "Eh" opening a sentence are no names.
#[test]
fn titled_names_group_by_their_key_and_a_title_alone_is_no_candidate() {
    let book = Book::new("fr")
        .chapter(
            "a",
            "A",
            &[(
                "a1",
                "M. Dupont entra. Puis M. de Villefort parla à Lady Catherine. Et voilà. Eh bien, Monsieur, dit-il.",
                "narration",
            )],
        )
        .chapter(
            "b",
            "B",
            &[(
                "b1",
                "M. Noirtier sortit. Puis Villefort revint, et Catherine. Mr. Bennet vit Mrs. Bennet et Miss Bennet. Oui, Sire. Puis Mr. Darcy salua Darcy.",
                "narration",
            )],
        )
        .chapter(
            "c",
            "C",
            &[(
                "c1",
                "M. Morrel dit oui. Puis Villefort sourit, et le père Dantès, et Dantès. Mrs. Bennet rit. Puis Lady Catherine partit.",
                "narration",
            )],
        );
    let mut store = Store::new();
    let sets: Vec<_> = ["a", "b", "c"]
        .iter()
        .map(|c| mention_set(&mut store, &book, c).2)
        .collect();
    let given: Vec<&ArtifactRef> = sets.iter().collect();
    let (_, cast) = reconcile(&mut store, &given);
    let mut groups: Vec<(Vec<String>, usize)> = cast["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            (
                strings(&c["labels"]),
                c["evidence"].as_array().unwrap().len(),
            )
        })
        .collect();
    groups.sort();
    let expected: Vec<(Vec<String>, usize)> = [
        (vec!["Catherine"], 1),
        (vec!["Dantès"], 1),
        (vec!["Darcy", "Mr. Darcy"], 2),
        (vec!["Lady Catherine"], 2),
        (vec!["M. Dupont"], 1),
        (vec!["M. Morrel"], 1),
        (vec!["M. Noirtier"], 1),
        (vec!["M. de Villefort", "Villefort"], 3),
        (vec!["Miss Bennet"], 1),
        (vec!["Mr. Bennet"], 1),
        (vec!["Mrs. Bennet"], 2),
        (vec!["père Dantès"], 1),
    ]
    .into_iter()
    .map(|(l, n)| (l.into_iter().map(String::from).collect(), n))
    .collect();
    assert_eq!(groups, expected);
    // One id per person whatever the request order, and across chapter prefixes.
    let reversed: Vec<&ArtifactRef> = sets.iter().rev().collect();
    assert_eq!(reconcile(&mut store, &reversed).1, cast);
    let (_, first_two) = reconcile(&mut store, &[&sets[0], &sets[1]]);
    assert_eq!(
        candidate(&first_two, "Villefort")["candidate_id"],
        candidate(&cast, "Villefort")["candidate_id"]
    );
}

/// "said Mrs. Bennet" names Mrs. Bennet, never the candidate of "Bennet" (the man); "dit
/// M. de Villefort" names Villefort. In slice mode a French line opened by `--` is dialogue.
#[test]
fn a_titled_reporting_clause_names_the_titled_candidate() {
    let book = Book::new("en").chapter(
        "c",
        "C",
        &[
            ("e1", "“Dining out,” said Mrs. Bennet.", "narration"),
            ("e2", "“Not I,” said Mr. Bennet.", "narration"),
            ("e3", "Then Bennet left, and Mrs. Bennet too.", "narration"),
        ],
    );
    let speakers = |book: &Book| -> Vec<Value> {
        let mut store = Store::new();
        let a = analyse_slice(&mut store, &book.slice("c"), &[]);
        a.attribution.1["decisions"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|d| d["speaker_kind"] == "candidate")
            .map(|d| {
                a.candidates.1["candidates"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|c| c["candidate_id"] == d["candidate_id"])
                    .unwrap()["labels"]
                    .clone()
            })
            .collect()
    };
    assert_eq!(
        speakers(&book),
        [json!(["Mrs. Bennet"]), json!(["Bennet", "Mr. Bennet"])]
    );
    let french = Book::new("fr").chapter(
        "c",
        "C",
        &[
            ("f1", "--Oui, dit M. de Villefort, je pars.", "narration"),
            ("f2", "--Non, répondit Dantès.", "narration"),
            ("f3", "Puis Villefort sortit, et Dantès resta.", "narration"),
        ],
    );
    assert_eq!(
        speakers(&french),
        [
            json!(["M. de Villefort", "Villefort"]),
            json!(["M. de Villefort", "Villefort"]),
            json!(["Dantès"])
        ]
    );
}

/// Version 1 and version 2 mention sets are never reconciled together: a whole-book set
/// names a reading book and a slice set names a slice, so there is no chapter in common to
/// scope by. The refusal is decided from the references.
#[test]
fn version_1_and_version_2_mention_sets_are_not_mixed() {
    let book = fixture_book();
    let mut store = Store::new();
    let reading = book.reading_book(&mut store);
    let [_, whole, _, _] = analyse_book(&mut store, &reading, "ch1");
    let sliced = mention_set(&mut store, &book, "ch2").2;
    assert_eq!((whole.0.schema_version, sliced.schema_version), (1, 2));
    for order in [[&whole.0, &sliced], [&sliced, &whole.0]] {
        let outcome = store.try_call("cast.reconcile", json!({"mention_sets":order}), WHOLE);
        assert_eq!(code(&outcome), "invalid_input");
        assert!(outcome.terminal()["error"]["message"]
            .as_str()
            .unwrap()
            .contains("version 1 and version 2"));
    }
    // Each version on its own is fine.
    reconcile(&mut store, &[&sliced]);
    reconcile(&mut store, &[&whole.0]);
}

/// Whole-book mode keeps its per-chapter scope: the same name in two chapters is two
/// candidates even when both mention sets are reconciled in one request.
#[test]
fn whole_book_reconcile_still_scopes_names_to_a_chapter() {
    let book = fixture_book();
    let mut store = Store::new();
    let reading = book.reading_book(&mut store);
    let ch1 = analyse_book(&mut store, &reading, "ch1")[1].0.clone();
    let ch2 = analyse_book(&mut store, &reading, "ch2")[1].0.clone();
    let (_, cast) = reconcile(&mut store, &[&ch1, &ch2]);
    let heloise: Vec<_> = cast["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["labels"] == json!(["Héloïse"]))
        .collect();
    assert_eq!(heloise.len(), 2);
    assert_ne!(heloise[0]["candidate_id"], heloise[1]["candidate_id"]);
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
        // Naming a slice without requiring the feature violates the request schema: it is
        // invalid_input for every processor, checked before anything else, including a
        // feature the processor does not implement. `unsupported` is for that feature.
        assert_eq!(
            code(&store.try_call(op, ok.clone(), WHOLE)),
            "invalid_input",
            "{op} no feature"
        );
        assert_eq!(
            code(&store.try_call(op, ok.clone(), &["trained-classifier"])),
            "invalid_input",
            "{op} no feature, other unknown feature"
        );
        assert_eq!(
            code(&store.try_call(op, ok.clone(), &[FEATURE, "trained-classifier"])),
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
    // A chapter_slice is closed: unlike other artifacts it admits no top-level extension.
    let mut extended = book.slice("ch1");
    extended["note"] = json!("x");
    assert_eq!(try_slice(extended, vec![]), "invalid_input");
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
fn slice_mode_corrections_are_placed_by_span_id_only() {
    let book = Book::new("en").chapter("c", "C", &[("b", "\"Hello,\" said Alice.", "narration")]);
    let mut store = Store::new();
    let a = analyse_slice(&mut store, &book.slice("c"), &[]);
    let span = a.segmentation.1["spans"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["kind"] == "dialogue")
        .unwrap()
        .clone();
    let decision_of = |attribution: &Value| -> Value {
        attribution["decisions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|d| d["span_id"] == span["span_id"])
            .unwrap()
            .clone()
    };
    assert_eq!(decision_of(&a.attribution.1)["speaker_kind"], "candidate");
    let source = store.put(
        "whisperbook.source_snapshot",
        &json!({"schema_id":"whisperbook.source_snapshot","schema_version":1}),
    );
    let correction = |target: &str, quote: &str| json!({"schema_id":"whisperbook.corrections","schema_version":1,"corrections":[{"correction_id":"c","logical_target_id":target,"kind":"speaker","value":"accepted-bob","anchor":{"source_snapshot":source,"range":{"start":0,"end":20},"quote":quote,"prefix":"","suffix":""},"made_at":"2026-11-14T00:00:00Z"}]});
    let mut attribute = |corrections: Value| -> Value {
        let r = store.put("whisperbook.corrections", &corrections);
        let (_, v) = store.call("cast.attribute", json!({"chapter_slice":a.slice,"segmentation":a.segmentation.0,"cast_candidates":a.candidates.0,"constraints":r}), SLICE);
        decision_of(&v)
    };
    // Placed by span id: the heuristic speaker is withdrawn (no accepted binding, so no
    // identity is applied).
    assert_eq!(
        attribute(correction(span["span_id"].as_str().unwrap(), ""))["speaker_kind"],
        "unknown"
    );
    // The anchor quote lies inside the span, but neither it nor the anchor range ever
    // places a slice-mode correction: the heuristic stands.
    assert_eq!(
        attribute(correction("accepted-utterance-1", "Hello,"))["speaker_kind"],
        "candidate"
    );
    assert_eq!(
        attribute(correction("accepted-utterance-2", "Goodbye."))["speaker_kind"],
        "candidate"
    );
}

#[test]
fn slice_mode_constraints_other_than_speaker_corrections_are_invalid_input() {
    let book = Book::new("en").chapter("c", "C", &[("b", "Alice said, \"Hello.\"", "narration")]);
    let mut store = Store::new();
    let a = analyse_slice(&mut store, &book.slice("c"), &[]);
    let entry = |kind: &str| json!({"correction_id":"c","logical_target_id":"x","kind":kind,"value":"v","made_at":"2026-11-14T00:00:00Z"});
    for kinds in [vec!["text"], vec!["speaker", "text"], vec!["pronunciation"]] {
        let corrections = json!({"schema_id":"whisperbook.corrections","schema_version":1,"corrections":kinds.iter().map(|k| entry(k)).collect::<Vec<_>>()});
        let r = store.put("whisperbook.corrections", &corrections);
        let slice = &a.slice;
        let segmentation = &a.segmentation.0;
        let candidates = &a.candidates.0;
        for (op, payload) in [
            (
                "cast.segment",
                json!({"chapter_slice":slice,"chapter_id":"c","constraints":r}),
            ),
            (
                "cast.mentions",
                json!({"chapter_slice":slice,"segmentation":segmentation,"constraints":r}),
            ),
            (
                "cast.attribute",
                json!({"chapter_slice":slice,"segmentation":segmentation,"cast_candidates":candidates,"constraints":r}),
            ),
        ] {
            let outcome = store.try_call(op, payload, SLICE);
            assert_eq!(code(&outcome), "invalid_input", "{op} {kinds:?}");
            assert!(!outcome.events.iter().any(|e| e.body["type"] == "artifact"));
        }
    }
    // Whole-book placement and its answer are unchanged: a non-speaker constraint is
    // still refused as unsupported there.
    let mut whole = Store::new();
    let reading = book.reading_book(&mut whole);
    let r = whole.put(
        "whisperbook.corrections",
        &json!({"schema_id":"whisperbook.corrections","schema_version":1,"corrections":[entry("text")]}),
    );
    assert_eq!(
        code(&whole.try_call(
            "cast.segment",
            json!({"reading_book":reading,"chapter_id":"c","constraints":r}),
            WHOLE
        )),
        "unsupported"
    );
}

// ---------------------------------------------------------------- reconcile, describe, excerpts

/// `cast.reconcile` writes `mention_sets` in ascending digest order whatever the order
/// of the request, and the output does not depend on that order at all.
#[test]
fn reconcile_orders_mention_sets_by_digest_whatever_the_request_order() {
    let mut store = Store::new();
    let granted = put_fixtures(
        &mut store,
        &[
            "chapter_slice",
            "segmentation",
            "mentions",
            "ch2_chapter_slice",
            "ch2_segmentation",
            "ch2_mentions",
        ],
    );
    let (ch1, ch2) = (granted[2].clone(), granted[5].clone());
    assert!(ch1.sha256 < ch2.sha256, "fixture digests ascend");
    let mut outputs = vec![];
    for sets in [
        vec![ch1.clone(), ch2.clone()],
        vec![ch2.clone(), ch1.clone()],
        vec![ch2.clone(), ch1.clone(), ch2.clone()],
    ] {
        let (r, v) = store.call("cast.reconcile", json!({"mention_sets":sets}), WHOLE);
        let listed: Vec<String> = v["mention_sets"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["sha256"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(listed, [ch1.sha256.clone(), ch2.sha256.clone()]);
        outputs.push((r.clone(), store.bytes(&r)));
    }
    assert!(outputs.windows(2).all(|w| w[0] == w[1]));
}

/// `cast.describe` reads version 2 mentions: the evidence of a slice-mode candidate
/// proposal, with the closure of the proposal granted.
#[test]
fn describe_reads_the_contract_candidates_and_their_version_2_mentions() {
    let mut store = Store::new();
    let granted = put_fixtures(
        &mut store,
        &[
            "chapter_slice",
            "segmentation",
            "mentions",
            "ch2_chapter_slice",
            "ch2_segmentation",
            "ch2_mentions",
            "cast_candidates",
        ],
    );
    let (_, sheet) = store.call(
        "cast.describe",
        json!({"cast_candidates":granted[6],"candidate_id":"c-mathilde"}),
        WHOLE,
    );
    assert_eq!(sheet["evidence"], json!(["m1", "m2"]));
    assert!(sheet["description"].as_str().unwrap().contains("Mathilde"));
    // A candidate the proposal does not hold is refused.
    assert_eq!(
        code(&store.try_call(
            "cast.describe",
            json!({"cast_candidates":granted[6],"candidate_id":"nobody"}),
            WHOLE
        )),
        "invalid_input"
    );
}

/// A context excerpt contains no block of the analysed slice: invalid_input, naming the
/// block, for every operation that takes a slice.
#[test]
fn a_context_excerpt_holding_an_analysed_block_is_invalid_input() {
    let mut store = Store::new();
    let granted = put_fixtures(
        &mut store,
        &[
            "chapter_slice",
            "segmentation",
            "mentions",
            "ch2_chapter_slice",
            "ch2_segmentation",
            "ch2_mentions",
            "cast_candidates",
            "excerpt",
        ],
    );
    // The contract's excerpt holds b4 and b5 of chapter 1: fine for chapter 2, and a
    // repeat of analysed blocks for chapter 1.
    let (slice1, seg1, cast, excerpt) = (&granted[0], &granted[1], &granted[6], &granted[7]);
    for (op, payload) in [
        (
            "cast.segment",
            json!({"chapter_slice":slice1,"chapter_id":"ch1","context":[excerpt]}),
        ),
        (
            "cast.mentions",
            json!({"chapter_slice":slice1,"segmentation":seg1,"context":[excerpt]}),
        ),
        (
            "cast.attribute",
            json!({"chapter_slice":slice1,"segmentation":seg1,"cast_candidates":cast,"context":[excerpt]}),
        ),
    ] {
        let outcome = store.try_call(op, payload, SLICE);
        assert_eq!(code(&outcome), "invalid_input", "{op}");
        assert_eq!(
            outcome.terminal()["error"]["message"],
            "invalid_input: context excerpt contains block b4 of the analysed chapter_slice",
            "{op}"
        );
        assert!(!outcome.events.iter().any(|e| e.body["type"] == "artifact"));
    }
    let (slice2, seg2) = (&granted[3], &granted[4]);
    let outcome = store.try_call(
        "cast.mentions",
        json!({"chapter_slice":slice2,"segmentation":seg2,"context":[excerpt]}),
        SLICE,
    );
    assert_eq!(code(&outcome), "completed");
}

// ---------------------------------------------------------------- answer with events

struct Cli {
    success: bool,
    events: Vec<Value>,
    stdout: String,
    stderr: String,
}
fn run_cli(store: &std::path::Path, stdin: &[u8]) -> Cli {
    use std::io::Write;
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_whisperbook-cast"))
        .args(["execute", "--store"])
        .arg(store)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    // The binary stops reading at its size limit: a broken pipe on a large input is fine.
    let _ = child.stdin.take().unwrap().write_all(stdin);
    let out = child.wait_with_output().unwrap();
    let stdout = String::from_utf8(out.stdout).unwrap();
    Cli {
        success: out.status.success(),
        events: stdout
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect(),
        stdout,
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}
/// The answer to any readable request: events only on stdout, sequences from zero, exactly
/// one terminal event, and it is the failure expected.
fn assert_terminal_failure(cli: &Cli, expected: &str) {
    assert!(
        cli.success,
        "exit status with events must be 0: {}",
        cli.stderr
    );
    assert!(cli.stderr.is_empty(), "{}", cli.stderr);
    assert!(!cli.events.is_empty(), "no event at all");
    for (n, e) in cli.events.iter().enumerate() {
        assert_eq!(e["sequence"], n as u64, "{e}");
        assert_eq!(e["execution_id"], "exec-1");
        assert_eq!(e["attempt_id"], "att-1");
        let terminal = matches!(
            e["type"].as_str(),
            Some("completed" | "failed" | "cancelled")
        );
        assert_eq!(terminal, n == cli.events.len() - 1, "{e}");
        assert_ne!(e["type"], "artifact");
    }
    let last = cli.events.last().unwrap();
    assert_eq!(last["type"], "failed", "{last}");
    assert_eq!(last["error"]["code"], expected, "{last}");
    assert!(last["error"]["message"].as_str().is_some());
    assert!(last["error"]["retryable"].is_boolean());
}
fn aref(schema: &str, version: u32, fill: char, byte_length: u64) -> Value {
    json!({"schema_id":schema,"schema_version":version,"sha256":fill.to_string().repeat(64),"media_type":"application/json","byte_length":byte_length})
}
fn invocation_of(operation: &str, payload: Value, grants: Vec<Value>, features: &[&str]) -> Value {
    json!({"execution_id":"exec-1","attempt_id":"att-1","request":{"operation_id":operation,"operation_version":1,"payload":payload,"input_artifacts":grants,"required_features":features,"execution_profile":{"profile_id":"default","adapter_id":"whisperbook-cast","adapter_version":ADAPTER_VERSION,"model_assets":[],"settings":{}}}})
}
fn answer_to(dir: &std::path::Path, request: &Value) -> Cli {
    run_cli(dir, &serde_json::to_vec(request).unwrap())
}

/// An artifact version the reader does not advertise is `unsupported`, decided from the
/// reference before any byte is read (the store here holds no objects at all), and the
/// answer is a terminal `failed` event, never a bare process error.
#[test]
fn an_unadvertised_artifact_version_is_a_failed_event_not_a_process_exit() {
    let store = Store::new();
    let book2 = aref("whisperbook.reading_book", 2, 'a', 10);
    let slice = aref("whisperbook.chapter_slice", 1, 'b', 10);
    let seg1 = aref("whisperbook.segmentation", 1, 'c', 10);
    let seg2 = aref("whisperbook.segmentation", 2, 'c', 10);
    let candidates = aref("whisperbook.cast_candidates", 1, 'd', 10);
    let cases = [
        (
            "cast.segment",
            json!({"reading_book":book2,"chapter_id":"ch1"}),
            vec![book2.clone()],
            vec![],
        ),
        (
            "cast.mentions",
            json!({"reading_book":book2,"segmentation":seg1}),
            vec![book2.clone(), seg1.clone()],
            vec![],
        ),
        (
            "cast.attribute",
            json!({"reading_book":book2,"segmentation":seg1,"cast_candidates":candidates}),
            vec![book2.clone(), seg1.clone()],
            vec![],
        ),
        // The same refusal in slice mode, and for every other version no reader has.
        (
            "cast.segment",
            json!({"chapter_slice":aref("whisperbook.chapter_slice",2,'b',10),"chapter_id":"ch1"}),
            vec![],
            vec![FEATURE],
        ),
        (
            "cast.mentions",
            json!({"chapter_slice":slice,"segmentation":aref("whisperbook.segmentation",3,'c',10)}),
            vec![slice.clone()],
            vec![FEATURE],
        ),
        (
            "cast.reconcile",
            json!({"mention_sets":[aref("whisperbook.mentions",3,'e',10)]}),
            vec![],
            vec![],
        ),
        (
            "cast.describe",
            json!({"cast_candidates":aref("whisperbook.cast_candidates",3,'f',10),"candidate_id":"c"}),
            vec![],
            vec![],
        ),
        (
            "cast.mentions",
            json!({"chapter_slice":slice,"segmentation":seg2,"context":[aref("whisperbook.script",2,'9',10)]}),
            vec![slice.clone(), seg2.clone()],
            vec![FEATURE],
        ),
    ];
    for (op, payload, grants, features) in cases {
        let cli = answer_to(
            store.dir.path(),
            &invocation_of(op, payload, grants, &features),
        );
        assert_terminal_failure(&cli, "unsupported");
        assert_eq!(cli.events.len(), 2, "{}", cli.stdout);
    }
    // A version this reader never opens is not an error: a grant that is not dereferenced
    // is ignored, here an extra version-2 book beside a slice request.
    let mut s = Store::new();
    put_fixtures(&mut s, &["chapter_slice"]);
    let mut request = serde_json::to_value(patched(fixture("cast.segment"))).unwrap();
    request["request"]["input_artifacts"]
        .as_array_mut()
        .unwrap()
        .push(book2);
    let cli = answer_to(s.dir.path(), &request);
    assert!(cli.success);
    assert_eq!(cli.events.last().unwrap()["type"], "completed");
}

#[test]
fn every_request_with_ids_ends_in_a_terminal_failed_event() {
    let store = Store::new();
    let dir = store.dir.path();
    let run = |text: &str| run_cli(dir, text.as_bytes());
    // Not decodable as an invocation, but carrying both ids (in either order).
    assert_terminal_failure(
        &run(r#"{"execution_id":"exec-1","attempt_id":"att-1","request":5}"#),
        "invalid_input",
    );
    assert_terminal_failure(
        &run(r#"{"attempt_id":"att-1","execution_id":"exec-1","surprise":true,"request":{}}"#),
        "invalid_input",
    );
    // Ids first, then text that is not JSON at all.
    assert_terminal_failure(
        &run(r#"{"attempt_id":"att-1","execution_id":"exec-1","request":{{{"#),
        "invalid_input",
    );
    // A payload that violates its operation's schema.
    let request = invocation_of("cast.segment", json!({"chapter_id":"ch1"}), vec![], &[]);
    assert_terminal_failure(&answer_to(dir, &request), "invalid_input");
    // A slice request that omits the feature token the request schema requires: invalid_input,
    // even beside a feature this processor does not implement.
    let slice = aref("whisperbook.chapter_slice", 1, 'b', 10);
    let seg = aref("whisperbook.segmentation", 2, 'c', 10);
    let candidates = aref("whisperbook.cast_candidates", 1, 'd', 10);
    for (operation, payload) in [
        (
            "cast.segment",
            json!({"chapter_slice":slice,"chapter_id":"ch1"}),
        ),
        (
            "cast.mentions",
            json!({"chapter_slice":slice,"segmentation":seg}),
        ),
        (
            "cast.attribute",
            json!({"chapter_slice":slice,"segmentation":seg,"cast_candidates":candidates}),
        ),
    ] {
        for features in [vec![], vec!["future.semantic_transform"]] {
            let request = invocation_of(operation, payload.clone(), vec![slice.clone()], &features);
            assert_terminal_failure(&answer_to(dir, &request), "invalid_input");
        }
    }
    // Grants that cannot be opened: a malformed digest, too many.
    let mut bad = aref("whisperbook.chapter_slice", 1, 'b', 10);
    bad["sha256"] = json!("not-a-digest");
    let request = invocation_of(
        "cast.segment",
        json!({"chapter_slice":bad,"chapter_id":"ch1"}),
        vec![bad.clone()],
        &[FEATURE],
    );
    assert_terminal_failure(&answer_to(dir, &request), "invalid_input");
    let many: Vec<Value> = (0..1025)
        .map(|n| {
            let mut r = aref("whisperbook.chapter_slice", 1, 'b', 10);
            r["sha256"] = json!(format!("{n:064x}"));
            r
        })
        .collect();
    let request = invocation_of(
        "cast.segment",
        json!({"chapter_slice":many[0],"chapter_id":"ch1"}),
        many,
        &[FEATURE],
    );
    assert_terminal_failure(&answer_to(dir, &request), "resource_exhausted");
    // A granted object that is not in the store.
    let request = invocation_of(
        "cast.segment",
        json!({"chapter_slice":slice,"chapter_id":"ch1"}),
        vec![slice.clone()],
        &[FEATURE],
    );
    assert_terminal_failure(&answer_to(dir, &request), "unavailable");
    // An operation this adapter does not implement, and an operation version it does not.
    let request = invocation_of("voice.prepare", json!({}), vec![], &[]);
    assert_terminal_failure(&answer_to(dir, &request), "unsupported");
    let mut request = invocation_of("cast.segment", json!({}), vec![], &[]);
    request["request"]["operation_version"] = json!(2);
    assert_terminal_failure(&answer_to(dir, &request), "unsupported");
    // Over the size limit, with its ids first.
    let mut big = String::from(r#"{"attempt_id":"att-1","execution_id":"exec-1","padding":""#);
    big.push_str(&"x".repeat(5 * 1024 * 1024));
    big.push_str(r#""}"#);
    assert_terminal_failure(&run(&big), "resource_exhausted");
    // A store that cannot be opened.
    let file = dir.join("not-a-directory");
    std::fs::write(&file, b"x").unwrap();
    let request = invocation_of("cast.segment", json!({"chapter_id":"c"}), vec![], &[]);
    assert_terminal_failure(&answer_to(&file, &request), "unavailable");
}

/// Input that names no execution and attempt has nobody to answer: the only bare exit.
#[test]
fn input_without_ids_is_the_only_bare_process_error() {
    let store = Store::new();
    for text in [
        "",
        "not json",
        "[]",
        r#"{"request":{}}"#,
        r#"{"execution_id":"e"}"#,
    ] {
        let cli = run_cli(store.dir.path(), text.as_bytes());
        assert!(!cli.success, "{text}");
        assert!(cli.stdout.is_empty(), "{text}");
        assert!(!cli.stderr.is_empty(), "{text}");
    }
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
