use serde_json::{json, Value};
use tempfile::TempDir;
use whisperbook_cast::*;

struct Fixture {
    dir: TempDir,
    grants: Vec<ArtifactRef>,
    reading: ArtifactRef,
    source: ArtifactRef,
}
impl Fixture {
    fn new(text: &str) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let ctx = ExecutionContext::new(dir.path(), vec![]).unwrap();
        let source = ctx
            .write_json(
                "whisperbook.source_snapshot",
                &json!({"schema_id":"whisperbook.source_snapshot","schema_version":1}),
            )
            .unwrap();
        let raw=ctx.write_json("whisperbook.raw_book",&json!({"schema_id":"whisperbook.raw_book","schema_version":1,"source_snapshot":source})).unwrap();
        let reading=ctx.write_json("whisperbook.reading_book",&json!({"schema_id":"whisperbook.reading_book","schema_version":1,"raw_book":raw,"source_map":[],"language":"en","chapters":[{"chapter_id":"ch","title":"Test","block_ids":["b"]}],"blocks":[{"block_id":"b","text":text,"role":"narration","source_ranges":[{"start":0,"end":text.len()}]}],"coverage":{"status":"complete"}})).unwrap();
        Self {
            dir,
            grants: vec![source.clone(), raw, reading.clone()],
            reading,
            source,
        }
    }
    fn call(&mut self, op: &str, payload: Value) -> (ArtifactRef, Value) {
        let inv = self.inv(op, payload);
        self.run(inv)
    }
    /// `call` under another profile; a speaker-ranker profile names and is granted its
    /// pinned model assets.
    fn call_as(
        &mut self,
        op: &str,
        payload: Value,
        profile: &str,
        features: &[&str],
    ) -> (ArtifactRef, Value) {
        let mut inv = self.inv(op, payload);
        inv.request.execution_profile.profile_id = profile.into();
        inv.request.required_features = features.iter().map(|f| f.to_string()).collect();
        if profile == "en-speaker-ranker-v1" {
            inv.request.execution_profile.model_assets = ranker_model_refs();
            inv.request.input_artifacts.extend(ranker_model_refs());
        }
        self.run(inv)
    }
    fn run(&mut self, inv: Invocation) -> (ArtifactRef, Value) {
        let ctx =
            ExecutionContext::new(self.dir.path(), inv.request.input_artifacts.clone()).unwrap();
        let events = execute(&inv, &ctx);
        let last = serde_json::to_value(events.last().unwrap()).unwrap();
        assert_eq!(last["type"], "completed", "{last}");
        for (n, e) in events.iter().enumerate() {
            assert_eq!(e.sequence, n as u64);
        }
        let r: ArtifactRef =
            serde_json::from_value(last["result"]["output_refs"][0].clone()).unwrap();
        self.grants.push(r.clone());
        let ctx = ExecutionContext::new(self.dir.path(), self.grants.clone()).unwrap();
        let value = ctx.read_json(&r).unwrap();
        (r, value)
    }
    fn inv(&self, op: &str, payload: Value) -> Invocation {
        Invocation {
            execution_id: "e".into(),
            attempt_id: "a".into(),
            request: Request {
                operation_id: op.into(),
                operation_version: 1,
                payload,
                input_artifacts: self.grants.clone(),
                required_features: vec![],
                execution_profile: ExecutionProfile {
                    profile_id: "default".into(),
                    adapter_id: "whisperbook-cast".into(),
                    adapter_version: ADAPTER_VERSION.into(),
                    model_assets: vec![],
                    settings: Default::default(),
                },
            },
        }
    }
    fn put(&mut self, schema: &str, value: Value) -> ArtifactRef {
        let ctx = ExecutionContext::new(self.dir.path(), self.grants.clone()).unwrap();
        let r = ctx.write_json(schema, &value).unwrap();
        self.grants.push(r.clone());
        r
    }
}
#[test]
fn all_five_operations_with_evidence_and_unknowns() {
    let mut f = Fixture::new("Alice said, \"Hello.\"\n\"I am alone.\"");
    let (seg, _) = f.call(
        "cast.segment",
        json!({"reading_book":f.reading,"chapter_id":"ch"}),
    );
    let (m, _) = f.call(
        "cast.mentions",
        json!({"reading_book":f.reading,"segmentation":seg}),
    );
    let (c, cv) = f.call("cast.reconcile", json!({"mention_sets":[m]}));
    assert!(cv["base_cast"].is_null());
    let (_, a) = f.call(
        "cast.attribute",
        json!({"reading_book":f.reading,"segmentation":seg,"cast_candidates":c}),
    );
    let candidate = a["decisions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|d| d["speaker_kind"] == "candidate")
        .unwrap();
    assert!(!candidate["evidence"].as_array().unwrap().is_empty());
    assert!(a["decisions"]
        .as_array()
        .unwrap()
        .iter()
        .any(|d| d["speaker_kind"] == "unknown"));
    let (_, sheet) = f.call(
        "cast.describe",
        json!({"cast_candidates":c,"candidate_id":cv["candidates"][0]["candidate_id"]}),
    );
    assert!(sheet["description"]
        .as_str()
        .unwrap()
        .contains("Gender: unknown. Age: unknown."));
}
#[test]
fn transitive_grants_required_and_unsupported_rejected() {
    let f = Fixture::new("Alice said, \"Hello.\"");
    let mut inv = f.inv(
        "cast.segment",
        json!({"reading_book":f.reading,"chapter_id":"ch"}),
    );
    inv.request.input_artifacts = vec![f.reading.clone()];
    let ctx = ExecutionContext::new(f.dir.path(), inv.request.input_artifacts.clone()).unwrap();
    let e = execute(&inv, &ctx);
    assert_eq!(e.last().unwrap().body["error"]["code"], "invalid_input");
    inv.request.required_features = vec!["trained-classifier".into()];
    let e = execute(&inv, &ctx);
    assert_eq!(e.last().unwrap().body["error"]["code"], "unsupported");
}
#[test]
fn fixed_snapshot_input_finish_order_is_irrelevant() {
    let mut f = Fixture::new("Alice said, \"Hello.\" Bob answered, \"Bye.\"");
    let (s, _) = f.call(
        "cast.segment",
        json!({"reading_book":f.reading,"chapter_id":"ch"}),
    );
    let (m, mv) = f.call(
        "cast.mentions",
        json!({"reading_book":f.reading,"segmentation":s}),
    );
    let mut second = mv.clone();
    second["mentions"].as_array_mut().unwrap().pop();
    let m2 = f.put("whisperbook.mentions", second);
    let (a, _) = f.call("cast.reconcile", json!({"mention_sets":[m,m2]}));
    let (b, _) = f.call("cast.reconcile", json!({"mention_sets":[m2,m]}));
    assert_eq!(a, b);
}
#[test]
fn constraints_never_override_host_speaker_with_heuristic() {
    let text = "Alice said, \"Hello.\"";
    let mut f = Fixture::new(text);
    let (s, sv) = f.call(
        "cast.segment",
        json!({"reading_book":f.reading,"chapter_id":"ch"}),
    );
    let (m, _) = f.call(
        "cast.mentions",
        json!({"reading_book":f.reading,"segmentation":s}),
    );
    let (c, _) = f.call("cast.reconcile", json!({"mention_sets":[m]}));
    let span = sv["spans"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["kind"] == "dialogue")
        .unwrap();
    let correction=f.put("whisperbook.corrections",json!({"schema_id":"whisperbook.corrections","schema_version":1,"corrections":[{"correction_id":"c","logical_target_id":"accepted-utterance-1","kind":"speaker","value":"accepted-bob","anchor":{"source_snapshot":f.source,"range":{"start":0,"end":text.len()},"quote":"Hello.","prefix":"","suffix":""},"made_at":"2026-11-14T00:00:00Z"}]}));
    let (_,a)=f.call("cast.attribute",json!({"reading_book":f.reading,"segmentation":s,"cast_candidates":c,"constraints":correction}));
    let decision = a["decisions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|d| d["span_id"] == span["span_id"])
        .unwrap();
    assert_eq!(decision["speaker_kind"], "unknown");
    assert!(decision.get("candidate_id").is_none());
}
#[test]
fn integrity_and_cancellation_are_real() {
    let f = Fixture::new("Hi");
    let ctx = ExecutionContext::new(f.dir.path(), f.grants.clone()).unwrap();
    std::fs::write(f.dir.path().join("objects").join(&f.reading.sha256), b"bad").unwrap();
    assert_eq!(
        ctx.read_json(&f.reading).unwrap_err().code,
        "artifact_integrity"
    );
    ctx.cancelled
        .store(true, std::sync::atomic::Ordering::Relaxed);
    let inv = f.inv(
        "cast.segment",
        json!({"reading_book":f.reading,"chapter_id":"ch"}),
    );
    let events = execute(&inv, &ctx);
    assert_eq!(events.last().unwrap().body["type"], "cancelled");
}

#[test]
fn accepted_snapshot_base_is_explicit_and_stale_base_is_rejected() {
    let mut f = Fixture::new("Alice said, \"Hello.\"");
    let snapshot=f.put("whisperbook.cast_snapshot",json!({"schema_id":"whisperbook.cast_snapshot","schema_version":1,"revision_id":"revision-1","characters":[],"bindings":[],"redirects":[]}));
    let (s, _) = f.call(
        "cast.segment",
        json!({"reading_book":f.reading,"chapter_id":"ch"}),
    );
    let (m, _) = f.call(
        "cast.mentions",
        json!({"reading_book":f.reading,"segmentation":s}),
    );
    let (c, cv) = f.call(
        "cast.reconcile",
        json!({"mention_sets":[m],"accepted_cast":snapshot}),
    );
    assert_eq!(cv["base_cast"], json!(snapshot));
    let newer=f.put("whisperbook.cast_snapshot",json!({"schema_id":"whisperbook.cast_snapshot","schema_version":1,"revision_id":"revision-2","characters":[],"bindings":[],"redirects":[]}));
    let inv=f.inv("cast.attribute",json!({"reading_book":f.reading,"segmentation":s,"cast_candidates":c,"accepted_cast":newer}));
    let ctx = ExecutionContext::new(f.dir.path(), f.grants.clone()).unwrap();
    let events = execute(&inv, &ctx);
    assert_eq!(events.last().unwrap().body["error"]["code"], "conflict");
}

#[test]
fn existing_corrupt_digest_is_never_overwritten() {
    let dir = tempfile::tempdir().unwrap();
    let ctx = ExecutionContext::new(dir.path(), vec![]).unwrap();
    let v = json!({"schema_id":"whisperbook.character_sheet","schema_version":1,"test":"value"});
    let r = ctx.write_json("whisperbook.character_sheet", &v).unwrap();
    let p = dir.path().join("objects").join(r.sha256);
    std::fs::write(&p, b"corruption").unwrap();
    assert!(ctx.write_json("whisperbook.character_sheet", &v).is_err());
    assert_eq!(std::fs::read(p).unwrap(), b"corruption");
}

#[test]
fn sentence_spans_preserve_unicode_quotes_and_reporting_evidence() {
    let text = "Alice said, “Déjà là ? Très bien !” Then she left. Bob stayed.";
    let mut f = Fixture::new(text);
    let (s, sv) = f.call(
        "cast.segment",
        json!({"reading_book":f.reading,"chapter_id":"ch"}),
    );
    let spans = sv["spans"].as_array().unwrap();
    let joined: String = spans
        .iter()
        .map(|s| {
            &text[s["range"]["start"].as_u64().unwrap() as usize
                ..s["range"]["end"].as_u64().unwrap() as usize]
        })
        .collect();
    assert_eq!(joined, text);
    assert_eq!(spans.iter().filter(|s| s["kind"] == "dialogue").count(), 2);
    let (m, _) = f.call(
        "cast.mentions",
        json!({"reading_book":f.reading,"segmentation":s}),
    );
    let (c, _) = f.call("cast.reconcile", json!({"mention_sets":[m]}));
    let (_, a) = f.call(
        "cast.attribute",
        json!({"reading_book":f.reading,"segmentation":s,"cast_candidates":c}),
    );
    assert_eq!(
        a["decisions"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|d| d["speaker_kind"] == "candidate")
            .count(),
        2
    );
}

#[test]
fn optional_top_level_metadata_is_accepted_but_nested_semantics_stay_closed() {
    let mut f = Fixture::new("Alice said, \"Hello.\"");
    let ctx = ExecutionContext::new(f.dir.path(), f.grants.clone()).unwrap();
    let mut book = ctx.read_json(&f.reading).unwrap();
    book["note"] = json!("minor metadata from a newer compatible producer");
    let reading = f.put("whisperbook.reading_book", book.clone());
    let (_, seg) = f.call(
        "cast.segment",
        json!({"reading_book":reading,"chapter_id":"ch"}),
    );
    assert!(!seg["spans"].as_array().unwrap().is_empty());
    book["blocks"][0]["new_semantic_field"] = json!("cannot silently change block semantics");
    let nested = f.put("whisperbook.reading_book", book);
    let inv = f.inv(
        "cast.segment",
        json!({"reading_book":nested,"chapter_id":"ch"}),
    );
    let ctx = ExecutionContext::new(f.dir.path(), f.grants.clone()).unwrap();
    let events = execute(&inv, &ctx);
    assert_eq!(
        events.last().unwrap().body["error"]["code"],
        "invalid_input"
    );
}

#[test]
fn closing_quotes_after_unicode_whitespace_stay_with_the_sentence() {
    for text in [
        "Alice posa sa tasse. « Allons-nous jusqu’à la mer ? » demanda-t-elle.",
        "Alice said, « Allons-nous jusqu’à la mer ?\u{202f}» Puis elle partit.",
        "Alice said, “Are we leaving ? ” Then she left.",
        "Alice said, « He asked “Are we leaving ? ” » Then she left.",
        "Alice said, « Bonjour. “Are we leaving ? ” » Then she left.",
    ] {
        let mut f = Fixture::new(text);
        let (_, sv) = f.call(
            "cast.segment",
            json!({"reading_book":f.reading,"chapter_id":"ch"}),
        );
        let spans = sv["spans"].as_array().unwrap();
        let pieces: Vec<_> = spans
            .iter()
            .map(|s| {
                &text[s["range"]["start"].as_u64().unwrap() as usize
                    ..s["range"]["end"].as_u64().unwrap() as usize]
            })
            .collect();
        assert_eq!(pieces.concat(), text);
        for (span, piece) in spans.iter().zip(pieces) {
            if span["kind"] == "dialogue" {
                assert!(
                    piece.chars().any(char::is_alphanumeric),
                    "punctuation-only dialogue: {piece:?}"
                );
            }
        }
    }
}

#[test]
fn neural_profile_is_pinned_and_never_silently_falls_back() {
    let mut f = Fixture::new("Alice said, \"hello.\"");
    let (s, _) = f.call(
        "cast.segment",
        json!({"reading_book":f.reading,"chapter_id":"ch"}),
    );
    let (m, _) = f.call(
        "cast.mentions",
        json!({"reading_book":f.reading,"segmentation":s}),
    );
    let (c, _) = f.call("cast.reconcile", json!({"mention_sets":[m]}));
    let mut inv = f.inv(
        "cast.attribute",
        json!({"reading_book":f.reading,"segmentation":s,"cast_candidates":c}),
    );
    inv.request.execution_profile.profile_id = "neural-qwen3-4b-instruct-q4-v3".into();
    inv.request.execution_profile.model_assets = vec![neural_model_ref()];
    let ctx = ExecutionContext::new(f.dir.path(), f.grants.clone()).unwrap();
    assert_eq!(
        execute(&inv, &ctx).last().unwrap().body["error"]["code"],
        "invalid_input"
    );
    inv.request.input_artifacts.push(neural_model_ref());
    let ctx = ExecutionContext::new(f.dir.path(), inv.request.input_artifacts.clone()).unwrap();
    let events = execute(&inv, &ctx);
    assert_eq!(events.last().unwrap().body["type"], "failed");
    assert_eq!(events.last().unwrap().body["error"]["code"], "unavailable");
    assert!(events.last().unwrap().body["error"]["message"]
        .as_str()
        .unwrap()
        .starts_with("artifact_io:"));
    assert!(!events.iter().any(|e| e.body["type"] == "artifact"));
    inv.request
        .execution_profile
        .settings
        .insert("temperature".into(), json!(0.7));
    assert_eq!(
        execute(&inv, &ctx).last().unwrap().body["error"]["code"],
        "unsupported"
    );
}

#[test]
fn npu_ranker_profile_is_pinned_and_unsupported_without_the_htp_feature() {
    let mut f = Fixture::new("Alice said, \"hello.\"");
    let (s, _) = f.call(
        "cast.segment",
        json!({"reading_book":f.reading,"chapter_id":"ch"}),
    );
    let (m, _) = f.call(
        "cast.mentions",
        json!({"reading_book":f.reading,"segmentation":s}),
    );
    let (c, _) = f.call("cast.reconcile", json!({"mention_sets":[m]}));
    let advertised = describe()["operations"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["operation_id"] == "cast.attribute")
        .unwrap()["profiles"]
        .as_array()
        .unwrap()
        .iter()
        .any(|p| p["profile_id"] == "en-speaker-ranker-v1-htp");
    assert_eq!(advertised, cfg!(feature = "htp"));
    let manifest: Value =
        serde_json::from_str(include_str!("../models/en-speaker-ranker-v1.json")).unwrap();
    let assets: Vec<ArtifactRef> = manifest["paths"]["htp"]["model_assets"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| {
            let mut a = a.clone();
            a.as_object_mut().unwrap().remove("name");
            serde_json::from_value(a).unwrap()
        })
        .collect();
    let mut inv = f.inv(
        "cast.attribute",
        json!({"reading_book":f.reading,"segmentation":s,"cast_candidates":c}),
    );
    inv.request.execution_profile.profile_id = "en-speaker-ranker-v1-htp".into();
    // The CPU path's assets are not this profile's.
    inv.request.execution_profile.model_assets = ranker_model_refs();
    inv.request.input_artifacts.extend(ranker_model_refs());
    let ctx = ExecutionContext::new(f.dir.path(), inv.request.input_artifacts.clone()).unwrap();
    assert_eq!(
        execute(&inv, &ctx).last().unwrap().body["error"]["code"],
        "unsupported"
    );
    // Its own assets, not granted: refused before anything runs.
    inv.request.execution_profile.model_assets = assets.clone();
    let ctx = ExecutionContext::new(f.dir.path(), inv.request.input_artifacts.clone()).unwrap();
    assert_eq!(
        execute(&inv, &ctx).last().unwrap().body["error"]["code"],
        "invalid_input"
    );
    // Granted: without the htp feature the path does not exist, and Cast never runs the CPU path instead.
    inv.request.input_artifacts.extend(assets);
    let ctx = ExecutionContext::new(f.dir.path(), inv.request.input_artifacts.clone()).unwrap();
    let events = execute(&inv, &ctx);
    let last = &events.last().unwrap().body;
    assert_eq!(last["type"], "failed");
    if cfg!(feature = "htp") {
        return; // a build with the bridge goes on to the runtime config, which this store lacks
    }
    assert_eq!(last["error"]["code"], "unsupported");
    assert!(
        last["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Cargo feature htp"),
        "{last}"
    );
    assert!(!events.iter().any(|e| e.body["type"] == "artifact"));
}

#[test]
fn gpu_ranker_profile_is_pinned_and_unsupported_without_the_gpu_feature() {
    let mut f = Fixture::new("Alice said, \"hello.\"");
    let (s, _) = f.call(
        "cast.segment",
        json!({"reading_book":f.reading,"chapter_id":"ch"}),
    );
    let (m, _) = f.call(
        "cast.mentions",
        json!({"reading_book":f.reading,"segmentation":s}),
    );
    let (c, _) = f.call("cast.reconcile", json!({"mention_sets":[m]}));
    let advertised = describe()["operations"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["operation_id"] == "cast.attribute")
        .unwrap()["profiles"]
        .as_array()
        .unwrap()
        .iter()
        .any(|p| p["profile_id"] == "en-speaker-ranker-v1-gpu");
    assert_eq!(advertised, cfg!(feature = "gpu"));
    let manifest: Value =
        serde_json::from_str(include_str!("../models/en-speaker-ranker-v1.json")).unwrap();
    let assets: Vec<ArtifactRef> = manifest["paths"]["gpu"]["model_assets"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| {
            let mut a = a.clone();
            a.as_object_mut().unwrap().remove("name");
            serde_json::from_value(a).unwrap()
        })
        .collect();
    let mut inv = f.inv(
        "cast.attribute",
        json!({"reading_book":f.reading,"segmentation":s,"cast_candidates":c}),
    );
    inv.request.execution_profile.profile_id = "en-speaker-ranker-v1-gpu".into();
    // The CPU path's assets are not this profile's.
    inv.request.execution_profile.model_assets = ranker_model_refs();
    inv.request.input_artifacts.extend(ranker_model_refs());
    let ctx = ExecutionContext::new(f.dir.path(), inv.request.input_artifacts.clone()).unwrap();
    assert_eq!(
        execute(&inv, &ctx).last().unwrap().body["error"]["code"],
        "unsupported"
    );
    // Its own assets, not granted: refused before anything runs.
    inv.request.execution_profile.model_assets = assets.clone();
    let ctx = ExecutionContext::new(f.dir.path(), inv.request.input_artifacts.clone()).unwrap();
    assert_eq!(
        execute(&inv, &ctx).last().unwrap().body["error"]["code"],
        "invalid_input"
    );
    // Granted: without the gpu feature the path does not exist, and Cast never runs the CPU path instead.
    inv.request.input_artifacts.extend(assets);
    let ctx = ExecutionContext::new(f.dir.path(), inv.request.input_artifacts.clone()).unwrap();
    let events = execute(&inv, &ctx);
    let last = &events.last().unwrap().body;
    assert_eq!(last["type"], "failed");
    if cfg!(feature = "gpu") {
        return; // a build with the bridge goes on to the runtime config, which this store lacks
    }
    assert_eq!(last["error"]["code"], "unsupported");
    assert!(
        last["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Cargo feature gpu"),
        "{last}"
    );
    assert!(!events.iter().any(|e| e.body["type"] == "artifact"));
}

#[test]
fn same_labels_in_different_chapters_remain_distinct_and_attribute_in_scope() {
    let mut f = Fixture::new("unused");
    let ctx = ExecutionContext::new(f.dir.path(), f.grants.clone()).unwrap();
    let mut book = ctx.read_json(&f.reading).unwrap();
    book["chapters"] = json!([
        {"chapter_id":"mother","title":"Mother","block_ids":["m"]},
        {"chapter_id":"daughter","title":"Daughter","block_ids":["d"]}
    ]);
    book["blocks"] = json!([
        {"block_id":"m","text":"Catherine said, \"I am the mother.\"","role":"narration","source_ranges":[]},
        {"block_id":"d","text":"Catherine said, \"I am the daughter.\"","role":"narration","source_ranges":[]}
    ]);
    f.reading = f.put("whisperbook.reading_book", book);
    let mut sets = vec![];
    let mut segmentations = vec![];
    for chapter in ["mother", "daughter"] {
        let (seg, _) = f.call(
            "cast.segment",
            json!({"reading_book":f.reading,"chapter_id":chapter}),
        );
        let (mentions, _) = f.call(
            "cast.mentions",
            json!({"reading_book":f.reading,"segmentation":seg}),
        );
        sets.push(mentions);
        segmentations.push(seg);
    }
    let (reference, cast) = f.call("cast.reconcile", json!({"mention_sets":sets}));
    let candidates = cast["candidates"].as_array().unwrap();
    assert_eq!(candidates.len(), 2);
    assert_eq!(candidates[0]["labels"], json!(["Catherine"]));
    assert_eq!(candidates[1]["labels"], json!(["Catherine"]));
    assert_ne!(candidates[0]["candidate_id"], candidates[1]["candidate_id"]);
    let mut speakers = vec![];
    for segmentation in segmentations {
        let (_, attribution) = f.call("cast.attribute",json!({"reading_book":f.reading,"segmentation":segmentation,"cast_candidates":reference}));
        let candidate = attribution["decisions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|d| d["speaker_kind"] == "candidate")
            .unwrap();
        speakers.push(candidate["candidate_id"].clone());
    }
    assert_ne!(speakers[0], speakers[1]);
}

#[test]
fn retired_neural_profile_requires_an_explicit_new_proposal() {
    let f = Fixture::new("Alice said, \"hello.\"");
    let mut invocation = f.inv(
        "cast.segment",
        json!({"reading_book":f.reading,"chapter_id":"ch"}),
    );
    invocation.request.execution_profile.profile_id = "neural-qwen3-4b-instruct-q4-v2".into();
    invocation.request.execution_profile.adapter_version = "0.1.0".into();
    let context = ExecutionContext::new(f.dir.path(), f.grants.clone()).unwrap();
    let events = execute(&invocation, &context);
    let error = &events.last().unwrap().body["error"];
    assert_eq!(error["code"], "unsupported");
    assert!(error["message"].as_str().unwrap().contains("v2 is retired"));
}

#[test]
fn optional_roles_retain_exact_narration_but_never_propose_characters() {
    let mut f = Fixture::new("Bob said, \"hello.\"");
    let ctx = ExecutionContext::new(f.dir.path(), f.grants.clone()).unwrap();
    let mut book = ctx.read_json(&f.reading).unwrap();
    book["chapters"][0]["block_ids"] = json!(["h", "n", "f", "b"]);
    let blocks = book["blocks"].as_array_mut().unwrap();
    for (id, role, text) in [
        ("h", "heading", "Alice said, \"a heading\"."),
        ("n", "note", "Margaret wrote this note. A second sentence."),
        ("f", "furniture", "Paris, page one."),
    ] {
        blocks.push(json!({"block_id":id,"text":text,"role":role,"source_ranges":[]}));
    }
    f.reading = f.put("whisperbook.reading_book", book.clone());
    let (segmentation, seg) = f.call(
        "cast.segment",
        json!({"reading_book":f.reading,"chapter_id":"ch"}),
    );
    for block in book["blocks"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|b| b["block_id"] != "b")
    {
        let spans: Vec<_> = seg["spans"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|s| s["block_id"] == block["block_id"])
            .collect();
        assert!(!spans.is_empty());
        if block["block_id"] == "n" {
            assert_eq!(spans.len(), 2);
        }
        assert!(spans.iter().all(|s| s["kind"] == "narration"));
        let text = block["text"].as_str().unwrap();
        let reconstructed: String = spans
            .iter()
            .map(|s| {
                &text[s["range"]["start"].as_u64().unwrap() as usize
                    ..s["range"]["end"].as_u64().unwrap() as usize]
            })
            .collect();
        assert_eq!(reconstructed, text);
    }
    let (mentions, _) = f.call(
        "cast.mentions",
        json!({"reading_book":f.reading,"segmentation":segmentation}),
    );
    let (_, cast) = f.call("cast.reconcile", json!({"mention_sets":[mentions]}));
    assert_eq!(cast["candidates"].as_array().unwrap().len(), 1);
    assert_eq!(cast["candidates"][0]["labels"], json!(["Bob"]));
}

#[test]
fn descriptions_only_under_ranker_profiles() {
    let mut f = Fixture::new("Alice said, \"Hello.\" A nurse came in.");
    let (seg, _) = f.call(
        "cast.segment",
        json!({"reading_book":f.reading,"chapter_id":"ch"}),
    );
    let payload = json!({"reading_book":f.reading,"segmentation":seg});
    let (rules, rules_set) = f.call_as("cast.mentions", payload.clone(), "rules-en-fr-v1", &[]);
    let (ranker, ranker_set) = f.call_as("cast.mentions", payload, "en-speaker-ranker-v1", &[]);
    let kinds = |set: &Value| -> Vec<(String, String)> {
        set["mentions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| {
                (
                    m["kind"].as_str().unwrap().to_string(),
                    m["text"].as_str().unwrap().to_string(),
                )
            })
            .collect()
    };
    assert!(kinds(&rules_set).iter().all(|(k, _)| k != "description"));
    let described: Vec<_> = kinds(&ranker_set)
        .into_iter()
        .filter(|(k, _)| k == "description")
        .collect();
    assert_eq!(described, vec![("description".into(), "nurse".into())]);
    // Without its description the ranker's set is the rules' set, mention for mention.
    let mut without = ranker_set["mentions"].clone();
    without
        .as_array_mut()
        .unwrap()
        .retain(|m| m["kind"] != "description");
    assert_eq!(without, rules_set["mentions"]);

    let gender = ["cast.candidate_gender.v1"];
    let (_, from_rules) = f.call_as(
        "cast.reconcile",
        json!({"mention_sets":[rules]}),
        "rules-en-fr-v1",
        &gender,
    );
    let (c, from_ranker) = f.call_as(
        "cast.reconcile",
        json!({"mention_sets":[ranker]}),
        "rules-en-fr-v1",
        &gender,
    );
    let candidates = from_ranker["candidates"].as_array().unwrap();
    let nurse: Vec<&Value> = candidates
        .iter()
        .filter(|c| c["labels"] == json!(["nurse"]))
        .collect();
    assert_eq!(nurse.len(), 1);
    // "nurse" is not one of gender.rs's gendered nouns, and nothing else here says.
    assert_eq!(nurse[0]["gender"], "unknown");
    assert_eq!(nurse[0]["evidence"].as_array().unwrap().len(), 1);
    // The name candidates are those of the rules' set, gender included.
    let names = |cast: &Value| -> Vec<(Value, Value)> {
        cast["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|c| c["labels"] != json!(["nurse"]))
            .map(|c| (c["labels"].clone(), c["gender"].clone()))
            .collect()
    };
    assert_eq!(names(&from_ranker), names(&from_rules));
    assert!(!names(&from_rules).is_empty());

    // A version-1 description candidate is valid evidence: describe and attribute accept it.
    let (_, sheet) = f.call(
        "cast.describe",
        json!({"cast_candidates":c,"candidate_id":nurse[0]["candidate_id"]}),
    );
    assert!(sheet["description"]
        .as_str()
        .unwrap()
        .starts_with("Mentioned as nurse."));
    f.call(
        "cast.attribute",
        json!({"reading_book":f.reading,"segmentation":seg,"cast_candidates":c}),
    );
}

#[test]
fn a_description_candidate_never_answers_for_a_name() {
    // "Nurse said" is a name to the rules; the chapter's "the nurse" is a description
    // candidate with the same lowercased label, which must not make the rules' answer ambiguous.
    let mut f = Fixture::new("\"Hello,\" Nurse said. The nurse left.");
    let (seg, _) = f.call(
        "cast.segment",
        json!({"reading_book":f.reading,"chapter_id":"ch"}),
    );
    let (m, _) = f.call_as(
        "cast.mentions",
        json!({"reading_book":f.reading,"segmentation":seg}),
        "en-speaker-ranker-v1",
        &[],
    );
    let (c, cast) = f.call("cast.reconcile", json!({"mention_sets":[m]}));
    let id_of = |label: &str| {
        cast["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["labels"] == json!([label]))
            .unwrap()["candidate_id"]
            .clone()
    };
    assert_ne!(id_of("Nurse"), id_of("nurse"));
    let (_, a) = f.call_as(
        "cast.attribute",
        json!({"reading_book":f.reading,"segmentation":seg,"cast_candidates":c}),
        "rules-en-fr-v1",
        &[],
    );
    let spoken: Vec<&Value> = a["decisions"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|d| d["speaker_kind"] != "narrator")
        .collect();
    assert_eq!(spoken.len(), 1);
    assert_eq!(spoken[0]["speaker_kind"], "candidate", "{a}");
    assert_eq!(spoken[0]["candidate_id"], id_of("Nurse"));
}

#[test]
fn a_description_never_changes_the_gender_of_a_name() {
    // The name "Widow" and the description "widow" share a lowercased label; the description's
    // noun is female, the pronouns after the name are male. Each keeps its own.
    let mut f = Fixture::new("Widow stood. He laughed. Widow sat. He smiled. The widow left.");
    let (seg, _) = f.call(
        "cast.segment",
        json!({"reading_book":f.reading,"chapter_id":"ch"}),
    );
    let payload = json!({"reading_book":f.reading,"segmentation":seg});
    let (rules, _) = f.call_as("cast.mentions", payload.clone(), "rules-en-fr-v1", &[]);
    let (ranker, _) = f.call_as("cast.mentions", payload, "en-speaker-ranker-v1", &[]);
    let gender = ["cast.candidate_gender.v1"];
    let of = |cast: &Value, label: &str| {
        cast["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["labels"] == json!([label]))
            .unwrap()["gender"]
            .clone()
    };
    let (_, from_rules) = f.call_as(
        "cast.reconcile",
        json!({"mention_sets":[rules]}),
        "default",
        &gender,
    );
    let (_, from_ranker) = f.call_as(
        "cast.reconcile",
        json!({"mention_sets":[ranker]}),
        "default",
        &gender,
    );
    assert_eq!(of(&from_rules, "Widow"), "male");
    assert_eq!(of(&from_ranker, "Widow"), "male");
    assert_eq!(of(&from_ranker, "widow"), "female");
}
