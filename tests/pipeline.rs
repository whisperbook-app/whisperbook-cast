//! End-to-end Contracts v2.0 pipeline, C ABI, limits, cancellation, and invariance tests.
use serde_json::{json, Value};
use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::atomic::{AtomicUsize, Ordering};
use tempfile::TempDir;
use whisperbook_cast::*;

extern "C" {
    fn wb_cast_describe() -> *mut c_char;
    fn wb_cast_call(invocation_json: *const c_char, store_path: *const c_char) -> *mut c_char;
    fn wb_cast_call_with_events(
        invocation_json: *const c_char,
        store_path: *const c_char,
        event_cb: Option<unsafe extern "C" fn(*const c_char, *mut c_void)>,
        cancel_cb: Option<unsafe extern "C" fn(*mut c_void) -> bool>,
        user_data: *mut c_void,
    ) -> *mut c_char;
    fn wb_cast_warm(store_path: *const c_char, request_json: *const c_char) -> *mut c_char;
    fn wb_cast_free(value: *mut c_char);
}

struct Fixture {
    dir: TempDir,
    grants: Vec<ArtifactRef>,
    slice: ArtifactRef,
}

impl Fixture {
    fn new(language: &str, blocks: &[(&str, &str, &str)]) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let ctx = ExecutionContext::new(dir.path(), vec![]).unwrap();
        let slice = ctx
            .write_json(
                "whisperbook.chapter_slice",
                &json!({
                    "schema_id": "whisperbook.chapter_slice",
                    "schema_version": ARTIFACT_SCHEMA_VERSION,
                    "chapter_id": "ch1",
                    "title": "Chapter 1",
                    "language": language,
                    "extent": "chapter",
                    "blocks": blocks.iter().map(|(id, text, role)| {
                        json!({"block_id": id, "text": text, "role": role})
                    }).collect::<Vec<_>>()
                }),
            )
            .unwrap();
        Self {
            dir,
            grants: vec![slice.clone()],
            slice,
        }
    }

    fn inv(&self, op: &str, payload: Value) -> Invocation {
        Invocation {
            execution_id: "exec-1".into(),
            attempt_id: "attempt-1".into(),
            request: Request {
                operation_id: op.into(),
                operation_version: OPERATION_VERSION,
                payload,
                input_artifacts: self.grants.clone(),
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
        }
    }

    fn run(&mut self, inv: Invocation) -> (ArtifactRef, Value) {
        let ctx =
            ExecutionContext::new(self.dir.path(), inv.request.input_artifacts.clone()).unwrap();
        let events = execute(&inv, &ctx);
        for (n, e) in events.iter().enumerate() {
            assert_eq!(e.sequence(), n as u64);
        }
        let last = serde_json::to_value(events.last().unwrap()).unwrap();
        assert_eq!(last["type"], "completed", "{last}");
        let r: ArtifactRef =
            serde_json::from_value(last["result"]["output_refs"][0].clone()).unwrap();
        if !self.grants.contains(&r) {
            self.grants.push(r.clone());
        }
        let ctx = ExecutionContext::new(self.dir.path(), self.grants.clone()).unwrap();
        let val = (*ctx.read_json_value(&r, &r.schema_id).unwrap()).clone();
        (r, val)
    }

    fn call(&mut self, op: &str, payload: Value) -> (ArtifactRef, Value) {
        let inv = self.inv(op, payload);
        self.run(inv)
    }

    fn put(&mut self, schema: &str, value: Value) -> ArtifactRef {
        let ctx = ExecutionContext::new(self.dir.path(), self.grants.clone()).unwrap();
        let r = ctx.write_json(schema, &value).unwrap();
        if !self.grants.contains(&r) {
            self.grants.push(r.clone());
        }
        r
    }
}

#[test]
fn describe_advertises_v2_capabilities_packs_and_mit_default() {
    let caps = describe();
    assert_eq!(caps.wire_version, WIRE_VERSION);
    assert_eq!(caps.adapter_id, ADAPTER_ID);
    assert_eq!(caps.adapter_version, ADAPTER_VERSION);
    assert_eq!(caps.transport, Some(TransportKind::InProcess));
    assert_eq!(caps.operations.len(), 5);
    for op in &caps.operations {
        assert_eq!(op.operation_versions, vec![OPERATION_VERSION]);
        assert!(op.features.contains(&"grants.dereferenced".to_string()));
        for prof in &op.profiles {
            assert!(prof.pack.is_some());
            assert!(prof.option_values.is_some());
            assert!(prof.licences.as_ref().is_some_and(|l| !l.is_empty()));
            // Default MIT build must never advertise QAIRT htp/gpu profiles.
            #[cfg(not(feature = "htp"))]
            assert_ne!(prof.profile_id, "en-speaker-ranker-v2-htp");
            #[cfg(not(feature = "gpu"))]
            assert_ne!(prof.profile_id, "en-speaker-ranker-v2-gpu");
        }
    }
}

#[test]
fn all_five_operations_end_to_end_with_traits_and_gender_hints() {
    let mut f = Fixture::new(
        "en",
        &[
            (
                "b0",
                "Then Doctor Alice, a tall, gentle elderly woman, entered the room.",
                "narration",
            ),
            ("b1", "“Hello,” said Doctor Alice.", "dialogue"),
            ("b2", "“I am alone,” he whispered.", "dialogue"),
        ],
    );
    let (seg, seg_val) = f.call(
        "cast.segment",
        json!({"chapter_slice": f.slice, "chapter_id": "ch1"}),
    );
    assert_eq!(seg_val["schema_version"], ARTIFACT_SCHEMA_VERSION);
    let (m, m_val) = f.call(
        "cast.mentions",
        json!({"chapter_slice": f.slice, "segmentation": seg}),
    );
    assert_eq!(m_val["schema_version"], ARTIFACT_SCHEMA_VERSION);
    let (c, cv) = f.call("cast.reconcile", json!({"mention_sets": [m]}));
    assert_eq!(cv["schema_version"], ARTIFACT_SCHEMA_VERSION);
    assert!(cv["base_cast"].is_null());
    assert_eq!(cv["storyteller_gender"], "unknown");
    let (_, a) = f.call(
        "cast.attribute",
        json!({"chapter_slice": f.slice, "segmentation": seg, "cast_candidates": c}),
    );
    assert_eq!(a["schema_version"], ARTIFACT_SCHEMA_VERSION);
    let decisions = a["decisions"].as_array().unwrap();
    let resolved = decisions
        .iter()
        .find(|d| d["speaker_kind"] == "candidate")
        .unwrap();
    assert!(!resolved["evidence"].as_array().unwrap().is_empty());
    assert!(resolved.get("gender_hint").is_none());

    let unknown = decisions
        .iter()
        .find(|d| d["speaker_kind"] == "unknown")
        .unwrap();
    assert_eq!(unknown["gender_hint"], "male");

    let cid = cv["candidates"][0]["candidate_id"].as_str().unwrap();
    let (_, sheet) = f.call(
        "cast.describe",
        json!({"cast_candidates": c, "candidate_id": cid}),
    );
    assert_eq!(sheet["schema_version"], ARTIFACT_SCHEMA_VERSION);
    assert_eq!(sheet["traits"]["role_hint"], "doctor");
    assert_eq!(sheet["traits"]["age_hint"], "older");
    assert!(sheet["evidence"][0]["mentions"]["sha256"].is_string());
    assert!(sheet["evidence"][0]["mention_id"].is_string());
}

#[test]
fn runtime_hints_are_invariant_in_outputs_and_provenance() {
    let f = Fixture::new(
        "en",
        &[("b0", "“Hi,” said Alice. Then Alice left.", "narration")],
    );
    let mut inv1 = f.inv(
        "cast.segment",
        json!({"chapter_slice": f.slice, "chapter_id": "ch1"}),
    );
    inv1.request.execution_profile.runtime_hints = Some(RuntimeHints {
        num_threads: Some(1),
        accelerator: Some(Accelerator::Cpu),
        batch_size: None,
        extra: Default::default(),
    });
    let mut inv2 = inv1.clone();
    inv2.request.execution_profile.runtime_hints = Some(RuntimeHints {
        num_threads: Some(8),
        accelerator: Some(Accelerator::Cpu),
        batch_size: Some(4),
        extra: Default::default(),
    });

    assert_eq!(
        inv1.request.derivation_key().unwrap(),
        inv2.request.derivation_key().unwrap()
    );

    let ctx1 = ExecutionContext::new(f.dir.path(), inv1.request.input_artifacts.clone()).unwrap();
    let ev1 = execute(&inv1, &ctx1);
    let ctx2 = ExecutionContext::new(f.dir.path(), inv2.request.input_artifacts.clone()).unwrap();
    let ev2 = execute(&inv2, &ctx2);

    let term1 = serde_json::to_value(ev1.last().unwrap()).unwrap();
    let term2 = serde_json::to_value(ev2.last().unwrap()).unwrap();
    assert_eq!(
        term1["result"]["output_refs"],
        term2["result"]["output_refs"]
    );
    assert_eq!(
        term1["result"]["implementation_provenance"],
        term2["result"]["implementation_provenance"]
    );
    assert!(
        term1["result"]["implementation_provenance"]["execution_profile"]
            .get("runtime_hints")
            .is_none()
    );
}

#[test]
fn handles_more_than_1024_grants_without_legacy_cap() {
    let mut f = Fixture::new("en", &[("b0", "“Hello,” said Alice.", "narration")]);
    // Add 1,100 dummy artifact grants (old v1 Cast rejected > 1,024!).
    for i in 0..1100 {
        f.grants.push(ArtifactRef {
            schema_id: "whisperbook.chapter_slice".into(),
            schema_version: ARTIFACT_SCHEMA_VERSION,
            sha256: format!("{i:064x}"),
            media_type: "application/json".into(),
            byte_length: 16,
        });
    }
    let (seg, _) = f.call(
        "cast.segment",
        json!({"chapter_slice": f.slice, "chapter_id": "ch1"}),
    );
    assert_eq!(seg.schema_id, "whisperbook.segmentation");
}

#[test]
fn cabi_describe_streaming_events_cancellation_and_warm() {
    let desc_raw = unsafe { wb_cast_describe() };
    assert!(!desc_raw.is_null());
    let desc_str = unsafe { CStr::from_ptr(desc_raw) }
        .to_str()
        .unwrap()
        .to_owned();
    unsafe { wb_cast_free(desc_raw) };
    let caps: Value = serde_json::from_str(&desc_str).unwrap();
    assert_eq!(caps["wire_version"], WIRE_VERSION);
    assert_eq!(caps["adapter_id"], ADAPTER_ID);

    let mut f = Fixture::new("fr", &[("b0", "« Bonjour, dit-il, viens ! »", "dialogue")]);
    let inv = f.inv(
        "cast.segment",
        json!({"chapter_slice": f.slice, "chapter_id": "ch1"}),
    );
    let inv_c = CString::new(serde_json::to_string(&inv).unwrap()).unwrap();
    let store_c = CString::new(f.dir.path().to_str().unwrap()).unwrap();

    // 1. Streaming call with event callback
    unsafe extern "C" fn count_events(_json: *const c_char, data: *mut c_void) {
        let counter = &*(data as *const AtomicUsize);
        counter.fetch_add(1, Ordering::SeqCst);
    }
    let seen = AtomicUsize::new(0);
    let out_raw = unsafe {
        wb_cast_call_with_events(
            inv_c.as_ptr(),
            store_c.as_ptr(),
            Some(count_events),
            None,
            (&seen as *const AtomicUsize) as *mut c_void,
        )
    };
    let out_str = unsafe { CStr::from_ptr(out_raw) }
        .to_str()
        .unwrap()
        .to_owned();
    unsafe { wb_cast_free(out_raw) };
    let events: Vec<Value> = serde_json::from_str(&out_str).unwrap();
    assert_eq!(seen.load(Ordering::SeqCst), events.len());
    assert_eq!(events.last().unwrap()["type"], "completed");

    // 2. Cooperative cancellation callback
    unsafe extern "C" fn always_cancel(_data: *mut c_void) -> bool {
        true
    }
    let cancel_raw = unsafe {
        wb_cast_call_with_events(
            inv_c.as_ptr(),
            store_c.as_ptr(),
            None,
            Some(always_cancel),
            std::ptr::null_mut(),
        )
    };
    let cancel_str = unsafe { CStr::from_ptr(cancel_raw) }
        .to_str()
        .unwrap()
        .to_owned();
    unsafe { wb_cast_free(cancel_raw) };
    let cancel_events: Vec<Value> = serde_json::from_str(&cancel_str).unwrap();
    assert_eq!(cancel_events.last().unwrap()["type"], "cancelled");

    // 3. Limits enforcement via wb_cast_call
    let mut limited = inv.clone();
    limited.limits = Some(Limits {
        max_input_bytes: Some(10),
        max_output_bytes: None,
        max_wall_ms: None,
        max_memory_bytes: None,
    });
    let lim_c = CString::new(serde_json::to_string(&limited).unwrap()).unwrap();
    let lim_raw = unsafe { wb_cast_call(lim_c.as_ptr(), store_c.as_ptr()) };
    let lim_str = unsafe { CStr::from_ptr(lim_raw) }
        .to_str()
        .unwrap()
        .to_owned();
    unsafe { wb_cast_free(lim_raw) };
    let lim_events: Vec<Value> = serde_json::from_str(&lim_str).unwrap();
    assert_eq!(lim_events.last().unwrap()["type"], "failed");
    assert_eq!(
        lim_events.last().unwrap()["error"]["code"],
        "resource_exhausted"
    );

    // 4. Warm-up on v2 cast.reconcile
    let (seg, _) = f.call(
        "cast.segment",
        json!({"chapter_slice": f.slice, "chapter_id": "ch1"}),
    );
    let (m, _) = f.call(
        "cast.mentions",
        json!({"chapter_slice": f.slice, "segmentation": seg}),
    );
    let warm_req = CString::new(
        json!({"operation_id": "cast.reconcile", "payload": {"mention_sets": [m]}}).to_string(),
    )
    .unwrap();
    let warm_raw = unsafe { wb_cast_warm(store_c.as_ptr(), warm_req.as_ptr()) };
    let warm_str = unsafe { CStr::from_ptr(warm_raw) }
        .to_str()
        .unwrap()
        .to_owned();
    unsafe { wb_cast_free(warm_raw) };
    let warm_val: Value = serde_json::from_str(&warm_str).unwrap();
    assert_eq!(warm_val["ok"], true);
    assert_eq!(warm_val["mention_sets"], 1);
}

#[test]
fn constraints_stale_base_and_integrity_checks() {
    let mut f = Fixture::new("en", &[("b0", "“Hello,” said Alice.", "narration")]);
    let (s, sv) = f.call(
        "cast.segment",
        json!({"chapter_slice": f.slice, "chapter_id": "ch1"}),
    );
    let (m, _) = f.call(
        "cast.mentions",
        json!({"chapter_slice": f.slice, "segmentation": s}),
    );
    let snap1 = f.put(
        "whisperbook.cast_snapshot",
        json!({
            "schema_id": "whisperbook.cast_snapshot",
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "revision_id": "rev-1",
            "characters": [],
            "bindings": [],
            "redirects": []
        }),
    );
    let (c, cv) = f.call(
        "cast.reconcile",
        json!({"mention_sets": [m], "accepted_cast": snap1}),
    );
    assert_eq!(cv["base_cast"], json!(snap1));

    // Stale base snapshot yields conflict
    let snap2 = f.put(
        "whisperbook.cast_snapshot",
        json!({
            "schema_id": "whisperbook.cast_snapshot",
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "revision_id": "rev-2",
            "characters": [],
            "bindings": [],
            "redirects": []
        }),
    );
    let stale_inv = f.inv(
        "cast.attribute",
        json!({
            "chapter_slice": f.slice,
            "segmentation": s,
            "cast_candidates": c,
            "accepted_cast": snap2
        }),
    );
    let ctx = ExecutionContext::new(f.dir.path(), f.grants.clone()).unwrap();
    let stale_events = execute(&stale_inv, &ctx);
    let term = serde_json::to_value(stale_events.last().unwrap()).unwrap();
    assert_eq!(term["error"]["code"], "conflict");

    // Host speaker correction suppresses heuristic when unbound
    let span_id = sv["spans"]
        .as_array()
        .unwrap()
        .iter()
        .find(|sp| sp["kind"] == "dialogue")
        .unwrap()["span_id"]
        .as_str()
        .unwrap();
    let corr = f.put(
        "whisperbook.corrections",
        json!({
            "schema_id": "whisperbook.corrections",
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "corrections": [{
                "correction_id": "c1",
                "logical_target_id": span_id,
                "kind": "speaker",
                "value": "accepted-bob",
                "made_at": "2026-12-04T00:00:00Z"
            }]
        }),
    );
    let (_, attr) = f.call(
        "cast.attribute",
        json!({
            "chapter_slice": f.slice,
            "segmentation": s,
            "cast_candidates": c,
            "constraints": corr
        }),
    );
    let dec = attr["decisions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|d| d["span_id"] == span_id)
        .unwrap();
    assert_eq!(dec["speaker_kind"], "unknown");
    assert!(dec.get("candidate_id").is_none());

    // Store integrity failure on corrupted bytes
    std::fs::write(
        f.dir.path().join("objects").join(&f.slice.sha256),
        b"corrupt",
    )
    .unwrap();
    let inv = f.inv(
        "cast.segment",
        json!({"chapter_slice": f.slice, "chapter_id": "ch1"}),
    );
    let ctx = ExecutionContext::new(f.dir.path(), f.grants.clone()).unwrap();
    let err_events = execute(&inv, &ctx);
    let term = serde_json::to_value(err_events.last().unwrap()).unwrap();
    assert_eq!(term["error"]["code"], "integrity_failure");
}

#[test]
fn ranker_v2_profile_emits_description_mentions_and_keeps_titles_apart() {
    let mut f = Fixture::new(
        "en",
        &[
            (
                "b0",
                "Then Mrs. Bennet spoke to the old nurse.",
                "narration",
            ),
            ("b1", "“Rest now,” said the old nurse.", "dialogue"),
        ],
    );
    let mut seg_inv = f.inv(
        "cast.segment",
        json!({"chapter_slice": f.slice, "chapter_id": "ch1"}),
    );
    seg_inv.request.execution_profile.profile_id = "en-speaker-ranker-v2".into();
    seg_inv.request.execution_profile.model_assets = ranker_model_refs();
    seg_inv.request.input_artifacts.extend(ranker_model_refs());
    let (seg, _) = f.run(seg_inv);

    let mut m_inv = f.inv(
        "cast.mentions",
        json!({"chapter_slice": f.slice, "segmentation": seg}),
    );
    m_inv.request.execution_profile.profile_id = "en-speaker-ranker-v2".into();
    m_inv.request.execution_profile.model_assets = ranker_model_refs();
    m_inv.request.input_artifacts.extend(ranker_model_refs());
    let (_, m_val) = f.run(m_inv);
    let mentions = m_val["mentions"].as_array().unwrap();
    assert!(
        mentions
            .iter()
            .any(|m| m["kind"] == "description" && m["text"] == "old nurse"),
        "{mentions:?}"
    );
}
