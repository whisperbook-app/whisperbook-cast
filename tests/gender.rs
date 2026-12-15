//! Candidate & storyteller gender detection through the Contracts v2.0 chapter-slice pipeline.
use serde_json::{json, Value};
use tempfile::TempDir;
use whisperbook_cast::*;

struct SliceBook {
    dir: TempDir,
    grants: Vec<ArtifactRef>,
    slice: ArtifactRef,
}

impl SliceBook {
    fn new(language: &str, text: &str) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let ctx = ExecutionContext::new(dir.path(), vec![]).unwrap();
        let paragraphs: Vec<&str> = text.split("\n\n").collect();
        let blocks: Vec<Value> = paragraphs
            .iter()
            .enumerate()
            .map(|(i, p)| json!({"block_id": format!("b{i}"), "text": p, "role": "narration"}))
            .collect();
        let slice = ctx
            .write_json(
                "whisperbook.chapter_slice",
                &json!({
                    "schema_id": "whisperbook.chapter_slice",
                    "schema_version": ARTIFACT_SCHEMA_VERSION,
                    "chapter_id": "ch",
                    "title": "Test",
                    "language": language,
                    "extent": "chapter",
                    "blocks": blocks
                }),
            )
            .unwrap();
        Self {
            dir,
            grants: vec![slice.clone()],
            slice,
        }
    }

    fn run(
        &mut self,
        op: &str,
        payload: Value,
        features: &[&str],
    ) -> Result<(ArtifactRef, Value), Value> {
        let inv = Invocation {
            execution_id: "e".into(),
            attempt_id: "a".into(),
            request: Request {
                operation_id: op.into(),
                operation_version: OPERATION_VERSION,
                payload,
                input_artifacts: self.grants.clone(),
                required_features: features.iter().map(|f| f.to_string()).collect(),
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
        let ctx = ExecutionContext::new(self.dir.path(), self.grants.clone()).unwrap();
        let events = execute(&inv, &ctx);
        let last = serde_json::to_value(events.last().unwrap()).unwrap();
        if last["type"] != "completed" {
            return Err(last);
        }
        let r: ArtifactRef =
            serde_json::from_value(last["result"]["output_refs"][0].clone()).unwrap();
        self.grants.push(r.clone());
        let ctx = ExecutionContext::new(self.dir.path(), self.grants.clone()).unwrap();
        let value = (*ctx.read_json_value(&r, &r.schema_id).unwrap()).clone();
        Ok((r, value))
    }

    fn call(&mut self, op: &str, payload: Value, features: &[&str]) -> (ArtifactRef, Value) {
        self.run(op, payload, features)
            .unwrap_or_else(|e| panic!("{op}: {e}"))
    }

    fn mentions(&mut self) -> (ArtifactRef, ArtifactRef) {
        let slice = self.slice.clone();
        let (seg, _) = self.call(
            "cast.segment",
            json!({"chapter_slice": slice, "chapter_id": "ch"}),
            &[],
        );
        let (m, _) = self.call(
            "cast.mentions",
            json!({"chapter_slice": slice, "segmentation": seg}),
            &[],
        );
        (seg, m)
    }
}

fn genders(language: &str, text: &str) -> (Value, Vec<(Vec<String>, String)>) {
    let mut book = SliceBook::new(language, text);
    let (_, m) = book.mentions();
    let (_, cast) = book.call("cast.reconcile", json!({"mention_sets": [m]}), &[]);
    assert_eq!(cast["schema_version"], ARTIFACT_SCHEMA_VERSION);
    let labels = cast["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let ls = c["labels"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap().to_string())
                .collect();
            (ls, c["gender"].as_str().unwrap().to_string())
        })
        .collect();
    (cast, labels)
}

fn gender_of(labels: &[(Vec<String>, String)], label: &str) -> String {
    labels
        .iter()
        .find(|(ls, _)| ls.iter().any(|l| l == label))
        .unwrap_or_else(|| panic!("no candidate {label} in {labels:?}"))
        .1
        .clone()
}

#[test]
fn titles_kin_nouns_and_appositions_decide() {
    let (_, g) = genders(
        "en",
        "Then Mrs. Bennet looked up.\n\nThen Mr. Darcy came in.\n\nI saw my brother Random at the gate.\n\nWe found Flora, his sister, in the hall.\n\nThen Lady Catherine was there, and Sir Walter.",
    );
    assert_eq!(gender_of(&g, "Mrs. Bennet"), "female");
    assert_eq!(gender_of(&g, "Mr. Darcy"), "male");
    assert_eq!(gender_of(&g, "Random"), "male");
    assert_eq!(gender_of(&g, "Flora"), "female");
    assert_eq!(gender_of(&g, "Lady Catherine"), "female");
    assert_eq!(gender_of(&g, "Sir Walter"), "male");
}

#[test]
fn a_subject_pronoun_after_a_name_counts_and_two_decide() {
    let (_, g) = genders(
        "en",
        "Random stood up. He walked to the door.\n\nThen Random laughed, and he poured the wine.\n\nWe saw Caine. Caine waited. He said nothing.",
    );
    assert_eq!(gender_of(&g, "Random"), "male");
    assert_eq!(gender_of(&g, "Caine"), "unknown");
}

#[test]
fn pronouns_after_someone_else_or_in_speech_do_not_count() {
    let (_, g) = genders(
        "en",
        "We saw Eric. Eric kissed her. She smiled.\n\nEric looked at the woman. She wept.\n\nEric said, \"She is coming.\" Eric said, \"She has gone.\"\n\nThen Julian told Eric that she was gone. Julian said she would come back.",
    );
    assert_eq!(gender_of(&g, "Eric"), "unknown");
}

#[test]
fn mrs_and_mr_stay_distinct_candidates_with_separate_genders() {
    let (_, g) = genders(
        "en",
        "Then Mr. Bennet read.\n\nThen Mrs. Bennet talked. She talked a great deal.",
    );
    assert_eq!(gender_of(&g, "Mr. Bennet"), "male");
    assert_eq!(gender_of(&g, "Mrs. Bennet"), "female");
}

#[test]
fn french_titles_and_pronouns_decide_and_impersonal_il_does_not() {
    let (_, g) = genders(
        "fr",
        "Puis Mme Danglars entra. Elle salua.\n\nPuis M. de Villefort sortit.\n\nOn vit Dantès. Dantès se leva. Il fallait partir.\n\nDantès sourit. Il prit la lettre.\n\nDantès rit. Il partit.",
    );
    assert_eq!(gender_of(&g, "Mme Danglars"), "female");
    assert_eq!(gender_of(&g, "M. de Villefort"), "male");
    assert_eq!(gender_of(&g, "Dantès"), "male");
}

fn first_person(n: usize) -> String {
    (0..n)
        .map(|i| format!("I walked on for a while, and I thought of the road number {i}."))
        .collect::<Vec<_>>()
        .join("\n\n")
}

#[test]
fn a_first_person_storyteller_is_gendered_from_how_the_text_refers_to_them() {
    let text = format!(
        "{}\n\n\"Good morning, sir.\"\n\n\"Hello, brother.\"\n\n\"Wake up, sir!\"\n\nI was a man who knew nothing.",
        first_person(25)
    );
    let (cast, _) = genders("en", &text);
    assert_eq!(cast["storyteller_gender"], "male");

    let text = format!(
        "{}\n\n\"Yes, miss.\"\n\n\"Sister, come.\"\n\n\"Thank you, madam.\"",
        first_person(25)
    );
    let (cast, _) = genders("en", &text);
    assert_eq!(cast["storyteller_gender"], "female");
}

#[test]
fn a_french_storyteller_is_gendered_by_agreement() {
    let narration = (0..25)
        .map(|i| format!("Je marchais longtemps, et je pensais à la route numéro {i}."))
        .collect::<Vec<_>>()
        .join("\n\n");
    let text =
        format!("{narration}\n\nJe suis allée au port.\n\nJe me suis levée tôt.\n\nJ'étais seule.");
    let (cast, _) = genders("fr", &text);
    assert_eq!(cast["storyteller_gender"], "female");
}

#[test]
fn describe_extracts_text_grounded_traits_and_structured_evidence() {
    let mut book = SliceBook::new(
        "en",
        "Then Doctor Losberne, a tall, gentle elderly man, entered the room.\n\n\"Hello,\" said Doctor Losberne.",
    );
    let (_, m) = book.mentions();
    let (cast_ref, cast) = book.call("cast.reconcile", json!({"mention_sets": [m]}), &[]);
    let doctor = cast["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| {
            c["labels"]
                .as_array()
                .unwrap()
                .iter()
                .any(|l| l == "Doctor Losberne")
        })
        .unwrap();
    let cid = doctor["candidate_id"].as_str().unwrap();
    let (_, sheet) = book.call(
        "cast.describe",
        json!({"cast_candidates": cast_ref, "candidate_id": cid}),
        &[],
    );
    assert_eq!(sheet["schema_version"], ARTIFACT_SCHEMA_VERSION);
    assert_eq!(sheet["traits"]["role_hint"], "doctor");
    assert_eq!(sheet["traits"]["age_hint"], "older");
    let descs = sheet["traits"]["descriptors"].as_array().unwrap();
    assert!(descs.iter().any(|d| d == "tall"));
    assert!(descs.iter().any(|d| d == "gentle"));
    // Evidence items are structured MentionEvidence objects in v2.
    let ev = sheet["evidence"].as_array().unwrap();
    assert!(!ev.is_empty());
    assert!(ev[0]["mentions"]["sha256"].is_string());
    assert!(ev[0]["mention_id"].is_string());
}
