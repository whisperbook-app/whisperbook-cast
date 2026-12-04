//! cast.candidate_gender.v1: cast_candidates version 2 through the real pipeline
//! (segment, mentions, reconcile), on authored text. No book text is stored here.
use serde_json::{json, Value};
use tempfile::TempDir;
use whisperbook_cast::*;

struct Book {
    dir: TempDir,
    grants: Vec<ArtifactRef>,
    reading: ArtifactRef,
}
impl Book {
    /// One chapter, one block per paragraph (paragraphs are separated by a blank line).
    fn new(language: &str, text: &str) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let ctx = ExecutionContext::new(dir.path(), vec![]).unwrap();
        let source = ctx
            .write_json(
                "whisperbook.source_snapshot",
                &json!({"schema_id":"whisperbook.source_snapshot","schema_version":1}),
            )
            .unwrap();
        let raw = ctx
            .write_json(
                "whisperbook.raw_book",
                &json!({"schema_id":"whisperbook.raw_book","schema_version":1,"source_snapshot":source}),
            )
            .unwrap();
        let paragraphs: Vec<&str> = text.split("\n\n").collect();
        let blocks: Vec<Value> = paragraphs
            .iter()
            .enumerate()
            .map(|(i, p)| json!({"block_id":format!("b{i}"),"text":p,"role":"narration","source_ranges":[{"start":0,"end":p.len()}]}))
            .collect();
        let ids: Vec<String> = (0..paragraphs.len()).map(|i| format!("b{i}")).collect();
        let reading = ctx
            .write_json(
                "whisperbook.reading_book",
                &json!({"schema_id":"whisperbook.reading_book","schema_version":1,"raw_book":raw,"source_map":[],"language":language,"chapters":[{"chapter_id":"ch","title":"Test","block_ids":ids}],"blocks":blocks,"coverage":{"status":"complete"}}),
            )
            .unwrap();
        Self {
            dir,
            grants: vec![source, raw, reading.clone()],
            reading,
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
                operation_version: 1,
                payload,
                input_artifacts: self.grants.clone(),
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
        let value = ctx.read_json(&r).unwrap();
        Ok((r, value))
    }
    fn call(&mut self, op: &str, payload: Value, features: &[&str]) -> (ArtifactRef, Value) {
        self.run(op, payload, features)
            .unwrap_or_else(|e| panic!("{op}: {e}"))
    }
    fn mentions(&mut self) -> (ArtifactRef, ArtifactRef) {
        let reading = self.reading.clone();
        let (seg, _) = self.call(
            "cast.segment",
            json!({"reading_book":reading,"chapter_id":"ch"}),
            &[],
        );
        let (m, _) = self.call(
            "cast.mentions",
            json!({"reading_book":reading,"segmentation":seg}),
            &[],
        );
        (seg, m)
    }
    fn put(&mut self, schema: &str, value: &Value) -> ArtifactRef {
        let ctx = ExecutionContext::new(self.dir.path(), self.grants.clone()).unwrap();
        let r = ctx.write_json(schema, value).unwrap();
        self.grants.push(r.clone());
        r
    }
}

/// The version-2 candidates of `text`, and each label's gender.
fn genders(language: &str, text: &str) -> (Value, Vec<(String, String)>) {
    let mut book = Book::new(language, text);
    let (_, m) = book.mentions();
    let (_, cast) = book.call(
        "cast.reconcile",
        json!({"mention_sets":[m]}),
        &[CANDIDATE_GENDER_FEATURE],
    );
    let labels = cast["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            (
                c["labels"][0].as_str().unwrap().to_string(),
                c["gender"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    (cast, labels)
}
fn gender_of(labels: &[(String, String)], label: &str) -> String {
    labels
        .iter()
        .find(|(l, _)| l == label)
        .unwrap_or_else(|| panic!("no candidate {label} in {labels:?}"))
        .1
        .clone()
}

#[test]
fn without_the_feature_the_candidates_keep_their_version_1_bytes() {
    let mut book = Book::new(
        "en",
        "Mrs. Bennet smiled. She sat down.\n\nMr. Darcy bowed. He left.",
    );
    let (_, m) = book.mentions();
    let (plain_ref, plain) = book.call("cast.reconcile", json!({"mention_sets":[m]}), &[]);
    let (gendered_ref, gendered) = book.call(
        "cast.reconcile",
        json!({"mention_sets":[m]}),
        &[CANDIDATE_GENDER_FEATURE],
    );
    assert_eq!(plain_ref.schema_version, 1);
    assert!(plain.get("storyteller_gender").is_none());
    assert!(plain["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .all(|c| c.get("gender").is_none()));
    assert_eq!(gendered_ref.schema_version, 2);
    assert_eq!(gendered["schema_version"], 2);
    // Version 2 is version 1 with the genders added: same candidates, ids, labels, evidence.
    let mut stripped = gendered.clone();
    stripped["schema_version"] = json!(1);
    stripped
        .as_object_mut()
        .unwrap()
        .remove("storyteller_gender");
    for c in stripped["candidates"].as_array_mut().unwrap() {
        c.as_object_mut().unwrap().remove("gender");
    }
    assert_eq!(stripped, plain);
}

#[test]
fn titles_kin_nouns_and_appositions_decide() {
    let (_, g) = genders(
        "en",
        "Mrs. Bennet looked up.\n\nThen Mr. Darcy came in.\n\nI saw my brother Random at the gate.\n\nWe found Flora, his sister, in the hall.\n\nLady Catherine was there, and Sir Walter.\n\nThey met Queen Moire.",
    );
    assert_eq!(gender_of(&g, "Bennet"), "female");
    assert_eq!(gender_of(&g, "Darcy"), "male");
    assert_eq!(gender_of(&g, "Random"), "male");
    assert_eq!(gender_of(&g, "Flora"), "female");
    // In whole-book mode a capitalised title is part of the name.
    assert_eq!(gender_of(&g, "Lady Catherine"), "female");
    assert_eq!(gender_of(&g, "Sir Walter"), "male");
    assert_eq!(gender_of(&g, "Queen Moire"), "female");
}

#[test]
fn a_subject_pronoun_after_a_name_counts_and_two_decide() {
    let (_, g) = genders(
        "en",
        "Random stood up. He walked to the door.\n\nRandom laughed, and he poured the wine.\n\nCaine waited. He said nothing.",
    );
    assert_eq!(gender_of(&g, "Random"), "male");
    // One pronoun is not enough.
    assert_eq!(gender_of(&g, "Caine"), "unknown");
}

#[test]
fn pronouns_after_someone_else_or_in_speech_do_not_count() {
    let (_, g) = genders(
        "en",
        "Eric kissed her. She smiled.\n\nEric looked at the woman. She wept.\n\nEric said, \"She is coming.\" Eric said, \"She has gone.\"\n\nThen Julian told Eric that she was gone. Julian said she would come back.",
    );
    // "her" and "the woman" are someone else; speech is not narration; and Eric is
    // not the first name in Julian's sentences.
    assert_eq!(gender_of(&g, "Eric"), "unknown");
}

#[test]
fn explicit_cues_that_disagree_give_unknown() {
    let (_, g) = genders(
        "en",
        "Mr. Bennet read.\n\nMrs. Bennet talked. She talked a great deal. She never stopped.",
    );
    // The whole-book key "bennet" holds both of them.
    assert_eq!(gender_of(&g, "Bennet"), "unknown");
}

#[test]
fn french_titles_and_pronouns_decide_and_impersonal_il_does_not() {
    let (_, g) = genders(
        "fr",
        "Mme Danglars entra. Elle salua.\n\nM. de Villefort sortit.\n\nDantès se leva. Il fallait partir.\n\nDantès sourit. Il prit la lettre.\n\nDantès rit. Il partit.",
    );
    assert_eq!(gender_of(&g, "Mme Danglars"), "female");
    assert_eq!(gender_of(&g, "Villefort"), "male");
    assert_eq!(gender_of(&g, "Dantès"), "male");
}

/// First-person narration with `n` sentences, so the storyteller is told in the first person.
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
fn the_storyteller_is_unknown_when_the_text_does_not_say_or_tells_in_the_third_person() {
    let (cast, _) = genders("en", &first_person(25));
    assert_eq!(cast["storyteller_gender"], "unknown");

    // Third person: "sir" in speech is said to a character, not to a storyteller.
    let third = (0..25)
        .map(|i| format!("He walked on for a while, and she thought of the road number {i}."))
        .collect::<Vec<_>>()
        .join("\n\n");
    let text = format!("{third}\n\n\"Good morning, sir.\"\n\n\"Yes, sir.\"\n\n\"Wake up, sir!\"");
    let (cast, _) = genders("en", &text);
    assert_eq!(cast["storyteller_gender"], "unknown");

    // What the storyteller says of others in their own speech says nothing of them.
    let text = format!(
        "{}\n\n\"Good morning, madam,\" I said.\n\n\"Yes, madam,\" I replied.\n\nI said, \"Thank you, madam.\"",
        first_person(25)
    );
    let (cast, _) = genders("en", &text);
    assert_eq!(cast["storyteller_gender"], "unknown");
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
fn attribute_and_describe_read_version_2_and_describe_states_the_gender() {
    let mut book = Book::new(
        "en",
        "Mrs. Bennet said, \"Hello.\"\n\n\"I am here,\" said Mrs. Bennet.",
    );
    let (seg, m) = book.mentions();
    let (c, cast) = book.call(
        "cast.reconcile",
        json!({"mention_sets":[m]}),
        &[CANDIDATE_GENDER_FEATURE],
    );
    let reading = book.reading.clone();
    book.call(
        "cast.attribute",
        json!({"reading_book":reading,"segmentation":seg,"cast_candidates":c}),
        &[],
    );
    let bennet = cast["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["labels"][0] == "Bennet")
        .unwrap()["candidate_id"]
        .clone();
    let (_, sheet) = book.call(
        "cast.describe",
        json!({"cast_candidates":c,"candidate_id":bennet}),
        &[],
    );
    assert!(
        sheet["description"]
            .as_str()
            .unwrap()
            .contains("Gender: female, from the book's text."),
        "{sheet}"
    );
}

#[test]
fn candidates_whose_gender_fields_do_not_match_their_version_are_refused() {
    let mut book = Book::new("en", "Mrs. Bennet looked up.");
    let (_, m) = book.mentions();
    let (_, cast) = book.call(
        "cast.reconcile",
        json!({"mention_sets":[m]}),
        &[CANDIDATE_GENDER_FEATURE],
    );
    // Version 1 with genders.
    let mut v1 = cast.clone();
    v1["schema_version"] = json!(1);
    let r = book.put("whisperbook.cast_candidates", &v1);
    let id = cast["candidates"][0]["candidate_id"].clone();
    let failed = book
        .run(
            "cast.describe",
            json!({"cast_candidates":r,"candidate_id":id}),
            &[],
        )
        .unwrap_err();
    assert_eq!(failed["error"]["code"], "invalid_input", "{failed}");
    assert!(
        failed["error"]["message"]
            .as_str()
            .unwrap()
            .contains("gender fields"),
        "{failed}"
    );
    // Version 2 without the storyteller's.
    let mut v2 = cast.clone();
    v2.as_object_mut().unwrap().remove("storyteller_gender");
    let r = book.put("whisperbook.cast_candidates", &v2);
    let failed = book
        .run(
            "cast.describe",
            json!({"cast_candidates":r,"candidate_id":id}),
            &[],
        )
        .unwrap_err();
    assert_eq!(failed["error"]["code"], "invalid_input", "{failed}");
    assert!(
        failed["error"]["message"]
            .as_str()
            .unwrap()
            .contains("gender fields"),
        "{failed}"
    );
}

#[test]
fn the_capability_catalogue_advertises_the_feature_and_the_versions() {
    let catalogue = describe();
    let op = |id: &str| {
        catalogue["operations"]
            .as_array()
            .unwrap()
            .iter()
            .find(|o| o["operation_id"] == id)
            .unwrap()
            .clone()
    };
    let reconcile = op("cast.reconcile");
    assert!(reconcile["features"]
        .as_array()
        .unwrap()
        .contains(&json!(CANDIDATE_GENDER_FEATURE)));
    assert_eq!(
        reconcile["output_schema_versions"][0]["versions"],
        json!([1, 2])
    );
    for id in ["cast.attribute", "cast.describe"] {
        let inputs = op(id)["input_schema_versions"].clone();
        let candidates = inputs
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["schema_id"] == "whisperbook.cast_candidates")
            .unwrap()
            .clone();
        assert_eq!(candidates["versions"], json!([1, 2]), "{id}");
        assert!(!op(id)["features"]
            .as_array()
            .unwrap()
            .contains(&json!(CANDIDATE_GENDER_FEATURE)));
    }
}
