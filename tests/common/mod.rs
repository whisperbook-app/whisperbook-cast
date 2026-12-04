//! Shared helpers for black-box tests: an artifact store plus request plumbing that goes
//! through the public `execute` entry point only.
#![allow(dead_code)]
use serde_json::{json, Value};
use tempfile::TempDir;
use whisperbook_cast::*;

pub struct Store {
    pub dir: TempDir,
    pub grants: Vec<ArtifactRef>,
}

pub struct Outcome {
    pub events: Vec<Event>,
}
impl Outcome {
    pub fn terminal(&self) -> &Value {
        &self.events.last().unwrap().body
    }
    pub fn error_code(&self) -> Option<String> {
        self.terminal()["error"]["code"]
            .as_str()
            .map(str::to_string)
    }
    pub fn output(&self) -> Option<ArtifactRef> {
        self.events
            .iter()
            .find(|e| e.body["type"] == "artifact")
            .map(|e| serde_json::from_value(e.body["artifact"].clone()).unwrap())
    }
}

impl Store {
    pub fn new() -> Self {
        Self {
            dir: tempfile::tempdir().unwrap(),
            grants: vec![],
        }
    }
    pub fn put(&mut self, schema: &str, value: &Value) -> ArtifactRef {
        let ctx = ExecutionContext::new(self.dir.path(), self.grants.clone()).unwrap();
        let r = ctx.write_json(schema, value).unwrap();
        if !self.grants.contains(&r) {
            self.grants.push(r.clone());
        }
        r
    }
    /// The stored bytes of an artifact, for byte-for-byte comparisons.
    pub fn bytes(&self, r: &ArtifactRef) -> Vec<u8> {
        std::fs::read(self.dir.path().join("objects").join(&r.sha256)).unwrap()
    }
    pub fn read(&self, r: &ArtifactRef) -> Value {
        ExecutionContext::new(self.dir.path(), self.grants.clone())
            .unwrap()
            .read_json(r)
            .unwrap()
    }
    pub fn invocation(&self, op: &str, payload: Value, features: &[&str]) -> Invocation {
        Invocation {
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
        }
    }
    pub fn execute(&self, inv: &Invocation) -> Outcome {
        let ctx =
            ExecutionContext::new(self.dir.path(), inv.request.input_artifacts.clone()).unwrap();
        let events = execute(inv, &ctx);
        for (n, e) in events.iter().enumerate() {
            assert_eq!(e.sequence, n as u64);
        }
        Outcome { events }
    }
    /// Grants the output of an outcome, as a host would after verifying it.
    pub fn accept(&mut self, outcome: &Outcome) {
        if let Some(r) = outcome.output() {
            if !self.grants.contains(&r) {
                self.grants.push(r);
            }
        }
    }
    pub fn try_call(&mut self, op: &str, payload: Value, features: &[&str]) -> Outcome {
        let outcome = self.execute(&self.invocation(op, payload, features));
        if let Some(r) = outcome.output() {
            if !self.grants.contains(&r) {
                self.grants.push(r);
            }
        }
        outcome
    }
    pub fn call(&mut self, op: &str, payload: Value, features: &[&str]) -> (ArtifactRef, Value) {
        let outcome = self.try_call(op, payload, features);
        assert_eq!(
            outcome.terminal()["type"],
            "completed",
            "{:?}",
            outcome.terminal()
        );
        let r = outcome.output().unwrap();
        let v = self.read(&r);
        (r, v)
    }
}

/// One block as (block_id, text, role).
pub type BlockRow = (String, String, String);

/// A reading book reduced to what the tests edit: chapters of (block_id, text, role).
#[derive(Clone)]
pub struct Book {
    pub language: &'static str,
    pub chapters: Vec<(String, String, Vec<BlockRow>)>,
}
impl Book {
    pub fn new(language: &'static str) -> Self {
        Self {
            language,
            chapters: vec![],
        }
    }
    pub fn chapter(mut self, id: &str, title: &str, blocks: &[(&str, &str, &str)]) -> Self {
        self.chapters.push((
            id.into(),
            title.into(),
            blocks
                .iter()
                .map(|(b, t, r)| (b.to_string(), t.to_string(), r.to_string()))
                .collect(),
        ));
        self
    }
    pub fn edit(mut self, block_id: &str, text: &str) -> Self {
        for (_, _, blocks) in &mut self.chapters {
            for b in blocks.iter_mut().filter(|b| b.0 == block_id) {
                b.1 = text.into();
            }
        }
        self
    }
    /// The whole-book reading_book artifact (version 1) as Document would emit it.
    pub fn reading_book(&self, store: &mut Store) -> ArtifactRef {
        let source = store.put(
            "whisperbook.source_snapshot",
            &json!({"schema_id":"whisperbook.source_snapshot","schema_version":1}),
        );
        let raw = store.put(
            "whisperbook.raw_book",
            &json!({"schema_id":"whisperbook.raw_book","schema_version":1,"source_snapshot":source}),
        );
        let chapters: Vec<_> = self
            .chapters
            .iter()
            .map(|(id, title, blocks)| {
                json!({"chapter_id":id,"title":title,"block_ids":blocks.iter().map(|b|&b.0).collect::<Vec<_>>()})
            })
            .collect();
        let blocks: Vec<_> = self
            .chapters
            .iter()
            .flat_map(|c| c.2.iter())
            .map(|(id, text, role)| {
                json!({"block_id":id,"text":text,"role":role,"source_ranges":[{"start":0,"end":text.len()}]})
            })
            .collect();
        store.put(
            "whisperbook.reading_book",
            &json!({"schema_id":"whisperbook.reading_book","schema_version":1,"raw_book":raw,"source_map":[],"language":self.language,"chapters":chapters,"blocks":blocks,"coverage":{"status":"complete"}}),
        )
    }
    /// The normative chapter_slice projection of docs/payloads.md.
    pub fn slice(&self, chapter_id: &str) -> Value {
        let (id, title, blocks) = self
            .chapters
            .iter()
            .find(|c| c.0 == chapter_id)
            .expect("chapter");
        json!({"schema_id":"whisperbook.chapter_slice","schema_version":1,"chapter_id":id,"title":title,"language":self.language,"extent":"chapter",
            "blocks":blocks.iter().map(|(b,t,r)|json!({"block_id":b,"text":t,"role":r})).collect::<Vec<_>>()})
    }
}

impl Book {
    /// An excerpt: the same projection restricted to blocks `from..to` of the chapter.
    pub fn excerpt(&self, chapter_id: &str, from: usize, to: usize) -> Value {
        let mut slice = self.slice(chapter_id);
        slice["extent"] = json!("excerpt");
        let blocks = slice["blocks"].as_array().unwrap()[from..to].to_vec();
        slice["blocks"] = json!(blocks);
        slice
    }
}

/// Two chapters, French book with an English incise; fixed text so golden digests are stable.
pub fn fixture_book() -> Book {
    Book::new("fr")
        .chapter(
            "ch1",
            "Rouen",
            &[
                ("b1", "Il pleuvait sur Rouen depuis l’aube.", "narration"),
                ("b2", "« Où est le café ? » demanda Héloïse.", "dialogue"),
            ],
        )
        .chapter(
            "ch2",
            "La route",
            &[
                ("b3", "Marc dit : « Bonjour. » Puis il partit.", "narration"),
                ("b4", "Héloïse répondit : « À demain. »", "dialogue"),
            ],
        )
}
