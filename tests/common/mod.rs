//! Shared helpers for Contracts v2.0 black-box tests in `whisperbook-cast`.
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
    pub fn terminal(&self) -> Value {
        serde_json::to_value(self.events.last().unwrap()).unwrap()
    }
    pub fn error_code(&self) -> Option<String> {
        self.terminal()["error"]["code"]
            .as_str()
            .map(str::to_string)
    }
    pub fn output(&self) -> Option<ArtifactRef> {
        self.events.iter().find_map(|e| match e {
            Event::Artifact { artifact, .. } => Some(artifact.clone()),
            _ => None,
        })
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
    pub fn bytes(&self, r: &ArtifactRef) -> Vec<u8> {
        std::fs::read(self.dir.path().join("objects").join(&r.sha256)).unwrap()
    }
    pub fn read(&self, r: &ArtifactRef) -> Value {
        let ctx = ExecutionContext::new(self.dir.path(), self.grants.clone()).unwrap();
        (*ctx.read_json_value(r, &r.schema_id).unwrap()).clone()
    }
    pub fn invocation(&self, op: &str, payload: Value, features: &[&str]) -> Invocation {
        Invocation {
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
        }
    }
    pub fn execute(&self, inv: &Invocation) -> Outcome {
        let ctx =
            ExecutionContext::new(self.dir.path(), inv.request.input_artifacts.clone()).unwrap();
        let events = execute(inv, &ctx);
        for (n, e) in events.iter().enumerate() {
            assert_eq!(e.sequence(), n as u64);
        }
        Outcome { events }
    }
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
        let term = outcome.terminal();
        assert_eq!(term["type"], "completed", "{term}");
        let r = outcome.output().unwrap();
        let v = self.read(&r);
        (r, v)
    }
}

pub type BlockRow = (String, String, String);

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
    pub fn slice(&self, chapter_id: &str) -> Value {
        let (id, title, blocks) = self
            .chapters
            .iter()
            .find(|c| c.0 == chapter_id)
            .expect("chapter");
        json!({
            "schema_id": "whisperbook.chapter_slice",
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "chapter_id": id,
            "title": title,
            "language": self.language,
            "extent": "chapter",
            "blocks": blocks.iter().map(|(b, t, r)| json!({"block_id": b, "text": t, "role": r})).collect::<Vec<_>>()
        })
    }
    pub fn excerpt(&self, chapter_id: &str, from: usize, to: usize) -> Value {
        let mut slice = self.slice(chapter_id);
        slice["extent"] = json!("excerpt");
        let blocks = slice["blocks"].as_array().unwrap()[from..to].to_vec();
        slice["blocks"] = json!(blocks);
        slice
    }
}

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
