//! Opt-in semantic development evaluation, independent of host implementations.
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{path::Path, time::Instant};
use whisperbook_cast::*;
#[derive(Deserialize)]
struct Corpus {
    purpose: String,
    cases: Vec<Case>,
}
#[derive(Deserialize)]
struct Case {
    id: String,
    language: String,
    text: String,
    expected: Vec<Expected>,
}
#[derive(Deserialize)]
struct Expected {
    contains: String,
    speaker: Option<String>,
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 3 {
        return Err("usage: neural_corpus MODEL_STORE CORPUS_JSON".into());
    }
    let corpus_bytes = std::fs::read(Path::new(&args[2]))?;
    let corpus: Corpus = serde_json::from_slice(&corpus_bytes)?;
    eprintln!("{}", corpus.purpose);
    println!(
        "{}",
        json!({"evaluation_metadata":{"adapter_version":env!("CARGO_PKG_VERSION"),"model":neural_model_ref(),"configuration":neural_configuration(),"corpus_sha256":format!("{:x}",Sha256::digest(&corpus_bytes)),"purpose":corpus.purpose}})
    );
    let ctx = ExecutionContext::new(&args[1], vec![neural_model_ref()])?;
    let engine = NeuralEngine { context: &ctx };
    let dummy = ArtifactRef {
        schema_id: "whisperbook.reading_book".into(),
        schema_version: 1,
        sha256: "a".repeat(64),
        media_type: "application/json".into(),
        byte_length: 1,
    };
    let (mut correct, mut total, mut failures) = (0, 0, 0);
    for case in corpus.cases {
        let book = ReadingBook {
            schema_id: "whisperbook.reading_book".into(),
            schema_version: 1,
            raw_book: dummy.clone(),
            source_map: vec![],
            language: case.language.clone(),
            chapters: vec![Chapter {
                chapter_id: "ch".into(),
                title: "Development evaluation".into(),
                block_ids: vec!["b".into()],
            }],
            blocks: vec![Block {
                block_id: "b".into(),
                text: case.text.clone(),
                role: "narration".into(),
                source_ranges: vec![],
            }],
            coverage: json!({"status":"complete"}),
        };
        let segmentation = Segmentation {
            schema_id: "whisperbook.segmentation".into(),
            schema_version: 1,
            reading_book: dummy.clone(),
            chapter_id: "ch".into(),
            spans: engine.segment(&book, "ch")?,
        };
        let mentions = Mentions {
            schema_id: "whisperbook.mentions".into(),
            schema_version: 1,
            reading_book: dummy.clone(),
            segmentation: dummy.clone(),
            chapter_id: "ch".into(),
            mentions: engine.mentions(&book, &segmentation)?,
        };
        let candidates = engine.reconcile(vec![(dummy.clone(), mentions)])?;
        let began = Instant::now();
        let result = engine.attribute(&book, &segmentation, &candidates);
        match result {
            Ok(decisions) => {
                let mut targets = vec![];
                for expected in case.expected {
                    let matching: Vec<_> = segmentation
                        .spans
                        .iter()
                        .filter(|s| {
                            case.text[s.range.start..s.range.end].contains(&expected.contains)
                        })
                        .collect();
                    if matching.len() != 1 {
                        return Err(format!(
                            "{} target must identify exactly one span: {}",
                            case.id, expected.contains
                        )
                        .into());
                    }
                    let decision = decisions
                        .iter()
                        .find(|d| d.span_id == matching[0].span_id)
                        .ok_or("missing decision")?;
                    let labels = decision
                        .candidate_id
                        .as_ref()
                        .and_then(|id| candidates.candidates.iter().find(|c| &c.candidate_id == id))
                        .map(|c| c.labels.clone())
                        .unwrap_or_default();
                    let matched = expected.speaker.as_ref().map_or(
                        matches!(decision.speaker_kind, SpeakerKind::Unknown),
                        |name| {
                            matches!(decision.speaker_kind, SpeakerKind::Candidate)
                                && labels.contains(name)
                        },
                    );
                    total += 1;
                    correct += usize::from(matched);
                    targets.push(json!({"text":expected.contains,"expected":expected.speaker,"actual_labels":labels,"correct":matched,"decision":decision}));
                }
                println!(
                    "{}",
                    json!({"id":case.id,"language":case.language,"source":case.text,"seconds":began.elapsed().as_secs_f64(),"targets":targets,"candidates":candidates.candidates,"segmentation":segmentation.spans})
                );
            }
            Err(error) => {
                failures += 1;
                println!(
                    "{}",
                    json!({"id":case.id,"error":error.to_string(),"seconds":began.elapsed().as_secs_f64()})
                );
            }
        }
    }
    println!(
        "{}",
        json!({"summary":{"correct":correct,"total":total,"runtime_failures":failures},"quality_claim":"Authored development corpus only; not held out and not a novel-level accuracy estimate."})
    );
    unload_neural_model()?;
    if failures > 0 {
        return Err("model runtime failures occurred".into());
    }
    Ok(())
}
