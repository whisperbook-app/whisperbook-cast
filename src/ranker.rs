//! `en-speaker-ranker-v1`: the English speaker ranker of whisperbook-speaker-model (run v3,
//! Ettin 150M fine-tuned on PDNC), rules first, then the model with abstention.
//!
//! Per chapter, as the training pipeline built its examples (`prep/build_examples.py`) and
//! scored them (`train/ranker.py predict`, `eval/phase1_check.py`):
//! - the roster: the chapter's name mentions through their candidates' labels and the titled
//!   names of its text, filtered by the words the book's source text capitalises mid-sentence,
//!   then the previous chapter's names, at most 40;
//! - scenes of at most 4,000 characters with two blocks of context, the mentions and twelve facts
//!   per (span, candidate), the rules' answer among them;
//! - one ONNX Runtime call per scene (the fp32 graph, loaded from the app's own library);
//! - the answer: the rules' candidate when the rules name a roster name, else the model's best
//!   name when its probability reaches 0.977, else `unknown`;
//! - since 1.8.0, speech tags with a pronoun the rules cannot read (`tags`): a quote tagged
//!   "I said" in the narration is the storyteller's (`narrator`); "she said" / "he said" drops a
//!   name of the other gender; and the open sentences of a quote take the one speaker its
//!   answered sentences were given;
//! - since 1.9.0, a quote tagged with a description ("said the nurse") that the model leaves open
//!   goes to the chapter's description candidate of that key, whom the roster cannot name;
//! - since 1.10.0, such a line carries the model's own best roster name as its one alternative
//!   (the candidate `candidate_for` maps it to, with its probability), and when the chapter has
//!   exactly one name candidate titled with the key's last word ("Doctor Losberne" for "doctor")
//!   the line goes straight to it, with no alternative.
//!
//! The model names a roster name; the decision names a Cast candidate: the one whose labels hold
//! that name, else, for a titled name ("Mrs. Bennet"), the one whose labels hold the name without
//! its title or its last word ("Bennet"), first among the chapter's candidates, then the book's.
//! Cast's candidates join people who share a surname, so "Mr. Bennet" and "Mrs. Bennet" can
//! become one candidate, as they are for the rules.
//!
//! Whole-book mode only: the roster needs the book's source text and the previous chapter, which
//! a chapter slice does not carry.
//!
//! Three paths, three profiles, each with its own threshold: `en-speaker-ranker-v1` runs the fp32
//! graph on the CPU (0.977); `en-speaker-ranker-v1-htp` runs the encoder on the Hexagon HTP and
//! its heads on the CPU (0.974, `npu`); `en-speaker-ranker-v1-gpu` runs the encoder in fp16 on the
//! Adreno GPU and its heads on the CPU (0.977, `gpu`). Everything before the model is shared. One
//! path is warm per process; asking for another one unloads it first.

#[cfg(feature = "gpu")]
pub mod adreno;
pub(crate) mod encode;
pub(crate) mod gpu;
#[cfg(feature = "htp")]
pub mod htp;
pub(crate) mod npu;
pub(crate) mod scenes;
pub(crate) mod tags;
pub(crate) mod titles;
pub(crate) mod tokenizer;

use crate::inputs::{InputSession, ValidatedReading};
use crate::{
    ArtifactRef, Candidates, Error, ExecutionContext, ExecutionProfile, Mentions, ReadingBook,
    Segmentation,
};
use scenes::{DialogueSpan, Scene};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

pub const PROFILE: &str = "en-speaker-ranker-v1";
/// whisperbook-speaker-model `runs/v3/onnx/ranker-fp32.onnx`.
pub const MODEL_SHA: &str = "2168a69e5267283c0bea760a79fad98686d74f07542eb4719d4348dbd6062b04";
pub const MODEL_BYTES: u64 = 603_161_133;
/// `jhu-clsp/ettin-encoder-150m` `tokenizer.json`.
pub const TOKENIZER_SHA: &str = "9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1";
pub const TOKENIZER_BYTES: u64 = 2_132_967;
/// The CPU path's threshold: v3's own, set on The Age of Innocence at 95% open-line precision.
/// The HTP path has its own (0.974), never shared.
pub const THRESHOLD: f64 = 0.977;
pub const MAX_TOKENS: usize = 2048;
pub const THREADS: usize = 4;
pub const LANGUAGES: [&str; 3] = ["en", "en-US", "en-GB"];

pub fn model_refs() -> Vec<ArtifactRef> {
    vec![
        ArtifactRef {
            schema_id: "whisperbook.model_asset".into(),
            schema_version: 1,
            sha256: MODEL_SHA.into(),
            media_type: "application/vnd.onnx".into(),
            byte_length: MODEL_BYTES,
        },
        ArtifactRef {
            schema_id: "whisperbook.model_asset".into(),
            schema_version: 1,
            sha256: TOKENIZER_SHA.into(),
            media_type: "application/json".into(),
            byte_length: TOKENIZER_BYTES,
        },
    ]
}

/// Whether `profile_id` is one of the ranker's three profiles.
pub(crate) fn is_profile(profile_id: &str) -> bool {
    profile_id == PROFILE || profile_id == npu::PROFILE || profile_id == gpu::PROFILE
}

pub(crate) fn validate_profile(p: &ExecutionProfile) -> Result<(), Error> {
    let assets = if p.profile_id == npu::PROFILE {
        npu::model_refs()
    } else if p.profile_id == gpu::PROFILE {
        gpu::model_refs()
    } else {
        model_refs()
    };
    if !is_profile(&p.profile_id) || p.model_assets != assets || !p.settings.is_empty() {
        return Err(Error::new(
            "unsupported",
            format!(
                "{} requires its exact pinned model assets, in order, and empty settings",
                p.profile_id
            ),
        ));
    }
    Ok(())
}

fn model_error(e: impl std::fmt::Display) -> Error {
    Error::new("model_inference", e.to_string())
}

/// ONNX Runtime, loaded once from `ORT_DYLIB_PATH` or the platform's library name (the app's own
/// `libonnxruntime.so` on Android). Loading explicitly turns a missing library into an error
/// rather than `ort`'s panic.
static RUNTIME: OnceLock<Result<(), String>> = OnceLock::new();

pub(crate) fn runtime() -> Result<(), Error> {
    RUNTIME
        .get_or_init(|| {
            let path = match std::env::var("ORT_DYLIB_PATH") {
                Ok(p) if !p.is_empty() => p,
                _ if cfg!(any(target_os = "macos", target_os = "ios")) => {
                    "libonnxruntime.dylib".into()
                }
                _ => "libonnxruntime.so".into(),
            };
            match ort::init_from(&path) {
                Ok(builder) => {
                    let _ = builder.with_name("whisperbook-cast").commit();
                    Ok(())
                }
                Err(e) => Err(format!("ONNX Runtime could not be loaded from {path}: {e}")),
            }
        })
        .clone()
        .map_err(|m| Error::new("model_inference", m))
}

struct Loaded {
    session: ort::session::Session,
    tokenizer: tokenizer::Tokenizer,
}

/// The process-warm model of one path, as the neural profile keeps its own.
enum Warm {
    Cpu(Loaded),
    #[cfg(feature = "htp")]
    Npu(Box<npu::Warm>),
    #[cfg(feature = "gpu")]
    Gpu(Box<gpu::Warm>),
}

static MODEL: Mutex<Option<Warm>> = Mutex::new(None);

/// Releases the warm model after current inference completes.
pub fn unload_model() -> Result<(), Error> {
    MODEL
        .lock()
        .map_err(|_| model_error("model lock poisoned"))?
        .take();
    Ok(())
}

/// The CPU path's session options, which the quick estimate's CPU probe (`crate::probe`) shares: every graph
/// optimisation, `THREADS` intra-op threads, one inter-op thread. `ort` sets the device policy MaxEfficiency
/// ("currently the same as PreferNPU") on every session; on the Mac that sent parts of the graph to Core ML and made
/// scenes six times slower. PreferCPU replaces it.
pub(crate) fn cpu_session_builder() -> Result<ort::session::builder::SessionBuilder, Error> {
    ort::session::Session::builder()
        .map_err(model_error)?
        .with_auto_device(ort::session::builder::AutoDevicePolicy::PreferCPU)
        .map_err(model_error)?
        .with_optimization_level(ort::session::builder::GraphOptimizationLevel::All)
        .map_err(model_error)?
        .with_intra_threads(THREADS)
        .map_err(model_error)?
        .with_inter_threads(1)
        .map_err(model_error)
}

/// SHA-256 of a file of `bytes` bytes; `None` when its length differs.
pub(crate) fn file_sha(path: &std::path::Path, bytes: u64) -> Result<Option<String>, Error> {
    npu::file_sha(path, bytes, &|| Ok(()))
}

fn load(ctx: &ExecutionContext) -> Result<Loaded, Error> {
    let refs = model_refs();
    let graph = ctx.verified_model_path(&refs[0])?;
    let tok_path = ctx.verified_model_path(&refs[1])?;
    let tok_bytes = std::fs::read(&tok_path).map_err(Error::io)?;
    let tokenizer = tokenizer::Tokenizer::from_json(&tok_bytes).map_err(model_error)?;
    runtime()?;
    // The CPU with every graph optimisation, as the phone benchmark ran it.
    let session = cpu_session_builder()?
        .commit_from_file(&graph)
        .map_err(model_error)?;
    Ok(Loaded { session, tokenizer })
}

/// One scene's answers: per kept span index, the softmax over its row: one probability per kept
/// roster name, then the model's "none of them".
pub(crate) type Answers = HashMap<usize, Vec<f32>>;

/// Softmax over one row of logits in f32, as torch computes it.
pub(crate) fn softmax(row: &[f32]) -> Vec<f32> {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = row.iter().map(|&x| (x - max).exp()).collect();
    let sum: f32 = exp.iter().sum();
    exp.into_iter().map(|e| e / sum).collect()
}

/// The best roster index of a softmax row (the first of equal maxima; the last column, "none of
/// them", never wins) and its probability.
fn best_name(probs: &[f32]) -> (usize, f64) {
    let mut best = 0;
    for k in 1..probs.len().saturating_sub(1) {
        if probs[k] > probs[best] {
            best = k;
        }
    }
    (best, f64::from(probs[best]))
}

/// The model's best roster name and its probability for each scene span that kept tokens.
fn score(loaded: &mut Loaded, scene: &Scene) -> Result<Answers, Error> {
    use ort::value::Tensor;
    let x = encode::encode(scene, &loaded.tokenizer, MAX_TOKENS).map_err(model_error)?;
    let mut out = HashMap::new();
    if x.spans == 0 || x.names == 0 {
        return Ok(out);
    }
    let (t, s, r) = (x.tokens, x.spans, x.names);
    let inputs = ort::inputs![
        "input_ids" => Tensor::from_array(([1usize, t], x.ids)).map_err(model_error)?,
        "span_pool" => Tensor::from_array(([s, t], x.span_pool)).map_err(model_error)?,
        "para_pool" => Tensor::from_array(([s, t], x.para_pool)).map_err(model_error)?,
        "name_pool" => Tensor::from_array(([r, t], x.name_pool)).map_err(model_error)?,
        "mention_pool" => Tensor::from_array(([r, t], x.mention_pool)).map_err(model_error)?,
        "facts" => Tensor::from_array(([s, r, scenes::NFACTS], x.facts)).map_err(model_error)?,
        "has_mention" => Tensor::from_array(([s, r, 1usize], x.has_mention)).map_err(model_error)?,
    ];
    let outputs = loaded.session.run(inputs).map_err(model_error)?;
    let (shape, logits) = outputs["logits"]
        .try_extract_tensor::<f32>()
        .map_err(model_error)?;
    if shape.len() != 2 || shape[0] as usize != s || shape[1] as usize != r + 1 {
        return Err(Error::new(
            "invalid_model_output",
            format!("logits shape {shape:?}, expected [{s}, {}]", r + 1),
        ));
    }
    for (row, &j) in x.kept.iter().enumerate() {
        out.insert(j, softmax(&logits[row * (r + 1)..(row + 1) * (r + 1)]));
    }
    Ok(out)
}

/// The NPU path's answers for `scenes`, loading it (and dropping the CPU path) when it is not warm.
#[cfg(feature = "htp")]
fn score_npu(
    ctx: &ExecutionContext,
    guard: &mut Option<Warm>,
    scenes: &[&Scene],
    observations: &mut Vec<Value>,
) -> Result<Vec<Answers>, Error> {
    if !matches!(guard, Some(Warm::Npu(_))) {
        *guard = None;
        *guard = Some(Warm::Npu(Box::new(npu::Warm::load(ctx)?)));
    }
    let Some(Warm::Npu(warm)) = guard.as_mut() else {
        return Err(model_error("model not loaded"));
    };
    let mut tally = npu::Tally::default();
    let scored = warm.score(ctx, scenes, &mut tally)?;
    let [a, b, c] = tally.scenes;
    if a + b + c > 0 {
        observations.push(json!({"code":"ranker_npu","severity":"info","message":format!("The HTP ran {} scene(s): {a} in the 1,024-token bucket, {b} in the 1,536, {c} in the 2,048; {} bucket load(s).", a + b + c, tally.loads)}));
    }
    Ok(scored)
}

#[cfg(not(feature = "htp"))]
fn score_npu(
    _: &ExecutionContext,
    _: &mut Option<Warm>,
    _: &[&Scene],
    _: &mut Vec<Value>,
) -> Result<Vec<Answers>, Error> {
    Err(Error::new(
        "unsupported",
        "this build of Cast has no NPU path",
    ))
}

/// The GPU path's answers for `scenes`, loading it (and dropping another path) when it is not warm.
#[cfg(feature = "gpu")]
fn score_gpu(
    ctx: &ExecutionContext,
    guard: &mut Option<Warm>,
    scenes: &[&Scene],
    observations: &mut Vec<Value>,
) -> Result<Vec<Answers>, Error> {
    if !matches!(guard, Some(Warm::Gpu(_))) {
        *guard = None;
        *guard = Some(Warm::Gpu(Box::new(gpu::Warm::load(ctx)?)));
    }
    let Some(Warm::Gpu(warm)) = guard.as_mut() else {
        return Err(model_error("model not loaded"));
    };
    let mut tally = gpu::Tally::default();
    let scored = warm.score(ctx, scenes, &mut tally)?;
    if let Some((ms, first)) = tally.loads {
        let built = first.map_or(String::new(), |f| {
            format!(" after building and keeping the kernels ({:.1} s)", f / 1e3)
        });
        observations.push(json!({"code":"ranker_gpu_load","severity":"info","message":format!("The GPU ({}) loaded the three buckets' graphs in {:.1} s{built}; System library QAIRT {}.", if warm.tier.is_empty() { "Adreno" } else { &warm.tier }, ms / 1e3, warm.system_build)}));
    }
    let [a, b, c] = tally.scenes;
    if a + b + c > 0 {
        observations.push(json!({"code":"ranker_gpu","severity":"info","message":format!("The GPU ran {} scene(s) in {:.1} s: {a} in the 1,024-token bucket, {b} in the 1,536, {c} in the 2,048.", a + b + c, tally.gpu_ms / 1e3)}));
    }
    Ok(scored)
}

#[cfg(not(feature = "gpu"))]
fn score_gpu(
    _: &ExecutionContext,
    _: &mut Option<Warm>,
    _: &[&Scene],
    _: &mut Vec<Value>,
) -> Result<Vec<Answers>, Error> {
    Err(Error::new(
        "unsupported",
        "this build of Cast has no GPU path",
    ))
}

pub(crate) struct Proposal {
    pub decisions: Vec<Value>,
    pub observations: Vec<Value>,
}

/// The words the book's source text capitalises mid-sentence, kept for the last source text.
static MID: Mutex<Option<(String, Arc<HashSet<String>>)>> = Mutex::new(None);

fn mid_sentence(
    ctx: &ExecutionContext,
    inputs: &mut InputSession<'_>,
    book: &ReadingBook,
) -> Result<Arc<HashSet<String>>, Error> {
    let raw: Value = crate::read(inputs, &book.raw_book, "whisperbook.raw_book")?;
    let source: ArtifactRef = serde_json::from_value(raw["source_text"].clone()).map_err(|_| {
        Error::new(
            "unsupported",
            "en-speaker-ranker-v1 needs the raw book's source text",
        )
    })?;
    if let Some((sha, mid)) = MID
        .lock()
        .map_err(|_| model_error("lock poisoned"))?
        .as_ref()
    {
        if *sha == source.sha256 {
            return Ok(mid.clone());
        }
    }
    let bytes = ctx.read(&source)?;
    let text = String::from_utf8(bytes)
        .map_err(|_| Error::new("invalid_artifact", "source text is not UTF-8"))?;
    let mid = Arc::new(scenes::mid_sentence(&text));
    *MID.lock().map_err(|_| model_error("lock poisoned"))? = Some((source.sha256, mid.clone()));
    Ok(mid)
}

/// The chapter's own names (`scenes::chapter_names`) from its mention set and text.
fn own_names(
    book: &ReadingBook,
    chapter_id: &str,
    sets: &HashMap<ArtifactRef, Arc<Mentions>>,
    reading: &ArtifactRef,
    candidate_of: &HashMap<(String, String), usize>,
    candidates: &Candidates,
    mid: &HashSet<String>,
) -> scenes::Counter {
    let blocks: HashMap<&str, &str> = book
        .blocks
        .iter()
        .map(|b| (b.block_id.as_str(), b.text.as_str()))
        .collect();
    let text = book
        .chapters
        .iter()
        .find(|c| c.chapter_id == chapter_id)
        .map(|c| {
            c.block_ids
                .iter()
                .map(|b| blocks.get(b.as_str()).copied().unwrap_or(""))
                .collect::<Vec<_>>()
                .join(" ")
        })
        .unwrap_or_default();
    let set = candidates
        .mention_sets
        .iter()
        .filter_map(|r| sets.get(r).map(|m| (r, m)))
        .find(|(_, m)| m.reading_book == *reading && m.chapter_id == chapter_id);
    let mut labels: Vec<&[String]> = Vec::new();
    if let Some((r, m)) = set {
        for mention in &m.mentions {
            if mention.kind != "name" {
                continue;
            }
            if let Some(&c) = candidate_of.get(&(r.sha256.clone(), mention.mention_id.clone())) {
                labels.push(&candidates.candidates[c].labels);
            }
        }
    }
    scenes::chapter_names(labels.into_iter(), &text, mid)
}

/// A description tag ("said the nurse") that names one of the chapter's description candidates:
/// the candidate, and where the tag's description is.
struct Described {
    candidate_id: String,
    /// The candidate's first label, whitespace made single.
    label: String,
    block_id: String,
    range: crate::Range,
}

/// The decision of a line its description tag gives to a description candidate, with the model's
/// best roster name for the line as its one alternative (`id`, its probability), if any.
fn described_decision(span_id: &str, d: &Described, alternative: Option<(String, f64)>) -> Value {
    let alternatives: Vec<Value> = alternative
        .map(|(id, p)| json!({"candidate_id": id, "confidence": p}))
        .into_iter()
        .collect();
    json!({"span_id":span_id,"speaker_kind":"candidate","candidate_id":d.candidate_id,"confidence":null,"alternatives":alternatives,"evidence":[{"block_id":d.block_id,"range":d.range}]})
}

/// The titles the rule takes: a profession or a rank names one person in a chapter ("the doctor",
/// "the captain"). A noble style ("the lady", "the old gentleman") does not: it names whoever the
/// story means, and "Lady Moire" is only one of them.
const TITLES: [&str; 16] = [
    "doctor",
    "surgeon",
    "captain",
    "colonel",
    "major",
    "general",
    "lieutenant",
    "sergeant",
    "corporal",
    "admiral",
    "commander",
    "inspector",
    "constable",
    "professor",
    "judge",
    "reverend",
];

/// The one name candidate of the chapter titled with `key`'s last word, when that word is one of
/// [`TITLES`]: a label of two or more
/// words whose first word, lowercased, is that word ("Doctor Losberne" for "doctor"). Two such
/// candidates, or none, give `None`.
fn titled_name(key: &str, scoped: &Candidates) -> Option<String> {
    let key = crate::descriptions::normal(key);
    let head = key.split_whitespace().last()?.to_lowercase();
    if !TITLES.contains(&head.as_str()) {
        return None;
    }
    let mut found: Vec<&str> = scoped
        .candidates
        .iter()
        .filter(|c| {
            c.labels.iter().any(|l| {
                let mut words = l.split_whitespace();
                words.next().is_some_and(|w| w.to_lowercase() == head) && words.next().is_some()
            })
        })
        .map(|c| c.candidate_id.as_str())
        .collect();
    found.dedup();
    match found[..] {
        [id] => Some(id.to_string()),
        _ => None,
    }
}

/// The decision of a line its description tag gives to `d`, and whether the title rule moved it
/// to the chapter's titled name. `row` is the model's softmax row for the line.
fn description_answer(
    span_id: &str,
    d: &Described,
    row: Option<&[f32]>,
    roster: &[String],
    scoped: &Candidates,
    all: &Candidates,
) -> (Value, bool) {
    if let Some(id) = titled_name(&d.label, scoped) {
        let titled = Described {
            candidate_id: id,
            label: d.label.clone(),
            block_id: d.block_id.clone(),
            range: d.range.clone(),
        };
        return (described_decision(span_id, &titled, None), true);
    }
    let alternative = row
        .filter(|r| r.len() > 1 && r.len() - 1 <= roster.len())
        .and_then(|r| {
            let (k, p) = best_name(r);
            candidate_for(&roster[k], scoped, all).map(|(id, _)| (id, p))
        });
    (described_decision(span_id, d, alternative), false)
}

/// The chapter's description candidates, by key with its whitespace made single: those of the
/// whole cast (`cast`, which the whole-book engines otherwise never see) whose evidence is a
/// description mention of the chapter's own mention set. A key that two of them share ("old
/// woman" and the PDF's "old  woman") names neither.
fn chapter_descriptions(
    cast: &Candidates,
    chapter_set: Option<(&ArtifactRef, &Mentions)>,
) -> HashMap<String, (String, String)> {
    let Some((r, set)) = chapter_set else {
        return HashMap::new();
    };
    let described: HashSet<&str> = set
        .mentions
        .iter()
        .filter(|m| m.kind == "description")
        .map(|m| m.mention_id.as_str())
        .collect();
    let mut found: HashMap<String, Vec<(&str, String)>> = HashMap::new();
    for c in &cast.candidates {
        let ours = c
            .evidence
            .iter()
            .any(|e| e.mentions == *r && described.contains(e.mention_id.as_str()));
        if !ours {
            continue;
        }
        let keys: HashSet<String> = c
            .labels
            .iter()
            .map(|l| crate::descriptions::normal(l))
            .collect();
        for k in keys {
            let first = c
                .labels
                .first()
                .map_or_else(String::new, |l| crate::descriptions::normal(l));
            found
                .entry(k)
                .or_default()
                .push((c.candidate_id.as_str(), first));
        }
    }
    found
        .into_iter()
        .filter_map(|(k, ids)| match &ids[..] {
            [(id, label)] => Some((k, (id.to_string(), label.clone()))),
            _ => None,
        })
        .collect()
}

/// What the ranker answers for each dialogue span the rules leave open (`tags::answers`): its runs
/// are the rules' runs (consecutive dialogue spans of one block), each with the pronoun tag of the
/// narration next to it in the same block and the description candidate its description tag names
/// (`descriptions`, from `chapter_descriptions`), and each roster name has the gender of its
/// candidate. A `tags::Answer::Description` indexes the returned list.
#[allow(clippy::too_many_arguments)]
fn tagged_answers<'a>(
    seg: &'a Segmentation,
    text_of: &HashMap<&str, &str>,
    rules_open: &HashSet<&str>,
    rows_of: &HashMap<String, Vec<f32>>,
    roster: &[String],
    scoped: &Candidates,
    all: &Candidates,
    descriptions: &HashMap<String, (String, String)>,
    threshold: f64,
) -> (HashMap<&'a str, tags::Answer>, Vec<Described>) {
    let gender_of: HashMap<&str, crate::gender::Gender> = all
        .candidates
        .iter()
        .filter_map(|c| c.gender.map(|g| (c.candidate_id.as_str(), g)))
        .collect();
    let genders: Vec<Option<crate::gender::Gender>> = roster
        .iter()
        .map(|n| {
            candidate_for(n, scoped, all)
                .and_then(|(c, _)| gender_of.get(c.as_str()).copied())
                .filter(|g| *g != crate::gender::Gender::Unknown)
        })
        .collect();
    let text = |s: &crate::Span| {
        text_of
            .get(s.block_id.as_str())
            .and_then(|t| t.get(s.range.start..s.range.end))
    };
    let spans = &seg.spans;
    let mut runs = Vec::new();
    let mut members: Vec<Vec<&str>> = Vec::new();
    let mut described: Vec<Described> = Vec::new();
    let mut i = 0;
    while i < spans.len() {
        if spans[i].kind != "dialogue" {
            i += 1;
            continue;
        }
        let start = i;
        while i + 1 < spans.len()
            && spans[i + 1].kind == "dialogue"
            && spans[i + 1].block_id == spans[start].block_id
        {
            i += 1;
        }
        let narration = |j: Option<usize>| {
            j.and_then(|j| spans.get(j))
                .filter(|n| n.kind == "narration" && n.block_id == spans[start].block_id)
        };
        let (before, after) = (narration(start.checked_sub(1)), narration(Some(i + 1)));
        let (preceding, following) = (before.and_then(text), after.and_then(text));
        let description = tags::description_tag(preceding, following)
            .and_then(|key| descriptions.get(&crate::descriptions::normal(&key)))
            .and_then(|(id, label)| {
                let (is_after, r) = tags::description_subject(preceding, following)?;
                let n = if is_after { after? } else { before? };
                described.push(Described {
                    candidate_id: id.clone(),
                    label: label.clone(),
                    block_id: n.block_id.clone(),
                    range: crate::Range {
                        start: n.range.start + r.start,
                        end: n.range.start + r.end,
                    },
                });
                Some(described.len() - 1)
            });
        let run = &spans[start..=i];
        runs.push(tags::RunInput {
            tag: tags::tag(preceding, following),
            description,
            open: run.iter().all(|s| rules_open.contains(s.span_id.as_str())),
            rows: run
                .iter()
                .map(|s| rows_of.get(&s.span_id).map(Vec::as_slice))
                .collect(),
        });
        members.push(run.iter().map(|s| s.span_id.as_str()).collect());
        i += 1;
    }
    let mut out = HashMap::new();
    for (ids, choices) in members
        .iter()
        .zip(tags::answers(&runs, &genders, threshold))
    {
        for (id, c) in ids.iter().zip(choices) {
            if let Some(c) = c {
                out.insert(*id, c);
            }
        }
    }
    (out, described)
}

/// The Cast candidate for a roster name: by label, then for a titled name by its untitled form and
/// its last word; among the chapter's candidates first, then the book's. Only a unique match counts.
fn candidate_for(
    name: &str,
    scoped: &Candidates,
    all: &Candidates,
) -> Option<(String, &'static str)> {
    let words: Vec<&str> = name.split_whitespace().collect();
    let titled = words.len() > 1 && scenes::titled(name).first().is_some_and(|(n, _)| n == name);
    let mut keys = vec![(scenes::norm_name(name), "label")];
    if titled {
        keys.push((scenes::norm_name(&words[1..].join(" ")), "untitled"));
        keys.push((scenes::norm_name(words[words.len() - 1]), "surname"));
    }
    for pool in [scoped, all] {
        for (key, how) in &keys {
            let found: Vec<&str> = pool
                .candidates
                .iter()
                .filter(|c| c.labels.iter().any(|l| scenes::norm_name(l) == *key))
                .map(|c| c.candidate_id.as_str())
                .collect();
            if found.len() == 1 {
                return Some((found[0].to_string(), how));
            }
        }
    }
    None
}

/// Debug builds only: with `WB_RANKER_DEBUG_DUMP=<dir>`, writes each chapter's roster, scenes and
/// model answers to `<dir>/<chapter_id>.json`, for the parity check against the Python pipeline
/// (whisperbook-speaker-model `eval/phase3_parity.py`). Release builds have no such path.
#[cfg(debug_assertions)]
fn debug_dump(
    chapter: &str,
    roster: &[String],
    scenes: &[Scene],
    rows: &HashMap<String, Vec<f32>>,
) {
    let Ok(dir) = std::env::var("WB_RANKER_DEBUG_DUMP") else {
        return;
    };
    let scenes: Vec<Value> = scenes
        .iter()
        .map(|s| {
            json!({"text": s.text, "roster": s.roster, "mentions": s.mentions,
                "spans": s.spans.iter().map(|r| json!({"span_id": r.span_id, "start": r.start, "end": r.end,
                    "para": r.para, "rules": r.rules,
                    "facts": r.facts.iter().map(|(k, v)| (k.to_string(), json!(v))).collect::<serde_json::Map<_, _>>()}))
                    .collect::<Vec<_>>()})
        })
        .collect();
    let answers: serde_json::Map<String, Value> = rows
        .iter()
        .map(|(k, row)| {
            let (best, p) = best_name(row);
            (k.clone(), json!([roster[best], p]))
        })
        .collect();
    let rows: serde_json::Map<String, Value> =
        rows.iter().map(|(k, v)| (k.clone(), json!(v))).collect();
    let body = json!({"chapter_id": chapter, "roster": roster, "scenes": scenes, "answers": answers,
        "rows": rows});
    let _ = std::fs::write(
        std::path::Path::new(&dir).join(format!("{chapter}.json")),
        body.to_string(),
    );
}

/// Rule decisions (made on Cast's default candidates) re-pointed at this profile's candidates:
/// the candidate of the name mention in the rule's evidence that reads its label once untitled
/// ("Mrs. Welland" for "Welland murmured"), else the same candidate, else the one holding its label.
struct Mapper<'a> {
    all: &'a Candidates,
    scoped: &'a Candidates,
    ids: HashSet<&'a str>,
    of_mention: HashMap<(String, String), usize>,
    chapter_set: Option<(&'a ArtifactRef, &'a Mentions)>,
    default_labels: HashMap<String, Vec<String>>,
    retitled: usize,
}

impl Mapper<'_> {
    fn map(&mut self, default_id: &str, evidence: Option<&Value>) -> Option<String> {
        let labels = self
            .default_labels
            .get(default_id)
            .cloned()
            .unwrap_or_default();
        let covered = evidence.and_then(|e| {
            let (r, set) = self.chapter_set?;
            let block = e["block_id"].as_str()?;
            let (s, t) = (
                e["range"]["start"].as_u64()? as usize,
                e["range"]["end"].as_u64()? as usize,
            );
            let m = titles::names(set, block, s, t, &labels)?;
            let &c = self
                .of_mention
                .get(&(r.sha256.clone(), m.mention_id.clone()))?;
            Some(self.all.candidates[c].candidate_id.clone())
        });
        let found = covered
            .or_else(|| {
                self.ids
                    .contains(default_id)
                    .then(|| default_id.to_string())
            })
            .or_else(|| {
                let labels = self.default_labels.get(default_id)?;
                labels
                    .iter()
                    .find_map(|l| candidate_for(l, self.scoped, self.all).map(|(c, _)| c))
            });
        if found.as_deref().is_some_and(|f| f != default_id) {
            self.retitled += 1;
        }
        found
    }

    /// A whole rule decision: a candidate re-pointed (or unknown when it has none), an unknown's
    /// alternatives re-pointed one by one with their evidence.
    fn decision(&mut self, mut d: Value) -> Value {
        match d["speaker_kind"].as_str() {
            Some("candidate") => {
                let id = d["candidate_id"].as_str().unwrap_or_default().to_string();
                match self.map(&id, d["evidence"].get(0)) {
                    Some(actual) => d["candidate_id"] = json!(actual),
                    None => {
                        d["speaker_kind"] = json!("unknown");
                        if let Some(o) = d.as_object_mut() {
                            o.remove("candidate_id");
                        }
                    }
                }
                d
            }
            Some("unknown") => {
                let alternatives: Vec<Value> =
                    d["alternatives"].as_array().cloned().unwrap_or_default();
                let mut out: Vec<String> = Vec::new();
                for (k, a) in alternatives.iter().enumerate() {
                    let id = a["candidate_id"].as_str().unwrap_or_default().to_string();
                    if let Some(actual) = self.map(&id, d["evidence"].get(k)) {
                        if !out.contains(&actual) {
                            out.push(actual);
                        }
                    }
                }
                d["alternatives"] = json!(out
                    .iter()
                    .map(|c| json!({"candidate_id": c, "confidence": null}))
                    .collect::<Vec<_>>());
                d
            }
            _ => d,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attribute(
    ctx: &ExecutionContext,
    inputs: &mut InputSession<'_>,
    book: &ValidatedReading,
    reading: &ArtifactRef,
    seg: &Segmentation,
    all: &Candidates,
    scoped: &Candidates,
    whole_cast: &Candidates,
    sets: &HashMap<ArtifactRef, Arc<Mentions>>,
    profile_id: &str,
) -> Result<Proposal, Error> {
    if !LANGUAGES.contains(&book.language.as_str()) {
        return Err(Error::new(
            "unsupported",
            format!("{profile_id} reads English books only"),
        ));
    }
    let npu = profile_id == npu::PROFILE;
    if npu && !cfg!(feature = "htp") {
        return Err(Error::new(
            "unsupported",
            format!("{profile_id}: this build of Cast has no NPU path (Cargo feature htp)"),
        ));
    }
    let gpu = profile_id == gpu::PROFILE;
    if gpu && !cfg!(feature = "gpu") {
        return Err(Error::new(
            "unsupported",
            format!("{profile_id}: this build of Cast has no GPU path (Cargo feature gpu)"),
        ));
    }
    let threshold = if npu {
        npu::THRESHOLD
    } else if gpu {
        gpu::THRESHOLD
    } else {
        THRESHOLD
    };
    // Cast's default view, which v3 was trained on: this profile's titles stripped from the
    // mentions and the same reconcile run again (candidate ids depend on chapter and text only).
    let default_sets: HashMap<ArtifactRef, Arc<Mentions>> = all
        .mention_sets
        .iter()
        .filter_map(|r| sets.get(r).map(|m| (r.clone(), Arc::new(titles::strip(m)))))
        .collect();
    let default_all = crate::rules::reconcile(
        default_sets
            .iter()
            .map(|(r, m)| (r.clone(), (**m).clone()))
            .collect(),
    )?;
    let default_scoped =
        crate::chapter_candidates(&default_all, &default_sets, reading, &seg.chapter_id);
    let rule_decisions = crate::rules::attribute_indexed(
        book,
        &book.index,
        seg,
        &default_scoped,
        crate::rules::Mode::Book,
    )?;
    let mut of_mention = HashMap::new();
    for (c, cand) in all.candidates.iter().enumerate() {
        for ev in &cand.evidence {
            of_mention.insert((ev.mentions.sha256.clone(), ev.mention_id.clone()), c);
        }
    }
    let chapter_set = all
        .mention_sets
        .iter()
        .filter_map(|r| sets.get(r).map(|m| (r, m.as_ref())))
        .find(|(_, m)| m.reading_book == *reading && m.chapter_id == seg.chapter_id);
    let mut mapper = Mapper {
        all,
        scoped,
        ids: all
            .candidates
            .iter()
            .map(|c| c.candidate_id.as_str())
            .collect(),
        of_mention,
        chapter_set,
        default_labels: default_all
            .candidates
            .iter()
            .map(|c| (c.candidate_id.clone(), c.labels.clone()))
            .collect(),
        retitled: 0,
    };
    let mut observations = vec![];
    if seg.spans.iter().all(|s| s.kind != "dialogue") {
        let decisions = rule_decisions
            .into_iter()
            .map(|d| mapper.decision(d))
            .collect();
        return Ok(Proposal {
            decisions,
            observations,
        });
    }
    let book: &ReadingBook = book;
    let mid = mid_sentence(ctx, inputs, book)?;
    let mut candidate_of = HashMap::new();
    for (c, cand) in default_all.candidates.iter().enumerate() {
        for ev in &cand.evidence {
            candidate_of.insert((ev.mentions.sha256.clone(), ev.mention_id.clone()), c);
        }
    }
    let position = book
        .chapters
        .iter()
        .position(|c| c.chapter_id == seg.chapter_id)
        .ok_or_else(|| {
            Error::new(
                "invalid_input",
                "segmentation chapter is not in the reading book",
            )
        })?;
    let own = own_names(
        book,
        &seg.chapter_id,
        &default_sets,
        reading,
        &candidate_of,
        &default_all,
        &mid,
    );
    let previous = if position > 0 {
        own_names(
            book,
            &book.chapters[position - 1].chapter_id,
            &default_sets,
            reading,
            &candidate_of,
            &default_all,
            &mid,
        )
        .most_common()
    } else {
        vec![]
    };
    let roster = scenes::roster(&own, &previous);
    let mut index_of = HashMap::new();
    for (i, n) in roster.iter().enumerate() {
        index_of.insert(scenes::norm_name(n), i); // a later duplicate wins, as in Python's dict
    }
    let labels_of: HashMap<&str, &[String]> = default_all
        .candidates
        .iter()
        .map(|c| (c.candidate_id.as_str(), c.labels.as_slice()))
        .collect();

    // The chapter's blocks and its dialogue spans, with the rules' answer as a roster index.
    let chapter_blocks: Vec<&str> = book.chapters[position]
        .block_ids
        .iter()
        .map(String::as_str)
        .collect();
    let block_index: HashMap<&str, usize> = chapter_blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (*b, i))
        .collect();
    let text_of: HashMap<&str, &str> = book
        .blocks
        .iter()
        .map(|b| (b.block_id.as_str(), b.text.as_str()))
        .collect();
    let block_texts: Vec<&str> = chapter_blocks
        .iter()
        .map(|b| text_of.get(b).copied().unwrap_or(""))
        .collect();
    let decision_at: HashMap<&str, usize> = seg
        .spans
        .iter()
        .enumerate()
        .map(|(i, s)| (s.span_id.as_str(), i))
        .collect();
    let mut dialogue = Vec::new();
    for s in seg.spans.iter().filter(|s| s.kind == "dialogue") {
        let Some(&block) = block_index.get(s.block_id.as_str()) else {
            continue;
        };
        let rule = decision_at
            .get(s.span_id.as_str())
            .and_then(|&i| rule_decisions.get(i));
        let rule_labels: &[String] = match rule {
            Some(d) if d["speaker_kind"] == "candidate" => labels_of
                .get(d["candidate_id"].as_str().unwrap_or_default())
                .copied()
                .unwrap_or(&[]),
            _ => &[],
        };
        let rules = rule_labels
            .iter()
            .find_map(|l| index_of.get(&scenes::norm_name(l)).copied());
        dialogue.push(DialogueSpan {
            span_id: s.span_id.clone(),
            block,
            start: s.range.start,
            end: s.range.end,
            rules,
        });
    }
    let scenes = scenes::scenes(&block_texts, &dialogue, &roster);

    // The model, for the spans the rules leave open.
    let mut rows_of: HashMap<String, Vec<f32>> = HashMap::new();
    let mut skipped_scenes = 0;
    if !roster.is_empty()
        && scenes
            .iter()
            .any(|s| s.spans.iter().any(|r| r.rules.is_none()))
    {
        let mut guard = MODEL
            .lock()
            .map_err(|_| model_error("model lock poisoned"))?;
        // The NFC check: the tokenizer port has no normaliser.
        let runnable: Vec<&Scene> = scenes
            .iter()
            .filter(|scene| {
                let sure = tokenizer::surely_nfc(&scene.text)
                    && scene.roster.iter().all(|n| tokenizer::surely_nfc(n));
                if !sure {
                    skipped_scenes += 1;
                }
                sure
            })
            .collect();
        let scored = if npu {
            score_npu(ctx, &mut guard, &runnable, &mut observations)?
        } else if gpu {
            score_gpu(ctx, &mut guard, &runnable, &mut observations)?
        } else {
            if !matches!(*guard, Some(Warm::Cpu(_))) {
                // Verified once per process: length and SHA-256 of both pinned assets. Warm calls
                // need no read: lib.rs checks on every invocation that both assets are granted, and
                // `authorize` would apply the 32 MiB artifact limit to the 603 MB graph.
                *guard = None; // the other path's memory first
                *guard = Some(Warm::Cpu(load(ctx)?));
            }
            let Some(Warm::Cpu(loaded)) = guard.as_mut() else {
                return Err(model_error("model not loaded"));
            };
            let mut scored = Vec::with_capacity(runnable.len());
            for scene in &runnable {
                ctx.check()?;
                scored.push(score(loaded, scene)?);
            }
            scored
        };
        for (scene, rows) in runnable.iter().zip(scored) {
            for (j, row) in rows {
                rows_of.insert(scene.spans[j].span_id.clone(), row);
            }
        }
    }
    #[cfg(debug_assertions)]
    debug_dump(&seg.chapter_id, &roster, &scenes, &rows_of);
    if skipped_scenes > 0 {
        observations.push(json!({"code":"ranker_scene_not_normalised","severity":"warning","message":format!("Abstained on {skipped_scenes} scene(s) whose text NFC normalisation might change; the tokenizer port has no NFC.")}));
    }

    // Rules first, then the model, else unknown; every candidate one of this profile's.
    let rules_of: HashMap<&str, Option<usize>> = dialogue
        .iter()
        .map(|d| (d.span_id.as_str(), d.rules))
        .collect();
    // Open for the tags: the rules named no candidate at all, on the roster or off it.
    let rules_open: HashSet<&str> = seg
        .spans
        .iter()
        .zip(&rule_decisions)
        .filter(|(s, d)| {
            d["speaker_kind"] != "candidate"
                && rules_of
                    .get(s.span_id.as_str())
                    .is_some_and(|r| r.is_none())
        })
        .map(|(s, _)| s.span_id.as_str())
        .collect();
    let (chosen, described) = tagged_answers(
        seg,
        &text_of,
        &rules_open,
        &rows_of,
        &roster,
        scoped,
        all,
        &chapter_descriptions(whole_cast, chapter_set),
        threshold,
    );
    let (mut by_model, mut unmapped) = (0, 0);
    let mut by_tag: HashMap<tags::How, usize> = HashMap::new();
    let mut storyteller = 0;
    let mut by_description = 0;
    let mut by_title = 0;
    let mut via: HashMap<&'static str, usize> = HashMap::new();
    let mut decisions = Vec::with_capacity(rule_decisions.len());
    for (s, rule) in seg.spans.iter().zip(rule_decisions) {
        let open = s.kind == "dialogue"
            && rules_of
                .get(s.span_id.as_str())
                .is_some_and(|r| r.is_none());
        if !open {
            decisions.push(mapper.decision(rule)); // narration, or the rules' candidate stands
            continue;
        }
        let model = match chosen.get(s.span_id.as_str()) {
            Some(tags::Answer::Narrator) => {
                storyteller += 1;
                decisions.push(json!({"span_id":s.span_id,"speaker_kind":"narrator","confidence":null,"alternatives":[],"evidence":[]}));
                continue;
            }
            Some(tags::Answer::Description(d)) => {
                let (decision, titled) = description_answer(
                    &s.span_id,
                    &described[*d],
                    rows_of.get(&s.span_id).map(Vec::as_slice),
                    &roster,
                    scoped,
                    all,
                );
                if titled {
                    by_title += 1;
                } else {
                    by_description += 1;
                }
                decisions.push(decision);
                continue;
            }
            Some(tags::Answer::Name(k, how)) => Some((*k, *how)),
            None => None,
        };
        decisions.push(match model.and_then(|(k, _)| candidate_for(&roster[k], scoped, all)) {
            Some((candidate, how)) => {
                by_model += 1;
                *by_tag.entry(model.unwrap().1).or_default() += 1;
                *via.entry(how).or_default() += 1;
                json!({"span_id":s.span_id,"speaker_kind":"candidate","candidate_id":candidate,"confidence":null,"alternatives":[],"evidence":[]})
            }
            None => {
                if model.is_some() {
                    unmapped += 1;
                }
                if rule["speaker_kind"] == "candidate" {
                    // The rules named someone outside the roster: training scored that line as
                    // the model's, which abstained; the rules' candidate stays as an alternative.
                    let id = rule["candidate_id"].as_str().unwrap_or_default().to_string();
                    let alternatives: Vec<Value> = mapper
                        .map(&id, rule["evidence"].get(0))
                        .map(|c| json!({"candidate_id": c, "confidence": null}))
                        .into_iter()
                        .collect();
                    json!({"span_id":s.span_id,"speaker_kind":"unknown","confidence":null,"alternatives":alternatives,"evidence":[]})
                } else {
                    mapper.decision(rule)
                }
            }
        });
    }
    if by_model > 0 {
        observations.push(json!({"code":"ranker_model_answers","severity":"info","message":format!("The model named {by_model} speaker(s) the rules left open, mapped to candidates by label {}, by the name without its title {}, by surname {}.", via.get("label").unwrap_or(&0), via.get("untitled").unwrap_or(&0), via.get("surname").unwrap_or(&0))}));
    }
    let quoted = by_tag.get(&tags::How::Quote).copied().unwrap_or(0);
    if quoted > 0 {
        observations.push(json!({"code":"ranker_quote_answers","severity":"info","message":format!("Of those, {quoted} took the speaker of another sentence of the same quote.")}));
    }
    if storyteller > 0 {
        observations.push(json!({"code":"ranker_storyteller_lines","severity":"info","message":format!("{storyteller} line(s) tagged \"I said\" in the narration are the storyteller's.")}));
    }
    if by_description > 0 {
        observations.push(json!({"code":"ranker_description_answers","severity":"info","message":format!("{by_description} line(s) tagged with a description (\"said the nurse\") went to the chapter's description candidate.")}));
    }
    if by_title > 0 {
        observations.push(json!({"code":"ranker_titled_description_answers","severity":"info","message":format!("{by_title} line(s) tagged with a description went to the chapter's name titled with it (\"said the doctor\" → \"Doctor Losberne\").")}));
    }
    if mapper.retitled > 0 {
        observations.push(json!({"code":"ranker_titled_rule_answers","severity":"info","message":format!("{} rule answer(s) moved to the titled candidate whose mention holds the rule's name (\"Mrs. Bennet\" around \"Bennet\").", mapper.retitled)}));
    }
    if unmapped > 0 {
        observations.push(json!({"code":"ranker_name_without_candidate","severity":"warning","message":format!("Abstained on {unmapped} span(s): the model's name maps to no single Cast candidate.")}));
    }
    Ok(Proposal {
        decisions,
        observations,
    })
}

#[cfg(test)]
mod description_tests {
    use super::*;
    use crate::{Candidate, CandidateEvidence, Mention, Range, Span};

    fn artifact(sha: &str) -> ArtifactRef {
        ArtifactRef {
            schema_id: "whisperbook.cast_mentions".into(),
            schema_version: 1,
            sha256: sha.into(),
            media_type: "application/json".into(),
            byte_length: 1,
        }
    }

    /// One block: a quote, then its narration.
    struct Chapter {
        text: String,
        seg: Segmentation,
        set: ArtifactRef,
        mentions: Mentions,
        cast: Candidates,
    }

    /// The chapter `“Lie still,”<narration>`, whose mention set holds the name "Mrs. Bedwin"
    /// and each of `described` as a description of this chapter (`true`) or of another one.
    fn chapter(narration: &str, described: &[(&str, bool)]) -> Chapter {
        let quote = "“Lie still,”";
        let text = format!("{quote}{narration}");
        let span = |id: &str, start, end, kind: &str| Span {
            span_id: id.into(),
            block_id: "b1".into(),
            range: Range { start, end },
            kind: kind.into(),
        };
        let seg = Segmentation {
            schema_id: "whisperbook.segmentation".into(),
            schema_version: 1,
            reading_book: artifact("reading"),
            chapter_id: "ch1".into(),
            spans: vec![
                span("d1", 0, quote.len(), "dialogue"),
                span("n1", quote.len(), text.len(), "narration"),
            ],
        };
        let (set, other) = (artifact("set-ch1"), artifact("set-ch2"));
        let mention = |id: &str, kind: &str| Mention {
            mention_id: id.into(),
            block_id: "b1".into(),
            range: Range { start: 0, end: 1 },
            text: id.into(),
            kind: kind.into(),
        };
        let mut mentions = vec![mention("m-bedwin", "name")];
        let evidence = |set: &ArtifactRef, id: &str| CandidateEvidence {
            mentions: set.clone(),
            mention_id: id.into(),
        };
        let mut candidates = vec![Candidate {
            candidate_id: "c-bedwin".into(),
            labels: vec!["Mrs. Bedwin".into()],
            evidence: vec![evidence(&set, "m-bedwin")],
            gender: None,
        }];
        for (k, (label, here)) in described.iter().enumerate() {
            let id = format!("m-desc-{k}");
            if *here {
                mentions.push(mention(&id, "description"));
            }
            candidates.push(Candidate {
                candidate_id: format!("c-{label}"),
                labels: vec![label.to_string()],
                evidence: vec![evidence(if *here { &set } else { &other }, &id)],
                gender: None,
            });
        }
        Chapter {
            text,
            seg,
            mentions: Mentions {
                schema_id: "whisperbook.cast_mentions".into(),
                schema_version: 1,
                reading_book: artifact("reading"),
                segmentation: artifact("seg"),
                chapter_id: "ch1".into(),
                mentions,
            },
            cast: Candidates {
                schema_id: "whisperbook.cast_candidates".into(),
                schema_version: 1,
                mention_sets: vec![set.clone(), other],
                base_cast: None,
                candidates,
                storyteller_gender: None,
            },
            set,
        }
    }

    /// What the ranker gives the quote when the model's row over the roster ["Mrs. Bedwin"] is
    /// `p`, then "none of them": a decision built as `attribute` builds it, or `None` when the
    /// ranker gives nothing and the rules' own decision (`unknown`) stands.
    fn decide(c: &Chapter, p: f32) -> Option<Value> {
        decide_with(c, p, &["Mrs. Bedwin"], &[("c-bedwin", "Mrs. Bedwin")])
    }

    /// As `decide`, over the roster `roster` (the model's row is `p` on its first name, the rest
    /// on "none of them") and with `names` (id, label) as the chapter's name candidates.
    fn decide_with(c: &Chapter, p: f32, roster: &[&str], names: &[(&str, &str)]) -> Option<Value> {
        let text_of: HashMap<&str, &str> = [("b1", c.text.as_str())].into();
        let open: HashSet<&str> = ["d1"].into();
        let mut row = vec![0.0; roster.len() + 1];
        row[0] = p;
        row[roster.len()] = 1.0 - p;
        let rows: HashMap<String, Vec<f32>> = [("d1".to_string(), row)].into();
        let roster: Vec<String> = roster.iter().map(|n| n.to_string()).collect();
        let names = crate::Candidates {
            candidates: names
                .iter()
                .map(|(id, label)| Candidate {
                    candidate_id: id.to_string(),
                    labels: vec![label.to_string()],
                    evidence: vec![],
                    gender: None,
                })
                .collect(),
            ..c.cast.clone()
        };
        let descriptions = chapter_descriptions(&c.cast, Some((&c.set, &c.mentions)));
        let (chosen, described) = tagged_answers(
            &c.seg,
            &text_of,
            &open,
            &rows,
            &roster,
            &names,
            &names,
            &descriptions,
            THRESHOLD,
        );
        match chosen.get("d1")? {
            tags::Answer::Description(d) => Some(
                description_answer(
                    "d1",
                    &described[*d],
                    rows.get("d1").map(Vec::as_slice),
                    &roster,
                    &names,
                    &names,
                )
                .0,
            ),
            tags::Answer::Name(k, _) => candidate_for(&roster[*k], &names, &names).map(|(id, _)| {
                json!({"span_id":"d1","speaker_kind":"candidate","candidate_id":id,"confidence":null,"alternatives":[],"evidence":[]})
            }),
            tags::Answer::Narrator => Some(json!({"speaker_kind":"narrator"})),
        }
    }

    #[test]
    fn description_tag_never_overrides_a_sure_model() {
        let c = chapter(" said the old lady.", &[("old lady", true)]);
        assert_eq!(decide(&c, 0.99).unwrap()["candidate_id"], "c-bedwin");
    }

    #[test]
    fn description_tag_answers_open_line() {
        let c = chapter(" said the nurse.", &[("nurse", true)]);
        let at = c.text.rfind("nurse").unwrap();
        assert_eq!(
            decide(&c, 0.60),
            Some(
                json!({"span_id":"d1","speaker_kind":"candidate","candidate_id":"c-nurse",
                "confidence":null,
                "alternatives":[{"candidate_id":"c-bedwin","confidence":f64::from(0.6f32)}],
                "evidence":[{"block_id":"b1","range":{"start":at,"end":at + "nurse".len()}}]})
            )
        );
    }

    #[test]
    fn description_tag_without_candidate() {
        // A `nurse` candidate of another chapter is not this chapter's.
        let c = chapter(" said the nurse.", &[("doctor", true), ("nurse", false)]);
        assert_eq!(decide(&c, 0.60), None);
    }

    #[test]
    fn description_keys_ignore_pdf_whitespace() {
        let c = chapter(" said the old  woman.", &[("old woman", true)]);
        assert_eq!(decide(&c, 0.60).unwrap()["candidate_id"], "c-old woman");
        let c = chapter(" said the old woman.", &[("old  woman", true)]);
        assert_eq!(decide(&c, 0.60).unwrap()["candidate_id"], "c-old  woman");
    }

    const BEDWIN: (&str, &str) = ("c-bedwin", "Mrs. Bedwin");

    #[test]
    fn description_line_carries_the_models_name() {
        let c = chapter(" said the nurse.", &[("nurse", true)]);
        let d = decide_with(&c, 0.75, &["Mrs. Bedwin"], &[BEDWIN]).unwrap();
        assert_eq!(d["candidate_id"], "c-nurse");
        assert_eq!(d["confidence"], Value::Null);
        assert_eq!(
            d["alternatives"],
            json!([{"candidate_id":"c-bedwin","confidence":0.75}])
        );
    }

    #[test]
    fn description_line_without_a_mapped_name_has_no_alternative() {
        let c = chapter(" said the nurse.", &[("nurse", true)]);
        let d = decide_with(&c, 0.75, &["Nobody"], &[BEDWIN]).unwrap();
        assert_eq!(d["candidate_id"], "c-nurse");
        assert_eq!(d["alternatives"], json!([]));
    }

    #[test]
    fn title_rule_gives_the_line_to_doctor_losberne() {
        let c = chapter(" said the doctor.", &[("doctor", true)]);
        let at = c.text.rfind("doctor").unwrap();
        let d = decide_with(
            &c,
            0.75,
            &["Mrs. Bedwin"],
            &[("c-losberne", "Doctor Losberne"), BEDWIN],
        )
        .unwrap();
        assert_eq!(d["candidate_id"], "c-losberne");
        assert_eq!(d["confidence"], Value::Null);
        assert_eq!(d["alternatives"], json!([]));
        assert_eq!(
            d["evidence"],
            json!([{"block_id":"b1","range":{"start":at,"end":at + "doctor".len()}}])
        );
    }

    #[test]
    fn title_rule_needs_one_titled_name() {
        let c = chapter(" said the doctor.", &[("doctor", true)]);
        let d = decide_with(
            &c,
            0.75,
            &["Mrs. Bedwin"],
            &[
                ("c-losberne", "Doctor Losberne"),
                ("c-grimwig", "Doctor Grimwig"),
                BEDWIN,
            ],
        )
        .unwrap();
        assert_eq!(d["candidate_id"], "c-doctor");
        assert_eq!(
            d["alternatives"],
            json!([{"candidate_id":"c-bedwin","confidence":0.75}])
        );
    }

    #[test]
    fn title_rule_takes_only_professional_and_rank_titles() {
        // "the lady" with the chapter's only "Lady Moire": a noble style, not a profession, so
        // the line stays on the description candidate and keeps its alternative.
        let c = chapter(" said the lady.", &[("lady", true)]);
        let d = decide_with(
            &c,
            0.75,
            &["Mrs. Bedwin"],
            &[("c-moire", "Lady Moire"), BEDWIN],
        )
        .unwrap();
        assert_eq!(d["candidate_id"], "c-lady");
        assert_eq!(
            d["alternatives"],
            json!([{"candidate_id":"c-bedwin","confidence":0.75}])
        );
        // Every listed title a description can end on moves, any case. (The others, "captain"
        // among them, are no description noun today: the tagger never gives them a candidate.)
        let nouns: Vec<&str> = TITLES
            .iter()
            .copied()
            .filter(|t| crate::descriptions::ROLE_NOUNS.contains(t))
            .collect();
        assert!(nouns.len() >= 5, "{nouns:?}");
        for title in nouns {
            let c = chapter(&format!(" said the {title}."), &[(title, true)]);
            let name = format!("{} Moire", title.to_uppercase());
            let d = decide_with(&c, 0.75, &["Mrs. Bedwin"], &[("c-moire", &name), BEDWIN]).unwrap();
            assert_eq!(d["candidate_id"], "c-moire", "{title}");
        }
        // A title not listed does not.
        for title in ["lady", "gentleman", "king", "mistress", "countess", "duke"] {
            let c = chapter(&format!(" said the {title}."), &[(title, true)]);
            let name = format!("{title} Moire");
            let d = decide_with(&c, 0.75, &["Mrs. Bedwin"], &[("c-moire", &name), BEDWIN])
                .unwrap_or_else(|| panic!("{title}: no decision"));
            assert_ne!(d["candidate_id"], "c-moire", "{title}");
        }
    }

    #[test]
    fn title_rule_ignores_one_word_labels() {
        let c = chapter(" said the doctor.", &[("doctor", true)]);
        let d = decide_with(&c, 0.75, &["Mrs. Bedwin"], &[("c-dr", "Doctor"), BEDWIN]).unwrap();
        assert_eq!(d["candidate_id"], "c-doctor");
    }

    #[test]
    fn title_rule_never_overrides_a_sure_model() {
        let c = chapter(" said the doctor.", &[("doctor", true)]);
        let d = decide_with(
            &c,
            0.99,
            &["Mrs. Bedwin"],
            &[("c-losberne", "Doctor Losberne"), BEDWIN],
        )
        .unwrap();
        assert_eq!(d["candidate_id"], "c-bedwin");
    }
}
