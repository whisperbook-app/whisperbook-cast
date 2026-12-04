//! `en-speaker-ranker-v2`: the English speaker ranker of `whisperbook-speaker-model` (run v3,
//! Ettin 150M fine-tuned on PDNC), operating natively on Contracts v2.0 `ChapterSlice`s.
//!
//! Three execution paths share identical scene construction, tokenization (full NFC with exact
//! original-byte offset mapping), and post-processing:
//! - `en-speaker-ranker-v2` (CPU fp32 ONNX, threshold 0.977, MIT/Apache-2.0 permissive baseline)
//! - `en-speaker-ranker-v2-htp` (Hexagon v73 HTP W8A16 QNN context binaries, feature `htp`, 0.974)
//! - `en-speaker-ranker-v2-gpu` (Adreno fp16 QNN DLC, feature `gpu`, 0.977)
//!
//! Key v2 upgrades:
//! - Native `ChapterSlice` v2 execution using `context` slices for cross-chapter mid-sentence
//!   capitalization filtering and previous-chapter roster continuity (zero `reading_book`/`raw_book`).
//! - Process-local caching of the stripped default-reconcile view keyed by `cast_candidates` SHA-256
//!   to eliminate `O(C^2)` per-chapter re-reconciliation.
//! - Explicit rule attributions outside the 40-slot roster are preserved when the model abstains.
//! - Calibrated top-K runner-up `alternatives`, nearest-mention `evidence`, and `gender_hint`
//!   on unresolved `unknown` decisions.
//! - Cooperative `runtime_hints.num_threads` support in ONNX Runtime CPU sessions.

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

use crate::rules::SliceIndex;
use crate::{
    Alternative, ArtifactRef, Candidates, ChapterSlice, Decision, Error, ExecutionContext,
    ExecutionProfile, Gender, GenderHint, Mentions, Range, Segmentation, SpeakerKind,
    SupportingSpan, ARTIFACT_SCHEMA_VERSION,
};
use scenes::{DialogueSpan, Scene};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

pub const PROFILE: &str = "en-speaker-ranker-v2";
/// `whisperbook-speaker-model` `runs/v3/onnx/ranker-fp32.onnx`.
pub const MODEL_SHA: &str = "2168a69e5267283c0bea760a79fad98686d74f07542eb4719d4348dbd6062b04";
pub const MODEL_BYTES: u64 = 603_161_133;
/// `jhu-clsp/ettin-encoder-150m` `tokenizer.json`.
pub const TOKENIZER_SHA: &str = "9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1";
pub const TOKENIZER_BYTES: u64 = 2_132_967;
/// CPU threshold calibrated on *The Age of Innocence* at 95% open-line precision.
pub const THRESHOLD: f64 = 0.977;
pub const MAX_TOKENS: usize = 2048;
pub const THREADS: usize = 4;
pub const LANGUAGES: [&str; 3] = ["en", "en-US", "en-GB"];

pub fn model_refs() -> Vec<ArtifactRef> {
    vec![
        ArtifactRef {
            schema_id: "whisperbook.model_asset".into(),
            schema_version: ARTIFACT_SCHEMA_VERSION,
            sha256: MODEL_SHA.into(),
            media_type: "application/vnd.onnx".into(),
            byte_length: MODEL_BYTES,
        },
        ArtifactRef {
            schema_id: "whisperbook.model_asset".into(),
            schema_version: ARTIFACT_SCHEMA_VERSION,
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
    if !is_profile(&p.profile_id) || p.model_assets != assets || !p.semantic_settings.is_empty() {
        return Err(Error::new(
            "unsupported",
            format!(
                "{} requires its exact pinned model assets, in order, and empty semantic_settings",
                p.profile_id
            ),
        ));
    }
    Ok(())
}

fn model_error(e: impl std::fmt::Display) -> Error {
    Error::new("model_inference", e.to_string())
}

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
    threads: usize,
}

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

/// CPU session options shared with `crate::probe`: all graph optimizations, `threads` intra-op
/// threads, one inter-op thread, and `PreferCPU` to avoid unintended CoreML/NPU fallback.
pub(crate) fn cpu_session_builder(
    threads: usize,
) -> Result<ort::session::builder::SessionBuilder, Error> {
    let threads = threads.clamp(1, 32);
    ort::session::Session::builder()
        .map_err(model_error)?
        .with_auto_device(ort::session::builder::AutoDevicePolicy::PreferCPU)
        .map_err(model_error)?
        .with_optimization_level(ort::session::builder::GraphOptimizationLevel::All)
        .map_err(model_error)?
        .with_intra_threads(threads)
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
    let threads = ctx.num_threads();
    let session = cpu_session_builder(threads)?
        .commit_from_file(&graph)
        .map_err(model_error)?;
    Ok(Loaded {
        session,
        tokenizer,
        threads,
    })
}

/// Per kept span index, the softmax over its row: one probability per kept roster name,
/// followed by "none of them".
pub(crate) type Answers = HashMap<usize, Vec<f32>>;

pub(crate) fn softmax(row: &[f32]) -> Vec<f32> {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = row.iter().map(|&x| (x - max).exp()).collect();
    let sum: f32 = exp.iter().sum();
    exp.into_iter().map(|e| e / sum).collect()
}

fn best_name(probs: &[f32]) -> (usize, f64) {
    let mut best = 0;
    for k in 1..probs.len().saturating_sub(1) {
        if probs[k] > probs[best] {
            best = k;
        }
    }
    (best, f64::from(probs[best]))
}

/// Top-K candidate alternatives from a softmax row (excluding `"none"` and an optional `skip_id`),
/// deduplicated by `candidate_id` in descending probability order.
fn top_alternatives(
    row: Option<&[f32]>,
    roster: &[String],
    scoped: &Candidates,
    all: &Candidates,
    skip_id: Option<&str>,
    limit: usize,
) -> Vec<Alternative> {
    let Some(row) = row else {
        return vec![];
    };
    let n = row.len().saturating_sub(1).min(roster.len());
    if n == 0 {
        return vec![];
    }
    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then_with(|| a.cmp(&b)));
    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    if let Some(skip) = skip_id {
        seen.insert(skip.to_string());
    }
    for k in indices {
        if out.len() >= limit {
            break;
        }
        let prob = f64::from(row[k]);
        if !prob.is_finite() || prob < 0.01 {
            break;
        }
        if let Some((cid, _)) = candidate_for(&roster[k], scoped, all) {
            if seen.insert(cid.clone()) {
                out.push(Alternative {
                    candidate_id: cid,
                    confidence: Some(prob.clamp(0.0, 1.0)),
                });
            }
        }
    }
    out
}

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
    pub decisions: Vec<Decision>,
    pub observations: Vec<Value>,
}

/// Process-local cache of mid-sentence capitalized vocabulary keyed by target + context slice SHAs.
static MID: Mutex<Option<(String, Arc<HashSet<String>>)>> = Mutex::new(None);

fn mid_sentence(
    slice_ref: &ArtifactRef,
    slice: &ChapterSlice,
    context_slices: &[(ArtifactRef, ChapterSlice)],
) -> Result<Arc<HashSet<String>>, Error> {
    let mut key_parts = vec![slice_ref.sha256.as_str()];
    for (r, _) in context_slices {
        key_parts.push(r.sha256.as_str());
    }
    let cache_key = crate::store::digest(key_parts.join(":").as_bytes());
    if let Some((sha, mid)) = MID
        .lock()
        .map_err(|_| model_error("lock poisoned"))?
        .as_ref()
    {
        if *sha == cache_key {
            return Ok(mid.clone());
        }
    }
    let mut combined = String::new();
    for (_, ctx_slice) in context_slices {
        for b in &ctx_slice.blocks {
            combined.push_str(&b.text);
            combined.push('\n');
        }
    }
    for b in &slice.blocks {
        combined.push_str(&b.text);
        combined.push('\n');
    }
    let mid = Arc::new(scenes::mid_sentence(&combined));
    *MID.lock().map_err(|_| model_error("lock poisoned"))? = Some((cache_key, mid.clone()));
    Ok(mid)
}

/// Cached default-reconcile view (titles stripped) keyed by `cast_candidates` SHA-256,
/// avoiding `O(C^2)` whole-book re-reconciliation across chapters.
type MentionMap = HashMap<ArtifactRef, Arc<Mentions>>;
type DefaultView = (String, Arc<MentionMap>, Arc<Candidates>);
type TaggedOutcome<'a> = (
    HashMap<&'a str, tags::Answer>,
    Vec<Described>,
    HashMap<&'a str, Option<GenderHint>>,
);
static DEFAULT_VIEW: Mutex<Option<DefaultView>> = Mutex::new(None);

fn cached_default_view(
    cast_ref: &ArtifactRef,
    all: &Candidates,
    sets: &MentionMap,
) -> Result<(Arc<MentionMap>, Arc<Candidates>), Error> {
    if let Some((sha, cached_sets, cached_all)) = DEFAULT_VIEW
        .lock()
        .map_err(|_| model_error("lock poisoned"))?
        .as_ref()
    {
        if *sha == cast_ref.sha256 {
            return Ok((cached_sets.clone(), cached_all.clone()));
        }
    }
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
    let sets_arc = Arc::new(default_sets);
    let all_arc = Arc::new(default_all);
    *DEFAULT_VIEW
        .lock()
        .map_err(|_| model_error("lock poisoned"))? =
        Some((cast_ref.sha256.clone(), sets_arc.clone(), all_arc.clone()));
    Ok((sets_arc, all_arc))
}

/// A chapter slice's own names (`scenes::chapter_names`) from its mention set (if present) and text.
fn slice_own_names(
    slice: &ChapterSlice,
    slice_ref: &ArtifactRef,
    sets: &HashMap<ArtifactRef, Arc<Mentions>>,
    candidate_of: &HashMap<(String, String), usize>,
    candidates: &Candidates,
    mid: &HashSet<String>,
) -> scenes::Counter {
    let text = slice
        .blocks
        .iter()
        .map(|b| b.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    let set = candidates
        .mention_sets
        .iter()
        .filter_map(|r| sets.get(r).map(|m| (r, m)))
        .find(|(_, m)| m.chapter_slice == *slice_ref && m.chapter_id == slice.chapter_id);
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

struct Described {
    candidate_id: String,
    label: String,
    block_id: String,
    range: Range,
}

fn described_decision(span_id: &str, d: &Described, alternatives: Vec<Alternative>) -> Decision {
    Decision::candidate(
        span_id.to_string(),
        d.candidate_id.clone(),
        None,
        alternatives,
        vec![SupportingSpan {
            block_id: d.block_id.clone(),
            range: d.range.clone(),
        }],
    )
}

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

fn description_answer(
    span_id: &str,
    d: &Described,
    row: Option<&[f32]>,
    roster: &[String],
    scoped: &Candidates,
    all: &Candidates,
) -> (Decision, bool) {
    if let Some(id) = titled_name(&d.label, scoped) {
        let titled = Described {
            candidate_id: id,
            label: d.label.clone(),
            block_id: d.block_id.clone(),
            range: d.range.clone(),
        };
        return (described_decision(span_id, &titled, vec![]), true);
    }
    let alternative = row
        .filter(|r| r.len() > 1 && r.len() - 1 <= roster.len())
        .and_then(|r| {
            let (k, p) = best_name(r);
            candidate_for(&roster[k], scoped, all).map(|(id, _)| Alternative {
                candidate_id: id,
                confidence: Some(p.clamp(0.0, 1.0)),
            })
        })
        .into_iter()
        .collect();
    (described_decision(span_id, d, alternative), false)
}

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
) -> TaggedOutcome<'a> {
    let gender_of: HashMap<&str, Gender> = all
        .candidates
        .iter()
        .map(|c| (c.candidate_id.as_str(), c.gender))
        .collect();
    let genders: Vec<Option<Gender>> = roster
        .iter()
        .map(|n| {
            candidate_for(n, scoped, all)
                .and_then(|(c, _)| gender_of.get(c.as_str()).copied())
                .filter(|g| *g != Gender::Unknown)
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
    let mut gender_hints: HashMap<&'a str, Option<GenderHint>> = HashMap::new();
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
        let tag = tags::tag(preceding, following);
        let hint = match tag {
            Some(tags::Tag::Female) => Some(GenderHint::Female),
            Some(tags::Tag::Male) => Some(GenderHint::Male),
            _ => crate::rules::pronoun_gender_hint(preceding, following),
        };
        let description = tags::description_tag(preceding, following)
            .and_then(|key| descriptions.get(&crate::descriptions::normal(&key)))
            .and_then(|(id, label)| {
                let (is_after, r) = tags::description_subject(preceding, following)?;
                let n = if is_after { after? } else { before? };
                described.push(Described {
                    candidate_id: id.clone(),
                    label: label.clone(),
                    block_id: n.block_id.clone(),
                    range: Range {
                        start: n.range.start + r.start,
                        end: n.range.start + r.end,
                    },
                });
                Some(described.len() - 1)
            });
        let run = &spans[start..=i];
        for s in run {
            gender_hints.insert(s.span_id.as_str(), hint);
        }
        runs.push(tags::RunInput {
            tag,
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
    (out, described, gender_hints)
}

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

/// Nearest mention span of `candidate_id` in the analysed chapter slice to `target_span`.
fn nearest_mention_evidence(
    candidate_id: &str,
    target_span: &crate::Span,
    block_index: &HashMap<&str, usize>,
    mentions_by_candidate: &HashMap<&str, Vec<(usize, SupportingSpan)>>,
) -> Vec<SupportingSpan> {
    let Some(list) = mentions_by_candidate.get(candidate_id) else {
        return vec![];
    };
    let Some(&target_block) = block_index.get(target_span.block_id.as_str()) else {
        return vec![];
    };
    list.iter()
        .min_by_key(|(bidx, sp)| {
            let block_dist = bidx.abs_diff(target_block);
            let byte_dist = if *bidx == target_block {
                sp.range.start.abs_diff(target_span.range.start)
            } else {
                sp.range.start
            };
            (block_dist, byte_dist)
        })
        .map(|(_, sp)| vec![sp.clone()])
        .unwrap_or_default()
}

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
    fn map(&mut self, default_id: &str, evidence: Option<&SupportingSpan>) -> Option<String> {
        let labels = self
            .default_labels
            .get(default_id)
            .cloned()
            .unwrap_or_default();
        let covered = evidence.and_then(|e| {
            let (r, set) = self.chapter_set?;
            let m = titles::names(set, &e.block_id, e.range.start, e.range.end, &labels)?;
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

    fn decision(&mut self, mut d: Decision) -> Decision {
        match d.speaker_kind {
            SpeakerKind::Candidate => {
                let id = d.candidate_id.clone().unwrap_or_default();
                match self.map(&id, d.evidence.first()) {
                    Some(actual) => {
                        d.candidate_id = Some(actual);
                        d.gender_hint = None;
                    }
                    None => {
                        d.speaker_kind = SpeakerKind::Unknown;
                        d.candidate_id = None;
                    }
                }
                d
            }
            SpeakerKind::Unknown => {
                let mut out: Vec<Alternative> = Vec::new();
                let mut seen: HashSet<String> = HashSet::new();
                for (k, a) in d.alternatives.iter().enumerate() {
                    if let Some(actual) = self.map(&a.candidate_id, d.evidence.get(k)) {
                        if seen.insert(actual.clone()) {
                            out.push(Alternative {
                                candidate_id: actual,
                                confidence: a.confidence,
                            });
                        }
                    }
                }
                d.alternatives = out;
                d.candidate_id = None;
                d
            }
            SpeakerKind::Narrator => {
                d.candidate_id = None;
                d.gender_hint = None;
                d
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attribute(
    ctx: &ExecutionContext,
    slice: &ChapterSlice,
    index: &SliceIndex,
    slice_ref: &ArtifactRef,
    context_slices: &[(ArtifactRef, ChapterSlice)],
    seg: &Segmentation,
    cast_ref: &ArtifactRef,
    all: &Candidates,
    scoped: &Candidates,
    whole_cast: &Candidates,
    sets: &HashMap<ArtifactRef, Arc<Mentions>>,
    profile_id: &str,
) -> Result<Proposal, Error> {
    if !LANGUAGES
        .iter()
        .any(|l| l.eq_ignore_ascii_case(&slice.language))
    {
        return Err(Error::new(
            "unsupported",
            format!("{profile_id} reads English chapter slices only"),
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

    let (default_sets, default_all) = cached_default_view(cast_ref, all, sets)?;
    let default_scoped =
        crate::chapter_candidates(&default_all, &default_sets, slice_ref, &seg.chapter_id);
    let rule_decisions = crate::rules::attribute_indexed(slice, index, seg, &default_scoped)?;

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
        .find(|(_, m)| m.chapter_slice == *slice_ref && m.chapter_id == seg.chapter_id);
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

    let mid = mid_sentence(slice_ref, slice, context_slices)?;
    let mut candidate_of = HashMap::new();
    for (c, cand) in default_all.candidates.iter().enumerate() {
        for ev in &cand.evidence {
            candidate_of.insert((ev.mentions.sha256.clone(), ev.mention_id.clone()), c);
        }
    }
    let own = slice_own_names(
        slice,
        slice_ref,
        &default_sets,
        &candidate_of,
        &default_all,
        &mid,
    );
    let mut prev_counter = scenes::Counter::default();
    for (ctx_ref, ctx_slice) in context_slices {
        let c = slice_own_names(
            ctx_slice,
            ctx_ref,
            &default_sets,
            &candidate_of,
            &default_all,
            &mid,
        );
        for (name, count) in c.items() {
            prev_counter.add(&name, count);
        }
    }
    let previous = prev_counter.most_common();
    let roster = scenes::roster(&own, &previous);
    let mut index_of = HashMap::new();
    for (i, n) in roster.iter().enumerate() {
        index_of.insert(scenes::norm_name(n), i);
    }
    let labels_of: HashMap<&str, &[String]> = default_all
        .candidates
        .iter()
        .map(|c| (c.candidate_id.as_str(), c.labels.as_slice()))
        .collect();

    let block_index: HashMap<&str, usize> = slice
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.block_id.as_str(), i))
        .collect();
    let text_of: HashMap<&str, &str> = slice
        .blocks
        .iter()
        .map(|b| (b.block_id.as_str(), b.text.as_str()))
        .collect();
    let block_texts: Vec<&str> = slice.blocks.iter().map(|b| b.text.as_str()).collect();
    let decision_at: HashMap<&str, usize> = seg
        .spans
        .iter()
        .enumerate()
        .map(|(i, s)| (s.span_id.as_str(), i))
        .collect();

    // Index this chapter's mentions per candidate for nearest-mention evidence lookup.
    let mut mentions_by_candidate: HashMap<&str, Vec<(usize, SupportingSpan)>> = HashMap::new();
    if let Some((set_ref, set)) = chapter_set {
        let by_id: HashMap<&str, &crate::Mention> = set
            .mentions
            .iter()
            .map(|m| (m.mention_id.as_str(), m))
            .collect();
        for cand in &all.candidates {
            for ev in &cand.evidence {
                if ev.mentions == *set_ref {
                    if let Some(m) = by_id.get(ev.mention_id.as_str()) {
                        if let Some(&bidx) = block_index.get(m.block_id.as_str()) {
                            mentions_by_candidate
                                .entry(cand.candidate_id.as_str())
                                .or_default()
                                .push((
                                    bidx,
                                    SupportingSpan {
                                        block_id: m.block_id.clone(),
                                        range: m.range.clone(),
                                    },
                                ));
                        }
                    }
                }
            }
        }
    }

    let mut dialogue = Vec::new();
    for s in seg.spans.iter().filter(|s| s.kind == "dialogue") {
        let Some(&block) = block_index.get(s.block_id.as_str()) else {
            continue;
        };
        let rule = decision_at
            .get(s.span_id.as_str())
            .and_then(|&i| rule_decisions.get(i));
        let rule_labels: &[String] = match rule {
            Some(d) if d.speaker_kind == SpeakerKind::Candidate => d
                .candidate_id
                .as_deref()
                .and_then(|id| labels_of.get(id).copied())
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

    // Run model for spans the rules left open. Full Unicode NFC is now built into tokenizer.rs,
    // so no scenes are skipped!
    let mut rows_of: HashMap<String, Vec<f32>> = HashMap::new();
    if !roster.is_empty()
        && scenes
            .iter()
            .any(|s| s.spans.iter().any(|r| r.rules.is_none()))
    {
        let mut guard = MODEL
            .lock()
            .map_err(|_| model_error("model lock poisoned"))?;
        let runnable: Vec<&Scene> = scenes.iter().collect();
        let scored = if npu {
            score_npu(ctx, &mut guard, &runnable, &mut observations)?
        } else if gpu {
            score_gpu(ctx, &mut guard, &runnable, &mut observations)?
        } else {
            let needs_reload = match &*guard {
                Some(Warm::Cpu(loaded)) => loaded.threads != ctx.num_threads(),
                _ => true,
            };
            if needs_reload {
                *guard = None;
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

    let rules_of: HashMap<&str, Option<usize>> = dialogue
        .iter()
        .map(|d| (d.span_id.as_str(), d.rules))
        .collect();
    let rules_open: HashSet<&str> = seg
        .spans
        .iter()
        .zip(&rule_decisions)
        .filter(|(s, d)| {
            d.speaker_kind != SpeakerKind::Candidate
                && rules_of
                    .get(s.span_id.as_str())
                    .is_some_and(|r| r.is_none())
        })
        .map(|(s, _)| s.span_id.as_str())
        .collect();
    let (chosen, described, gender_hints) = tagged_answers(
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
            decisions.push(mapper.decision(rule));
            continue;
        }
        let row = rows_of.get(&s.span_id).map(Vec::as_slice);
        let model = match chosen.get(s.span_id.as_str()) {
            Some(tags::Answer::Narrator) => {
                storyteller += 1;
                decisions.push(Decision::narrator(s.span_id.clone()));
                continue;
            }
            Some(tags::Answer::Description(d)) => {
                let (decision, titled) =
                    description_answer(&s.span_id, &described[*d], row, &roster, scoped, all);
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
        decisions.push(
            match model.and_then(|(k, how)| {
                candidate_for(&roster[k], scoped, all).map(|(cid, via_how)| (k, how, cid, via_how))
            }) {
                Some((k, how, candidate, via_how)) => {
                    by_model += 1;
                    *by_tag.entry(how).or_default() += 1;
                    *via.entry(via_how).or_default() += 1;
                    let confidence = if how == tags::How::Model {
                        row.and_then(|r| r.get(k).copied())
                            .map(|p| f64::from(p).clamp(0.0, 1.0))
                    } else {
                        None
                    };
                    let alternatives =
                        top_alternatives(row, &roster, scoped, all, Some(&candidate), 3);
                    let evidence = nearest_mention_evidence(
                        &candidate,
                        s,
                        &block_index,
                        &mentions_by_candidate,
                    );
                    Decision::candidate(
                        s.span_id.clone(),
                        candidate,
                        confidence,
                        alternatives,
                        evidence,
                    )
                }
                None => {
                    if model.is_some() {
                        unmapped += 1;
                    }
                    // v2 fix: never discard an explicit rule attribution outside the 40-slot
                    // roster when the model abstains!
                    if rule.speaker_kind == SpeakerKind::Candidate {
                        mapper.decision(rule)
                    } else {
                        let mut mapped = mapper.decision(rule);
                        let mut alts = top_alternatives(row, &roster, scoped, all, None, 3);
                        let mut seen: HashSet<String> =
                            alts.iter().map(|a| a.candidate_id.clone()).collect();
                        for existing in mapped.alternatives {
                            if seen.insert(existing.candidate_id.clone()) {
                                alts.push(existing);
                            }
                        }
                        mapped.alternatives = alts;
                        if mapped.gender_hint.is_none() {
                            mapped.gender_hint =
                                gender_hints.get(s.span_id.as_str()).copied().flatten();
                        }
                        mapped
                    }
                }
            },
        );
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
        observations.push(json!({"code":"ranker_titled_description_answers","severity":"info","message":format!("{by_title} line(s) tagged with a description went to the chapter's name titled with it (\"said the doctor\" -> \"Doctor Losberne\").")}));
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
    use crate::{Candidate, Mention, MentionEvidence, Span};

    fn artifact(sha: &str) -> ArtifactRef {
        ArtifactRef {
            schema_id: "whisperbook.mentions".into(),
            schema_version: ARTIFACT_SCHEMA_VERSION,
            sha256: sha.into(),
            media_type: "application/json".into(),
            byte_length: 1,
        }
    }

    struct Chapter {
        text: String,
        seg: Segmentation,
        set: ArtifactRef,
        mentions: Mentions,
        cast: Candidates,
    }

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
            schema_version: ARTIFACT_SCHEMA_VERSION,
            chapter_slice: artifact("slice"),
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
        let evidence = |set: &ArtifactRef, id: &str| MentionEvidence {
            mentions: set.clone(),
            mention_id: id.into(),
        };
        let mut candidates = vec![Candidate {
            candidate_id: "c-bedwin".into(),
            labels: vec!["Mrs. Bedwin".into()],
            evidence: vec![evidence(&set, "m-bedwin")],
            gender: Gender::Female,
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
                gender: Gender::Unknown,
            });
        }
        Chapter {
            text,
            seg,
            mentions: Mentions {
                schema_id: "whisperbook.mentions".into(),
                schema_version: ARTIFACT_SCHEMA_VERSION,
                chapter_slice: artifact("slice"),
                segmentation: artifact("seg"),
                chapter_id: "ch1".into(),
                mentions,
            },
            cast: Candidates {
                schema_id: "whisperbook.cast_candidates".into(),
                schema_version: ARTIFACT_SCHEMA_VERSION,
                mention_sets: vec![set.clone(), other],
                base_cast: None,
                candidates,
                storyteller_gender: Gender::Unknown,
            },
            set,
        }
    }

    fn decide(c: &Chapter, p: f32) -> Option<Decision> {
        decide_with(c, p, &["Mrs. Bedwin"], &[("c-bedwin", "Mrs. Bedwin")])
    }

    fn decide_with(
        c: &Chapter,
        p: f32,
        roster: &[&str],
        names: &[(&str, &str)],
    ) -> Option<Decision> {
        let text_of: HashMap<&str, &str> = [("b1", c.text.as_str())].into();
        let open: HashSet<&str> = ["d1"].into();
        let mut row = vec![0.0; roster.len() + 1];
        row[0] = p;
        row[roster.len()] = 1.0 - p;
        let rows: HashMap<String, Vec<f32>> = [("d1".to_string(), row)].into();
        let roster: Vec<String> = roster.iter().map(|n| n.to_string()).collect();
        let names = Candidates {
            candidates: names
                .iter()
                .map(|(id, label)| Candidate {
                    candidate_id: id.to_string(),
                    labels: vec![label.to_string()],
                    evidence: vec![],
                    gender: Gender::Unknown,
                })
                .collect(),
            ..c.cast.clone()
        };
        let descriptions = chapter_descriptions(&c.cast, Some((&c.set, &c.mentions)));
        let (chosen, described, _) = tagged_answers(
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
            tags::Answer::Name(k, _) => candidate_for(&roster[*k], &names, &names)
                .map(|(id, _)| Decision::candidate("d1".into(), id, None, vec![], vec![])),
            tags::Answer::Narrator => Some(Decision::narrator("d1".into())),
        }
    }

    #[test]
    fn description_tag_never_overrides_a_sure_model() {
        let c = chapter(" said the old lady.", &[("old lady", true)]);
        assert_eq!(
            decide(&c, 0.99).unwrap().candidate_id.as_deref(),
            Some("c-bedwin")
        );
    }

    #[test]
    fn description_tag_answers_open_line() {
        let c = chapter(" said the nurse.", &[("nurse", true)]);
        let at = c.text.rfind("nurse").unwrap();
        let d = decide(&c, 0.60).unwrap();
        assert_eq!(d.candidate_id.as_deref(), Some("c-nurse"));
        assert_eq!(d.confidence, None);
        assert_eq!(d.alternatives.len(), 1);
        assert_eq!(d.alternatives[0].candidate_id, "c-bedwin");
        assert_eq!(
            d.evidence[0].range,
            Range {
                start: at,
                end: at + "nurse".len()
            }
        );
    }

    #[test]
    fn description_tag_without_candidate() {
        let c = chapter(" said the nurse.", &[("doctor", true), ("nurse", false)]);
        assert!(decide(&c, 0.60).is_none());
    }

    #[test]
    fn title_rule_gives_the_line_to_doctor_losberne() {
        let c = chapter(" said the doctor.", &[("doctor", true)]);
        let d = decide_with(
            &c,
            0.75,
            &["Mrs. Bedwin"],
            &[
                ("c-losberne", "Doctor Losberne"),
                ("c-bedwin", "Mrs. Bedwin"),
            ],
        )
        .unwrap();
        assert_eq!(d.candidate_id.as_deref(), Some("c-losberne"));
        assert!(d.alternatives.is_empty());
    }
}
