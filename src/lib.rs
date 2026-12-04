//! Standalone EN/FR cast proposals with explicit rules and pinned offline neural attribution.
mod descriptions;
mod ffi;
mod gender;
pub use gender::Gender;
mod inputs;
use inputs::{InputSession, ValidatedReading};
mod neural;
mod probe;
mod ranker;
pub use neural::{
    model_ref as neural_model_ref, unload_model as unload_neural_model, NeuralEngine,
};
mod rules;
mod store;
/// The GPU path's bridge to QNN (feature `gpu`), public for `examples/gpu_probe.rs`.
#[cfg(feature = "gpu")]
#[doc(hidden)]
pub use ranker::adreno as ranker_adreno;
/// The NPU path's bridge to QNN (feature `htp`), public for `examples/htp_replay.rs`.
#[cfg(feature = "htp")]
#[doc(hidden)]
pub use ranker::htp as ranker_htp;
pub use ranker::{model_refs as ranker_model_refs, unload_model as unload_ranker_model};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
pub use store::ExecutionContext;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(deny_unknown_fields)]
pub struct ArtifactRef {
    pub schema_id: String,
    pub schema_version: u32,
    pub sha256: String,
    pub media_type: String,
    pub byte_length: u64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionProfile {
    pub profile_id: String,
    pub adapter_id: String,
    pub adapter_version: String,
    pub model_assets: Vec<ArtifactRef>,
    pub settings: serde_json::Map<String, Value>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub operation_id: String,
    pub operation_version: u32,
    pub payload: Value,
    pub input_artifacts: Vec<ArtifactRef>,
    pub required_features: Vec<String>,
    pub execution_profile: ExecutionProfile,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Invocation {
    pub execution_id: String,
    pub attempt_id: String,
    pub request: Request,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Error {
    pub code: String,
    pub message: String,
    pub retryable: bool,
}
impl Error {
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            retryable: false,
        }
    }
    pub(crate) fn io(e: std::io::Error) -> Self {
        Self::new("artifact_io", e.to_string())
    }
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}
impl std::error::Error for Error {}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Range {
    pub start: usize,
    pub end: usize,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Chapter {
    pub chapter_id: String,
    pub title: String,
    pub block_ids: Vec<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Block {
    pub block_id: String,
    pub text: String,
    pub role: String,
    pub source_ranges: Vec<Range>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceMapEntry {
    pub block_id: String,
    pub reading_range: Range,
    pub raw_block_id: String,
    pub raw_range: Range,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReadingBook {
    pub schema_id: String,
    pub schema_version: u32,
    pub raw_book: ArtifactRef,
    pub source_map: Vec<SourceMapEntry>,
    pub language: String,
    pub chapters: Vec<Chapter>,
    pub blocks: Vec<Block>,
    pub coverage: Value,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Span {
    pub span_id: String,
    pub block_id: String,
    pub range: Range,
    pub kind: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Segmentation {
    pub schema_id: String,
    pub schema_version: u32,
    pub reading_book: ArtifactRef,
    pub chapter_id: String,
    pub spans: Vec<Span>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mention {
    pub mention_id: String,
    pub block_id: String,
    pub range: Range,
    pub text: String,
    pub kind: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Mentions {
    pub schema_id: String,
    pub schema_version: u32,
    pub reading_book: ArtifactRef,
    pub segmentation: ArtifactRef,
    pub chapter_id: String,
    pub mentions: Vec<Mention>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateEvidence {
    pub mentions: ArtifactRef,
    pub mention_id: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Candidate {
    pub candidate_id: String,
    pub labels: Vec<String>,
    pub evidence: Vec<CandidateEvidence>,
    /// Version 2 only (`cast.candidate_gender.v1`): what the book's text says of them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gender: Option<Gender>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Candidates {
    pub schema_id: String,
    pub schema_version: u32,
    pub mention_sets: Vec<ArtifactRef>,
    pub base_cast: Option<ArtifactRef>,
    pub candidates: Vec<Candidate>,
    /// Version 2 only: the gender of a first-person storyteller, `unknown` otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub storyteller_gender: Option<Gender>,
}
impl Candidates {
    /// The version's shape: version 1 carries no gender, version 2 one on every candidate
    /// and the storyteller's.
    pub fn check_version(&self) -> Result<(), Error> {
        let shaped = match self.schema_version {
            1 => {
                self.storyteller_gender.is_none()
                    && self.candidates.iter().all(|c| c.gender.is_none())
            }
            2 => {
                self.storyteller_gender.is_some()
                    && self.candidates.iter().all(|c| c.gender.is_some())
            }
            _ => false,
        };
        if shaped {
            Ok(())
        } else {
            Err(Error::new(
                "invalid_artifact",
                format!(
                    "cast_candidates version {} has the wrong gender fields",
                    self.schema_version
                ),
            ))
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeakerKind {
    Candidate,
    Narrator,
    Unknown,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SupportingSpan {
    pub block_id: String,
    pub range: Range,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Alternative {
    pub candidate_id: String,
    pub confidence: Option<f64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Decision {
    pub span_id: String,
    pub speaker_kind: SpeakerKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub candidate_id: Option<String>,
    pub confidence: Option<f64>,
    pub alternatives: Vec<Alternative>,
    pub evidence: Vec<SupportingSpan>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Attribution {
    pub schema_id: String,
    pub schema_version: u32,
    pub reading_book: ArtifactRef,
    pub segmentation: ArtifactRef,
    pub cast_candidates: ArtifactRef,
    pub decisions: Vec<Decision>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CharacterSheet {
    pub schema_id: String,
    pub schema_version: u32,
    pub cast_candidates: ArtifactRef,
    pub candidate_id: String,
    pub description: String,
    pub evidence: Vec<String>,
}
/// Wire feature token for chapter-sized analysis inputs.
const CHAPTER_SLICE_FEATURE: &str = "cast.chapter_slice.v1";
/// cast.reconcile emits cast_candidates version 2: a gender per candidate and the
/// storyteller's (whisperbook-contracts, protocol.md, "Voices by gender").
pub const CANDIDATE_GENDER_FEATURE: &str = "cast.candidate_gender.v1";
/// Artifact kinds a chapter-slice request may not carry as `context`: they would
/// smuggle the whole book back in.
const WHOLE_BOOK_SCHEMAS: [&str; 4] = [
    "whisperbook.reading_book",
    "whisperbook.raw_book",
    "whisperbook.source_snapshot",
    "whisperbook.book_revision",
];
/// One chapter, or a contiguous run of its blocks, projected from a reading book
/// (`whisperbook.chapter_slice` version 1). It names no parent book, so its digest
/// depends only on the text it carries. Unlike other artifacts it is closed: the schema
/// admits no unknown top-level field, and neither does this reader.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChapterSlice {
    pub schema_id: String,
    pub schema_version: u32,
    pub chapter_id: String,
    pub title: String,
    pub language: String,
    pub extent: String,
    pub blocks: Vec<SliceBlock>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SliceBlock {
    pub block_id: String,
    pub text: String,
    pub role: String,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub language_ranges: Option<Vec<LanguageRange>>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LanguageRange {
    pub range: Range,
    pub language: String,
}
impl ChapterSlice {
    /// Structural rules of the normative projection that a schema cannot state.
    fn validate(&self) -> Result<(), Error> {
        let bad = |m: &str| Err(Error::new("invalid_artifact", m));
        if !matches!(self.extent.as_str(), "chapter" | "excerpt") {
            return bad("chapter_slice extent must be chapter or excerpt");
        }
        if self.chapter_id.is_empty() || self.language.is_empty() {
            return bad("chapter_slice needs chapter_id and language");
        }
        let mut ids = HashSet::new();
        for b in &self.blocks {
            if b.block_id.is_empty() || !ids.insert(&b.block_id) {
                return bad("chapter_slice block_id is empty or duplicated");
            }
            if !matches!(
                b.role.as_str(),
                "narration" | "dialogue" | "heading" | "note" | "furniture" | "unknown"
            ) || b.language.as_deref() == Some("")
            {
                return bad("chapter_slice block role or language is invalid");
            }
            if let Some(ranges) = &b.language_ranges {
                let mut end = 0;
                if ranges.is_empty() {
                    return bad("chapter_slice language_ranges must not be empty");
                }
                for r in ranges {
                    let (s, e) = (r.range.start, r.range.end);
                    if r.language.is_empty()
                        || s >= e
                        || s < end
                        || e > b.text.len()
                        || !b.text.is_char_boundary(s)
                        || !b.text.is_char_boundary(e)
                    {
                        return bad("chapter_slice language range is not ordered, in bounds and on character boundaries");
                    }
                    end = e;
                }
            }
        }
        Ok(())
    }
    /// The slice as a one-chapter reading book, which is all the rule and neural engines
    /// read (language, block order, block text and role). It has no source ranges and no
    /// raw book: `raw_book` holds the slice reference only to fill the field, and slice
    /// mode never dereferences it.
    fn as_book(&self, slice: &ArtifactRef) -> ReadingBook {
        ReadingBook {
            schema_id: "whisperbook.reading_book".into(),
            schema_version: 1,
            raw_book: slice.clone(),
            source_map: vec![],
            language: self.language.clone(),
            chapters: vec![Chapter {
                chapter_id: self.chapter_id.clone(),
                title: self.title.clone(),
                block_ids: self.blocks.iter().map(|b| b.block_id.clone()).collect(),
            }],
            blocks: self
                .blocks
                .iter()
                .map(|b| Block {
                    block_id: b.block_id.clone(),
                    text: b.text.clone(),
                    role: b.role.clone(),
                    source_ranges: vec![],
                })
                .collect(),
            coverage: json!({"status":"partial"}),
        }
    }
}
/// Version 2 of segmentation, mentions and attribution: bound to the analysed chapter
/// slice instead of the whole reading book. Block ids and byte ranges are those of the
/// reading book's blocks, because a slice block is a verbatim projection of one.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SegmentationV2 {
    pub schema_id: String,
    pub schema_version: u32,
    pub chapter_slice: ArtifactRef,
    pub chapter_id: String,
    pub spans: Vec<Span>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MentionsV2 {
    pub schema_id: String,
    pub schema_version: u32,
    pub chapter_slice: ArtifactRef,
    pub segmentation: ArtifactRef,
    pub chapter_id: String,
    pub mentions: Vec<Mention>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AttributionV2 {
    pub schema_id: String,
    pub schema_version: u32,
    pub chapter_slice: ArtifactRef,
    pub segmentation: ArtifactRef,
    pub cast_candidates: ArtifactRef,
    pub decisions: Vec<Decision>,
}
/// Capability metadata for engine integrations; unsupported packs are never silently loaded.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EngineCapabilities {
    pub engine_id: String,
    pub languages: Vec<String>,
    pub model_assets: Vec<ArtifactRef>,
    pub calibrated_confidence: bool,
}
/// An engine supplies proposals; accepted host identity and canonical IDs remain external.
pub trait CastEngine {
    fn capabilities(&self) -> EngineCapabilities;
    fn segment(&self, book: &ReadingBook, chapter_id: &str) -> Result<Vec<Span>, Error>;
    fn mentions(
        &self,
        book: &ReadingBook,
        segmentation: &Segmentation,
    ) -> Result<Vec<Mention>, Error>;
    fn reconcile(&self, sets: Vec<(ArtifactRef, Mentions)>) -> Result<Candidates, Error>;
    fn attribute(
        &self,
        book: &ReadingBook,
        segmentation: &Segmentation,
        candidates: &Candidates,
    ) -> Result<Vec<Decision>, Error>;
}
#[derive(Default)]
pub struct RuleEngine;
impl CastEngine for RuleEngine {
    fn capabilities(&self) -> EngineCapabilities {
        EngineCapabilities {
            engine_id: "rules-en-fr-v1".into(),
            languages: vec!["en".into(), "fr".into()],
            model_assets: vec![],
            calibrated_confidence: false,
        }
    }
    fn segment(&self, b: &ReadingBook, c: &str) -> Result<Vec<Span>, Error> {
        rules::validate_book(b)?;
        rules::segment(b, c)
    }
    fn mentions(&self, b: &ReadingBook, s: &Segmentation) -> Result<Vec<Mention>, Error> {
        rules::validate_book(b)?;
        rules::validate_segmentation(b, s, &s.reading_book)?;
        rules::mentions(b, s)
    }
    fn reconcile(&self, s: Vec<(ArtifactRef, Mentions)>) -> Result<Candidates, Error> {
        rules::reconcile(s)
    }
    fn attribute(
        &self,
        b: &ReadingBook,
        s: &Segmentation,
        c: &Candidates,
    ) -> Result<Vec<Decision>, Error> {
        rules::validate_book(b)?;
        rules::validate_segmentation(b, s, &s.reading_book)?;
        rules::attribute(b, s, c)?.into_iter().map(decode).collect()
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SegmentPayload {
    pub reading_book: ArtifactRef,
    pub chapter_id: String,
    #[serde(default)]
    pub context: Vec<ArtifactRef>,
    #[serde(default)]
    pub constraints: Option<ArtifactRef>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MentionsPayload {
    pub reading_book: ArtifactRef,
    pub segmentation: ArtifactRef,
    #[serde(default)]
    pub context: Vec<ArtifactRef>,
    #[serde(default)]
    pub constraints: Option<ArtifactRef>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReconcilePayload {
    pub mention_sets: Vec<ArtifactRef>,
    #[serde(default)]
    pub accepted_cast: Option<ArtifactRef>,
    #[serde(default)]
    pub corrections: Option<ArtifactRef>,
    #[serde(default)]
    pub context: Vec<ArtifactRef>,
    #[serde(default)]
    pub scope: Option<ReconcileScope>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReconcileScope {
    pub chapter_ids: Vec<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttributePayload {
    pub reading_book: ArtifactRef,
    pub segmentation: ArtifactRef,
    pub cast_candidates: ArtifactRef,
    #[serde(default)]
    pub prior_attribution: Option<ArtifactRef>,
    #[serde(default)]
    pub context: Vec<ArtifactRef>,
    #[serde(default)]
    pub constraints: Option<ArtifactRef>,
    #[serde(default)]
    pub accepted_cast: Option<ArtifactRef>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DescribePayload {
    pub cast_candidates: ArtifactRef,
    pub candidate_id: String,
    #[serde(default)]
    pub context: Vec<ArtifactRef>,
    #[serde(default)]
    pub constraints: Option<ArtifactRef>,
    #[serde(default)]
    pub accepted_cast: Option<ArtifactRef>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Event {
    pub execution_id: String,
    pub attempt_id: String,
    pub sequence: u64,
    #[serde(flatten)]
    pub body: Value,
}

/// Operations implemented by this adapter, in the order `describe` lists them.
const OPERATIONS: [&str; 5] = [
    "cast.segment",
    "cast.mentions",
    "cast.reconcile",
    "cast.attribute",
    "cast.describe",
];
/// Exact language tags of every operation and of every profile entry. Tags compare
/// ASCII case-insensitively, with no prefix or region fallback.
const OPERATION_LANGUAGES: [&str; 5] = ["en", "fr", "en-US", "en-GB", "fr-FR"];
const RULE_FEATURE: &str = "en-fr-rule-baseline";
const NEURAL_FEATURE: &str = "offline-neural-attribution";
/// Capability only, never required: the operation accepts grants of its dereferenced set.
const DEREFERENCED_FEATURE: &str = "grants.dereferenced.v1";

pub(crate) fn language_supported(tag: &str) -> bool {
    OPERATION_LANGUAGES
        .iter()
        .any(|advertised| advertised.eq_ignore_ascii_case(tag))
}

/// The artifact versions an operation reads: every kind its dereferenced set can contain
/// (payload references, mention sets, and for the closure operations what the mentions
/// name). reading_book version 2 (block language) is not implemented and not advertised.
fn input_versions(operation_id: &str) -> Vec<(&'static str, Vec<u32>)> {
    let book = ("reading_book", vec![1]);
    let slice = ("chapter_slice", vec![1]);
    let segmentation = ("segmentation", vec![1, 2]);
    let mentions = ("mentions", vec![1, 2]);
    let corrections = ("corrections", vec![1]);
    let snapshot = ("cast_snapshot", vec![1]);
    match operation_id {
        "cast.segment" => vec![slice, book, corrections],
        "cast.mentions" => vec![slice, book, segmentation, corrections],
        "cast.reconcile" => vec![mentions, snapshot, corrections, slice, book, segmentation],
        "cast.attribute" => vec![
            slice,
            book,
            segmentation,
            mentions,
            ("cast_candidates", vec![1, 2]),
            snapshot,
            corrections,
            ("attribution", vec![1, 2]),
        ],
        "cast.describe" => vec![
            ("cast_candidates", vec![1, 2]),
            mentions,
            snapshot,
            corrections,
            slice,
            book,
            segmentation,
        ],
        _ => vec![],
    }
}
fn output_versions(operation_id: &str) -> (&'static str, Vec<u32>) {
    match operation_id {
        "cast.segment" => ("segmentation", vec![1, 2]),
        "cast.mentions" => ("mentions", vec![1, 2]),
        "cast.reconcile" => ("cast_candidates", vec![1, 2]),
        "cast.attribute" => ("attribution", vec![1, 2]),
        _ => ("character_sheet", vec![1]),
    }
}
/// Whether a reference's version is one the operation advertises. A kind the operation
/// does not list is version 1 only.
fn advertised_input_version(operation_id: &str, r: &ArtifactRef) -> bool {
    let listed = input_versions(operation_id);
    match listed
        .iter()
        .find(|(name, _)| format!("whisperbook.{name}") == r.schema_id)
    {
        Some((_, versions)) => versions.contains(&r.schema_version),
        None => r.schema_version == 1,
    }
}

/// Published protocol adapter version. Kept pinned at `"1.0.0"` so persisted books,
/// `whisperbook-conductor`, and `whisperbook-android` remain compatible until a coordinated
/// multi-version protocol bump is introduced across all callers.
pub const ADAPTER_VERSION: &str = "1.0.0";

pub fn describe() -> Value {
    let operations = OPERATIONS.into_iter().map(|operation_id| {
        let output = output_versions(operation_id);
        let profile = |profile_id: &str, model_assets: Vec<ArtifactRef>| json!({"profile_id":profile_id,"adapter_id":"whisperbook-cast","adapter_version":ADAPTER_VERSION,"model_assets":model_assets,"settings":{},"languages":OPERATION_LANGUAGES,"features":profile_features(operation_id,profile_id)});
        #[allow(unused_mut)]
        let mut profiles = vec![
            profile("default", vec![]),
            profile("rules-en-fr-v1", vec![]),
            profile(neural::PROFILE, vec![neural::model_ref()]),
            json!({"profile_id":ranker::PROFILE,"adapter_id":"whisperbook-cast","adapter_version":ADAPTER_VERSION,"model_assets":ranker::model_refs(),"settings":{},"languages":ranker::LANGUAGES,"features":profile_features(operation_id,ranker::PROFILE)}),
        ];
        #[cfg(feature = "htp")]
        profiles.push(json!({"profile_id":ranker::npu::PROFILE,"adapter_id":"whisperbook-cast","adapter_version":ADAPTER_VERSION,"model_assets":ranker::npu::model_refs(),"settings":{},"languages":ranker::LANGUAGES,"features":profile_features(operation_id,ranker::npu::PROFILE)}));
        #[cfg(feature = "gpu")]
        profiles.push(json!({"profile_id":ranker::gpu::PROFILE,"adapter_id":"whisperbook-cast","adapter_version":ADAPTER_VERSION,"model_assets":ranker::gpu::model_refs(),"settings":{},"languages":ranker::LANGUAGES,"features":profile_features(operation_id,ranker::gpu::PROFILE)}));
        json!({
            "operation_id":operation_id,"operation_versions":[1],
            "input_schema_versions":input_versions(operation_id).into_iter().map(|(s,v)|json!({"schema_id":format!("whisperbook.{s}"),"versions":v})).collect::<Vec<_>>(),
            "output_schema_versions":[{"schema_id":format!("whisperbook.{}",output.0),"versions":output.1}],
            "features":operation_features(operation_id),"languages":OPERATION_LANGUAGES,"media_types":["application/json"],
            "profiles":profiles
        })
    }).collect::<Vec<_>>();
    json!({"wire_version":"1.2.0","adapter_id":"whisperbook-cast","adapter_version":ADAPTER_VERSION,"operations":operations,"diagnostic":false})
}

/// Features an operation can honour; a required feature outside this list is `unsupported`.
fn operation_features(operation_id: &str) -> Vec<&'static str> {
    let mut features = vec![RULE_FEATURE];
    if operation_id == "cast.attribute" {
        features.push(NEURAL_FEATURE);
    }
    if is_analysis_operation(operation_id) {
        features.push(CHAPTER_SLICE_FEATURE);
    }
    if operation_id == "cast.reconcile" {
        features.push(CANDIDATE_GENDER_FEATURE);
    }
    features.push(DEREFERENCED_FEATURE);
    features
}
/// The features one profile entry honours: the operation's, except that neural attribution
/// belongs to the neural entry alone and chapter-slice mode is not honoured by the
/// speaker-ranker profiles (which read whole books only). A host infers support only from
/// this list, and a request requiring a feature outside it is `unsupported`.
fn profile_features(operation_id: &str, profile_id: &str) -> Vec<&'static str> {
    operation_features(operation_id)
        .into_iter()
        .filter(|f| *f != NEURAL_FEATURE || profile_id == neural::PROFILE)
        .filter(|f| *f != CHAPTER_SLICE_FEATURE || !ranker::is_profile(profile_id))
        .collect()
}
/// The operations that accept either a whole book or a chapter slice.
fn is_analysis_operation(operation_id: &str) -> bool {
    matches!(
        operation_id,
        "cast.segment" | "cast.mentions" | "cast.attribute"
    )
}

pub fn neural_configuration() -> Value {
    json!({"runtime":"llama-cpp-2@0.1.161","native_revision":"d81235049384534c167caea52b85a694f6103d14","template":"qwen3-instruct2507-chatml-v1","prompt":"source-grounded-basis-speaker-v3","entity_filter":"source-entity-classifier-v2","entity_source_policy":"conservative-person-clues-and-shared-name-guard-v1","entity_filter_batch_candidates":8,"entity_filter_max_output_tokens":256,"entity_filter_system_sha256":store::digest(neural::entity_system_prompt().as_bytes()),"context_tokens":2048,"max_output_tokens":96,"sampler":"grammar-then-greedy","cpu_threads":4,"timeout_seconds_per_utterance":120,"timeout_seconds_per_invocation":600,"system_prompt_sha256":store::digest(neural::system_prompt().as_bytes()),"context_window":"nearest 9 or fewer complete source spans, shrunk to token budget","speaker_evidence_max_spans":2,"attribution_bases":["named_reporting","resolved_reporting","action_continuation"],"evidence_grammar":"complete narration-name anchor first; distinct citations; adjacent grammatical-basis guard; unknown always available","identity_scope":"reading-book SHA and chapter; duplicate labels are not accepted identity","neural_operations":["cast.attribute"],"rules_operations":["cast.segment","cast.mentions","cast.reconcile","cast.describe"]})
}

pub fn execute(invocation: &Invocation, context: &ExecutionContext) -> Vec<Event> {
    let mut events = vec![];
    let mut emit = |body| {
        events.push(Event {
            execution_id: invocation.execution_id.clone(),
            attempt_id: invocation.attempt_id.clone(),
            sequence: events.len() as u64,
            body,
        });
    };
    emit(
        json!({"type":"progress","done":0,"total":1,"message":"validating declared input artifacts"}),
    );
    let result = run(&invocation.request, context);
    match result {
        Ok((output, observations)) => {
            emit(json!({"type":"artifact","artifact":output}));
            emit(
                json!({"type":"completed","result":{"input_dependencies":invocation.request.input_artifacts,"output_refs":[output],"coverage":{"status":"partial"},"implementation_provenance":{"adapter_id":"whisperbook-cast","adapter_version":invocation.request.execution_profile.adapter_version,"execution_profile":invocation.request.execution_profile,"diagnostic":false},"quality_observations":quality_observations(&invocation.request, observations)}}),
            );
        }
        Err(error) => {
            let error = wire_error(error);
            emit(
                json!({"type":if error.code=="cancelled" {"cancelled"} else {"failed"},"error":error}),
            )
        }
    }
    events
}
/// The input phase of `cast.reconcile`: every input read and checked as the operation reads it,
/// then the mention sets, in order.
fn reconcile_inputs(
    inputs: &mut InputSession<'_>,
    p: &ReconcilePayload,
) -> Result<Vec<(ArtifactRef, Mentions)>, Error> {
    validate_aux(inputs, &p.context, p.corrections.as_ref(), false)?;
    if let Some(r) = &p.accepted_cast {
        let _: Value = read(inputs, r, "whisperbook.cast_snapshot")?;
    }
    // Decided from the references, before any byte is read: whole-book (version 1)
    // and slice (version 2) mention sets name different scopes and never mix.
    if p.mention_sets.iter().any(|r| r.schema_version == 2)
        && p.mention_sets.iter().any(|r| r.schema_version != 2)
    {
        return Err(Error::new(
            "incompatible_inputs",
            "mention sets of version 1 and version 2 cannot be reconciled together",
        ));
    }
    let mut sets = vec![];
    for r in &p.mention_sets {
        let m = validated_mentions(inputs, r)?;
        if let Some(scope) = &p.scope {
            if !scope.chapter_ids.contains(&m.chapter_id) {
                return Err(Error::new(
                    "incompatible_inputs",
                    "mention set outside explicit reconciliation scope",
                ));
            }
        }
        sets.push((r.clone(), (*m).clone()));
    }
    Ok(sets)
}

/// `cast.candidate_gender.v1`: reads each mention set's text and segmentation, as the
/// mention sets were checked against (cached in this process), and makes `candidates`
/// version 2.
fn annotate_gender(
    inputs: &mut InputSession<'_>,
    candidates: &mut Candidates,
    sets: &[(ArtifactRef, Mentions)],
) -> Result<(), Error> {
    let mut loaded = vec![];
    for (r, m) in sets {
        let slice = r.schema_version == 2;
        let book = load_text(inputs, &m.reading_book, slice, &[])?;
        let seg = read_segmentation(inputs, &m.segmentation, &m.reading_book, &book, slice)?;
        loaded.push((book, seg));
    }
    let texts: Vec<gender::SetText> = loaded
        .iter()
        .map(|(book, seg)| gender::SetText {
            book,
            index: &book.index,
            spans: &seg.spans,
        })
        .collect();
    gender::annotate(candidates, sets, &texts);
    Ok(())
}

/// What a host asks to warm: an operation and the payload it will send that operation.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarmRequest {
    pub operation_id: String,
    pub payload: Value,
}
/// What a warm-up read: how many mention sets, each with its closure.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WarmReport {
    pub mention_sets: usize,
}

/// Fills this process's caches with what a later `cast.reconcile` of [`WarmRequest::payload`]
/// will read: each mention set's closure verified, and its reading book decoded and indexed.
/// The first reconciliation in a process spent most of its time there, 7–11 s of 11–16 s on a
/// phone for a long book; a host calls this while another worker attributes the next chapter
/// (whisperbook-speaker-model, phase 4, step 5).
///
/// It is a process hint outside the wire protocol, as `wb_cast_unload_model` is: no event, no
/// output, nothing written. It reads what the named roots lead to without a grant list; the
/// reconciliation after it is granted, verified and fingerprinted as before.
pub fn warm(root: impl AsRef<std::path::Path>, request: &WarmRequest) -> Result<WarmReport, Error> {
    if request.operation_id != "cast.reconcile" {
        return Err(Error::new(
            "unsupported",
            "only cast.reconcile can be warmed",
        ));
    }
    let payload: ReconcilePayload = decode(request.payload.clone())?;
    let mut refs = vec![];
    store::nested_refs(&request.payload, &mut refs)?;
    if let Some(r) = refs
        .iter()
        .find(|r| !advertised_input_version(&request.operation_id, r))
    {
        return Err(Error::new(
            "unsupported",
            format!(
                "{} version {} is not an input version of {}",
                r.schema_id, r.schema_version, request.operation_id
            ),
        ));
    }
    let ctx = ExecutionContext::for_warm(root)?;
    let mut inputs = InputSession::new(&ctx);
    inputs.dereference_closure(true);
    let sets = reconcile_inputs(&mut inputs, &payload)?;
    Ok(WarmReport {
        mention_sets: sets.len(),
    })
}

/// The answer to a request that was refused before `execute` could run it: one terminal
/// `failed` event carrying the typed error. A process never exits without an event once an
/// Invocation has been read.
pub fn refusal(execution_id: &str, attempt_id: &str, error: Error) -> Vec<Event> {
    let error = wire_error(error);
    vec![Event {
        execution_id: execution_id.into(),
        attempt_id: attempt_id.into(),
        sequence: 0,
        body: json!({"type":"failed","error":error}),
    }]
}
fn wire_error(error: Error) -> Error {
    let code = match error.code.as_str() {
        "unsupported" => "unsupported",
        "cancelled" => "cancelled",
        "stale_input" | "conflict" => "conflict",
        "limit_exceeded" | "model_output_limit" | "resource_exhausted" => "resource_exhausted",
        "artifact_integrity" | "invalid_store" | "integrity_failure" => "integrity_failure",
        "artifact_io"
        | "model_inference"
        | "model_timeout"
        | "invalid_model_output"
        | "unavailable" => "unavailable",
        "invalid_request"
        | "invalid_artifact"
        | "invalid_artifact_ref"
        | "incompatible_inputs"
        | "artifact_access_denied"
        | "invalid_input" => "invalid_input",
        _ => "unavailable",
    };
    Error {
        code: code.into(),
        message: format!("{}: {}", error.code, error.message),
        retryable: error.retryable,
    }
}
fn quality_observations(req: &Request, extra: Vec<Value>) -> Value {
    let base = if req.execution_profile.profile_id == neural::PROFILE
        && req.operation_id == "cast.attribute"
    {
        json!([{"code":"offline_neural_attribution","severity":"info","message":format!("Pinned local Qwen3 classifies name candidates, then attributes using at most 9 complete neighbouring source spans per utterance, shrunk to the token budget. Experimental, uncalibrated proposals; confidence null. Speaker prompt SHA-256 {}; entity-filter prompt SHA-256 {}.", store::digest(neural::system_prompt().as_bytes()),store::digest(neural::entity_system_prompt().as_bytes()))}])
    } else if req.execution_profile.profile_id == neural::PROFILE {
        json!([{"code":"structural_rules","severity":"info","message":"This operation uses structural rules under the explicit neural profile. Model-backed name validation and speaker attribution run only in cast.attribute; character descriptions remain rules."}])
    } else {
        json!([{"code":"rule_baseline","severity":"info","message":"Evidence-based EN/FR rules; unresolved identity and speaker ambiguity remain explicit. Confidence is null because the rules are not calibrated."}])
    };
    let mut observations = base.as_array().unwrap().clone();
    observations.extend(extra);
    Value::Array(observations)
}

fn decode<T: serde::de::DeserializeOwned>(v: Value) -> Result<T, Error> {
    serde_json::from_value(v).map_err(|e| Error::new("invalid_request", e.to_string()))
}
fn read<T: serde::de::DeserializeOwned>(
    inputs: &mut InputSession<'_>,
    r: &ArtifactRef,
    schema: &str,
) -> Result<T, Error> {
    inputs.read(r, schema)
}
/// A candidate proposal of either version, with the gender fields its version has.
fn read_candidates(inputs: &mut InputSession<'_>, r: &ArtifactRef) -> Result<Candidates, Error> {
    let cast: Candidates = read(inputs, r, "whisperbook.cast_candidates")?;
    if cast.schema_version != r.schema_version {
        return Err(Error::new(
            "invalid_artifact",
            "cast_candidates version differs from its reference",
        ));
    }
    cast.check_version()?;
    Ok(cast)
}
/// A request payload decoded into its operation's closed structure. The bool is slice mode.
enum Parsed {
    Segment(SegmentPayload, bool),
    Mentions(MentionsPayload, bool),
    Reconcile(ReconcilePayload),
    Attribute(Box<AttributePayload>, bool),
    Describe(DescribePayload),
}
impl Parsed {
    /// The request-schema rules, checked before anything is read: closed payload objects,
    /// exactly one of `reading_book` and `chapter_slice`, the feature a slice requires, and
    /// no whole-book artifact in slice-mode context. Violations are `invalid_input`.
    fn from_request(req: &Request) -> Result<Self, Error> {
        Ok(match req.operation_id.as_str() {
            "cast.segment" => {
                let (p, slice) = analysis_payload(req)?;
                Self::Segment(p, slice)
            }
            "cast.mentions" => {
                let (p, slice) = analysis_payload(req)?;
                Self::Mentions(p, slice)
            }
            "cast.attribute" => {
                let (p, slice) = analysis_payload(req)?;
                Self::Attribute(Box::new(p), slice)
            }
            "cast.reconcile" => Self::Reconcile(decode(req.payload.clone())?),
            "cast.describe" => Self::Describe(decode(req.payload.clone())?),
            _ => {
                return Err(Error::new(
                    "unsupported",
                    "operation not implemented by cast",
                ))
            }
        })
    }
    /// Whole-book analysis, `cast.reconcile` and `cast.describe` dereference the transitive
    /// closure of their payload references; only slice mode reads less.
    fn dereferences_closure(&self) -> bool {
        !matches!(
            self,
            Self::Segment(_, true) | Self::Mentions(_, true) | Self::Attribute(_, true)
        )
    }
}
fn run(req: &Request, ctx: &ExecutionContext) -> Result<(ArtifactRef, Vec<Value>), Error> {
    let mut inputs = InputSession::new(ctx);
    run_with_inputs(req, ctx, &mut inputs)
}
fn run_with_inputs(
    req: &Request,
    ctx: &ExecutionContext,
    inputs: &mut InputSession<'_>,
) -> Result<(ArtifactRef, Vec<Value>), Error> {
    ctx.check()?;
    if req.operation_version != 1 {
        return Err(Error::new("unsupported", "unsupported operation version"));
    }
    if !OPERATIONS.contains(&req.operation_id.as_str()) {
        return Err(Error::new(
            "unsupported",
            "operation not implemented by cast",
        ));
    }
    // The request schema is checked first; everything after it is negotiation.
    let parsed = Parsed::from_request(req)?;
    let p = &req.execution_profile;
    if p.profile_id == "neural-qwen3-4b-instruct-q4-v2" {
        return Err(Error::new("unsupported", "neural v2 is retired in adapter 1.0.0; explicitly choose the v3 profile to produce a new proposal. Existing accepted identities are not changed."));
    }
    if p.adapter_id != "whisperbook-cast"
        || p.adapter_version != ADAPTER_VERSION
        || (p.profile_id != neural::PROFILE
            && !ranker::is_profile(&p.profile_id)
            && (!p.model_assets.is_empty()
                || !p.settings.is_empty()
                || !["default", "rules-en-fr-v1"].contains(&p.profile_id.as_str())))
    {
        return Err(Error::new(
            "unsupported",
            "unsupported execution profile, model assets, or settings",
        ));
    }
    // A feature is honoured only if the selected profile entry lists it.
    let honoured = profile_features(&req.operation_id, &p.profile_id);
    if let Some(feature) = req
        .required_features
        .iter()
        .find(|f| !honoured.contains(&f.as_str()))
    {
        return Err(Error::new(
            "unsupported",
            format!(
                "required feature {feature} is not honoured by this operation and profile entry"
            ),
        ));
    }
    // Decided from the reference, before any byte is read.
    let mut refs = vec![];
    store::nested_refs(&req.payload, &mut refs)?;
    if let Some(r) = refs
        .iter()
        .find(|r| !advertised_input_version(&req.operation_id, r))
    {
        return Err(Error::new(
            "unsupported",
            format!(
                "{} version {} is not an input version of {}",
                r.schema_id, r.schema_version, req.operation_id
            ),
        ));
    }
    if req.input_artifacts != ctx.grants() {
        return Err(Error::new(
            "artifact_access_denied",
            "context grants differ from invocation",
        ));
    }
    let neural = p.profile_id == neural::PROFILE;
    if neural {
        neural::validate_profile(p)?;
        if p.model_assets.iter().any(|r| !ctx.grants().contains(r)) {
            return Err(Error::new(
                "artifact_access_denied",
                "neural model asset is not explicitly granted",
            ));
        }
    }
    let ranker = ranker::is_profile(&p.profile_id);
    if ranker {
        ranker::validate_profile(p)?;
        if p.model_assets.iter().any(|r| !ctx.grants().contains(r)) {
            return Err(Error::new(
                "artifact_access_denied",
                "ranker model asset is not explicitly granted",
            ));
        }
        #[cfg(not(feature = "htp"))]
        if p.profile_id == ranker::npu::PROFILE {
            return Err(Error::new(
                "unsupported",
                "en-speaker-ranker-v1-htp requires a build with Cargo feature htp",
            ));
        }
        #[cfg(not(feature = "gpu"))]
        if p.profile_id == ranker::gpu::PROFILE {
            return Err(Error::new(
                "unsupported",
                "en-speaker-ranker-v1-gpu requires a build with Cargo feature gpu",
            ));
        }
    }
    // From here on every read verifies the transitive closure of what it names, once per
    // invocation, except in slice mode, which reads exactly the artifacts it names.
    inputs.dereference_closure(parsed.dereferences_closure());
    let mut observations = vec![];
    let output = match parsed {
        Parsed::Segment(p, slice) => {
            validate_aux(inputs, &p.context, p.constraints.as_ref(), slice)?;
            let book = load_text(inputs, &p.reading_book, slice, &p.context)?;
            let spans = rules::segment_indexed(&book, &book.index, &p.chapter_id, mode(slice))?;
            if slice {
                ctx.write_json(
                    "whisperbook.segmentation",
                    &SegmentationV2 {
                        schema_id: "whisperbook.segmentation".into(),
                        schema_version: 2,
                        chapter_slice: p.reading_book,
                        chapter_id: p.chapter_id,
                        spans,
                    },
                )
            } else {
                ctx.write_json(
                    "whisperbook.segmentation",
                    &Segmentation {
                        schema_id: "whisperbook.segmentation".into(),
                        schema_version: 1,
                        reading_book: p.reading_book,
                        chapter_id: p.chapter_id,
                        spans,
                    },
                )
            }
        }
        Parsed::Mentions(p, slice) => {
            validate_aux(inputs, &p.context, p.constraints.as_ref(), slice)?;
            let book = load_text(inputs, &p.reading_book, slice, &p.context)?;
            let seg = read_segmentation(inputs, &p.segmentation, &p.reading_book, &book, slice)?;
            // Only the speaker-ranker profiles describe unnamed people ("a nurse"): every other
            // profile's mention sets stay byte for byte what they were.
            let mut mentions =
                rules::mentions_indexed(&book, &book.index, &seg, mode(slice), ranker)?;
            if ranker {
                // en-speaker-ranker-v1 keeps "Mr. Bennet" and "Mrs. Bennet" apart (owner, 2026-11-19).
                if slice {
                    return Err(Error::new(
                        "unsupported",
                        format!(
                            "{} reads whole books only",
                            req.execution_profile.profile_id
                        ),
                    ));
                }
                let text: HashMap<&str, &str> = book
                    .blocks
                    .iter()
                    .map(|b| (b.block_id.as_str(), b.text.as_str()))
                    .collect();
                let mut spans: HashMap<&str, Vec<&Range>> = HashMap::new();
                for s in &seg.spans {
                    spans.entry(s.block_id.as_str()).or_default().push(&s.range);
                }
                mentions = ranker::titles::extend(
                    &seg.reading_book.sha256,
                    |b| text.get(b).map(|t| t.to_string()),
                    |b, start, end| {
                        spans
                            .get(b)
                            .is_some_and(|r| r.iter().any(|r| r.start <= start && end <= r.end))
                    },
                    mentions,
                );
            }
            if slice {
                ctx.write_json(
                    "whisperbook.mentions",
                    &MentionsV2 {
                        schema_id: "whisperbook.mentions".into(),
                        schema_version: 2,
                        chapter_slice: p.reading_book,
                        segmentation: p.segmentation,
                        chapter_id: seg.chapter_id.clone(),
                        mentions,
                    },
                )
            } else {
                ctx.write_json(
                    "whisperbook.mentions",
                    &Mentions {
                        schema_id: "whisperbook.mentions".into(),
                        schema_version: 1,
                        reading_book: p.reading_book,
                        segmentation: p.segmentation,
                        chapter_id: seg.chapter_id.clone(),
                        mentions,
                    },
                )
            }
        }
        Parsed::Reconcile(p) => {
            let mut sets = reconcile_inputs(inputs, &p)?;
            let mut candidates = rules::reconcile_sets(&mut sets)?;
            candidates.base_cast = p.accepted_cast;
            if req
                .required_features
                .iter()
                .any(|f| f == CANDIDATE_GENDER_FEATURE)
            {
                annotate_gender(inputs, &mut candidates, &sets)?;
            }
            ctx.write_json("whisperbook.cast_candidates", &candidates)
        }
        Parsed::Attribute(p, slice) => {
            let p = *p;
            if let Some(r) = &p.accepted_cast {
                let _: Value = read(inputs, r, "whisperbook.cast_snapshot")?;
            }
            validate_aux(inputs, &p.context, p.constraints.as_ref(), slice)?;
            let book = load_text(inputs, &p.reading_book, slice, &p.context)?;
            let seg = read_segmentation(inputs, &p.segmentation, &p.reading_book, &book, slice)?;
            let candidates = read_candidates(inputs, &p.cast_candidates)?;
            // Slice mode reads the mention sets the candidates name and nothing behind
            // them: another chapter's slice and segmentation are not part of this request.
            let sets = if slice {
                slice_mention_sets(
                    inputs,
                    &candidates,
                    &p.reading_book,
                    &p.segmentation,
                    &book,
                    &seg,
                )?
            } else {
                validate_candidates(inputs, &candidates)?
            };
            if let (Some(base), Some(accepted)) = (&candidates.base_cast, &p.accepted_cast) {
                if base != accepted {
                    return Err(Error::new(
                        "stale_input",
                        "accepted snapshot differs from candidate proposal base",
                    ));
                }
            }
            if let Some(r) = &p.prior_attribution {
                let _: Value = read(inputs, r, "whisperbook.attribution")?;
            }
            // Whole-book engines name speakers by name: a description candidate ("nurse") would
            // make the rules' "Nurse said" ambiguous, and the ranker's roster maps names to
            // candidates by label. Every engine sees the candidates it saw before descriptions;
            // only the ranker's description tag ("said the nurse") reads the whole cast.
            let named = (!slice).then(|| name_candidates(&candidates, &sets));
            let whole_cast = &candidates;
            let candidates = named.as_deref().unwrap_or(&candidates);
            let scoped = chapter_candidates(candidates, &sets, &p.reading_book, &seg.chapter_id);
            let mut decisions = if ranker {
                if slice {
                    return Err(Error::new(
                        "unsupported",
                        format!("{} attributes whole books only: its roster needs the source text and the previous chapter", req.execution_profile.profile_id),
                    ));
                }
                let proposal = ranker::attribute(
                    ctx,
                    inputs,
                    &book,
                    &p.reading_book,
                    &seg,
                    candidates,
                    &scoped,
                    whole_cast,
                    &sets,
                    &req.execution_profile.profile_id,
                )?;
                observations = proposal.observations;
                proposal.decisions
            } else if neural {
                let proposal = neural::attribute(ctx, &book, &seg, &scoped)?;
                observations = proposal.observations;
                proposal
                    .decisions
                    .into_iter()
                    .map(|d| {
                        serde_json::to_value(d)
                            .map_err(|e| Error::new("invalid_output", e.to_string()))
                    })
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                rules::attribute_indexed(&book, &book.index, &seg, &scoped, mode(slice))?
            };
            if let Some(r) = &p.constraints {
                if slice {
                    apply_corrections(
                        inputs,
                        r,
                        p.accepted_cast.as_ref(),
                        &p.cast_candidates,
                        &book,
                        &seg,
                        &mut decisions,
                        Placement::SpanId,
                    )?;
                } else {
                    preserve_corrections(
                        inputs,
                        r,
                        p.accepted_cast.as_ref(),
                        &p.cast_candidates,
                        &book,
                        &seg,
                        &mut decisions,
                    )?;
                }
            }
            let decisions = decisions
                .into_iter()
                .map(decode)
                .collect::<Result<Vec<Decision>, Error>>()?;
            if slice {
                ctx.write_json(
                    "whisperbook.attribution",
                    &AttributionV2 {
                        schema_id: "whisperbook.attribution".into(),
                        schema_version: 2,
                        chapter_slice: p.reading_book,
                        segmentation: p.segmentation,
                        cast_candidates: p.cast_candidates,
                        decisions,
                    },
                )
            } else {
                ctx.write_json(
                    "whisperbook.attribution",
                    &Attribution {
                        schema_id: "whisperbook.attribution".into(),
                        schema_version: 1,
                        reading_book: p.reading_book,
                        segmentation: p.segmentation,
                        cast_candidates: p.cast_candidates,
                        decisions,
                    },
                )
            }
        }
        Parsed::Describe(p) => {
            if let Some(r) = &p.accepted_cast {
                let _: Value = read(inputs, r, "whisperbook.cast_snapshot")?;
            }
            validate_aux(inputs, &p.context, p.constraints.as_ref(), false)?;
            let cast = read_candidates(inputs, &p.cast_candidates)?;
            let sets = validate_candidates(inputs, &cast)?;
            let candidate = cast
                .candidates
                .iter()
                .find(|c| c.candidate_id == p.candidate_id)
                .ok_or_else(|| Error::new("invalid_request", "candidate_id not found"))?;
            let mut evidence = vec![];
            for e in &candidate.evidence {
                let set = sets.get(&e.mentions).ok_or_else(|| {
                    Error::new(
                        "invalid_artifact",
                        "candidate evidence outside mention_sets",
                    )
                })?;
                let m = set
                    .mentions
                    .iter()
                    .find(|m| m.mention_id == e.mention_id)
                    .ok_or_else(|| {
                        Error::new("invalid_artifact", "candidate evidence mention missing")
                    })?;
                evidence.push(m.mention_id.clone());
            }
            evidence.sort();
            evidence.dedup();
            ctx.write_json("whisperbook.character_sheet",&CharacterSheet {schema_id:"whisperbook.character_sheet".into(),schema_version:1,cast_candidates:p.cast_candidates,candidate_id:p.candidate_id,description:format!("Mentioned as {}. Gender: {}. Age: unknown. Identity and voice characteristics require host review.",candidate.labels.join(" / "),match candidate.gender {Some(Gender::Female)=>"female, from the book's text",Some(Gender::Male)=>"male, from the book's text",_=>"unknown"}),evidence})
        }
    };
    output.map(|artifact| (artifact, observations))
}

/// The rule mode of an analysis request: chapter-slice requests use the slice name rules.
fn mode(slice: bool) -> rules::Mode {
    if slice {
        rules::Mode::Slice
    } else {
        rules::Mode::Book
    }
}
/// Splits an analysis request into whole-book or chapter-slice mode. Exactly one of
/// `reading_book` and `chapter_slice` is named, and a chapter slice must be accompanied
/// by the required feature (the request schema's rule). In slice mode the slice
/// reference is moved into the `reading_book` field of the shared payload structs: from
/// there on that field means "the text basis", which is the slice. Every other payload
/// field keeps its meaning and its closed-object checking.
fn analysis_payload<T: serde::de::DeserializeOwned>(req: &Request) -> Result<(T, bool), Error> {
    let mut payload = req.payload.clone();
    let object = payload
        .as_object_mut()
        .ok_or_else(|| Error::new("invalid_request", "payload must be an object"))?;
    let slice = match (
        object.contains_key("reading_book"),
        object.contains_key("chapter_slice"),
    ) {
        (true, false) => false,
        (false, true) => true,
        _ => {
            return Err(Error::new(
                "invalid_request",
                "payload must name exactly one of reading_book or chapter_slice",
            ))
        }
    };
    if slice {
        if !req
            .required_features
            .iter()
            .any(|f| f == CHAPTER_SLICE_FEATURE)
        {
            return Err(Error::new(
                "invalid_request",
                "a chapter_slice payload must require cast.chapter_slice.v1",
            ));
        }
        if object
            .get("context")
            .and_then(Value::as_array)
            .is_some_and(|items| {
                items.iter().any(|r| {
                    r.get("schema_id")
                        .and_then(Value::as_str)
                        .is_some_and(|id| WHOLE_BOOK_SCHEMAS.contains(&id))
                })
            })
        {
            return Err(Error::new(
                "invalid_request",
                "chapter-slice context may not carry reading_book, raw_book, source_snapshot or book_revision",
            ));
        }
        let basis = object.remove("chapter_slice").unwrap();
        object.insert("reading_book".into(), basis);
    }
    Ok((decode(payload)?, slice))
}
/// Loads the analysed text with its block and chapter index. Whole-book mode takes the
/// validated reading book of the invocation's input session. Slice mode reads the chapter
/// slice and the declared context slices and nothing else; the result is a one-chapter
/// view of the slice, held by the operation and not cached.
fn load_text(
    inputs: &mut InputSession<'_>,
    basis: &ArtifactRef,
    slice: bool,
    context: &[ArtifactRef],
) -> Result<Arc<ValidatedReading>, Error> {
    if !slice {
        return inputs.reading(basis);
    }
    let chapter: ChapterSlice = read(inputs, basis, "whisperbook.chapter_slice")?;
    chapter.validate()?;
    if chapter.extent != "chapter" {
        return Err(Error::new(
            "invalid_artifact",
            "the analysed chapter_slice must have extent chapter",
        ));
    }
    let own: HashSet<_> = chapter.blocks.iter().map(|b| &b.block_id).collect();
    for r in context
        .iter()
        .filter(|r| r.schema_id == "whisperbook.chapter_slice")
    {
        let excerpt: ChapterSlice = read(inputs, r, "whisperbook.chapter_slice")?;
        excerpt.validate()?;
        if let Some(repeated) = excerpt.blocks.iter().find(|b| own.contains(&b.block_id)) {
            return Err(Error::new(
                "invalid_input",
                format!(
                    "context excerpt contains block {} of the analysed chapter_slice",
                    repeated.block_id
                ),
            ));
        }
    }
    let book = chapter.as_book(basis);
    rules::validate_book(&book)?;
    Ok(Arc::new(ValidatedReading::new(book)))
}
/// Reads a segmentation of the matching mode and checks it against the analysed text.
/// Whole-book mode takes it from the input session. Version 2 is normalised into the
/// shared struct with its slice reference in the `reading_book` field.
fn read_segmentation(
    inputs: &mut InputSession<'_>,
    r: &ArtifactRef,
    basis: &ArtifactRef,
    book: &ValidatedReading,
    slice: bool,
) -> Result<Arc<Segmentation>, Error> {
    if !slice {
        return inputs.segmentation(r, basis);
    }
    let v2: SegmentationV2 = read_v2(inputs, r, "whisperbook.segmentation")?;
    let seg = Segmentation {
        schema_id: v2.schema_id,
        schema_version: v2.schema_version,
        reading_book: v2.chapter_slice,
        chapter_id: v2.chapter_id,
        spans: v2.spans,
    };
    rules::validate_segmentation_indexed(book, &book.index, &seg, basis)?;
    Ok(Arc::new(seg))
}
/// Reads mentions of either version without validating them; version 2 is normalised
/// like a version 2 segmentation.
fn read_mentions(inputs: &mut InputSession<'_>, r: &ArtifactRef) -> Result<Mentions, Error> {
    if r.schema_version != 2 {
        return read(inputs, r, "whisperbook.mentions");
    }
    let v2: MentionsV2 = read_v2(inputs, r, "whisperbook.mentions")?;
    Ok(Mentions {
        schema_id: v2.schema_id,
        schema_version: v2.schema_version,
        reading_book: v2.chapter_slice,
        segmentation: v2.segmentation,
        chapter_id: v2.chapter_id,
        mentions: v2.mentions,
    })
}
/// Version 2 artifacts replace `reading_book` with `chapter_slice` and must not carry both.
fn read_v2<T: serde::de::DeserializeOwned>(
    inputs: &mut InputSession<'_>,
    r: &ArtifactRef,
    schema: &str,
) -> Result<T, Error> {
    if r.schema_version != 2 {
        return Err(Error::new(
            "incompatible_inputs",
            format!("chapter-slice analysis needs {schema} version 2"),
        ));
    }
    let value: Value = read(inputs, r, schema)?;
    if value.get("reading_book").is_some() {
        return Err(Error::new(
            "invalid_artifact",
            "a version 2 artifact must not reference the reading_book",
        ));
    }
    decode(value)
}
fn validate_aux(
    inputs: &mut InputSession<'_>,
    context: &[ArtifactRef],
    constraints: Option<&ArtifactRef>,
    slice: bool,
) -> Result<(), Error> {
    for r in context {
        inputs.verify(r)?;
    }
    if let Some(r) = constraints {
        let value: Value = read(inputs, r, "whisperbook.corrections")?;
        let entries = value
            .get("corrections")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::new("invalid_artifact", "corrections array missing"))?;
        if entries
            .iter()
            .any(|c| c.get("kind").and_then(Value::as_str) != Some("speaker"))
        {
            // Slice-mode constraints carry speaker corrections only; whole-book mode
            // keeps its original answer.
            return Err(if slice {
                Error::new(
                    "invalid_input",
                    "slice-mode constraints carry speaker corrections only",
                )
            } else {
                Error::new(
                    "unsupported",
                    "cast baseline supports speaker constraints only",
                )
            });
        }
    }
    Ok(())
}
/// How a speaker correction finds the spans it governs.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Placement {
    /// Whole-book mode: the anchor's source range must overlap the block's source ranges.
    Anchored,
    /// Slice mode: a slice carries no source ranges, so the span whose `span_id` equals the
    /// correction's `logical_target_id` is the only one it governs. Anchors and quotes are
    /// carried by value and never place a correction.
    SpanId,
}
fn preserve_corrections(
    inputs: &mut InputSession<'_>,
    r: &ArtifactRef,
    accepted_cast: Option<&ArtifactRef>,
    candidates_ref: &ArtifactRef,
    book: &ReadingBook,
    seg: &Segmentation,
    decisions: &mut [Value],
) -> Result<(), Error> {
    apply_corrections(
        inputs,
        r,
        accepted_cast,
        candidates_ref,
        book,
        seg,
        decisions,
        Placement::Anchored,
    )
}
#[allow(clippy::too_many_arguments)]
fn apply_corrections(
    inputs: &mut InputSession<'_>,
    r: &ArtifactRef,
    accepted_cast: Option<&ArtifactRef>,
    candidates_ref: &ArtifactRef,
    book: &ReadingBook,
    seg: &Segmentation,
    decisions: &mut [Value],
    placement: Placement,
) -> Result<(), Error> {
    let corrections: Value = read(inputs, r, "whisperbook.corrections")?;
    let accepted = match accepted_cast {
        Some(r) => Some(read::<Value>(inputs, r, "whisperbook.cast_snapshot")?),
        None => None,
    };
    let cast = read_candidates(inputs, candidates_ref)?;
    if let (Some(base), Some(snapshot)) = (&cast.base_cast, accepted_cast) {
        if base != snapshot {
            return Err(Error::new(
                "stale_input",
                "accepted snapshot differs from candidate proposal base",
            ));
        }
    }
    let raw: Option<Value> = match placement {
        Placement::Anchored => Some(read(inputs, &book.raw_book, "whisperbook.raw_book")?),
        Placement::SpanId => None,
    };
    let source = raw.as_ref().and_then(|raw| raw.get("source_snapshot"));
    let entries = corrections
        .get("corrections")
        .and_then(Value::as_array)
        .ok_or_else(|| Error::new("invalid_artifact", "corrections array missing"))?;
    for correction in entries {
        if correction.get("kind").and_then(Value::as_str) != Some("speaker") {
            continue;
        }
        let target = correction
            .get("logical_target_id")
            .and_then(Value::as_str)
            .unwrap_or("");
        let quote = correction
            .pointer("/anchor/quote")
            .and_then(Value::as_str)
            .unwrap_or("");
        let anchor_source = correction.pointer("/anchor/source_snapshot");
        let anchor_range: Option<Range> = correction
            .pointer("/anchor/range")
            .cloned()
            .and_then(|v| serde_json::from_value(v).ok());
        let affected: Vec<_> = seg
            .spans
            .iter()
            .enumerate()
            .filter(|(_, span)| {
                if span.span_id == target {
                    return true;
                }
                if placement == Placement::SpanId {
                    return false;
                }
                let block = book
                    .blocks
                    .iter()
                    .find(|b| b.block_id == span.block_id)
                    .unwrap();
                !quote.is_empty()
                    && block.text[span.range.start..span.range.end].contains(quote)
                    && source == anchor_source
                    && anchor_range.as_ref().is_some_and(|a| {
                        block
                            .source_ranges
                            .iter()
                            .any(|s| s.start < a.end && a.start < s.end)
                    })
            })
            .map(|(i, _)| i)
            .collect();
        // An anchor that no longer places uniquely suppresses suggestions but never applies an identity.
        for &i in &affected {
            let span = &seg.spans[i];
            decisions[i] = json!({"span_id":span.span_id,"speaker_kind":"unknown","confidence":null,"alternatives":[],"evidence":[]});
            if affected.len() != 1 {
                continue;
            }
            if let Some(snapshot) = &accepted {
                let logical = correction
                    .get("value")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let bindings = snapshot
                    .get("bindings")
                    .and_then(Value::as_array)
                    .ok_or_else(|| {
                        Error::new("invalid_artifact", "accepted snapshot bindings missing")
                    })?;
                let matching: Vec<_> = bindings
                    .iter()
                    .filter(|b| {
                        b.get("logical_character_id").and_then(Value::as_str) == Some(logical)
                            && b.get("cast_candidates") == Some(&json!(candidates_ref))
                    })
                    .collect();
                if matching.len() == 1 {
                    if let Some(candidate) = matching[0].get("candidate_id").and_then(Value::as_str)
                    {
                        if cast.candidates.iter().any(|c| c.candidate_id == candidate) {
                            decisions[i] = json!({"span_id":span.span_id,"speaker_kind":"candidate","candidate_id":candidate,"confidence":null,"alternatives":[],"evidence":[{"block_id":span.block_id,"range":span.range}]});
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Reads and fully validates one mention set. Version 1 comes from the input session,
/// which holds the validated reading book, segmentation and mention set for the whole
/// invocation; version 2 is checked against its own chapter slice and segmentation.
fn validated_mentions(
    inputs: &mut InputSession<'_>,
    r: &ArtifactRef,
) -> Result<Arc<Mentions>, Error> {
    if r.schema_version != 2 {
        return inputs.mentions(r);
    }
    let mentions = read_mentions(inputs, r)?;
    let book = load_text(inputs, &mentions.reading_book, true, &[])?;
    let seg = read_segmentation(
        inputs,
        &mentions.segmentation,
        &mentions.reading_book,
        &book,
        true,
    )?;
    rules::validate_mentions(&book, &book.index, &seg, &mentions)?;
    Ok(Arc::new(mentions))
}
/// `cast` without its version-1 description candidates: those whose evidence is not all names.
/// Before descriptions, no other version-1 candidate was valid. Borrowed when it has none, as
/// every cast without description mentions has none.
fn name_candidates<'a>(
    cast: &'a Candidates,
    sets: &HashMap<ArtifactRef, Arc<Mentions>>,
) -> Cow<'a, Candidates> {
    let described: HashSet<(&str, &str)> = sets
        .iter()
        .flat_map(|(r, set)| {
            set.mentions
                .iter()
                .filter(|m| m.kind == "description")
                .map(move |m| (r.sha256.as_str(), m.mention_id.as_str()))
        })
        .collect();
    let is_description = |c: &Candidate| {
        c.evidence
            .iter()
            .any(|e| described.contains(&(e.mentions.sha256.as_str(), e.mention_id.as_str())))
    };
    if !cast.candidates.iter().any(is_description) {
        return Cow::Borrowed(cast);
    }
    let mut out = cast.clone();
    out.candidates.retain(|c| !is_description(c));
    Cow::Owned(out)
}
// Only explicit mention evidence scopes a name cluster to a chapter. Identical
// labels in another chapter are not proof of the same character.
fn chapter_candidates(
    cast: &Candidates,
    sets: &HashMap<ArtifactRef, Arc<Mentions>>,
    reading: &ArtifactRef,
    chapter: &str,
) -> Candidates {
    let scoped_sets: HashSet<_> = cast
        .mention_sets
        .iter()
        .filter(|reference| {
            sets.get(*reference)
                .is_some_and(|m| m.reading_book == *reading && m.chapter_id == chapter)
        })
        .collect();
    Candidates {
        schema_id: cast.schema_id.clone(),
        schema_version: cast.schema_version,
        mention_sets: cast.mention_sets.clone(),
        base_cast: cast.base_cast.clone(),
        candidates: cast
            .candidates
            .iter()
            .filter(|candidate| {
                candidate
                    .evidence
                    .iter()
                    .any(|e| scoped_sets.contains(&e.mentions))
            })
            .cloned()
            .collect(),
        storyteller_gender: cast.storyteller_gender,
    }
}
/// Reads and fully validates every mention set a candidate proposal names, and returns
/// them so that scoping and description do not read them again.
fn validate_candidates(
    inputs: &mut InputSession<'_>,
    cast: &Candidates,
) -> Result<HashMap<ArtifactRef, Arc<Mentions>>, Error> {
    let mut sets = HashMap::new();
    for r in &cast.mention_sets {
        sets.insert(r.clone(), validated_mentions(inputs, r)?);
    }
    validate_candidate_evidence(cast, &sets)?;
    Ok(sets)
}
/// Slice-mode `cast.attribute` dereferences the candidates' mention sets and nothing
/// behind them, because the sets of other chapters name slices and segmentations that
/// are not part of the request. The set of the analysed slice is validated against the
/// slice and segmentation that are; the evidence of the others is checked by value.
fn slice_mention_sets(
    inputs: &mut InputSession<'_>,
    cast: &Candidates,
    analysed: &ArtifactRef,
    segmentation: &ArtifactRef,
    book: &ValidatedReading,
    seg: &Segmentation,
) -> Result<HashMap<ArtifactRef, Arc<Mentions>>, Error> {
    let mut sets = HashMap::new();
    for r in &cast.mention_sets {
        let mentions = read_mentions(inputs, r)?;
        if mentions.reading_book == *analysed && mentions.segmentation == *segmentation {
            rules::validate_mentions(book, &book.index, seg, &mentions)?;
        }
        sets.insert(r.clone(), Arc::new(mentions));
    }
    validate_candidate_evidence(cast, &sets)?;
    Ok(sets)
}
fn validate_candidate_evidence(
    cast: &Candidates,
    sets: &HashMap<ArtifactRef, Arc<Mentions>>,
) -> Result<(), Error> {
    // Mention ids are indexed once per set. The first mention of an id is the one found,
    // as a scan would: the sets of other chapters reach slice mode unvalidated.
    let mention_indexes: HashMap<&ArtifactRef, HashMap<&str, &Mention>> = sets
        .iter()
        .map(|(r, set)| {
            let mut index = HashMap::with_capacity(set.mentions.len());
            for m in &set.mentions {
                index.entry(m.mention_id.as_str()).or_insert(m);
            }
            (r, index)
        })
        .collect();
    let mut ids = HashSet::new();
    for c in &cast.candidates {
        if !ids.insert(&c.candidate_id) || c.labels.is_empty() || c.evidence.is_empty() {
            return Err(Error::new(
                "invalid_artifact",
                "candidate missing labels/evidence or duplicate ID",
            ));
        }
        let labels: HashSet<_> = c.labels.iter().map(|l| l.to_lowercase()).collect();
        for e in &c.evidence {
            let set = mention_indexes.get(&e.mentions).ok_or_else(|| {
                Error::new(
                    "invalid_artifact",
                    "candidate evidence outside mention_sets",
                )
            })?;
            let m = set.get(e.mention_id.as_str()).ok_or_else(|| {
                Error::new("invalid_artifact", "candidate evidence missing mention")
            })?;
            // A description is evidence only for a candidate that stays inside the one
            // mention set (one chapter) that carries it: in slice mode, and in whole-book mode
            // since the speaker-ranker profiles describe unnamed people.
            let described = m.kind == "description"
                && c.evidence.iter().all(|other| other.mentions == e.mentions);
            if (m.kind != "name" && !described) || !labels.contains(&m.text.to_lowercase()) {
                return Err(Error::new(
                    "invalid_artifact",
                    "candidate label lacks name evidence",
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod correction_tests {
    use super::*;
    #[test]
    fn explicit_approved_correction_restores_candidate_excluded_by_private_filter() {
        let dir = tempfile::tempdir().unwrap();
        let writer = ExecutionContext::new(dir.path(), vec![]).unwrap();
        let source = writer
            .write_json(
                "whisperbook.source_snapshot",
                &json!({"schema_id":"whisperbook.source_snapshot","schema_version":1}),
            )
            .unwrap();
        let raw=writer.write_json("whisperbook.raw_book",&json!({"schema_id":"whisperbook.raw_book","schema_version":1,"source_snapshot":source})).unwrap();
        let original = Candidates {
            schema_id: "whisperbook.cast_candidates".into(),
            schema_version: 1,
            mention_sets: vec![],
            base_cast: None,
            candidates: vec![
                Candidate {
                    candidate_id: "original-c0".into(),
                    labels: vec!["Mira".into()],
                    evidence: vec![],
                    gender: None,
                },
                Candidate {
                    candidate_id: "original-c1".into(),
                    labels: vec!["Idris".into()],
                    evidence: vec![],
                    gender: None,
                },
            ],
            storyteller_gender: None,
        };
        let candidates = writer
            .write_json("whisperbook.cast_candidates", &original)
            .unwrap();
        let accepted=writer.write_json("whisperbook.cast_snapshot",&json!({"schema_id":"whisperbook.cast_snapshot","schema_version":1,"bindings":[{"logical_character_id":"approved-mira","cast_candidates":candidates,"candidate_id":"original-c0"}]})).unwrap();
        let corrections=writer.write_json("whisperbook.corrections",&json!({"schema_id":"whisperbook.corrections","schema_version":1,"corrections":[{"kind":"speaker","logical_target_id":"s","value":"approved-mira"}]})).unwrap();
        let book = ReadingBook {
            schema_id: "whisperbook.reading_book".into(),
            schema_version: 1,
            raw_book: raw.clone(),
            source_map: vec![],
            language: "en".into(),
            chapters: vec![],
            blocks: vec![Block {
                block_id: "b".into(),
                text: "hello".into(),
                role: "narration".into(),
                source_ranges: vec![],
            }],
            coverage: json!({"status":"partial"}),
        };
        let seg = Segmentation {
            schema_id: "whisperbook.segmentation".into(),
            schema_version: 1,
            reading_book: source.clone(),
            chapter_id: "ch".into(),
            spans: vec![Span {
                span_id: "s".into(),
                block_id: "b".into(),
                range: Range { start: 0, end: 5 },
                kind: "dialogue".into(),
            }],
        };
        // Neural classification excluded C0 and its local speaker decision chose C1.
        // Correction handling must still consult the original artifact and exact binding.
        let mut decisions = vec![
            json!({"span_id":"s","speaker_kind":"candidate","candidate_id":"original-c1","confidence":null,"alternatives":[],"evidence":[]}),
        ];
        let ctx = ExecutionContext::new(
            dir.path(),
            vec![
                source,
                raw,
                candidates.clone(),
                accepted.clone(),
                corrections.clone(),
            ],
        )
        .unwrap();
        let mut inputs = InputSession::new(&ctx);
        preserve_corrections(
            &mut inputs,
            &corrections,
            Some(&accepted),
            &candidates,
            &book,
            &seg,
            &mut decisions,
        )
        .unwrap();
        assert_eq!(decisions[0]["candidate_id"], "original-c0");
        assert!(decisions[0]["confidence"].is_null());
    }
}

#[cfg(test)]
mod wire_error_tests {
    use super::*;
    #[test]
    fn model_and_store_failures_use_normative_codes_with_domain_prefixes() {
        for (domain, expected) in [
            ("invalid_model_output", "unavailable"),
            ("model_inference", "unavailable"),
            ("model_timeout", "unavailable"),
            ("model_output_limit", "resource_exhausted"),
            ("artifact_integrity", "integrity_failure"),
            ("artifact_access_denied", "invalid_input"),
            ("stale_input", "conflict"),
            ("unsupported", "unsupported"),
            ("cancelled", "cancelled"),
        ] {
            let wire = wire_error(Error::new(domain, "synthetic failure"));
            assert_eq!(wire.code, expected);
            assert!(wire.message.starts_with(&format!("{domain}: ")));
        }
    }
}

#[cfg(test)]
mod input_tests;
