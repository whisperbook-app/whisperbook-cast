//! Standalone EN/FR cast processor for Whisperbook Contracts v2.0 (ADR 0022/0023/0024).
//!
//! Operates natively on `whisperbook.chapter_slice` v2 artifacts with explicit rules,
//! pinned offline neural attribution (Qwen3-4B), and the English speaker ranker (CPU permissive
//! baseline + optional `htp` Hexagon NPU and `gpu` Adreno QAIRT backends).
mod descriptions;
mod ffi;
mod gender;
mod neural;
mod probe;
mod ranker;
mod rules;
mod store;

pub use neural::{
    model_ref as neural_model_ref, unload_model as unload_neural_model, NeuralEngine,
};
/// The GPU path's bridge to QNN (feature `gpu`), public for `examples/gpu_probe.rs`.
#[cfg(feature = "gpu")]
#[doc(hidden)]
pub use ranker::adreno as ranker_adreno;
/// The NPU path's bridge to QNN (feature `htp`), public for `examples/htp_replay.rs`.
#[cfg(feature = "htp")]
#[doc(hidden)]
pub use ranker::htp as ranker_htp;
pub use ranker::{model_refs as ranker_model_refs, unload_model as unload_ranker_model};
pub use store::ExecutionContext;
pub use whisperbook_wire as wire;
pub use whisperbook_wire::{
    Accelerator, ArtifactRef, Capabilities, CommercialUse, Coverage, CoverageStatus, Event,
    ExecutionProfile, ExecutionResult, Gender, Invocation, LicenceAppliesTo, LicenceInfo, Limits,
    MentionEvidence, OperationCapability, PackAxis, PackAxisValue, PackDefinition, ProfileEntry,
    Provenance, QualityObservation, QualitySeverity, Request, RuntimeHints, SchemaVersions,
    SpeakerKind, TextStyle, TransportKind, ARTIFACT_SCHEMA_VERSION, OPERATION_VERSION,
    WIRE_VERSION,
};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;
use whisperbook_wire::{CollectingSink, EventEmitter};

pub const ADAPTER_ID: &str = "whisperbook-cast";
pub const ADAPTER_VERSION: &str = env!("CARGO_PKG_VERSION");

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

/// Half-open UTF-8 byte interval `[start, end)`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Range {
    pub start: usize,
    pub end: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct LanguageRange {
    pub range: Range,
    pub language: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct StyleRange {
    pub range: Range,
    pub style: TextStyle,
}

/// One block inside a `whisperbook.chapter_slice` v2 artifact.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SliceBlock {
    pub block_id: String,
    pub text: String,
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language_ranges: Option<Vec<LanguageRange>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub style_ranges: Option<Vec<StyleRange>>,
}

/// Contracts v2.0 `whisperbook.chapter_slice` (open top-level for forward-compatible additions).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChapterSlice {
    pub schema_id: String,
    pub schema_version: u32,
    pub chapter_id: String,
    pub title: String,
    pub language: String,
    pub extent: String,
    pub blocks: Vec<SliceBlock>,
}

impl ChapterSlice {
    /// Structural validation beyond JSON Schema checks.
    pub fn validate(&self) -> Result<(), Error> {
        let bad = |m: &str| Err(Error::new("invalid_artifact", m));
        if self.schema_id != "whisperbook.chapter_slice"
            || self.schema_version != ARTIFACT_SCHEMA_VERSION
        {
            return bad("chapter_slice requires schema_id whisperbook.chapter_slice v2");
        }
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
                "narration"
                    | "dialogue"
                    | "heading"
                    | "note"
                    | "furniture"
                    | "verse"
                    | "blockquote"
                    | "table"
                    | "unknown"
            ) || b.language.as_deref() == Some("")
            {
                return bad("chapter_slice block role or language is invalid");
            }
            if let Some(ranges) = &b.language_ranges {
                if ranges.is_empty() {
                    return bad("chapter_slice language_ranges must not be empty");
                }
                let mut end = 0;
                for r in ranges {
                    let (s, e) = (r.range.start, r.range.end);
                    if r.language.is_empty()
                        || s >= e
                        || s < end
                        || e > b.text.len()
                        || !b.text.is_char_boundary(s)
                        || !b.text.is_char_boundary(e)
                    {
                        return bad(
                            "chapter_slice language_range is not ordered, in bounds, and on char boundaries",
                        );
                    }
                    end = e;
                }
            }
            if let Some(ranges) = &b.style_ranges {
                if ranges.is_empty() {
                    return bad("chapter_slice style_ranges must not be empty");
                }
                let mut end = 0;
                for r in ranges {
                    let (s, e) = (r.range.start, r.range.end);
                    if s >= e
                        || s < end
                        || e > b.text.len()
                        || !b.text.is_char_boundary(s)
                        || !b.text.is_char_boundary(e)
                    {
                        return bad(
                            "chapter_slice style_range is not ordered, in bounds, and on char boundaries",
                        );
                    }
                    end = e;
                }
            }
        }
        Ok(())
    }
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
    pub chapter_slice: ArtifactRef,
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
    pub chapter_slice: ArtifactRef,
    pub segmentation: ArtifactRef,
    pub chapter_id: String,
    pub mentions: Vec<Mention>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Candidate {
    pub candidate_id: String,
    pub labels: Vec<String>,
    pub evidence: Vec<MentionEvidence>,
    pub gender: Gender,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Candidates {
    pub schema_id: String,
    pub schema_version: u32,
    pub mention_sets: Vec<ArtifactRef>,
    pub base_cast: Option<ArtifactRef>,
    pub candidates: Vec<Candidate>,
    pub storyteller_gender: Gender,
}

/// Optional voice-routing gender hint emitted ONLY on unresolved `speaker_kind == "unknown"` spans.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GenderHint {
    Female,
    Male,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SupportingSpan {
    pub block_id: String,
    pub range: Range,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Alternative {
    pub candidate_id: String,
    pub confidence: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Decision {
    pub span_id: String,
    pub speaker_kind: SpeakerKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gender_hint: Option<GenderHint>,
    pub confidence: Option<f64>,
    pub alternatives: Vec<Alternative>,
    pub evidence: Vec<SupportingSpan>,
}

impl Decision {
    pub fn narrator(span_id: String) -> Self {
        Self {
            span_id,
            speaker_kind: SpeakerKind::Narrator,
            candidate_id: None,
            gender_hint: None,
            confidence: None,
            alternatives: vec![],
            evidence: vec![],
        }
    }

    pub fn candidate(
        span_id: String,
        candidate_id: String,
        confidence: Option<f64>,
        alternatives: Vec<Alternative>,
        evidence: Vec<SupportingSpan>,
    ) -> Self {
        Self {
            span_id,
            speaker_kind: SpeakerKind::Candidate,
            candidate_id: Some(candidate_id),
            gender_hint: None,
            confidence,
            alternatives,
            evidence,
        }
    }

    pub fn unknown(
        span_id: String,
        gender_hint: Option<GenderHint>,
        alternatives: Vec<Alternative>,
        evidence: Vec<SupportingSpan>,
    ) -> Self {
        Self {
            span_id,
            speaker_kind: SpeakerKind::Unknown,
            candidate_id: None,
            gender_hint,
            confidence: None,
            alternatives,
            evidence,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Attribution {
    pub schema_id: String,
    pub schema_version: u32,
    pub chapter_slice: ArtifactRef,
    pub segmentation: ArtifactRef,
    pub cast_candidates: ArtifactRef,
    pub decisions: Vec<Decision>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CharacterTraits {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub age_hint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role_hint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub descriptors: Option<Vec<String>>,
}

impl CharacterTraits {
    fn is_empty(&self) -> bool {
        self.age_hint.is_none()
            && self.role_hint.is_none()
            && self.descriptors.as_ref().is_none_or(Vec::is_empty)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CharacterSheet {
    pub schema_id: String,
    pub schema_version: u32,
    pub cast_candidates: ArtifactRef,
    pub candidate_id: String,
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub traits: Option<CharacterTraits>,
    pub evidence: Vec<MentionEvidence>,
}

/// Capability metadata for internal engine integrations.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EngineCapabilities {
    pub engine_id: String,
    pub languages: Vec<String>,
    pub model_assets: Vec<ArtifactRef>,
    pub calibrated_confidence: bool,
}

pub trait CastEngine {
    fn capabilities(&self) -> EngineCapabilities;
    fn segment(&self, slice: &ChapterSlice, chapter_id: &str) -> Result<Vec<Span>, Error>;
    fn mentions(
        &self,
        slice: &ChapterSlice,
        segmentation: &Segmentation,
    ) -> Result<Vec<Mention>, Error>;
    fn reconcile(&self, sets: Vec<(ArtifactRef, Mentions)>) -> Result<Candidates, Error>;
    fn attribute(
        &self,
        slice: &ChapterSlice,
        segmentation: &Segmentation,
        candidates: &Candidates,
    ) -> Result<Vec<Decision>, Error>;
}

#[derive(Default)]
pub struct RuleEngine;

impl CastEngine for RuleEngine {
    fn capabilities(&self) -> EngineCapabilities {
        EngineCapabilities {
            engine_id: "rules-en-fr-v2".into(),
            languages: vec!["en".into(), "fr".into()],
            model_assets: vec![],
            calibrated_confidence: false,
        }
    }
    fn segment(&self, s: &ChapterSlice, c: &str) -> Result<Vec<Span>, Error> {
        rules::validate_slice(s)?;
        rules::segment(s, c)
    }
    fn mentions(&self, s: &ChapterSlice, seg: &Segmentation) -> Result<Vec<Mention>, Error> {
        rules::validate_slice(s)?;
        rules::validate_segmentation(s, seg, &seg.chapter_slice)?;
        rules::mentions(s, seg, false)
    }
    fn reconcile(&self, sets: Vec<(ArtifactRef, Mentions)>) -> Result<Candidates, Error> {
        rules::reconcile(sets)
    }
    fn attribute(
        &self,
        s: &ChapterSlice,
        seg: &Segmentation,
        c: &Candidates,
    ) -> Result<Vec<Decision>, Error> {
        rules::validate_slice(s)?;
        rules::validate_segmentation(s, seg, &seg.chapter_slice)?;
        rules::attribute(s, seg, c)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SegmentPayload {
    pub chapter_slice: ArtifactRef,
    pub chapter_id: String,
    #[serde(default)]
    pub context: Vec<ArtifactRef>,
    #[serde(default)]
    pub constraints: Option<ArtifactRef>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MentionsPayload {
    pub chapter_slice: ArtifactRef,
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
    pub chapter_slice: ArtifactRef,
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

const OPERATIONS: [&str; 5] = [
    "cast.segment",
    "cast.mentions",
    "cast.reconcile",
    "cast.attribute",
    "cast.describe",
];
const OPERATION_LANGUAGES: [&str; 5] = ["en", "fr", "en-US", "en-GB", "fr-FR"];
const RULE_FEATURE: &str = "en-fr-rule-baseline";
const NEURAL_FEATURE: &str = "offline-neural-attribution";
const DEREFERENCED_FEATURE: &str = "grants.dereferenced";

pub(crate) fn language_supported(tag: &str) -> bool {
    OPERATION_LANGUAGES
        .iter()
        .any(|advertised| advertised.eq_ignore_ascii_case(tag))
}

fn schema_v2(name: &str) -> SchemaVersions {
    SchemaVersions {
        schema_id: format!("whisperbook.{name}"),
        versions: vec![ARTIFACT_SCHEMA_VERSION],
    }
}

fn input_schemas(operation_id: &str) -> Vec<SchemaVersions> {
    match operation_id {
        "cast.segment" => vec![schema_v2("chapter_slice"), schema_v2("corrections")],
        "cast.mentions" => vec![
            schema_v2("chapter_slice"),
            schema_v2("segmentation"),
            schema_v2("corrections"),
        ],
        "cast.reconcile" => vec![
            schema_v2("mentions"),
            schema_v2("cast_snapshot"),
            schema_v2("corrections"),
            schema_v2("chapter_slice"),
            schema_v2("segmentation"),
        ],
        "cast.attribute" => vec![
            schema_v2("chapter_slice"),
            schema_v2("segmentation"),
            schema_v2("mentions"),
            schema_v2("cast_candidates"),
            schema_v2("cast_snapshot"),
            schema_v2("corrections"),
            schema_v2("attribution"),
        ],
        "cast.describe" => vec![
            schema_v2("cast_candidates"),
            schema_v2("mentions"),
            schema_v2("cast_snapshot"),
            schema_v2("corrections"),
            schema_v2("chapter_slice"),
            schema_v2("segmentation"),
        ],
        _ => vec![],
    }
}

fn output_schema(operation_id: &str) -> SchemaVersions {
    match operation_id {
        "cast.segment" => schema_v2("segmentation"),
        "cast.mentions" => schema_v2("mentions"),
        "cast.reconcile" => schema_v2("cast_candidates"),
        "cast.attribute" => schema_v2("attribution"),
        _ => schema_v2("character_sheet"),
    }
}

fn operation_features(operation_id: &str) -> Vec<&'static str> {
    let mut features = vec![RULE_FEATURE];
    if operation_id == "cast.attribute" {
        features.push(NEURAL_FEATURE);
    }
    features.push(DEREFERENCED_FEATURE);
    features
}

fn profile_features(operation_id: &str, profile_id: &str) -> Vec<String> {
    operation_features(operation_id)
        .into_iter()
        .filter(|f| *f != NEURAL_FEATURE || profile_id == neural::PROFILE)
        .map(str::to_owned)
        .collect()
}

fn bilingual_labels(en: &str, fr: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    map.insert("en".into(), en.into());
    map.insert("fr".into(), fr.into());
    map
}

fn ranker_pack_definition() -> PackDefinition {
    #[allow(unused_mut)]
    let mut accel_values = vec![PackAxisValue {
        value: "cpu".into(),
        labels: bilingual_labels("CPU (fp32 ONNX)", "CPU (ONNX fp32)"),
    }];
    #[cfg(feature = "htp")]
    accel_values.push(PackAxisValue {
        value: "npu".into(),
        labels: bilingual_labels("Hexagon NPU (QAIRT HTP)", "NPU Hexagon (QAIRT HTP)"),
    });
    #[cfg(feature = "gpu")]
    accel_values.push(PackAxisValue {
        value: "gpu".into(),
        labels: bilingual_labels("Adreno GPU (QAIRT fp16)", "GPU Adreno (QAIRT fp16)"),
    });
    PackDefinition {
        pack_id: "en-speaker-ranker-v2".into(),
        labels: bilingual_labels(
            "English Speaker Ranker (Ettin 150M)",
            "Classeur de locuteurs anglais (Ettin 150M)",
        ),
        axes: vec![PackAxis {
            axis_id: "accelerator".into(),
            labels: bilingual_labels("Accelerator", "Accélérateur"),
            values: accel_values,
        }],
    }
}

fn ranker_base_licences() -> Vec<LicenceInfo> {
    vec![
        LicenceInfo {
            name: "MIT License (Ettin-150M weights and tokenizer)".into(),
            spdx: Some("MIT".into()),
            applies_to: LicenceAppliesTo::Model,
            commercial_use: CommercialUse::Allowed,
            acceptance_required: false,
            text: None,
            permissive_fallback: None,
        },
        LicenceInfo {
            name: "CC BY 4.0 (PDNC training annotations)".into(),
            spdx: Some("CC-BY-4.0".into()),
            applies_to: LicenceAppliesTo::Data,
            commercial_use: CommercialUse::Allowed,
            acceptance_required: false,
            text: None,
            permissive_fallback: None,
        },
    ]
}

fn build_profiles(operation_id: &str) -> Vec<ProfileEntry> {
    let all_langs: Vec<String> = OPERATION_LANGUAGES
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    let en_langs: Vec<String> = ranker::LANGUAGES.iter().map(|s| (*s).to_owned()).collect();
    let rules_pack = PackDefinition {
        pack_id: "cast-rules".into(),
        labels: bilingual_labels("Built-in EN/FR Rules", "Règles EN/FR intégrées"),
        axes: vec![],
    };
    let rules_licence = vec![LicenceInfo {
        name: "MIT License".into(),
        spdx: Some("MIT".into()),
        applies_to: LicenceAppliesTo::Runtime,
        commercial_use: CommercialUse::Allowed,
        acceptance_required: false,
        text: None,
        permissive_fallback: None,
    }];
    let neural_pack = PackDefinition {
        pack_id: "cast-neural-qwen3".into(),
        labels: bilingual_labels(
            "Offline Qwen3-4B Attribution",
            "Attribution hors-ligne Qwen3-4B",
        ),
        axes: vec![],
    };
    let neural_licences = vec![LicenceInfo {
        name: "Apache-2.0 (Qwen3-4B-Instruct-2507)".into(),
        spdx: Some("Apache-2.0".into()),
        applies_to: LicenceAppliesTo::Model,
        commercial_use: CommercialUse::Allowed,
        acceptance_required: false,
        text: None,
        permissive_fallback: None,
    }];

    let ranker_pack = ranker_pack_definition();
    let mut cpu_opts = BTreeMap::new();
    cpu_opts.insert("accelerator".into(), "cpu".into());

    #[allow(unused_mut)]
    let mut profiles = vec![
        ProfileEntry {
            profile_id: "default".into(),
            adapter_id: ADAPTER_ID.into(),
            adapter_version: ADAPTER_VERSION.into(),
            model_assets: vec![],
            semantic_settings: Map::new(),
            default_runtime_hints: None,
            languages: Some(all_langs.clone()),
            features: Some(profile_features(operation_id, "default")),
            pack: Some(rules_pack.clone()),
            option_values: Some(BTreeMap::new()),
            licences: Some(rules_licence.clone()),
        },
        ProfileEntry {
            profile_id: "rules-en-fr-v2".into(),
            adapter_id: ADAPTER_ID.into(),
            adapter_version: ADAPTER_VERSION.into(),
            model_assets: vec![],
            semantic_settings: Map::new(),
            default_runtime_hints: None,
            languages: Some(all_langs.clone()),
            features: Some(profile_features(operation_id, "rules-en-fr-v2")),
            pack: Some(rules_pack),
            option_values: Some(BTreeMap::new()),
            licences: Some(rules_licence),
        },
        ProfileEntry {
            profile_id: neural::PROFILE.into(),
            adapter_id: ADAPTER_ID.into(),
            adapter_version: ADAPTER_VERSION.into(),
            model_assets: vec![neural::model_ref()],
            semantic_settings: Map::new(),
            default_runtime_hints: Some(RuntimeHints {
                num_threads: Some(4),
                accelerator: Some(Accelerator::Cpu),
                batch_size: None,
                extra: BTreeMap::new(),
            }),
            languages: Some(all_langs),
            features: Some(profile_features(operation_id, neural::PROFILE)),
            pack: Some(neural_pack),
            option_values: Some(BTreeMap::new()),
            licences: Some(neural_licences),
        },
        ProfileEntry {
            profile_id: ranker::PROFILE.into(),
            adapter_id: ADAPTER_ID.into(),
            adapter_version: ADAPTER_VERSION.into(),
            model_assets: ranker::model_refs(),
            semantic_settings: Map::new(),
            default_runtime_hints: Some(RuntimeHints {
                num_threads: Some(ranker::THREADS as u64),
                accelerator: Some(Accelerator::Cpu),
                batch_size: None,
                extra: BTreeMap::new(),
            }),
            languages: Some(en_langs.clone()),
            features: Some(profile_features(operation_id, ranker::PROFILE)),
            pack: Some(ranker_pack.clone()),
            option_values: Some(cpu_opts),
            licences: Some(ranker_base_licences()),
        },
    ];

    #[cfg(feature = "htp")]
    {
        let mut htp_opts = BTreeMap::new();
        htp_opts.insert("accelerator".into(), "npu".into());
        let mut licences = ranker_base_licences();
        licences.push(LicenceInfo {
            name: "Qualcomm AI Stack License (QAIRT HTP runtime)".into(),
            spdx: None,
            applies_to: LicenceAppliesTo::Runtime,
            commercial_use: CommercialUse::Blocked,
            acceptance_required: true,
            text: None,
            permissive_fallback: Some(ranker::PROFILE.into()),
        });
        profiles.push(ProfileEntry {
            profile_id: ranker::npu::PROFILE.into(),
            adapter_id: ADAPTER_ID.into(),
            adapter_version: ADAPTER_VERSION.into(),
            model_assets: ranker::npu::model_refs(),
            semantic_settings: Map::new(),
            default_runtime_hints: Some(RuntimeHints {
                num_threads: Some(ranker::THREADS as u64),
                accelerator: Some(Accelerator::Npu),
                batch_size: None,
                extra: BTreeMap::new(),
            }),
            languages: Some(en_langs.clone()),
            features: Some(profile_features(operation_id, ranker::npu::PROFILE)),
            pack: Some(ranker_pack.clone()),
            option_values: Some(htp_opts),
            licences: Some(licences),
        });
    }

    #[cfg(feature = "gpu")]
    {
        let mut gpu_opts = BTreeMap::new();
        gpu_opts.insert("accelerator".into(), "gpu".into());
        let mut licences = ranker_base_licences();
        licences.push(LicenceInfo {
            name: "Qualcomm AI Stack License (QAIRT GPU runtime)".into(),
            spdx: None,
            applies_to: LicenceAppliesTo::Runtime,
            commercial_use: CommercialUse::Blocked,
            acceptance_required: true,
            text: None,
            permissive_fallback: Some(ranker::PROFILE.into()),
        });
        profiles.push(ProfileEntry {
            profile_id: ranker::gpu::PROFILE.into(),
            adapter_id: ADAPTER_ID.into(),
            adapter_version: ADAPTER_VERSION.into(),
            model_assets: ranker::gpu::model_refs(),
            semantic_settings: Map::new(),
            default_runtime_hints: Some(RuntimeHints {
                num_threads: Some(ranker::THREADS as u64),
                accelerator: Some(Accelerator::Gpu),
                batch_size: None,
                extra: BTreeMap::new(),
            }),
            languages: Some(en_langs),
            features: Some(profile_features(operation_id, ranker::gpu::PROFILE)),
            pack: Some(ranker_pack),
            option_values: Some(gpu_opts),
            licences: Some(licences),
        });
    }

    profiles
}

/// Advertise Contracts v2.0 capabilities for `whisperbook-cast`.
pub fn describe() -> Capabilities {
    let operations = OPERATIONS
        .into_iter()
        .map(|op_id| OperationCapability {
            operation_id: op_id.into(),
            operation_versions: vec![OPERATION_VERSION],
            input_schema_versions: input_schemas(op_id),
            output_schema_versions: vec![output_schema(op_id)],
            features: operation_features(op_id)
                .into_iter()
                .map(str::to_owned)
                .collect(),
            languages: OPERATION_LANGUAGES
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
            media_types: vec!["application/json".into()],
            profiles: build_profiles(op_id),
        })
        .collect();
    Capabilities {
        wire_version: WIRE_VERSION.into(),
        adapter_id: ADAPTER_ID.into(),
        adapter_version: ADAPTER_VERSION.into(),
        transport: Some(TransportKind::InProcess),
        operations,
        diagnostic: false,
    }
}

pub fn neural_configuration() -> Value {
    json!({
        "runtime": "llama-cpp-2@0.1.161",
        "native_revision": "d81235049384534c167caea52b85a694f6103d14",
        "template": "qwen3-instruct2507-chatml-v1",
        "prompt": "source-grounded-basis-speaker-v3",
        "entity_filter": "source-entity-classifier-v2",
        "entity_source_policy": "conservative-person-clues-and-shared-name-guard-v1",
        "entity_filter_batch_candidates": 8,
        "entity_filter_max_output_tokens": 256,
        "entity_filter_system_sha256": store::digest(neural::entity_system_prompt().as_bytes()),
        "context_tokens": 2048,
        "max_output_tokens": 96,
        "sampler": "grammar-then-greedy",
        "cpu_threads": 4,
        "timeout_seconds_per_utterance": 120,
        "timeout_seconds_per_invocation": 600,
        "system_prompt_sha256": store::digest(neural::system_prompt().as_bytes()),
        "context_window": "nearest 9 or fewer complete source spans, shrunk to token budget",
        "speaker_evidence_max_spans": 2,
        "attribution_bases": ["named_reporting", "resolved_reporting", "action_continuation"],
        "evidence_grammar": "complete narration-name anchor first; distinct citations; adjacent grammatical-basis guard; unknown always available",
        "identity_scope": "chapter-slice SHA and chapter; duplicate labels are not accepted identity",
        "neural_operations": ["cast.attribute"],
        "rules_operations": ["cast.segment", "cast.mentions", "cast.reconcile", "cast.describe"]
    })
}

/// Uniform Contracts v2.0 execution handler invoked by `whisperbook-wire` CLI and C ABI.
pub fn handle_execution(wire_ctx: &mut wire::ExecutionContext<'_>) -> wire::Result<()> {
    let threads = wire_ctx
        .invocation
        .request
        .execution_profile
        .runtime_hints
        .as_ref()
        .and_then(|h| h.num_threads)
        .map(|n| n as usize)
        .unwrap_or(ranker::THREADS);
    let ctx = match ExecutionContext::from_wire(
        wire_ctx.store.root(),
        &wire_ctx.invocation.request.input_artifacts,
        wire_ctx.invocation.limits.as_ref(),
        wire_ctx.cancel.clone(),
        threads,
    ) {
        Ok(c) => c,
        Err(e) => {
            wire_ctx.emitter.terminal_error(&store::to_wire_error(&e))?;
            return Ok(());
        }
    };
    wire_ctx
        .emitter
        .progress(0, 1, Some("validating declared input artifacts".into()))?;
    match run(&wire_ctx.invocation.request, &ctx) {
        Ok((output, observations)) => {
            wire_ctx.emitter.artifact(output.clone())?;
            let result = ExecutionResult {
                input_dependencies: wire_ctx.invocation.request.input_artifacts.clone(),
                output_refs: vec![output],
                coverage: Coverage {
                    status: CoverageStatus::Partial,
                    source_ranges: None,
                    missing_ranges: None,
                },
                implementation_provenance: Provenance {
                    adapter_id: ADAPTER_ID.into(),
                    adapter_version: wire_ctx
                        .invocation
                        .request
                        .execution_profile
                        .adapter_version
                        .clone(),
                    execution_profile: wire_ctx.invocation.request.execution_profile.to_semantic(),
                    diagnostic: false,
                },
                quality_observations: quality_observations(
                    &wire_ctx.invocation.request,
                    observations,
                ),
            };
            wire_ctx.emitter.completed(result)?;
        }
        Err(err) => {
            wire_ctx
                .emitter
                .terminal_error(&store::to_wire_error(&err))?;
        }
    }
    Ok(())
}

/// Direct in-process execution helper returning all emitted Contracts v2.0 events.
pub fn execute(invocation: &Invocation, context: &ExecutionContext) -> Vec<Event> {
    let mut sink = CollectingSink::default();
    let mut emitter = EventEmitter::new(
        &mut sink,
        invocation.execution_id.clone(),
        invocation.attempt_id.clone(),
    );
    let _ = emitter.progress(0, 1, Some("validating declared input artifacts".into()));
    match run(&invocation.request, context) {
        Ok((output, observations)) => {
            let _ = emitter.artifact(output.clone());
            let result = ExecutionResult {
                input_dependencies: invocation.request.input_artifacts.clone(),
                output_refs: vec![output],
                coverage: Coverage {
                    status: CoverageStatus::Partial,
                    source_ranges: None,
                    missing_ranges: None,
                },
                implementation_provenance: Provenance {
                    adapter_id: ADAPTER_ID.into(),
                    adapter_version: invocation.request.execution_profile.adapter_version.clone(),
                    execution_profile: invocation.request.execution_profile.to_semantic(),
                    diagnostic: false,
                },
                quality_observations: quality_observations(&invocation.request, observations),
            };
            let _ = emitter.completed(result);
        }
        Err(err) => {
            let _ = emitter.terminal_error(&store::to_wire_error(&err));
        }
    }
    sink.events().to_vec()
}

fn quality_observations(req: &Request, extra: Vec<Value>) -> Vec<QualityObservation> {
    let mut out = Vec::new();
    if req.execution_profile.profile_id == neural::PROFILE && req.operation_id == "cast.attribute" {
        out.push(QualityObservation {
            code: "offline_neural_attribution".into(),
            severity: QualitySeverity::Info,
            message: format!(
                "Pinned local Qwen3 classifies name candidates, then attributes using at most 9 complete neighbouring source spans per utterance, shrunk to the token budget. Experimental, uncalibrated proposals; confidence null. Speaker prompt SHA-256 {}; entity-filter prompt SHA-256 {}.",
                store::digest(neural::system_prompt().as_bytes()),
                store::digest(neural::entity_system_prompt().as_bytes())
            ),
        });
    } else if req.execution_profile.profile_id == neural::PROFILE {
        out.push(QualityObservation {
            code: "structural_rules".into(),
            severity: QualitySeverity::Info,
            message: "This operation uses structural rules under the explicit neural profile. Model-backed name validation and speaker attribution run only in cast.attribute; character descriptions remain text-grounded rules.".into(),
        });
    } else {
        out.push(QualityObservation {
            code: "rule_baseline".into(),
            severity: QualitySeverity::Info,
            message: "Evidence-based EN/FR chapter-slice rules; unresolved identity and speaker ambiguity remain explicit.".into(),
        });
    }
    for v in extra {
        if let (Some(code), Some(message)) = (
            v.get("code").and_then(Value::as_str),
            v.get("message").and_then(Value::as_str),
        ) {
            let severity = match v.get("severity").and_then(Value::as_str) {
                Some("warning") => QualitySeverity::Warning,
                Some("error") => QualitySeverity::Error,
                _ => QualitySeverity::Info,
            };
            out.push(QualityObservation {
                code: code.to_string(),
                message: message.to_string(),
                severity,
            });
        }
    }
    out
}

/// What a host asks `wb_cast_warm` to pre-verify in memory.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarmRequest {
    pub operation_id: String,
    pub payload: Value,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WarmReport {
    pub mention_sets: usize,
}

/// Pre-reads and validates a `cast.reconcile` payload's mention sets into the store's cache.
pub fn warm(root: impl AsRef<std::path::Path>, request: &WarmRequest) -> Result<WarmReport, Error> {
    if request.operation_id != "cast.reconcile" {
        return Err(Error::new(
            "unsupported",
            "only cast.reconcile can be warmed",
        ));
    }
    let payload: ReconcilePayload = decode(request.payload.clone())?;
    let ctx = ExecutionContext::for_warm(root)?;
    let sets = reconcile_inputs(&ctx, &payload)?;
    Ok(WarmReport {
        mention_sets: sets.len(),
    })
}

fn decode<T: serde::de::DeserializeOwned>(v: Value) -> Result<T, Error> {
    serde_json::from_value(v).map_err(|e| Error::new("invalid_request", e.to_string()))
}

/// Checks every `ArtifactRef` nested in a payload has `schema_version == 2`.
fn check_nested_v2_refs(value: &Value) -> Result<(), Error> {
    match value {
        Value::Object(map) => {
            if let (Some(Value::String(id)), Some(Value::Number(ver))) =
                (map.get("schema_id"), map.get("schema_version"))
            {
                if ver.as_u64() != Some(u64::from(ARTIFACT_SCHEMA_VERSION)) {
                    return Err(Error::new(
                        "unsupported",
                        format!(
                            "{id} version {ver} is unsupported; Contracts v2.0 requires schema_version {ARTIFACT_SCHEMA_VERSION}"
                        ),
                    ));
                }
            }
            for v in map.values() {
                check_nested_v2_refs(v)?;
            }
        }
        Value::Array(items) => {
            for item in items {
                check_nested_v2_refs(item)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn read_chapter_slice(ctx: &ExecutionContext, r: &ArtifactRef) -> Result<ChapterSlice, Error> {
    let slice: ChapterSlice = ctx.read_json(r, "whisperbook.chapter_slice")?;
    rules::validate_slice(&slice)?;
    Ok(slice)
}

fn read_context_slices(
    ctx: &ExecutionContext,
    analysed: &ChapterSlice,
    context: &[ArtifactRef],
) -> Result<Vec<(ArtifactRef, ChapterSlice)>, Error> {
    let own: HashSet<&str> = analysed
        .blocks
        .iter()
        .map(|b| b.block_id.as_str())
        .collect();
    let mut out = Vec::new();
    for r in context {
        if r.schema_id == "whisperbook.chapter_slice" {
            let excerpt = read_chapter_slice(ctx, r)?;
            if let Some(repeated) = excerpt
                .blocks
                .iter()
                .find(|b| own.contains(b.block_id.as_str()))
            {
                return Err(Error::new(
                    "invalid_input",
                    format!(
                        "context excerpt contains block {} of the analysed chapter_slice",
                        repeated.block_id
                    ),
                ));
            }
            out.push((r.clone(), excerpt));
        } else {
            // Non-slice context artifacts must still be valid granted artifacts.
            ctx.authorize(r)?;
            let _ = ctx.read_bytes(r)?;
        }
    }
    Ok(out)
}

fn read_segmentation(
    ctx: &ExecutionContext,
    r: &ArtifactRef,
    slice_ref: &ArtifactRef,
    slice: &ChapterSlice,
    index: &rules::SliceIndex,
) -> Result<Segmentation, Error> {
    let seg: Segmentation = ctx.read_json(r, "whisperbook.segmentation")?;
    rules::validate_segmentation_indexed(slice, index, &seg, slice_ref)?;
    Ok(seg)
}

fn read_mentions_validated(
    ctx: &ExecutionContext,
    r: &ArtifactRef,
) -> Result<(Mentions, ChapterSlice, rules::SliceIndex, Segmentation), Error> {
    let mentions: Mentions = ctx.read_json(r, "whisperbook.mentions")?;
    let slice = read_chapter_slice(ctx, &mentions.chapter_slice)?;
    let index = rules::SliceIndex::new(&slice);
    let seg = read_segmentation(
        ctx,
        &mentions.segmentation,
        &mentions.chapter_slice,
        &slice,
        &index,
    )?;
    rules::validate_mentions(&slice, &index, &seg, &mentions)?;
    Ok((mentions, slice, index, seg))
}

fn validate_constraints(
    ctx: &ExecutionContext,
    constraints: Option<&ArtifactRef>,
) -> Result<(), Error> {
    if let Some(r) = constraints {
        let value = ctx.read_json_value(r, "whisperbook.corrections")?;
        let entries = value
            .get("corrections")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::new("invalid_artifact", "corrections array missing"))?;
        if entries
            .iter()
            .any(|c| c.get("kind").and_then(Value::as_str) != Some("speaker"))
        {
            return Err(Error::new(
                "invalid_input",
                "cast constraints carry speaker corrections only",
            ));
        }
    }
    Ok(())
}

type LoadedMentionSet = (
    ArtifactRef,
    Mentions,
    ChapterSlice,
    rules::SliceIndex,
    Segmentation,
);

fn reconcile_inputs(
    ctx: &ExecutionContext,
    p: &ReconcilePayload,
) -> Result<Vec<LoadedMentionSet>, Error> {
    for r in &p.context {
        ctx.authorize(r)?;
        let _ = ctx.read_bytes(r)?;
    }
    validate_constraints(ctx, p.corrections.as_ref())?;
    if let Some(r) = &p.accepted_cast {
        let _ = ctx.read_json_value(r, "whisperbook.cast_snapshot")?;
    }
    let mut sets = vec![];
    for r in &p.mention_sets {
        let (m, slice, index, seg) = read_mentions_validated(ctx, r)?;
        if let Some(scope) = &p.scope {
            if !scope.chapter_ids.contains(&m.chapter_id) {
                return Err(Error::new(
                    "incompatible_inputs",
                    "mention set outside explicit reconciliation scope",
                ));
            }
        }
        sets.push((r.clone(), m, slice, index, seg));
    }
    Ok(sets)
}

fn run(req: &Request, ctx: &ExecutionContext) -> Result<(ArtifactRef, Vec<Value>), Error> {
    ctx.check()?;
    if req.operation_version != OPERATION_VERSION {
        return Err(Error::new(
            "unsupported",
            format!(
                "unsupported operation version {}; expected {OPERATION_VERSION}",
                req.operation_version
            ),
        ));
    }
    if !OPERATIONS.contains(&req.operation_id.as_str()) {
        return Err(Error::new(
            "unsupported",
            "operation not implemented by cast",
        ));
    }
    check_nested_v2_refs(&req.payload)?;

    let p = &req.execution_profile;
    let is_neural = p.profile_id == neural::PROFILE;
    let is_ranker = ranker::is_profile(&p.profile_id);
    if p.adapter_id != ADAPTER_ID
        || p.adapter_version != ADAPTER_VERSION
        || (!is_neural
            && !is_ranker
            && (!p.model_assets.is_empty()
                || !p.semantic_settings.is_empty()
                || !["default", "rules-en-fr-v2"].contains(&p.profile_id.as_str())))
    {
        return Err(Error::new(
            "unsupported",
            "unsupported execution profile, model assets, or semantic_settings",
        ));
    }

    let honoured = profile_features(&req.operation_id, &p.profile_id);
    if let Some(feature) = req.required_features.iter().find(|f| !honoured.contains(f)) {
        return Err(Error::new(
            "unsupported",
            format!(
                "required feature {feature} is not honoured by this operation and profile entry"
            ),
        ));
    }

    if is_neural {
        neural::validate_profile(p)?;
        if p.model_assets.iter().any(|r| !ctx.is_granted(r)) {
            return Err(Error::new(
                "artifact_access_denied",
                "neural model asset is not explicitly granted",
            ));
        }
    }
    if is_ranker {
        ranker::validate_profile(p)?;
        if p.model_assets.iter().any(|r| !ctx.is_granted(r)) {
            return Err(Error::new(
                "artifact_access_denied",
                "ranker model asset is not explicitly granted",
            ));
        }
        #[cfg(not(feature = "htp"))]
        if p.profile_id == ranker::npu::PROFILE {
            return Err(Error::new(
                "unsupported",
                "en-speaker-ranker-v2-htp requires a build with Cargo feature htp",
            ));
        }
        #[cfg(not(feature = "gpu"))]
        if p.profile_id == ranker::gpu::PROFILE {
            return Err(Error::new(
                "unsupported",
                "en-speaker-ranker-v2-gpu requires a build with Cargo feature gpu",
            ));
        }
    }

    let mut observations = vec![];
    let output = match req.operation_id.as_str() {
        "cast.segment" => {
            let payload: SegmentPayload = decode(req.payload.clone())?;
            validate_constraints(ctx, payload.constraints.as_ref())?;
            let slice = read_chapter_slice(ctx, &payload.chapter_slice)?;
            if slice.extent != "chapter" {
                return Err(Error::new(
                    "invalid_artifact",
                    "the analysed chapter_slice must have extent chapter",
                ));
            }
            let _ = read_context_slices(ctx, &slice, &payload.context)?;
            let index = rules::SliceIndex::new(&slice);
            let spans = rules::segment_indexed(&slice, &index, &payload.chapter_id)?;
            ctx.write_json(
                "whisperbook.segmentation",
                &Segmentation {
                    schema_id: "whisperbook.segmentation".into(),
                    schema_version: ARTIFACT_SCHEMA_VERSION,
                    chapter_slice: payload.chapter_slice,
                    chapter_id: payload.chapter_id,
                    spans,
                },
            )?
        }
        "cast.mentions" => {
            let payload: MentionsPayload = decode(req.payload.clone())?;
            validate_constraints(ctx, payload.constraints.as_ref())?;
            let slice = read_chapter_slice(ctx, &payload.chapter_slice)?;
            if slice.extent != "chapter" {
                return Err(Error::new(
                    "invalid_artifact",
                    "the analysed chapter_slice must have extent chapter",
                ));
            }
            let _ = read_context_slices(ctx, &slice, &payload.context)?;
            let index = rules::SliceIndex::new(&slice);
            let seg = read_segmentation(
                ctx,
                &payload.segmentation,
                &payload.chapter_slice,
                &slice,
                &index,
            )?;
            let mut mentions = rules::mentions_indexed(&slice, &index, &seg, is_ranker)?;
            if is_ranker {
                let text: HashMap<&str, &str> = slice
                    .blocks
                    .iter()
                    .map(|b| (b.block_id.as_str(), b.text.as_str()))
                    .collect();
                let mut spans_by_block: HashMap<&str, Vec<&Range>> = HashMap::new();
                for s in &seg.spans {
                    spans_by_block
                        .entry(s.block_id.as_str())
                        .or_default()
                        .push(&s.range);
                }
                mentions = ranker::titles::extend(
                    &seg.chapter_slice.sha256,
                    |b| text.get(b).map(|t| (*t).to_string()),
                    |b, start, end| {
                        spans_by_block
                            .get(b)
                            .is_some_and(|r| r.iter().any(|r| r.start <= start && end <= r.end))
                    },
                    mentions,
                );
            }
            ctx.write_json(
                "whisperbook.mentions",
                &Mentions {
                    schema_id: "whisperbook.mentions".into(),
                    schema_version: ARTIFACT_SCHEMA_VERSION,
                    chapter_slice: payload.chapter_slice,
                    segmentation: payload.segmentation,
                    chapter_id: seg.chapter_id,
                    mentions,
                },
            )?
        }
        "cast.reconcile" => {
            let payload: ReconcilePayload = decode(req.payload.clone())?;
            let mut loaded = reconcile_inputs(ctx, &payload)?;
            // Sort & deduplicate deterministically by mention set SHA-256.
            loaded.sort_by(|a, b| a.0.sha256.cmp(&b.0.sha256));
            loaded.dedup_by(|a, b| a.0 == b.0);
            let mut sets: Vec<(ArtifactRef, Mentions)> = loaded
                .iter()
                .map(|(r, m, _, _, _)| (r.clone(), m.clone()))
                .collect();
            let mut candidates = rules::reconcile_sets(&mut sets)?;
            candidates.base_cast = payload.accepted_cast;
            let texts: Vec<gender::SetText<'_>> = loaded
                .iter()
                .map(|(_, _, slice, index, seg)| gender::SetText {
                    slice,
                    index,
                    spans: &seg.spans,
                })
                .collect();
            gender::annotate(&mut candidates, &sets, &texts);
            ctx.write_json("whisperbook.cast_candidates", &candidates)?
        }
        "cast.attribute" => {
            let payload: AttributePayload = decode(req.payload.clone())?;
            if let Some(r) = &payload.accepted_cast {
                let _ = ctx.read_json_value(r, "whisperbook.cast_snapshot")?;
            }
            validate_constraints(ctx, payload.constraints.as_ref())?;
            let slice = read_chapter_slice(ctx, &payload.chapter_slice)?;
            if slice.extent != "chapter" {
                return Err(Error::new(
                    "invalid_artifact",
                    "the analysed chapter_slice must have extent chapter",
                ));
            }
            let context_slices = read_context_slices(ctx, &slice, &payload.context)?;
            let index = rules::SliceIndex::new(&slice);
            let seg = read_segmentation(
                ctx,
                &payload.segmentation,
                &payload.chapter_slice,
                &slice,
                &index,
            )?;
            let candidates: Candidates =
                ctx.read_json(&payload.cast_candidates, "whisperbook.cast_candidates")?;
            let sets = slice_mention_sets(
                ctx,
                &candidates,
                &payload.chapter_slice,
                &payload.segmentation,
                &slice,
                &index,
                &seg,
            )?;
            if let (Some(base), Some(accepted)) = (&candidates.base_cast, &payload.accepted_cast) {
                if base != accepted {
                    return Err(Error::new(
                        "stale_input",
                        "accepted snapshot differs from candidate proposal base",
                    ));
                }
            }
            if let Some(r) = &payload.prior_attribution {
                let _ = ctx.read_json_value(r, "whisperbook.attribution")?;
            }
            let named = name_candidates(&candidates, &sets);
            let whole_cast = &candidates;
            let named_cast: &Candidates = &named;
            let scoped =
                chapter_candidates(named_cast, &sets, &payload.chapter_slice, &seg.chapter_id);
            let mut decisions = if is_ranker {
                let proposal = ranker::attribute(
                    ctx,
                    &slice,
                    &index,
                    &payload.chapter_slice,
                    &context_slices,
                    &seg,
                    &payload.cast_candidates,
                    named_cast,
                    &scoped,
                    whole_cast,
                    &sets,
                    &req.execution_profile.profile_id,
                )?;
                observations = proposal.observations;
                proposal.decisions
            } else if is_neural {
                let proposal = neural::attribute(ctx, &slice, &seg, &scoped)?;
                observations = proposal.observations;
                proposal.decisions
            } else {
                rules::attribute_indexed(&slice, &index, &seg, &scoped)?
            };
            if let Some(r) = &payload.constraints {
                apply_corrections(
                    ctx,
                    r,
                    payload.accepted_cast.as_ref(),
                    &payload.cast_candidates,
                    &candidates,
                    &seg,
                    &mut decisions,
                )?;
            }
            ctx.write_json(
                "whisperbook.attribution",
                &Attribution {
                    schema_id: "whisperbook.attribution".into(),
                    schema_version: ARTIFACT_SCHEMA_VERSION,
                    chapter_slice: payload.chapter_slice,
                    segmentation: payload.segmentation,
                    cast_candidates: payload.cast_candidates,
                    decisions,
                },
            )?
        }
        "cast.describe" => {
            let payload: DescribePayload = decode(req.payload.clone())?;
            if let Some(r) = &payload.accepted_cast {
                let _ = ctx.read_json_value(r, "whisperbook.cast_snapshot")?;
            }
            validate_constraints(ctx, payload.constraints.as_ref())?;
            let mut context_slices: HashMap<ArtifactRef, ChapterSlice> = HashMap::new();
            for r in &payload.context {
                if r.schema_id == "whisperbook.chapter_slice" {
                    let s = read_chapter_slice(ctx, r)?;
                    context_slices.insert(r.clone(), s);
                } else {
                    ctx.authorize(r)?;
                    let _ = ctx.read_bytes(r)?;
                }
            }
            let cast: Candidates =
                ctx.read_json(&payload.cast_candidates, "whisperbook.cast_candidates")?;
            let mut sets: HashMap<ArtifactRef, Arc<Mentions>> = HashMap::new();
            for r in &cast.mention_sets {
                let m: Mentions = ctx.read_json(r, "whisperbook.mentions")?;
                if !context_slices.contains_key(&m.chapter_slice)
                    && ctx.is_granted(&m.chapter_slice)
                {
                    if let Ok(s) = read_chapter_slice(ctx, &m.chapter_slice) {
                        context_slices.insert(m.chapter_slice.clone(), s);
                    }
                }
                sets.insert(r.clone(), Arc::new(m));
            }
            validate_candidate_evidence(&cast, &sets)?;
            let candidate = cast
                .candidates
                .iter()
                .find(|c| c.candidate_id == payload.candidate_id)
                .ok_or_else(|| Error::new("invalid_request", "candidate_id not found"))?;
            let sheet =
                build_character_sheet(&payload.cast_candidates, candidate, &sets, &context_slices)?;
            ctx.write_json("whisperbook.character_sheet", &sheet)?
        }
        _ => {
            return Err(Error::new(
                "unsupported",
                "operation not implemented by cast",
            ))
        }
    };
    Ok((output, observations))
}

/// Apply host speaker corrections by `span_id == logical_target_id`.
fn apply_corrections(
    ctx: &ExecutionContext,
    r: &ArtifactRef,
    accepted_cast: Option<&ArtifactRef>,
    candidates_ref: &ArtifactRef,
    cast: &Candidates,
    seg: &Segmentation,
    decisions: &mut [Decision],
) -> Result<(), Error> {
    let corrections = ctx.read_json_value(r, "whisperbook.corrections")?;
    let accepted = match accepted_cast {
        Some(acc) => Some(ctx.read_json_value(acc, "whisperbook.cast_snapshot")?),
        None => None,
    };
    if let (Some(base), Some(snapshot)) = (&cast.base_cast, accepted_cast) {
        if base != snapshot {
            return Err(Error::new(
                "stale_input",
                "accepted snapshot differs from candidate proposal base",
            ));
        }
    }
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
        let affected: Vec<usize> = seg
            .spans
            .iter()
            .enumerate()
            .filter(|(_, span)| span.span_id == target)
            .map(|(i, _)| i)
            .collect();
        for &i in &affected {
            let span = &seg.spans[i];
            decisions[i] = Decision::unknown(span.span_id.clone(), None, vec![], vec![]);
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
                            decisions[i] = Decision::candidate(
                                span.span_id.clone(),
                                candidate.to_string(),
                                None,
                                vec![],
                                vec![SupportingSpan {
                                    block_id: span.block_id.clone(),
                                    range: span.range.clone(),
                                }],
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Text-grounded `cast.describe`: extracts `age_hint`, `role_hint`, and bounded `descriptors`
/// strictly from the candidate's labels and narration context around its mentions.
fn build_character_sheet(
    cast_candidates: &ArtifactRef,
    candidate: &Candidate,
    sets: &HashMap<ArtifactRef, Arc<Mentions>>,
    slices: &HashMap<ArtifactRef, ChapterSlice>,
) -> Result<CharacterSheet, Error> {
    let mut evidence: Vec<MentionEvidence> = Vec::new();
    let mut contexts: Vec<String> = Vec::new();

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
            .ok_or_else(|| Error::new("invalid_artifact", "candidate evidence mention missing"))?;
        evidence.push(e.clone());
        if let Some(slice) = slices.get(&set.chapter_slice) {
            if let Some(block) = slice.blocks.iter().find(|b| b.block_id == m.block_id) {
                let lo = floor_boundary(&block.text, m.range.start.saturating_sub(100));
                let hi = ceil_boundary(&block.text, (m.range.end + 120).min(block.text.len()));
                contexts.push(block.text[lo..hi].to_lowercase());
            }
        }
    }

    evidence.sort_by(|a, b| {
        (&a.mentions.sha256, &a.mention_id).cmp(&(&b.mentions.sha256, &b.mention_id))
    });
    evidence.dedup();

    let traits = extract_traits(candidate, &contexts);
    let gender_str = match candidate.gender {
        Gender::Female => "female (from text)",
        Gender::Male => "male (from text)",
        Gender::Unknown => "unknown",
    };

    let mut parts = vec![format!(
        "Mentioned as {} across {} evidence mention(s). Gender: {gender_str}.",
        candidate.labels.join(" / "),
        evidence.len()
    )];
    if let Some(ref role) = traits.role_hint {
        parts.push(format!("Role hint: {role}."));
    }
    if let Some(ref age) = traits.age_hint {
        parts.push(format!("Age hint: {age}."));
    }
    if let Some(ref descs) = traits.descriptors {
        if !descs.is_empty() {
            parts.push(format!("Observed descriptors: {}.", descs.join(", ")));
        }
    }
    parts
        .push("Canonical identity and voice choice remain provisional pending host review.".into());

    Ok(CharacterSheet {
        schema_id: "whisperbook.character_sheet".into(),
        schema_version: ARTIFACT_SCHEMA_VERSION,
        cast_candidates: cast_candidates.clone(),
        candidate_id: candidate.candidate_id.clone(),
        description: parts.join(" "),
        traits: (!traits.is_empty()).then_some(traits),
        evidence,
    })
}

fn floor_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

fn contains_word(haystack: &str, word: &str) -> bool {
    haystack.match_indices(word).any(|(start, _)| {
        let before = haystack[..start].chars().next_back();
        let after = haystack[start + word.len()..].chars().next();
        !before.is_some_and(char::is_alphanumeric) && !after.is_some_and(char::is_alphanumeric)
    })
}

fn extract_traits(candidate: &Candidate, contexts: &[String]) -> CharacterTraits {
    const ROLE_MAP: &[(&str, &str)] = &[
        ("doctor", "doctor"),
        ("dr.", "doctor"),
        ("docteur", "doctor"),
        ("surgeon", "surgeon"),
        ("physician", "doctor"),
        ("captain", "captain"),
        ("capitaine", "captain"),
        ("colonel", "colonel"),
        ("general", "general"),
        ("général", "general"),
        ("inspector", "inspector"),
        ("detective", "detective"),
        ("professor", "professor"),
        ("nurse", "nurse"),
        ("abbé", "clergy"),
        ("reverend", "clergy"),
        ("king", "royalty"),
        ("queen", "royalty"),
        ("prince", "royalty"),
        ("princess", "royalty"),
        ("roi", "royalty"),
        ("reine", "royalty"),
        ("duke", "noble"),
        ("duchess", "noble"),
        ("count", "noble"),
        ("countess", "noble"),
        ("comte", "noble"),
        ("comtesse", "noble"),
        ("baron", "noble"),
        ("baronne", "noble"),
        ("marquis", "noble"),
        ("marquise", "noble"),
        ("lady", "noble"),
        ("lord", "noble"),
        ("servant", "servant"),
        ("butler", "servant"),
        ("maid", "servant"),
        ("sailor", "sailor"),
        ("marin", "sailor"),
    ];

    const DESCRIPTOR_LIST: &[&str] = &[
        "tall",
        "short",
        "thin",
        "stout",
        "pale",
        "gentle",
        "stern",
        "calm",
        "quiet",
        "soft",
        "hoarse",
        "deep",
        "sharp",
        "cheerful",
        "nervous",
        "grave",
        "tired",
        "weary",
        "grand",
        "petit",
        "pâle",
        "doux",
        "douce",
        "calme",
        "sévère",
        "nerveux",
        "nerveuse",
        "souriant",
        "souriante",
        "fatigué",
        "fatiguée",
    ];

    let mut role_hint: Option<String> = None;
    for label in &candidate.labels {
        let lower = label.to_lowercase();
        for &(kw, canonical) in ROLE_MAP {
            if kw.ends_with('.') {
                if lower.starts_with(kw) {
                    role_hint = Some(canonical.to_string());
                    break;
                }
            } else if contains_word(&lower, kw) {
                role_hint = Some(canonical.to_string());
                break;
            }
        }
        if role_hint.is_some() {
            break;
        }
    }

    let mut child_hits = 0usize;
    let mut young_hits = 0usize;
    let mut older_hits = 0usize;
    let mut adult_hits = 0usize;
    let mut descriptors: BTreeSet<String> = BTreeSet::new();

    for ctx in contexts {
        if role_hint.is_none() {
            for &(kw, canonical) in ROLE_MAP {
                if !kw.ends_with('.') && contains_word(ctx, kw) {
                    role_hint = Some(canonical.to_string());
                    break;
                }
            }
        }
        if ["child", "boy", "girl", "enfant", "garçon", "fillette"]
            .iter()
            .any(|w| contains_word(ctx, w))
        {
            child_hits += 1;
        }
        if [
            "young",
            "youth",
            "teenager",
            "jeune",
            "jeune homme",
            "jeune fille",
        ]
        .iter()
        .any(|w| contains_word(ctx, w))
        {
            young_hits += 1;
        }
        if [
            "old",
            "elderly",
            "aged",
            "grey-haired",
            "gray-haired",
            "white-haired",
            "vieux",
            "vieille",
            "âgé",
            "âgée",
            "vieillard",
            "grandfather",
            "grandmother",
            "grand-père",
            "grand-mère",
        ]
        .iter()
        .any(|w| contains_word(ctx, w))
        {
            older_hits += 1;
        }
        if ["middle-aged", "adult", "âge mûr"]
            .iter()
            .any(|w| contains_word(ctx, w))
        {
            adult_hits += 1;
        }
        for &d in DESCRIPTOR_LIST {
            if descriptors.len() < 8 && contains_word(ctx, d) {
                descriptors.insert(d.to_string());
            }
        }
    }

    let age_hint = {
        let counts = [
            ("child", child_hits),
            ("young", young_hits),
            ("adult", adult_hits),
            ("older", older_hits),
        ];
        let max = counts.iter().map(|(_, c)| *c).max().unwrap_or(0);
        if max == 0 {
            None
        } else {
            let winners: Vec<&str> = counts
                .iter()
                .filter(|(_, c)| *c == max)
                .map(|(k, _)| *k)
                .collect();
            if winners.len() == 1 {
                Some(winners[0].to_string())
            } else {
                None
            }
        }
    };

    let descriptors = if descriptors.is_empty() {
        None
    } else {
        Some(descriptors.into_iter().collect())
    };

    CharacterTraits {
        age_hint,
        role_hint,
        descriptors,
    }
}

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

pub(crate) fn chapter_candidates(
    cast: &Candidates,
    sets: &HashMap<ArtifactRef, Arc<Mentions>>,
    slice_ref: &ArtifactRef,
    chapter: &str,
) -> Candidates {
    let scoped_sets: HashSet<_> = cast
        .mention_sets
        .iter()
        .filter(|reference| {
            sets.get(*reference)
                .is_some_and(|m| m.chapter_slice == *slice_ref && m.chapter_id == chapter)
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

fn slice_mention_sets(
    ctx: &ExecutionContext,
    cast: &Candidates,
    analysed: &ArtifactRef,
    segmentation: &ArtifactRef,
    slice: &ChapterSlice,
    index: &rules::SliceIndex,
    seg: &Segmentation,
) -> Result<HashMap<ArtifactRef, Arc<Mentions>>, Error> {
    let mut sets = HashMap::new();
    for r in &cast.mention_sets {
        let mentions: Mentions = ctx.read_json(r, "whisperbook.mentions")?;
        if mentions.chapter_slice == *analysed && mentions.segmentation == *segmentation {
            rules::validate_mentions(slice, index, seg, &mentions)?;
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
mod tests {
    use super::*;

    #[test]
    fn explicit_approved_correction_restores_candidate() {
        let dir = tempfile::tempdir().unwrap();
        let writer = ExecutionContext::new(dir.path(), vec![]).unwrap();
        let original = Candidates {
            schema_id: "whisperbook.cast_candidates".into(),
            schema_version: ARTIFACT_SCHEMA_VERSION,
            mention_sets: vec![],
            base_cast: None,
            candidates: vec![
                Candidate {
                    candidate_id: "original-c0".into(),
                    labels: vec!["Mira".into()],
                    evidence: vec![],
                    gender: Gender::Female,
                },
                Candidate {
                    candidate_id: "original-c1".into(),
                    labels: vec!["Idris".into()],
                    evidence: vec![],
                    gender: Gender::Male,
                },
            ],
            storyteller_gender: Gender::Unknown,
        };
        let candidates = writer
            .write_json("whisperbook.cast_candidates", &original)
            .unwrap();
        let accepted = writer
            .write_json(
                "whisperbook.cast_snapshot",
                &json!({
                    "schema_id": "whisperbook.cast_snapshot",
                    "schema_version": ARTIFACT_SCHEMA_VERSION,
                    "bindings": [{
                        "logical_character_id": "approved-mira",
                        "cast_candidates": candidates,
                        "candidate_id": "original-c0"
                    }]
                }),
            )
            .unwrap();
        let corrections = writer
            .write_json(
                "whisperbook.corrections",
                &json!({
                    "schema_id": "whisperbook.corrections",
                    "schema_version": ARTIFACT_SCHEMA_VERSION,
                    "corrections": [{
                        "kind": "speaker",
                        "logical_target_id": "s",
                        "value": "approved-mira"
                    }]
                }),
            )
            .unwrap();
        let seg = Segmentation {
            schema_id: "whisperbook.segmentation".into(),
            schema_version: ARTIFACT_SCHEMA_VERSION,
            chapter_slice: candidates.clone(),
            chapter_id: "ch".into(),
            spans: vec![Span {
                span_id: "s".into(),
                block_id: "b".into(),
                range: Range { start: 0, end: 5 },
                kind: "dialogue".into(),
            }],
        };
        let mut decisions = vec![Decision::candidate(
            "s".into(),
            "original-c1".into(),
            None,
            vec![],
            vec![],
        )];
        let ctx = ExecutionContext::new(
            dir.path(),
            vec![candidates.clone(), accepted.clone(), corrections.clone()],
        )
        .unwrap();
        apply_corrections(
            &ctx,
            &corrections,
            Some(&accepted),
            &candidates,
            &original,
            &seg,
            &mut decisions,
        )
        .unwrap();
        assert_eq!(decisions[0].speaker_kind, SpeakerKind::Candidate);
        assert_eq!(decisions[0].candidate_id.as_deref(), Some("original-c0"));
        assert!(decisions[0].confidence.is_none());
        assert!(decisions[0].gender_hint.is_none());
    }

    #[test]
    fn wire_error_mapping_preserves_normative_codes() {
        for (domain, expected) in [
            ("invalid_model_output", wire::ErrorCode::Unavailable),
            ("model_inference", wire::ErrorCode::Unavailable),
            ("model_timeout", wire::ErrorCode::Unavailable),
            ("model_output_limit", wire::ErrorCode::ResourceExhausted),
            ("artifact_integrity", wire::ErrorCode::IntegrityFailure),
            ("artifact_access_denied", wire::ErrorCode::InvalidInput),
            ("stale_input", wire::ErrorCode::Conflict),
            ("unsupported", wire::ErrorCode::Unsupported),
            ("cancelled", wire::ErrorCode::Cancelled),
        ] {
            let wire_err = store::to_wire_error(&Error::new(domain, "synthetic failure"));
            assert_eq!(wire_err.code, expected);
        }
    }
}
