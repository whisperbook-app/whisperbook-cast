//! Standalone EN/FR cast proposals with explicit rules and pinned offline neural attribution.
mod ffi;
mod inputs;
use inputs::InputSession;
mod neural;
pub use neural::{
    model_ref as neural_model_ref, unload_model as unload_neural_model, NeuralEngine,
};
mod rules;
mod store;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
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
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Candidates {
    pub schema_id: String,
    pub schema_version: u32,
    pub mention_sets: Vec<ArtifactRef>,
    pub base_cast: Option<ArtifactRef>,
    pub candidates: Vec<Candidate>,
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

pub fn describe() -> Value {
    let operations = [
        ("cast.segment",vec!["reading_book"],"segmentation"),
        ("cast.mentions",vec!["reading_book","segmentation"],"mentions"),
        ("cast.reconcile",vec!["mentions","cast_snapshot","corrections"],"cast_candidates"),
        ("cast.attribute",vec!["reading_book","segmentation","cast_candidates","corrections","cast_snapshot","attribution"],"attribution"),
        ("cast.describe",vec!["cast_candidates","mentions"],"character_sheet")
    ].into_iter().map(|(operation_id,inputs,output)| json!({
        "operation_id":operation_id,"operation_versions":[1],
        "input_schema_versions":inputs.into_iter().map(|s|json!({"schema_id":format!("whisperbook.{s}"),"versions":[1]})).collect::<Vec<_>>(),
        "output_schema_versions":[{"schema_id":format!("whisperbook.{output}"),"versions":[1]}],
        "features":if operation_id == "cast.attribute" {vec!["en-fr-rule-baseline", "offline-neural-attribution"]} else {vec!["en-fr-rule-baseline"]},"languages":["en","fr","en-US","en-GB","fr-FR"],"media_types":["application/json"],
        "profiles":[{"profile_id":"default","adapter_id":"whisperbook-cast","adapter_version":"1.0.0","model_assets":[],"settings":{}},{"profile_id":"rules-en-fr-v1","adapter_id":"whisperbook-cast","adapter_version":"1.0.0","model_assets":[],"settings":{}},{"profile_id":neural::PROFILE,"adapter_id":"whisperbook-cast","adapter_version":"1.0.0","model_assets":[neural::model_ref()],"settings":{}}]
    })).collect::<Vec<_>>();
    json!({"wire_version":"1.0.0","adapter_id":"whisperbook-cast","adapter_version":"1.0.0","operations":operations,"diagnostic":false})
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
                json!({"type":"completed","result":{"input_dependencies":invocation.request.input_artifacts,"output_refs":[output],"coverage":{"status":"partial"},"implementation_provenance":{"adapter_id":"whisperbook-cast","adapter_version":"1.0.0","execution_profile":invocation.request.execution_profile,"diagnostic":false},"quality_observations":quality_observations(&invocation.request, observations)}}),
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
    if req.input_artifacts != ctx.grants() {
        return Err(Error::new(
            "artifact_access_denied",
            "context grants differ from invocation",
        ));
    }
    if req
        .required_features
        .iter()
        .any(|s| s != "en-fr-rule-baseline" && s != "offline-neural-attribution")
    {
        return Err(Error::new(
            "unsupported",
            "required feature is not implemented",
        ));
    }
    let p = &req.execution_profile;
    if p.profile_id == "neural-qwen3-4b-instruct-q4-v2" {
        return Err(Error::new("unsupported", "neural v2 is retired in adapter 1.0.0; explicitly choose the v3 profile to produce a new proposal. Existing accepted identities are not changed."));
    }
    if p.adapter_id != "whisperbook-cast"
        || p.adapter_version != "1.0.0"
        || (p.profile_id != neural::PROFILE
            && (!p.model_assets.is_empty()
                || !p.settings.is_empty()
                || !["default", "rules-en-fr-v1"].contains(&p.profile_id.as_str())))
    {
        return Err(Error::new(
            "unsupported",
            "unsupported execution profile, model assets, or settings",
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
    if (!neural || req.operation_id != "cast.attribute")
        && req
            .required_features
            .iter()
            .any(|f| f == "offline-neural-attribution")
    {
        return Err(Error::new(
            "unsupported",
            "offline-neural-attribution requires cast.attribute with the neural profile",
        ));
    }
    let mut observations = vec![];
    let output = match req.operation_id.as_str() {
        "cast.segment" => {
            let p: SegmentPayload = decode(req.payload.clone())?;
            validate_aux(inputs, &p.context, p.constraints.as_ref())?;
            let book = inputs.reading(&p.reading_book)?;
            let spans = rules::segment_indexed(&book, &book.index, &p.chapter_id)?;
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
        "cast.mentions" => {
            let p: MentionsPayload = decode(req.payload.clone())?;
            validate_aux(inputs, &p.context, p.constraints.as_ref())?;
            let book = inputs.reading(&p.reading_book)?;
            let seg = inputs.segmentation(&p.segmentation, &p.reading_book)?;
            let mentions = rules::mentions_indexed(&book, &book.index, &seg)?;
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
        "cast.reconcile" => {
            let p: ReconcilePayload = decode(req.payload.clone())?;
            validate_aux(inputs, &p.context, p.corrections.as_ref())?;
            if let Some(r) = &p.accepted_cast {
                let _: Value = read(inputs, r, "whisperbook.cast_snapshot")?;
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
            let mut candidates = rules::reconcile(sets)?;
            candidates.base_cast = p.accepted_cast;
            ctx.write_json("whisperbook.cast_candidates", &candidates)
        }
        "cast.attribute" => {
            let p: AttributePayload = decode(req.payload.clone())?;
            if let Some(r) = &p.accepted_cast {
                let _: Value = read(inputs, r, "whisperbook.cast_snapshot")?;
            }
            validate_aux(inputs, &p.context, p.constraints.as_ref())?;
            let book = inputs.reading(&p.reading_book)?;
            let seg = inputs.segmentation(&p.segmentation, &p.reading_book)?;
            let candidates: Candidates =
                read(inputs, &p.cast_candidates, "whisperbook.cast_candidates")?;
            validate_candidates(inputs, &candidates)?;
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
            let scoped = chapter_candidates(inputs, &candidates, &p.reading_book, &seg.chapter_id)?;
            let mut decisions = if neural {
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
                rules::attribute_indexed(&book, &book.index, &seg, &scoped)?
            };
            if let Some(r) = &p.constraints {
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
            let decisions = decisions
                .into_iter()
                .map(decode)
                .collect::<Result<Vec<Decision>, Error>>()?;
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
        "cast.describe" => {
            let p: DescribePayload = decode(req.payload.clone())?;
            if let Some(r) = &p.accepted_cast {
                let _: Value = read(inputs, r, "whisperbook.cast_snapshot")?;
            }
            validate_aux(inputs, &p.context, p.constraints.as_ref())?;
            let cast: Candidates = read(inputs, &p.cast_candidates, "whisperbook.cast_candidates")?;
            validate_candidates(inputs, &cast)?;
            let candidate = cast
                .candidates
                .iter()
                .find(|c| c.candidate_id == p.candidate_id)
                .ok_or_else(|| Error::new("invalid_request", "candidate_id not found"))?;
            let mut evidence = vec![];
            for e in &candidate.evidence {
                let set: Mentions = read(inputs, &e.mentions, "whisperbook.mentions")?;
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
            ctx.write_json("whisperbook.character_sheet",&CharacterSheet {schema_id:"whisperbook.character_sheet".into(),schema_version:1,cast_candidates:p.cast_candidates,candidate_id:p.candidate_id,description:format!("Mentioned as {}. Gender: unknown. Age: unknown. Identity and voice characteristics require host review.",candidate.labels.join(" / ")),evidence})
        }
        _ => Err(Error::new(
            "unsupported",
            "operation not implemented by cast",
        )),
    };
    output.map(|artifact| (artifact, observations))
}

fn validate_aux(
    inputs: &mut InputSession<'_>,
    context: &[ArtifactRef],
    constraints: Option<&ArtifactRef>,
) -> Result<(), Error> {
    for r in context {
        inputs.verified.json(r)?;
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
            return Err(Error::new(
                "unsupported",
                "cast baseline supports speaker constraints only",
            ));
        }
    }
    Ok(())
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
    let corrections: Value = read(inputs, r, "whisperbook.corrections")?;
    let accepted = match accepted_cast {
        Some(r) => Some(read::<Value>(inputs, r, "whisperbook.cast_snapshot")?),
        None => None,
    };
    let cast: Candidates = read(inputs, candidates_ref, "whisperbook.cast_candidates")?;
    if let (Some(base), Some(snapshot)) = (&cast.base_cast, accepted_cast) {
        if base != snapshot {
            return Err(Error::new(
                "stale_input",
                "accepted snapshot differs from candidate proposal base",
            ));
        }
    }
    let raw: Value = read(inputs, &book.raw_book, "whisperbook.raw_book")?;
    let source = raw.get("source_snapshot");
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
                let block = book
                    .blocks
                    .iter()
                    .find(|b| b.block_id == span.block_id)
                    .unwrap();
                !quote.is_empty()
                    && source == anchor_source
                    && block.text[span.range.start..span.range.end].contains(quote)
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

fn validated_mentions(
    inputs: &mut InputSession<'_>,
    r: &ArtifactRef,
) -> Result<std::sync::Arc<Mentions>, Error> {
    inputs.mentions(r)
}
// Only explicit mention evidence scopes a name cluster to a chapter. Identical
// labels in another chapter are not proof of the same character.
fn chapter_candidates(
    inputs: &mut InputSession<'_>,
    cast: &Candidates,
    reading: &ArtifactRef,
    chapter: &str,
) -> Result<Candidates, Error> {
    let mut scoped_sets = std::collections::HashSet::new();
    for reference in &cast.mention_sets {
        let mentions = inputs.mentions(reference)?;
        if mentions.reading_book == *reading && mentions.chapter_id == chapter {
            scoped_sets.insert(reference.clone());
        }
    }
    Ok(Candidates {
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
    })
}
fn validate_candidates(inputs: &mut InputSession<'_>, cast: &Candidates) -> Result<(), Error> {
    let mut sets = std::collections::HashMap::new();
    for r in &cast.mention_sets {
        sets.insert(r.clone(), validated_mentions(inputs, r)?);
    }
    let mention_indexes: std::collections::HashMap<_, _> = sets
        .iter()
        .map(|(r, set)| {
            (
                r.clone(),
                set.mentions
                    .iter()
                    .map(|m| (m.mention_id.as_str(), m))
                    .collect::<std::collections::HashMap<_, _>>(),
            )
        })
        .collect();
    let mut ids = std::collections::HashSet::new();
    for c in &cast.candidates {
        if !ids.insert(&c.candidate_id) || c.labels.is_empty() || c.evidence.is_empty() {
            return Err(Error::new(
                "invalid_artifact",
                "candidate missing labels/evidence or duplicate ID",
            ));
        }
        let labels: std::collections::HashSet<_> =
            c.labels.iter().map(|l| l.to_lowercase()).collect();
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
            if m.kind != "name" || !labels.contains(&m.text.to_lowercase()) {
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
                },
                Candidate {
                    candidate_id: "original-c1".into(),
                    labels: vec!["Idris".into()],
                    evidence: vec![],
                },
            ],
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
