//! Authored smoke probes. Model root must contain objects/<pinned model SHA>.
use serde_json::json;
use std::time::Instant;
use whisperbook_cast::*;
fn main() {
    let root = std::env::args()
        .nth(1)
        .expect("usage: neural_probe MODEL_STORE");
    let ctx = ExecutionContext::new(root, vec![neural_model_ref()]).unwrap();
    let engine = NeuralEngine { context: &ctx };
    let dummy = ArtifactRef {
        schema_id: "whisperbook.chapter_slice".into(),
        schema_version: ARTIFACT_SCHEMA_VERSION,
        sha256: "a".repeat(64),
        media_type: "application/json".into(),
        byte_length: 1,
    };
    for (language,text,wanted) in [
        ("en","Alice was the only woman in the room. Bob was the only man. She turned to him and said, \"we should leave now.\"",Some("Alice")),
        ("fr","Élodie était la seule femme dans la pièce. Marc était le seul homme. Elle se tourna vers lui et déclara : « nous devons partir. »",Some("Élodie")),
        ("en","Alice and Bob stood by the door. \"we should leave now.\"",None),
        ("fr","Élodie et Marc attendaient devant la porte. « nous devons partir. »",None),
        ("en","Mira and Idris waited in silence. \"Everyone must leave.\"",None),
        ("fr","Sofia et Noé attendaient. « Chacun doit partir. »",None),
        ("en","Rose greeted Hope. \"we should leave,\" Rose announced.",Some("Rose")),
        ("fr","Blanche salua Fleur. « nous partons », déclara Fleur.",Some("Fleur")),
    ] {
        let slice = ChapterSlice {
            schema_id: "whisperbook.chapter_slice".into(),
            schema_version: ARTIFACT_SCHEMA_VERSION,
            chapter_id: "ch".into(),
            title: "Authored neural probe".into(),
            language: language.into(),
            extent: "chapter".into(),
            blocks: vec![SliceBlock {
                block_id: "b".into(),
                text: text.into(),
                role: "narration".into(),
                language: None,
                language_ranges: None,
                style_ranges: None,
            }],
        };
        let seg = Segmentation {
            schema_id: "whisperbook.segmentation".into(),
            schema_version: ARTIFACT_SCHEMA_VERSION,
            chapter_slice: dummy.clone(),
            chapter_id: "ch".into(),
            spans: engine.segment(&slice, "ch").unwrap(),
        };
        let mentions = Mentions {
            schema_id: "whisperbook.mentions".into(),
            schema_version: ARTIFACT_SCHEMA_VERSION,
            chapter_slice: dummy.clone(),
            segmentation: dummy.clone(),
            chapter_id: "ch".into(),
            mentions: engine.mentions(&slice, &seg).unwrap(),
        };
        let candidates = engine.reconcile(vec![(dummy.clone(), mentions)]).unwrap();
        let began = Instant::now();
        let decisions = engine.attribute(&slice, &seg, &candidates).unwrap();
        let d=decisions.iter().find(|d|!matches!(d.speaker_kind,SpeakerKind::Narrator)).unwrap();
        let actual=d.candidate_id.as_ref().map(|id|candidates.candidates.iter().find(|c|&c.candidate_id==id).unwrap().labels[0].as_str());
        println!("{}",json!({"language":language,"source":text,"expected":wanted,"actual":actual,"seconds":began.elapsed().as_secs_f64(),"peak_rss_bytes":peak_rss_bytes(),"decision":d}));
        // Report semantic errors as data so all authored cases run.
        assert!(d.confidence.is_none());
    }
}

#[cfg(unix)]
fn peak_rss_bytes() -> Option<u64> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: getrusage initializes the complete valid rusage value on success.
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return None;
    }
    let rss = unsafe { usage.assume_init() }.ru_maxrss as u64;
    #[cfg(target_os = "macos")]
    {
        Some(rss)
    }
    #[cfg(not(target_os = "macos"))]
    {
        Some(rss * 1024)
    }
}
#[cfg(not(unix))]
fn peak_rss_bytes() -> Option<u64> {
    None
}
