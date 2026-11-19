//! A scene as the ONNX graph reads it, ported from whisperbook-speaker-model `train/ranker.py`
//! (`Encoded`, `pool_matrix`) and `compress/onnx_ranker.py` (`tensors`): the token ids, then the
//! mean-pooling matrices over the tokens of each span, turn, roster name and mention, and the
//! facts per (span, candidate).

use super::scenes::{Scene, NFACTS};
use super::tokenizer::{Encoding, Tokenizer, TokenizerError};
use std::collections::HashMap;

const DEFAULT_FACTS: [f32; NFACTS] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

/// The graph's inputs for one scene, row-major. `kept` holds, per row of the span matrices, the
/// index of its span in `scene.spans`: a span with no token left after truncation has no row.
pub(crate) struct Inputs {
    pub ids: Vec<i64>,
    pub tokens: usize,
    pub spans: usize,
    pub names: usize,
    pub span_pool: Vec<f32>,
    pub para_pool: Vec<f32>,
    pub name_pool: Vec<f32>,
    pub mention_pool: Vec<f32>,
    pub facts: Vec<f32>,
    pub has_mention: Vec<f32>,
    pub kept: Vec<usize>,
}

/// The tokens whose character range overlaps `[a, b)`, as `Encoded.tokens` finds them.
struct Index<'e> {
    content: Vec<(usize, usize, usize)>,
    ends: Vec<usize>,
    _enc: &'e Encoding,
}

impl<'e> Index<'e> {
    fn new(enc: &'e Encoding) -> Self {
        let content: Vec<_> = enc
            .offsets
            .iter()
            .enumerate()
            .filter(|(_, (a, b))| b > a)
            .map(|(t, &(a, b))| (t, a, b))
            .collect();
        let ends = content.iter().map(|&(_, _, b)| b).collect();
        Self {
            content,
            ends,
            _enc: enc,
        }
    }
    fn tokens(&self, a: usize, b: usize) -> Vec<usize> {
        let mut k = self.ends.partition_point(|&e| e <= a); // bisect_right
        let mut out = Vec::new();
        while k < self.content.len() && self.content[k].1 < b {
            out.push(self.content[k].0);
            k += 1;
        }
        out
    }
}

/// `pool_matrix`: one row per group, `1 / len(group)` at each of its tokens (assigned, as torch's
/// indexed assignment does, so a repeated token keeps one share).
fn pool(groups: &[Vec<usize>], tokens: usize) -> Vec<f32> {
    let mut m = vec![0f32; groups.len() * tokens];
    for (i, g) in groups.iter().enumerate() {
        if g.is_empty() {
            continue;
        }
        let w = 1.0 / g.len() as f32;
        for &t in g {
            m[i * tokens + t] = w;
        }
    }
    m
}

/// Encodes `"<name> | <name> | …\n\n<text>"`, truncated to `max_len` tokens.
pub(crate) fn encode(
    scene: &Scene,
    tok: &Tokenizer,
    max_len: usize,
) -> Result<Inputs, TokenizerError> {
    let mut head = String::new();
    let mut ranges = Vec::new();
    let mut pos = 0;
    for (i, name) in scene.roster.iter().enumerate() {
        if i > 0 {
            head.push_str(" | ");
            pos += 3;
        }
        let n = name.chars().count();
        ranges.push((pos, pos + n));
        head.push_str(name);
        pos += n;
    }
    let shift = pos + 2;
    let enc = tok.encode(&format!("{head}\n\n{}", scene.text), max_len)?;
    let index = Index::new(&enc);
    let tokens = enc.ids.len();
    let roster_tokens: Vec<Vec<usize>> = ranges.iter().map(|&(a, b)| index.tokens(a, b)).collect();
    let mut mention_tokens = vec![Vec::new(); scene.roster.len()];
    for &(i, a, b) in &scene.mentions {
        mention_tokens[i].extend(index.tokens(a + shift, b + shift));
    }
    let mut kept = Vec::new();
    let mut span_tokens = Vec::new();
    for (j, s) in scene.spans.iter().enumerate() {
        let t = index.tokens(s.start + shift, s.end + shift);
        if !t.is_empty() {
            kept.push(j);
            span_tokens.push(t);
        }
    }
    // A turn: all quoted tokens of the span's paragraph, in span order.
    let mut by_para: HashMap<usize, Vec<usize>> = HashMap::new();
    for (&j, t) in kept.iter().zip(&span_tokens) {
        by_para.entry(scene.spans[j].para).or_default().extend(t);
    }
    let para_tokens: Vec<Vec<usize>> = kept
        .iter()
        .map(|&j| by_para[&scene.spans[j].para].clone())
        .collect();
    let (s, r) = (kept.len(), scene.roster.len());
    let mut facts = Vec::with_capacity(s * r * NFACTS);
    for &j in &kept {
        for k in 0..r {
            match scene.spans[j].facts.get(&k) {
                Some(v) => facts.extend(v.iter().map(|&x| x as f32)),
                None => facts.extend(DEFAULT_FACTS),
            }
        }
    }
    let has: Vec<f32> = mention_tokens
        .iter()
        .map(|m| if m.is_empty() { 0.0 } else { 1.0 })
        .collect();
    let has_mention = (0..s).flat_map(|_| has.iter().copied()).collect();
    Ok(Inputs {
        ids: enc.ids.clone(),
        tokens,
        spans: s,
        names: r,
        span_pool: pool(&span_tokens, tokens),
        para_pool: pool(&para_tokens, tokens),
        name_pool: pool(&roster_tokens, tokens),
        mention_pool: pool(&mention_tokens, tokens),
        facts,
        has_mention,
        kept,
    })
}
