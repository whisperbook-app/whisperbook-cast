//! The ranker's scenes, ported from whisperbook-speaker-model `prep/build_examples.py` (`build`,
//! without the PDNC labels): each chapter's roster of candidate names, its windows of blocks, the
//! mentions of each name and, per dialogue span, the rules' answer and twelve facts per candidate.
//!
//! Positions are characters, as Python's `str` indexes them, never bytes. Python's regular
//! expressions use lookarounds, which the `regex` crate lacks, so `titled`, `mid_sentence` and
//! `find_mentions` match by hand with the same backtracking.

use std::collections::{BTreeMap, HashMap, HashSet};
use unicode_normalization::UnicodeNormalization;

pub(crate) const WINDOW_CHARS: usize = 4000;
pub(crate) const CONTEXT_BLOCKS: usize = 2;
pub(crate) const MAX_ROSTER: usize = 40;
pub(crate) const NFACTS: usize = 12;

const TITLES: [&str; 24] = [
    "Mr",
    "Mrs",
    "Miss",
    "Ms",
    "Dr",
    "Sir",
    "Lady",
    "Lord",
    "Colonel",
    "Captain",
    "Major",
    "General",
    "Uncle",
    "Aunt",
    "Madame",
    "Mademoiselle",
    "Monsieur",
    "Professor",
    "Inspector",
    "Master",
    "Mister",
    "Father",
    "Mother",
    "Cousin",
];
const PARTICLES: [&str; 11] = [
    "van", "von", "der", "den", "de", "du", "la", "le", "di", "da", "del",
];
const ABBREVIATED: [&str; 4] = ["Mr", "Mrs", "Ms", "Dr"];

/// Python's `\w` for `str` patterns.
fn word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

/// The end of a capitalised Unicode name word starting at `p`, not followed by `'`.
fn capitalised_word(chars: &[char], p: usize) -> Option<usize> {
    if p >= chars.len() || !chars[p].is_uppercase() {
        return None;
    }
    let mut e = p + 1;
    while e < chars.len() && is_letter(chars[e]) {
        e += 1;
    }
    // A shorter run cannot end on a word boundary, so only the longest one can match.
    if e == p + 1 || (e < chars.len() && (word(chars[e]) || chars[e] == '\'')) {
        return None;
    }
    Some(e)
}

/// `TITLED.match(text, p)`: `\b(TITLE)\.?\s+((?:PARTICLE\s+)*[A-Z][a-zA-Z]+)\b(?!')`, as Python
/// backtracks it. Returns (title, name, end).
fn titled_at(chars: &[char], p: usize) -> Option<(&'static str, String, usize)> {
    if p > 0 && word(chars[p - 1]) {
        return None;
    }
    for title in TITLES {
        let t: Vec<char> = title.chars().collect();
        if p + t.len() > chars.len() || chars[p..p + t.len()] != t[..] {
            continue;
        }
        let q = p + t.len();
        for dot in [true, false] {
            if dot && chars.get(q) != Some(&'.') {
                continue;
            }
            let r = q + usize::from(dot);
            let mut s = r;
            while s < chars.len() && chars[s].is_whitespace() {
                s += 1;
            }
            if s == r {
                continue;
            }
            // The greedy particles; at each place at most one alternative is followed by spaces.
            let mut stops = vec![s];
            let mut at = s;
            'more: loop {
                for part in PARTICLES {
                    let pc: Vec<char> = part.chars().collect();
                    if at + pc.len() > chars.len() {
                        continue;
                    }
                    let first_ok = chars[at] == pc[0] || chars[at] == pc[0].to_ascii_uppercase();
                    if !first_ok || chars[at + 1..at + pc.len()] != pc[1..] {
                        continue;
                    }
                    let mut w = at + pc.len();
                    let w0 = w;
                    while w < chars.len() && chars[w].is_whitespace() {
                        w += 1;
                    }
                    if w > w0 {
                        at = w;
                        stops.push(at);
                        continue 'more;
                    }
                }
                break;
            }
            for &start in stops.iter().rev() {
                if let Some(end) = capitalised_word(chars, start) {
                    return Some((title, chars[s..end].iter().collect(), end));
                }
            }
        }
    }
    None
}

/// `TITLED.findall(text)`, as `"Mr. Name"` for the abbreviated titles and `"Title Name"`
/// otherwise, counted in first-seen order (Python's `Counter`).
pub(crate) fn titled(text: &str) -> Vec<(String, usize)> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Counter::default();
    let mut p = 0;
    while p < chars.len() {
        if let Some((title, name, end)) = titled_at(&chars, p) {
            let label = if ABBREVIATED.contains(&title) {
                format!("{title}. {name}")
            } else {
                format!("{title} {name}")
            };
            out.add(&label, 1);
            p = end;
        } else {
            p += 1;
        }
    }
    out.items()
}

fn titled_full(label: &str) -> bool {
    let chars: Vec<char> = label.chars().collect();
    titled_at(&chars, 0).is_some_and(|(_, _, end)| end == chars.len())
}

/// `roster_rules`: how often each word is capitalised mid-sentence,
/// `(?<=[a-z,;] )([A-Z][a-zA-Z]+)\b(?!')`, over the book's source text.
pub(crate) fn mid_sentence(book_text: &str) -> HashSet<String> {
    let chars: Vec<char> = book_text.nfc().collect();
    let mut out = HashSet::new();
    let mut p = 2;
    while p < chars.len() {
        let before = chars[p - 2];
        if chars[p - 1] == ' ' && (before.is_lowercase() || before == ',' || before == ';') {
            if let Some(end) = capitalised_word(&chars, p) {
                out.insert(chars[p..end].iter().collect());
                p = end;
                continue;
            }
        }
        p += 1;
    }
    out
}

fn bare(w: &str) -> bool {
    TITLES.contains(&w) || ["M", "Mme", "Mlle", "St"].contains(&w)
}

/// `keep_label`: drops contractions, "I", bare titles and sentence openers.
pub(crate) fn keep_label(label: &str, mid: &HashSet<String>) -> bool {
    if label.contains('\'') || label.contains('\u{2019}') || label == "I" {
        return false;
    }
    if label.contains(' ') {
        if titled_full(label) {
            return true;
        }
        return label
            .split_whitespace()
            .all(|w| !bare(w) && mid.contains(w));
    }
    !bare(label) && mid.contains(label)
}

/// Python's `Counter`: counts in first-seen order, and `most_common` as a stable sort.
#[derive(Default, Clone)]
pub(crate) struct Counter {
    order: Vec<String>,
    counts: HashMap<String, usize>,
}

impl Counter {
    pub(crate) fn add(&mut self, key: &str, n: usize) {
        if !self.counts.contains_key(key) {
            self.order.push(key.to_string());
        }
        *self.counts.entry(key.to_string()).or_default() += n;
    }
    pub(crate) fn items(&self) -> Vec<(String, usize)> {
        self.order
            .iter()
            .map(|k| (k.clone(), self.counts[k]))
            .collect()
    }
    pub(crate) fn contains(&self, key: &str) -> bool {
        self.counts.contains_key(key)
    }
    pub(crate) fn most_common(&self) -> Vec<String> {
        let mut items = self.items();
        items.sort_by_key(|item| std::cmp::Reverse(item.1)); // stable, as Python's sort
        items.into_iter().map(|(k, _)| k).collect()
    }
}

/// One chapter's own names: each name mention's candidate labels that `keep_label` keeps, then
/// the titled names of the chapter text (its blocks joined by spaces).
pub(crate) fn chapter_names<'a>(
    mention_labels: impl Iterator<Item = &'a [String]>,
    chapter_text: &str,
    mid: &HashSet<String>,
) -> Counter {
    let mut own = Counter::default();
    for labels in mention_labels {
        for label in labels {
            if keep_label(label, mid) {
                own.add(label, 1);
            }
        }
    }
    for (name, n) in titled(chapter_text) {
        own.add(&name, n);
    }
    own
}

/// The roster: the chapter's names by count, then the previous chapter's names it lacks, at
/// most 40.
pub(crate) fn roster(own: &Counter, previous: &[String]) -> Vec<String> {
    let mut r = own.most_common();
    r.extend(previous.iter().filter(|n| !own.contains(n)).cloned());
    r.truncate(MAX_ROSTER);
    r
}

pub(crate) fn norm_name(name: &str) -> String {
    let nfc: String = name.nfc().collect();
    nfc.replace('.', " ")
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// `find_mentions`: every match of each name, a dot optional where the name has one, not inside a
/// word, as (name index, start, end) sorted by start then index.
pub(crate) fn find_mentions(names: &[String], text: &str) -> Vec<(usize, usize, usize)> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    for (i, name) in names.iter().enumerate() {
        let pat: Vec<char> = name.chars().collect();
        if pat.is_empty() {
            continue;
        }
        let mut p = 0;
        while p < chars.len() {
            if p > 0 && is_letter(chars[p - 1]) {
                p += 1;
                continue;
            }
            if let Some(end) = match_name(&chars, p, &pat, 0) {
                out.push((i, p, end));
                p = if end > p { end } else { p + 1 };
            } else {
                p += 1;
            }
        }
    }
    out.sort_by_key(|&(i, s, _)| (s, i));
    out
}

/// Matches `pat[k..]` at `p`, each '.' optional and tried present first; the end must not be
/// followed by a lowercase letter.
fn match_name(chars: &[char], p: usize, pat: &[char], k: usize) -> Option<usize> {
    if k == pat.len() {
        return (p >= chars.len() || !chars[p].is_lowercase()).then_some(p);
    }
    if pat[k] == '.' {
        if chars.get(p) == Some(&'.') {
            if let Some(e) = match_name(chars, p + 1, pat, k + 1) {
                return Some(e);
            }
        }
        return match_name(chars, p, pat, k + 1);
    }
    (chars.get(p) == Some(&pat[k]))
        .then(|| match_name(chars, p + 1, pat, k + 1))
        .flatten()
}

/// The characters in the first `bytes` bytes of `text`, as `len(text.encode()[:bytes].decode("utf-8",
/// "ignore"))`: a character cut by the end does not count.
fn chars_before(text: &str, bytes: usize) -> usize {
    let b = &text.as_bytes()[..bytes.min(text.len())];
    match std::str::from_utf8(b) {
        Ok(s) => s.chars().count(),
        Err(e) => std::str::from_utf8(&b[..e.valid_up_to()]).map_or(0, |s| s.chars().count()),
    }
}

/// The chapter's blocks grouped into windows of at most 4,000 characters (block indexes).
pub(crate) fn windows(block_chars: &[usize]) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut current = Vec::new();
    let mut size = 0;
    for (b, &n) in block_chars.iter().enumerate() {
        if !current.is_empty() && size + n > WINDOW_CHARS {
            out.push(std::mem::take(&mut current));
            size = 0;
        }
        current.push(b);
        size += n;
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

/// One dialogue span of a scene.
#[derive(Debug, Clone)]
pub(crate) struct SpanRow {
    pub span_id: String,
    pub start: usize,
    pub end: usize,
    pub para: usize,
    /// The rules' candidate as a roster index, when one of its labels is in the roster.
    pub rules: Option<usize>,
    /// Facts per roster index: 5 local ones, then 7 of conversation structure.
    pub facts: BTreeMap<usize, Vec<f64>>,
}

/// One scene: the text the model reads after the roster, the roster, the mentions and the spans.
#[derive(Debug, Clone)]
pub(crate) struct Scene {
    pub text: String,
    pub roster: Vec<String>,
    pub mentions: Vec<(usize, usize, usize)>,
    pub spans: Vec<SpanRow>,
}

/// A dialogue span as the scene builder needs it: its block (an index into the chapter's
/// blocks), its byte range in that block, and the roster index of the rules' answer.
pub(crate) struct DialogueSpan {
    pub span_id: String,
    pub block: usize,
    pub start: usize,
    pub end: usize,
    pub rules: Option<usize>,
}

/// The scenes of one chapter: `blocks` is the chapter's block texts in order, `spans` its
/// dialogue spans.
pub(crate) fn scenes(blocks: &[&str], spans: &[DialogueSpan], roster: &[String]) -> Vec<Scene> {
    let lens: Vec<usize> = blocks.iter().map(|b| b.chars().count()).collect();
    let mut by_block: HashMap<usize, Vec<&DialogueSpan>> = HashMap::new();
    for s in spans {
        by_block.entry(s.block).or_default().push(s);
    }
    let mut out = Vec::new();
    for window in windows(&lens) {
        if !window.iter().any(|b| by_block.contains_key(b)) {
            continue;
        }
        let first = window[0];
        let context: Vec<usize> = (first.saturating_sub(CONTEXT_BLOCKS)..first).collect();
        let mut pieces = Vec::new();
        let mut block_at = HashMap::new();
        let mut pos = 0;
        for &b in context.iter().chain(window.iter()) {
            block_at.insert(b, pos);
            pieces.push(blocks[b]);
            pos += lens[b] + 1;
        }
        let text = pieces.join("\n");
        let chars: Vec<char> = text.chars().collect();
        let mentions = find_mentions(roster, &text);
        let mut rows = Vec::new();
        for (para, &b) in window.iter().enumerate() {
            let Some(list) = by_block.get(&b) else {
                continue;
            };
            let mut list = list.clone();
            list.sort_by_key(|s| s.start);
            for s in list {
                let block = blocks[b];
                let cs = block_at[&b] + chars_before(block, s.start);
                let ce = block_at[&b] + chars_before(block, s.end);
                rows.push(SpanRow {
                    span_id: s.span_id.clone(),
                    start: cs,
                    end: ce,
                    para,
                    rules: s.rules,
                    facts: BTreeMap::new(),
                });
            }
        }
        let ranges: Vec<(usize, usize)> = rows.iter().map(|r| (r.start, r.end)).collect();
        for r in rows.iter_mut() {
            let mut facts: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
            for &(i, ms, me) in &mentions {
                let inside = r.start <= ms && ms < r.end;
                let in_any = inside || ranges.iter().any(|&(a, b)| a <= ms && ms < b);
                let f = facts
                    .entry(i)
                    .or_insert_with(|| vec![0.0, 0.0, 0.0, 1.0, 0.0]);
                if inside {
                    f[0] = 1.0;
                }
                if !in_any {
                    let gap: i64 = if me <= r.start {
                        r.start as i64 - me as i64
                    } else {
                        ms as i64 - r.end as i64
                    };
                    let (a, b) = (me.min(r.start), ms.max(r.end));
                    let same_line = a >= b || !chars[a..b.min(chars.len())].contains(&'\n');
                    if same_line && (0..=60).contains(&gap) {
                        f[1] = 1.0;
                    }
                    if same_line {
                        f[2] = 1.0;
                    }
                    f[3] = f[3].min(((1 + gap.max(0)) as f64).log2() / 16.0);
                }
            }
            if let Some(k) = r.rules {
                facts
                    .entry(k)
                    .or_insert_with(|| vec![0.0, 0.0, 0.0, 1.0, 0.0])[4] = 1.0;
            }
            r.facts = facts;
        }
        add_turn_facts(&mut rows);
        out.push(Scene {
            text,
            roster: roster.to_vec(),
            mentions,
            spans: rows,
        });
    }
    out
}

/// `add_turn_facts`: the seven facts of conversation structure, from the names next to a span
/// or chosen by the rules (a paragraph's tags) and the names said inside spans.
fn add_turn_facts(rows: &mut [SpanRow]) {
    let mut paras: Vec<usize> = rows.iter().map(|r| r.para).collect();
    paras.sort_unstable();
    paras.dedup();
    let at: HashMap<usize, usize> = paras.iter().enumerate().map(|(i, &p)| (p, i)).collect();
    let mut tags: HashMap<usize, HashSet<usize>> = HashMap::new();
    let mut named_in: HashMap<usize, HashSet<usize>> = HashMap::new();
    for r in rows.iter() {
        for (&k, v) in &r.facts {
            if v[1] != 0.0 || v[4] != 0.0 {
                tags.entry(r.para).or_default().insert(k);
            }
            if v[0] != 0.0 {
                named_in.entry(r.para).or_default().insert(k);
            }
        }
    }
    let empty = HashSet::new();
    let tag = |i: isize| -> HashSet<usize> {
        if i >= 0 && (i as usize) < paras.len() {
            tags.get(&paras[i as usize]).cloned().unwrap_or_default()
        } else {
            HashSet::new()
        }
    };
    let named_before: Vec<HashSet<usize>> = (0..rows.len())
        .map(|j| {
            let i = at[&rows[j].para];
            if i > 0 {
                named_in.get(&paras[i - 1]).cloned().unwrap_or_default()
            } else {
                empty.clone()
            }
        })
        .collect();
    let siblings: Vec<HashSet<usize>> = (0..rows.len())
        .map(|j| {
            rows.iter()
                .enumerate()
                .filter(|(o, other)| *o != j && other.para == rows[j].para)
                .flat_map(|(_, other)| {
                    other
                        .facts
                        .iter()
                        .filter(|(_, v)| v[0] != 0.0)
                        .map(|(&k, _)| k)
                })
                .collect()
        })
        .collect();
    for (j, r) in rows.iter_mut().enumerate() {
        let i = at[&r.para] as isize;
        let sets = [
            tag(i),
            tag(i - 1),
            tag(i - 2),
            tag(i + 1),
            tag(i + 2),
            named_before[j].clone(),
            siblings[j].clone(),
        ];
        for cands in &sets {
            for &k in cands {
                r.facts
                    .entry(k)
                    .or_insert_with(|| vec![0.0, 0.0, 0.0, 1.0, 0.0]);
            }
        }
        for (k, f) in r.facts.iter_mut() {
            f.extend(sets.iter().map(|c| if c.contains(k) { 1.0 } else { 0.0 }));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn titled_names_backtrack_like_python() {
        let t = titled("Mr. Darcy and Mrs Bennet met Mr. van der Luyden, then Mr. De Griers's man and Sir William.");
        let names: Vec<_> = t.into_iter().map(|(n, _)| n).collect();
        // "Mr. De Griers's" falls back to zero particles: Python's TITLED gives "Mr. De".
        assert_eq!(
            names,
            [
                "Mr. Darcy",
                "Mrs. Bennet",
                "Mr. van der Luyden",
                "Mr. De",
                "Sir William"
            ]
        );
    }

    #[test]
    fn mentions_allow_a_missing_dot() {
        let m = find_mentions(
            &["Mrs. Bennet".into(), "Kitty".into()],
            "Mrs Bennet and Kittys; Mrs. Bennet, Kitty.",
        );
        // Python's find_mentions on the same text; "Kittys" is not a mention.
        assert_eq!(m, vec![(0, 0, 10), (0, 23, 34), (1, 36, 41)]);
    }

    #[test]
    fn capitalised_mid_sentence() {
        let mid = mid_sentence("said Darcy; and, Bingley's sister\nFor him, said Jane");
        assert!(
            mid.contains("Darcy")
                && mid.contains("Jane")
                && !mid.contains("Bingley")
                && !mid.contains("For")
        );
    }
}
