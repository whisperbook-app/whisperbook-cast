//! Ettin's tokenizer (`tokenizer.json` of `jhu-clsp/ettin-encoder-150m`), ported from Hugging Face
//! `tokenizers` for the English speaker ranker: added tokens first, then the GPT-2 byte-level
//! pre-tokenizer and BPE, `[CLS] … [SEP]`, and character offsets (untrimmed: the template
//! post-processor does not apply the byte-level `trim_offsets`). The ids and offsets were checked
//! against the Python tokenizer on every scene of the training and evaluation books.
//!
//! Not ported: the NFC normaliser. Cast's offline crates have no Unicode normalisation, so
//! [`Tokenizer::encode`] refuses text that NFC might change (see [`surely_nfc`]).

use regex::Regex;
use serde_json::Value;
use std::collections::HashMap;
use unicode_normalization::{char::canonical_combining_class, UnicodeNormalization};

/// One encoded sequence: token ids and, per token, its character range in the input (`(0, 0)` for
/// `[CLS]` and `[SEP]`), as `return_offsets_mapping` gives them in Python.
#[derive(Debug, Clone, PartialEq)]
pub struct Encoding {
    pub ids: Vec<i64>,
    pub offsets: Vec<(usize, usize)>,
}

pub struct Tokenizer {
    vocab: HashMap<String, i64>,
    ranks: HashMap<(String, String), usize>,
    /// Added tokens as (content, id, lstrip), longest first within equal starts.
    added: Vec<(Vec<char>, i64, bool)>,
    cls: i64,
    sep: i64,
    pre: Regex,
    byte_char: [char; 256],
}

#[derive(Debug)]
pub struct TokenizerError(pub String);

impl std::fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

fn bad(m: impl Into<String>) -> TokenizerError {
    TokenizerError(m.into())
}

/// GPT-2's map from bytes to printable characters.
fn bytes_to_unicode() -> [char; 256] {
    let mut out = ['\0'; 256];
    let mut extra = 0u32;
    for b in 0..256u32 {
        let printable =
            (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        out[b as usize] = if printable {
            char::from_u32(b).unwrap()
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
    }
    out
}

/// True when NFC certainly leaves `text` unchanged: no combining marks, no Hangul, no CJK
/// compatibility ideographs and none of the characters below U+2200 that NFC replaces. Text that
/// fails this check may still be NFC; the caller treats it as not encodable.
#[cfg(test)]
pub fn surely_nfc(text: &str) -> bool {
    text.chars().all(|c| {
        let u = c as u32;
        if u < 0x0300 {
            return true;
        }
        let combining = matches!(u, 0x0300..=0x036F | 0x0483..=0x0489 | 0x0591..=0x05C7 | 0x0610..=0x061A
            | 0x064B..=0x065F | 0x0670 | 0x06D6..=0x06ED | 0x0900..=0x0DFF | 0x0E31..=0x0EFF
            | 0x0F00..=0x0FFF | 0x1000..=0x109F | 0x1100..=0x11FF | 0x1AB0..=0x1AFF | 0x1B00..=0x1B7F
            | 0x1DC0..=0x1DFF | 0x1F00..=0x1FFF | 0x20D0..=0x20FF | 0x302A..=0x302F | 0x3099..=0x309A
            | 0xAC00..=0xD7A3 | 0xF900..=0xFAFF | 0xFB1D..=0xFB4F | 0xFE20..=0xFE2F | 0x1D15E..=0x1D1C0
            | 0x2F800..=0x2FA1F);
        let singleton = matches!(u, 0x0340 | 0x0341 | 0x0343 | 0x0344 | 0x0374 | 0x037E | 0x0387
            | 0x2000 | 0x2001 | 0x2126 | 0x212A | 0x212B | 0x2329 | 0x232A);
        !combining && !singleton
    })
}

/// Normalize text to NFC (mapping PDF quad spaces U+2000..=U+200A to ASCII space) while
/// preserving a character-index map back to the original input string so span/mention offsets
/// remain exact even when combining marks are composed.
fn normalize_with_char_map(text: &str) -> (Vec<char>, Vec<(usize, usize)>) {
    let mut norm_chars = Vec::with_capacity(text.len());
    let mut map: Vec<(usize, usize)> = Vec::with_capacity(text.len());
    let mut cluster = String::new();
    let mut cluster_start = 0usize;
    let mut cluster_end = 0usize;

    let flush = |cluster: &mut String,
                 start: usize,
                 end: usize,
                 norm_chars: &mut Vec<char>,
                 map: &mut Vec<(usize, usize)>| {
        if cluster.is_empty() {
            return;
        }
        for nc in cluster.nfc() {
            norm_chars.push(nc);
            map.push((start, end));
        }
        cluster.clear();
    };

    for (orig_idx, raw_c) in text.chars().enumerate() {
        let c = match raw_c {
            '\u{2000}'..='\u{200A}' => ' ',
            other => other,
        };
        if cluster.is_empty() {
            cluster_start = orig_idx;
        } else if canonical_combining_class(c) == 0 {
            flush(
                &mut cluster,
                cluster_start,
                cluster_end,
                &mut norm_chars,
                &mut map,
            );
            cluster_start = orig_idx;
        }
        cluster.push(c);
        cluster_end = orig_idx + 1;
    }
    flush(
        &mut cluster,
        cluster_start,
        cluster_end,
        &mut norm_chars,
        &mut map,
    );
    (norm_chars, map)
}

impl Tokenizer {
    /// Reads `tokenizer.json`. Only the configuration Ettin uses is accepted: BPE without dropout or
    /// byte fallback, the NFC normaliser, the byte-level pre-tokenizer with its regex and no prefix
    /// space, and the `[CLS] A [SEP]` template.
    pub fn from_json(bytes: &[u8]) -> Result<Self, TokenizerError> {
        let t: Value =
            serde_json::from_slice(bytes).map_err(|e| bad(format!("tokenizer.json: {e}")))?;
        let model = &t["model"];
        if model["type"] != "BPE" || !model["dropout"].is_null() || model["byte_fallback"] == true {
            return Err(bad(
                "tokenizer.json: only byte-level BPE without dropout or byte fallback",
            ));
        }
        if t["normalizer"]["type"] != "NFC" {
            return Err(bad("tokenizer.json: the normaliser must be NFC"));
        }
        let pre = &t["pre_tokenizer"];
        if pre["type"] != "ByteLevel"
            || pre["add_prefix_space"] != false
            || pre["use_regex"] != true
        {
            return Err(bad(
                "tokenizer.json: the pre-tokenizer must be ByteLevel with its regex",
            ));
        }
        if t["post_processor"]["type"] != "TemplateProcessing" {
            return Err(bad("tokenizer.json: the post-processor must be a template"));
        }
        let vocab: HashMap<String, i64> = model["vocab"]
            .as_object()
            .ok_or_else(|| bad("tokenizer.json: no vocabulary"))?
            .iter()
            .map(|(k, v)| {
                v.as_i64()
                    .map(|id| (k.clone(), id))
                    .ok_or_else(|| bad("tokenizer.json: bad id"))
            })
            .collect::<Result<_, _>>()?;
        let mut ranks = HashMap::new();
        for (rank, m) in model["merges"]
            .as_array()
            .ok_or_else(|| bad("tokenizer.json: no merges"))?
            .iter()
            .enumerate()
        {
            let pair = match m {
                Value::String(s) => {
                    let (a, b) = s
                        .split_once(' ')
                        .ok_or_else(|| bad("tokenizer.json: bad merge"))?;
                    (a.to_string(), b.to_string())
                }
                Value::Array(p) if p.len() == 2 => (
                    p[0].as_str().unwrap_or_default().to_string(),
                    p[1].as_str().unwrap_or_default().to_string(),
                ),
                _ => return Err(bad("tokenizer.json: bad merge")),
            };
            ranks.entry(pair).or_insert(rank);
        }
        let mut added = Vec::new();
        for a in t["added_tokens"]
            .as_array()
            .ok_or_else(|| bad("tokenizer.json: no added tokens"))?
        {
            if a["single_word"] == true || a["rstrip"] == true {
                return Err(bad(
                    "tokenizer.json: single-word and rstrip added tokens are not supported",
                ));
            }
            let content: Vec<char> = a["content"].as_str().unwrap_or_default().chars().collect();
            let id = a["id"]
                .as_i64()
                .ok_or_else(|| bad("tokenizer.json: bad added token"))?;
            added.push((content, id, a["lstrip"] == true));
        }
        added.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
        let id_of = |s: &str| {
            added
                .iter()
                .find(|(c, _, _)| c.iter().collect::<String>() == s)
                .map(|(_, id, _)| *id)
                .ok_or_else(|| bad(format!("tokenizer.json: no {s}")))
        };
        let (cls, sep) = (id_of("[CLS]")?, id_of("[SEP]")?);
        // GPT-2's pattern without its lookahead `\s+(?!\S)`, which `pieces` applies by hand.
        let pre = Regex::new(r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+")
            .map_err(|e| bad(format!("pre-tokenizer: {e}")))?;
        Ok(Self {
            vocab,
            ranks,
            added,
            cls,
            sep,
            pre,
            byte_char: bytes_to_unicode(),
        })
    }

    /// Encodes `text` as `tokenizer(text, truncation=True, max_length=max_len)` does in Python,
    /// applying full NFC normalization + PDF quad-space cleanup while mapping token offsets back
    /// to original input character coordinates.
    pub fn encode(&self, text: &str, max_len: usize) -> Result<Encoding, TokenizerError> {
        let (chars, char_map) = normalize_with_char_map(text);
        let mut ids = vec![self.cls];
        let mut offsets = vec![(0, 0)];
        let mut start = 0;
        let mut i = 0;
        while i <= chars.len() {
            let found = if i < chars.len() {
                self.added_at(&chars, i)
            } else {
                None
            };
            if i == chars.len() || found.is_some() {
                let (from, to, id) = found.unwrap_or((i, i, 0));
                if start < from {
                    self.encode_plain(&chars, start, from, &mut ids, &mut offsets);
                }
                if i == chars.len() {
                    break;
                }
                ids.push(id);
                offsets.push((from, to));
                start = to;
                i = to;
            } else {
                i += 1;
            }
        }
        let keep = max_len.saturating_sub(1);
        if ids.len() > keep {
            ids.truncate(keep);
            offsets.truncate(keep);
        }
        ids.push(self.sep);
        offsets.push((0, 0));
        // Map normalized char offsets back to original character positions.
        for (a, b) in &mut offsets {
            if *b > *a {
                let orig_start = char_map.get(*a).map_or(*a, |m| m.0);
                let orig_end = char_map.get(*b - 1).map_or(*b, |m| m.1);
                *a = orig_start;
                *b = orig_end;
            }
        }
        Ok(Encoding { ids, offsets })
    }

    /// The longest added token match starting at `i`, as (start, end, id), as the leftmost-longest
    /// search of `tokenizers` finds it: an `lstrip` token matches `\s*<content>`, so it may start
    /// on the whitespace before its content.
    fn added_at(&self, chars: &[char], i: usize) -> Option<(usize, usize, i64)> {
        let mut best: Option<(usize, usize, i64)> = None;
        for (content, id, lstrip) in &self.added {
            let mut at = i;
            if *lstrip {
                while at < chars.len() && chars[at].is_whitespace() {
                    at += 1;
                }
            }
            if content.is_empty()
                || at + content.len() > chars.len()
                || chars[at..at + content.len()] != content[..]
            {
                continue;
            }
            let end = at + content.len();
            if best.is_none_or(|(_, e, _)| end > e) {
                best = Some((i, end, *id));
            }
        }
        best
    }

    fn encode_plain(
        &self,
        chars: &[char],
        from: usize,
        to: usize,
        ids: &mut Vec<i64>,
        offsets: &mut Vec<(usize, usize)>,
    ) {
        let piece: String = chars[from..to].iter().collect();
        // Track running char offset in O(L) instead of re-counting `piece[..a].chars()` (O(L^2)).
        let mut byte_cursor = 0usize;
        let mut char_cursor = from;
        for (a, b) in self.pieces(&piece) {
            if a > byte_cursor {
                char_cursor += piece[byte_cursor..a].chars().count();
                byte_cursor = a;
            }
            self.bpe_word(&piece[a..b], char_cursor, ids, offsets);
        }
    }

    /// The pre-tokenizer's pieces as byte ranges, with GPT-2's `\s+(?!\S)`: a whitespace run
    /// followed by a non-space gives its last character to the next piece.
    fn pieces(&self, s: &str) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut at = 0;
        while at < s.len() {
            let Some(m) = self.pre.find_at(s, at) else {
                break;
            };
            let (a, mut b) = (m.start(), m.end());
            let text = &s[a..b];
            if text.chars().all(char::is_whitespace) && b < s.len() {
                let last = text.chars().last().unwrap();
                if text.chars().count() > 1 {
                    b -= last.len_utf8();
                }
            }
            out.push((a, b));
            at = b;
        }
        out
    }

    /// BPE on one pre-tokenized piece; `char_start` is the piece's first character in the text.
    fn bpe_word(
        &self,
        word: &str,
        char_start: usize,
        ids: &mut Vec<i64>,
        offsets: &mut Vec<(usize, usize)>,
    ) {
        // One symbol per byte; each byte keeps the character range of the character it came from.
        let mut symbols: Vec<String> = Vec::new();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (k, c) in word.chars().enumerate() {
            let mut buf = [0u8; 4];
            for &b in c.encode_utf8(&mut buf).as_bytes() {
                symbols.push(self.byte_char[b as usize].to_string());
                spans.push((char_start + k, char_start + k + 1));
            }
        }
        loop {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..symbols.len().saturating_sub(1) {
                if let Some(&r) = self
                    .ranks
                    .get(&(symbols[i].clone(), symbols[i + 1].clone()))
                {
                    if best.is_none_or(|(br, _)| r < br) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((rank, _)) = best else { break };
            // Merge every non-overlapping occurrence of the best pair, left to right.
            let mut i = 0;
            while i + 1 < symbols.len() {
                if self
                    .ranks
                    .get(&(symbols[i].clone(), symbols[i + 1].clone()))
                    == Some(&rank)
                {
                    let right = symbols.remove(i + 1);
                    symbols[i].push_str(&right);
                    let (_, end) = spans.remove(i + 1);
                    spans[i].1 = end;
                }
                i += 1;
            }
        }
        // Offsets keep their spaces: Ettin's post-processor is the `[CLS] A [SEP]` template, so the
        // byte-level `trim_offsets` never runs (checked against Python: " said" spans its space).
        for (sym, span) in symbols.into_iter().zip(spans) {
            ids.push(self.vocab.get(&sym).copied().unwrap_or(0));
            offsets.push(span);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::BufRead;

    /// Opt-in: `WB_RANKER_TOKENIZER=<tokenizer.json> WB_RANKER_TOKENS=<jsonl>` compares every line
    /// (`{"text", "ids", "offsets"}`, written by the Python tokenizer) with this port.
    #[test]
    fn matches_the_python_tokenizer() {
        let (Ok(tj), Ok(cases)) = (
            std::env::var("WB_RANKER_TOKENIZER"),
            std::env::var("WB_RANKER_TOKENS"),
        ) else {
            return;
        };
        let tok = Tokenizer::from_json(&std::fs::read(tj).unwrap()).unwrap();
        let mut n = 0;
        let mut bad_lines = 0;
        for line in std::io::BufReader::new(std::fs::File::open(cases).unwrap()).lines() {
            let v: Value = serde_json::from_str(&line.unwrap()).unwrap();
            let text = v["text"].as_str().unwrap();
            let want_ids: Vec<i64> = v["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap())
                .collect();
            let want_off: Vec<(usize, usize)> = v["offsets"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| {
                    (
                        p[0].as_u64().unwrap() as usize,
                        p[1].as_u64().unwrap() as usize,
                    )
                })
                .collect();
            let got = tok.encode(text, 2048).unwrap();
            if got.ids != want_ids || got.offsets != want_off {
                bad_lines += 1;
                if bad_lines <= 3 {
                    let k = (0..got.ids.len().min(want_ids.len()))
                        .find(|&k| got.ids[k] != want_ids[k] || got.offsets[k] != want_off[k])
                        .unwrap_or(got.ids.len().min(want_ids.len()));
                    eprintln!(
                        "line {n}: first difference at token {k}: got {:?} {:?}, want {:?} {:?} (lengths {} / {})",
                        got.ids.get(k), got.offsets.get(k), want_ids.get(k), want_off.get(k), got.ids.len(), want_ids.len()
                    );
                }
            }
            n += 1;
        }
        eprintln!("{n} sequences, {bad_lines} differ");
        assert_eq!(bad_lines, 0);
    }

    #[test]
    fn nfc_check() {
        assert!(surely_nfc("“Well,” said she — café"));
        assert!(!surely_nfc("cafe\u{301}"));
    }
}
