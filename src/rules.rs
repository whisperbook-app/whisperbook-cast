//! Clean-slate Contracts v2.0 EN/FR structural rule engine (`ChapterSlice` v2).
//!
//! Covers:
//! - Double quotes (`“...”`, `"..."`, `«...»`), UK single-quote dialogue (`‘...’`),
//!   multi-paragraph open-quote continuation, and dialogue dashes (`—`, `–`, `- `, `--`).
//! - French hyphenated incises (`dit-il`, `répondit-elle`, `s’écria-t-il`, `murmura-t-on`,
//!   `dit M. de Villefort`) without swallowing closing guillemets.
//! - Unicode NFC-normalized name keys (`slice_name_key`), title + particle handling,
//!   and optional description mentions for ranker profiles.
//! - Bilingual EN/FR reporting-clause attribution with `gender_hint` on unresolved `unknown` lines.
use crate::*;
use regex::Regex;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::OnceLock;
use unicode_normalization::UnicodeNormalization;

/// Invocation-local block index over a validated [`ChapterSlice`].
pub(crate) struct SliceIndex {
    blocks: HashMap<String, usize>,
}

impl SliceIndex {
    pub(crate) fn new(slice: &ChapterSlice) -> Self {
        Self {
            blocks: slice
                .blocks
                .iter()
                .enumerate()
                .map(|(i, b)| (b.block_id.clone(), i))
                .collect(),
        }
    }

    pub(crate) fn block<'a>(&self, slice: &'a ChapterSlice, id: &str) -> Option<&'a SliceBlock> {
        self.blocks.get(id).map(|&i| &slice.blocks[i])
    }
}

/// Prose blocks that can establish dialogue, character mentions, and speaker context.
/// Structural non-prose blocks (`heading`, `note`, `furniture`, `table`) are retained as single
/// narration spans for lossless coverage but never feed speaker proposals.
pub(crate) fn cast_source_block(block: &SliceBlock) -> bool {
    !matches!(
        block.role.as_str(),
        "heading" | "note" | "furniture" | "table"
    )
}

pub(crate) fn validate_slice(slice: &ChapterSlice) -> Result<(), Error> {
    slice.validate()?;
    if !language_supported(&slice.language) {
        return Err(Error::new("unsupported", "rule engine supports EN/FR only"));
    }
    Ok(())
}

pub(crate) fn validate_segmentation(
    slice: &ChapterSlice,
    seg: &Segmentation,
    r: &ArtifactRef,
) -> Result<(), Error> {
    validate_segmentation_indexed(slice, &SliceIndex::new(slice), seg, r)
}

pub(crate) fn validate_segmentation_indexed(
    slice: &ChapterSlice,
    index: &SliceIndex,
    seg: &Segmentation,
    r: &ArtifactRef,
) -> Result<(), Error> {
    if &seg.chapter_slice != r {
        return Err(Error::new(
            "incompatible_inputs",
            "segmentation belongs to another chapter_slice",
        ));
    }
    if seg.chapter_id != slice.chapter_id {
        return Err(Error::new(
            "incompatible_inputs",
            "segmentation chapter_id differs from chapter_slice",
        ));
    }
    let mut ids = HashSet::new();
    let mut ends: BTreeMap<&str, usize> = BTreeMap::new();
    for s in &seg.spans {
        let b = index
            .block(slice, &s.block_id)
            .ok_or_else(|| Error::new("invalid_artifact", "span block missing"))?;
        if !ids.insert(&s.span_id)
            || !matches!(
                s.kind.as_str(),
                "narration" | "dialogue" | "thought" | "stage_direction"
            )
            || !valid_range(&b.text, &s.range)
            || s.range.start < *ends.get(s.block_id.as_str()).unwrap_or(&0)
        {
            return Err(Error::new(
                "invalid_artifact",
                "invalid, overlapping, or duplicate span",
            ));
        }
        ends.insert(s.block_id.as_str(), s.range.end);
    }
    Ok(())
}

pub(crate) fn validate_mentions(
    slice: &ChapterSlice,
    index: &SliceIndex,
    seg: &Segmentation,
    m: &Mentions,
) -> Result<(), Error> {
    if m.chapter_id != seg.chapter_id || m.chapter_slice != seg.chapter_slice {
        return Err(Error::new(
            "incompatible_inputs",
            "mentions refer to a different chapter_slice",
        ));
    }
    let mut ids = HashSet::new();
    let mut spans: HashMap<&str, Vec<&Range>> = HashMap::new();
    for span in &seg.spans {
        spans.entry(&span.block_id).or_default().push(&span.range);
    }
    for mention in &m.mentions {
        let b = index
            .block(slice, &mention.block_id)
            .ok_or_else(|| Error::new("invalid_artifact", "mention block missing"))?;
        if !ids.insert(&mention.mention_id)
            || !matches!(mention.kind.as_str(), "name" | "pronoun" | "description")
            || !valid_range(&b.text, &mention.range)
            || b.text[mention.range.start..mention.range.end] != mention.text
            || !spans.get(mention.block_id.as_str()).is_some_and(|ranges| {
                let position = ranges.partition_point(|r| r.start <= mention.range.start);
                position > 0 && ranges[position - 1].end >= mention.range.end
            })
        {
            return Err(Error::new(
                "invalid_artifact",
                "mention evidence does not match chapter_slice span",
            ));
        }
    }
    Ok(())
}

pub(crate) fn valid_range(t: &str, r: &Range) -> bool {
    r.start < r.end && r.end <= t.len() && t.is_char_boundary(r.start) && t.is_char_boundary(r.end)
}

pub(crate) fn id(prefix: &str, parts: &[&str]) -> String {
    format!(
        "{prefix}-{}",
        &store::digest(parts.join("\0").as_bytes())[..24]
    )
}

/// Opens a dialogue line: an em or en dash, a spaced hyphen, or the double hyphen used in
/// plain-text French editions.
fn dialogue_opener(trimmed: &str) -> bool {
    trimmed.starts_with('—')
        || trimmed.starts_with('–')
        || trimmed.starts_with("- ")
        || trimmed.starts_with("--")
}

/// Matching opening mark for a closing quote character.
fn matching_opener(closing: char) -> char {
    match closing {
        '”' => '“',
        '»' => '«',
        '"' => '"',
        '’' => '‘',
        _ => closing,
    }
}

/// Whether `‘` at `pos` is a leading English elision (`‘tis`, `‘twas`, `‘em`, `‘cause`, `‘til`, `‘round`).
fn is_leading_elision(text: &str, pos: usize) -> bool {
    let rest = &text[pos + '‘'.len_utf8()..];
    let word: String = rest
        .chars()
        .take_while(|c| c.is_alphabetic())
        .collect::<String>()
        .to_lowercase();
    matches!(
        word.as_str(),
        "tis" | "twas" | "twere" | "twill" | "twould" | "em" | "cause" | "til" | "round" | "neath"
    )
}

/// Whether `’` at `pos` is an apostrophe inside a word (`don’t`, `l’homme`) or a non-final
/// plural possessive (`dogs’ bark`) rather than a closing UK single quote.
fn is_apostrophe_not_closer(text: &str, pos: usize) -> bool {
    let before = text[..pos].chars().next_back();
    let after_str = &text[pos + '’'.len_utf8()..];
    let after = after_str.chars().next();
    if before.is_some_and(char::is_alphanumeric) && after.is_some_and(char::is_alphanumeric) {
        return true;
    }
    // Plural possessive inside single-quoted dialogue: `‘The dogs’ bark,’ he said.`
    if matches!(before, Some('s' | 'S'))
        && after.is_some_and(char::is_whitespace)
        && after_str
            .trim_start()
            .chars()
            .next()
            .is_some_and(char::is_lowercase)
        && after_str.contains('’')
    {
        return true;
    }
    false
}

/// Whether a single-quoted span `‘...’` in a block is dialogue rather than a scare-quoted word.
/// Accepts speech ending in sentence/clause punctuation (`‘Hello,’`, `‘Wait!’`, `‘Yes.’`),
/// multi-word utterances adjacent to a reporting clause, or speech in a UK-single-quote chapter.
fn is_uk_single_dialogue(text: &str, start: usize, end: usize, uk_chapter: bool) -> bool {
    let inner = &text[start + '‘'.len_utf8()..end - '’'.len_utf8()];
    let trimmed = inner.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed
        .chars()
        .last()
        .is_some_and(|c| matches!(c, ',' | '.' | '!' | '?' | '…' | '—' | '–' | ';' | ':'))
    {
        return true;
    }
    if uk_chapter && trimmed.split_whitespace().count() >= 2 {
        return true;
    }
    // Single word or short phrase adjacent to an explicit reporting verb (`‘No’ he said`).
    let after = &text[end..];
    let before = &text[..start];
    pronoun_gender_hint(Some(before), Some(after)).is_some()
        || !explicit_subjects(&after[..after.len().min(64).min(floor_char_boundary(after, 64))])
            .is_empty()
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

/// Whether `next_block` continues an unclosed multi-paragraph quotation whose closing mark is
/// `closing`: either it opens with the matching opening quote mark (standard English/French
/// convention) or it contains an unmatched `closing` mark.
fn next_block_continues_quote(next_block: &SliceBlock, closing: char) -> bool {
    if !cast_source_block(next_block) || next_block.text.is_empty() {
        return false;
    }
    let opener = matching_opener(closing);
    let trimmed = next_block.text.trim_start();
    if trimmed.starts_with(opener) {
        return true;
    }
    if opener != closing {
        // Contains `closing` before any `opener` (e.g. second paragraph ends with `”` or `»`).
        let first_close = next_block.text.find(closing);
        let first_open = next_block.text.find(opener);
        return match (first_close, first_open) {
            (Some(c), Some(o)) => c < o,
            (Some(_), None) => true,
            _ => false,
        };
    }
    false
}

/// Scan a single block's quote spans, returning `(dialogue_mask, unclosed_closing_char_and_start)`.
fn scan_block_quotes(
    text: &str,
    carried_closing: Option<char>,
    uk_chapter: bool,
) -> (Vec<bool>, Option<(char, usize)>) {
    let mut dialogue = vec![false; text.len()];
    let mut stack: Vec<(char, usize)> = vec![];
    let mut skip_leading_opener = false;

    if let Some(closing) = carried_closing {
        let opener = matching_opener(closing);
        let trimmed = text.trim_start();
        if !trimmed.starts_with(opener) {
            stack.push((closing, 0));
        } else {
            // Normal scan will push the opening mark at the start of the paragraph.
            skip_leading_opener = false;
        }
    }
    let _ = skip_leading_opener;

    for (pos, c) in text.char_indices() {
        if c == '’' && is_apostrophe_not_closer(text, pos) {
            continue;
        }
        if stack.last().is_some_and(|(end, _)| *end == c) {
            let (end_char, start) = stack.pop().unwrap();
            let span_end = pos + c.len_utf8();
            if stack.is_empty() {
                let accept =
                    if end_char == '’' && start < text.len() && text[start..].starts_with('‘') {
                        is_uk_single_dialogue(text, start, span_end, uk_chapter)
                    } else {
                        true
                    };
                if accept {
                    dialogue[start..span_end].fill(true);
                }
            }
            continue;
        }
        let closing = match c {
            '“' => '”',
            '«' => '»',
            '"' => '"',
            '‘' if stack.is_empty() => {
                let prev = text[..pos].chars().next_back();
                if prev.is_some_and(char::is_alphanumeric) || is_leading_elision(text, pos) {
                    '\0'
                } else {
                    '’'
                }
            }
            _ => '\0',
        };
        if closing != '\0' {
            stack.push((closing, pos));
        }
    }

    let unclosed = if stack.len() == 1 {
        Some(stack[0])
    } else {
        None
    };
    (dialogue, unclosed)
}

pub(crate) fn segment(slice: &ChapterSlice, chapter_id: &str) -> Result<Vec<Span>, Error> {
    segment_indexed(slice, &SliceIndex::new(slice), chapter_id)
}

pub(crate) fn segment_indexed(
    slice: &ChapterSlice,
    index: &SliceIndex,
    chapter_id: &str,
) -> Result<Vec<Span>, Error> {
    if slice.chapter_id != chapter_id {
        return Err(Error::new(
            "invalid_request",
            "chapter_id does not match chapter_slice",
        ));
    }
    // Heuristic: is this chapter primarily using UK single-quote typography?
    let mut double_openers = 0usize;
    let mut single_openers = 0usize;
    for b in &slice.blocks {
        if !cast_source_block(b) {
            continue;
        }
        for c in b.text.chars() {
            match c {
                '“' | '«' | '"' => double_openers += 1,
                '‘' => single_openers += 1,
                _ => {}
            }
        }
    }
    let uk_chapter = single_openers > 0 && single_openers >= double_openers * 2;

    let mut spans = vec![];
    let tags = french_tags();
    let mut carried_closing: Option<char> = None;

    for (k, b) in slice.blocks.iter().enumerate() {
        if b.text.is_empty() {
            continue;
        }
        if !cast_source_block(b) {
            carried_closing = None;
            spans.push(make_span(b, 0, b.text.len(), false));
            continue;
        }

        let (mut dialogue, unclosed) = scan_block_quotes(&b.text, carried_closing, uk_chapter);
        if let Some((closing, start)) = unclosed {
            // Check if the immediately following non-empty block continues the quote.
            let next_block = slice.blocks[k + 1..].iter().find(|nb| !nb.text.is_empty());
            if next_block.is_some_and(|nb| next_block_continues_quote(nb, closing)) {
                dialogue[start..b.text.len()].fill(true);
                carried_closing = Some(closing);
            } else if carried_closing == Some(closing) {
                // Multi-paragraph continuation closing silently at paragraph end? No: only keep
                // unclosed if another paragraph continues; otherwise treat dangling opener as narration.
                carried_closing = None;
            } else {
                carried_closing = None;
            }
        } else {
            carried_closing = None;
        }

        let mut line_start = 0;
        for line in b.text.split_inclusive('\n') {
            let trimmed = line.trim_start();
            if dialogue_opener(trimmed) {
                let offset = line.len() - trimmed.len();
                dialogue[line_start + offset..line_start + line.len()].fill(true);
            }
            line_start += line.len();
        }

        // Explicit French reporting clauses (including hyphenated incises like `dit-il`,
        // `répondit-elle`, `s’écria-t-il`, `murmura-t-on`) inside guillemets/dash speech are
        // narration. Never swallow a closing `»`, `”`, or `"` into the narration span.
        for c in tags.captures_iter(&b.text) {
            if c.name("name")
                .is_some_and(|n| slice_name_key(n.as_str()).is_none())
            {
                continue;
            }
            let tag = c.name("tag").unwrap();
            let has_punct = c.name("punct").is_some();
            if !has_punct {
                let after = &b.text[tag.end()..];
                let trimmed_after = after.trim_start_matches([' ', '\t', '\u{a0}', '\u{202f}']);
                let valid_end = trimmed_after.is_empty()
                    || trimmed_after.starts_with('\n')
                    || trimmed_after.starts_with(['»', '”', '"', '’']);
                if !valid_end {
                    continue;
                }
            }
            if dialogue[tag.start()..tag.end()].iter().any(|v| *v) {
                dialogue[tag.start()..tag.end()].fill(false);
            }
        }

        let mut start = 0;
        let mut state = dialogue[0];
        for (pos, _) in b.text.char_indices().skip(1) {
            if dialogue[pos] != state {
                spans.push(make_span(b, start, pos, state));
                start = pos;
                state = dialogue[pos];
            }
        }
        spans.push(make_span(b, start, b.text.len(), state));
    }

    let mut sentences = vec![];
    let mut previous_block = None;
    let mut closing_quotes = HashSet::new();
    for span in spans {
        let block = index.block(slice, &span.block_id).unwrap();
        if previous_block != Some(block.block_id.as_str()) {
            closing_quotes = closing_quote_positions(&block.text);
            previous_block = Some(block.block_id.as_str());
        }
        sentences.extend(split_sentences(block, &span, &closing_quotes));
    }
    Ok(sentences)
}

fn split_sentences(block: &SliceBlock, span: &Span, closing_quotes: &HashSet<usize>) -> Vec<Span> {
    let text = &block.text[span.range.start..span.range.end];
    let chars: Vec<_> = text.char_indices().collect();
    let is_closing = |index: usize| closing_quotes.contains(&(span.range.start + chars[index].0));
    let mut cuts = vec![];
    for (i, (pos, c)) in chars.iter().enumerate() {
        if !matches!(c, '.' | '!' | '?' | '…') {
            continue;
        }
        if *c == '.' {
            let before = &text[..*pos];
            let word = before
                .split_whitespace()
                .next_back()
                .unwrap_or("")
                .trim_start_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase();
            if matches!(
                word.as_str(),
                "mr" | "mrs" | "ms" | "dr" | "mme" | "mlle" | "m" | "mm" | "prof" | "st" | "etc"
            ) {
                continue;
            }
            if i > 0
                && i + 1 < chars.len()
                && chars[i - 1].1.is_ascii_digit()
                && chars[i + 1].1.is_ascii_digit()
            {
                continue;
            }
        }
        let mut j = i + 1;
        while j < chars.len() && (matches!(chars[j].1, '.' | '!' | '?' | '…') || is_closing(j)) {
            j += 1;
        }
        if j < chars.len() && !chars[j].1.is_whitespace() {
            continue;
        }
        loop {
            while j < chars.len() && chars[j].1.is_whitespace() {
                j += 1;
            }
            if j < chars.len() && is_closing(j) {
                j += 1;
            } else {
                break;
            }
        }
        cuts.push(if j == chars.len() {
            text.len()
        } else {
            chars[j].0
        });
    }
    cuts.push(text.len());
    cuts.sort_unstable();
    cuts.dedup();
    let mut start = 0;
    let mut out = vec![];
    for end in cuts {
        if end > start {
            out.push(make_span(
                block,
                span.range.start + start,
                span.range.start + end,
                span.kind == "dialogue",
            ));
            start = end;
        }
    }
    out
}

fn closing_quote_positions(text: &str) -> HashSet<usize> {
    let mut stack = vec![];
    let mut closers = HashSet::new();
    for (pos, c) in text.char_indices() {
        if matches!(c, '\'' | '’') {
            let before = text[..pos].chars().next_back();
            let after = text[pos + c.len_utf8()..].chars().next();
            if before.is_some_and(char::is_alphanumeric) && after.is_some_and(char::is_alphanumeric)
            {
                continue;
            }
        }
        if stack.last() == Some(&c) {
            stack.pop();
            closers.insert(pos);
            continue;
        }
        let closing = match c {
            '“' => '”',
            '«' => '»',
            '"' => '"',
            '‘' => '’',
            '\'' => '\'',
            _ => continue,
        };
        stack.push(closing);
    }
    closers
}

fn make_span(b: &SliceBlock, start: usize, end: usize, dialogue: bool) -> Span {
    Span {
        span_id: id(
            "span",
            &[
                &b.block_id,
                &start.to_string(),
                &end.to_string(),
                &b.text[start..end],
            ],
        ),
        block_id: b.block_id.clone(),
        range: Range { start, end },
        kind: if dialogue { "dialogue" } else { "narration" }.into(),
    }
}

fn name_pattern() -> &'static str {
    r"[\p{Lu}][\p{L}\p{M}'’\-]*(?:[ \t]+[\p{Lu}][\p{L}\p{M}'’\-]*){0,2}"
}

const FR_INCISE_VERBS: &str = "dit|disait|demanda|demandait|répondit|répondait|s['’]écria|s['’]écriait|ajouta|ajoutait|murmura|murmurait|cria|criait|souffla|déclara|reprit|reprenait|interrogea|continua|poursuivit|chuchota|hurla|soupira|balbutia|observa|remarqua|expliqua|insista|annonça|répliqua|grommela|questionna|interrompit";

/// French reporting incises inside guillemets or dash dialogue:
/// supports named subjects (`dit M. de Villefort`), unhyphenated pronouns (`dit il`),
/// and hyphenated literary incises (`dit-il`, `répondit-elle`, `s’écria-t-il`, `murmura-t-on`).
fn french_tags() -> &'static Regex {
    static TAGS: OnceLock<Regex> = OnceLock::new();
    TAGS.get_or_init(|| {
        Regex::new(&format!(
            r"(?P<tag>(?:,\s*|[—–]\s*|--\s*)(?:{FR_INCISE_VERBS})(?:(?:-t)?-(?:il|elle|on|je|ils|elles)\b|\s+(?:(?P<name>{})|il|elle|on)\b)(?P<punct>\s*[,.;!?…]|\s*[—–]|\s*--)?)",
            titled_name_pattern()
        ))
        .unwrap()
    })
}

/// Titles written before a name: `(lowercase form, may end with a full stop, may be lowercase)`.
const TITLES: [(&str, bool, bool); 43] = [
    ("m", true, false),
    ("mr", true, false),
    ("mrs", true, false),
    ("ms", true, false),
    ("dr", true, false),
    ("mme", true, false),
    ("mlle", true, false),
    ("mgr", false, false),
    ("mister", false, false),
    ("miss", false, false),
    ("sir", false, false),
    ("lady", false, false),
    ("lord", false, false),
    ("madam", false, false),
    ("captain", false, false),
    ("major", false, false),
    ("reverend", false, false),
    ("father", false, false),
    ("uncle", false, false),
    ("aunt", false, false),
    ("doctor", false, false),
    ("colonel", false, true),
    ("monsieur", false, true),
    ("madame", false, true),
    ("mademoiselle", false, true),
    ("docteur", false, true),
    ("maître", false, true),
    ("abbé", false, true),
    ("père", false, true),
    ("frère", false, true),
    ("sœur", false, true),
    ("comte", false, true),
    ("comtesse", false, true),
    ("duc", false, true),
    ("duchesse", false, true),
    ("baron", false, true),
    ("baronne", false, true),
    ("marquis", false, true),
    ("marquise", false, true),
    ("capitaine", false, true),
    ("général", false, true),
    ("oncle", false, true),
    ("tante", false, true),
];

const FORMS_OF_ADDRESS: [&str; 14] = [
    "sire",
    "monseigneur",
    "majesté",
    "excellence",
    "altesse",
    "milord",
    "milady",
    "ma'am",
    "ma’am",
    "majesty",
    "highness",
    "excellency",
    "lordship",
    "ladyship",
];

const ADDRESS_POSSESSIVES: [&str; 8] = ["votre", "vos", "sa", "son", "ses", "notre", "your", "his"];
const MASCULINE_CIVIL: [&str; 4] = ["m", "mr", "mister", "monsieur"];
const ABBREVIATIONS: [&str; 10] = [
    "mr", "mrs", "ms", "dr", "mme", "mlle", "m", "mm", "prof", "st",
];
const PARTICLES: [&str; 5] = ["de", "du", "des", "von", "van"];

fn title_word(word: &str) -> Option<(&'static str, bool)> {
    let nfc: String = word.nfc().collect();
    let lower = nfc.to_lowercase();
    let mut chars = nfc.chars();
    let first = chars.next()?;
    let rest = chars.as_str();
    let capitalised =
        first.is_uppercase() && (rest.to_lowercase() == rest || rest.to_uppercase() == rest);
    TITLES
        .iter()
        .find(|(t, _, lowercase)| *t == lower && (capitalised || (*lowercase && nfc == *t)))
        .map(|(t, dot, _)| (*t, *dot))
}

fn form_of_address(word: &str) -> bool {
    let lower = word.nfc().collect::<String>().to_lowercase();
    FORMS_OF_ADDRESS.contains(&lower.as_str())
}

fn key_title(title: &str) -> Option<&str> {
    if MASCULINE_CIVIL.contains(&title) {
        return None;
    }
    Some(match title {
        "mme" => "madame",
        "mlle" => "mademoiselle",
        "mgr" => "monseigneur",
        other => other,
    })
}

/// Canonical Unicode NFC grouping key for a name mention: normalizes titles (`mme` = `madame`),
/// strips plain masculine civil titles (`Mr. Darcy` -> `darcy`) and nobility particles, and
/// rejects bare titles, single initials, and forms of address.
pub(crate) fn slice_name_key(text: &str) -> Option<String> {
    let nfc: String = text.nfc().collect();
    let words: Vec<&str> = nfc.split_whitespace().collect();
    let (first, tail) = words.split_first()?;
    let bare = first.strip_suffix('.').unwrap_or(first).to_lowercase();
    let titled = !tail.is_empty()
        && TITLES
            .iter()
            .any(|(t, dot, _)| *t == bare && (*dot || !first.ends_with('.')));
    let key = if titled {
        let mut name: Vec<String> = tail.iter().map(|w| w.to_lowercase()).collect();
        if name.len() > 2 && name[0] == "de" && name[1] == "la" {
            name.drain(..2);
        } else if name.len() > 1 && PARTICLES.contains(&name[0].as_str()) {
            name.remove(0);
        }
        for elision in ["d'", "d’"] {
            if let Some(rest) = name[0].strip_prefix(elision) {
                name[0] = rest.to_string();
            }
        }
        let name = name.join(" ");
        if title_only(&name) {
            return None;
        }
        match key_title(&bare) {
            Some(title) => format!("{title} {name}"),
            None => name,
        }
    } else {
        nfc.to_lowercase()
    };
    (!key.trim().is_empty() && !title_only(key.trim_end_matches('.'))).then_some(key)
}

fn title_only(key: &str) -> bool {
    title_or_initial(key) || form_of_address(key) || TITLES.iter().any(|(t, _, _)| *t == key)
}

#[derive(Clone, Debug)]
struct Word {
    start: usize,
    end: usize,
    cap_start: Option<usize>,
}

impl Word {
    fn text<'a>(&self, t: &'a str) -> &'a str {
        &t[self.start..self.end]
    }
    fn elided(&self) -> bool {
        self.cap_start.is_some_and(|c| c != self.start)
    }
    fn name<'a>(&self, t: &'a str) -> &'a str {
        &t[self.cap_start.unwrap_or(self.start)..self.end]
    }
}

fn words(t: &str) -> Vec<Word> {
    static WORD: OnceLock<Regex> = OnceLock::new();
    let re = WORD.get_or_init(|| Regex::new(r"[\p{L}\p{M}]+(?:['’\-][\p{L}\p{M}]+)*").unwrap());
    re.find_iter(t)
        .map(|m| {
            let s = m.as_str();
            let cap_start = if s.chars().next().is_some_and(char::is_uppercase) {
                Some(m.start())
            } else {
                s.char_indices()
                    .zip(s.chars().skip(1))
                    .find(|((_, c), next)| matches!(c, '\'' | '’') && next.is_uppercase())
                    .map(|((i, c), _)| m.start() + i + c.len_utf8())
            };
            Word {
                start: m.start(),
                end: m.end(),
                cap_start,
            }
        })
        .collect()
}

fn blank(t: &str) -> bool {
    !t.is_empty()
        && t.chars()
            .all(|c| matches!(c, ' ' | '\t' | '\u{a0}' | '\u{202f}'))
}

fn sentence_initial(t: &str, start: usize) -> bool {
    let before = &t[..start];
    let mut it = before.char_indices().rev().peekable();
    while let Some((pos, c)) = it.next() {
        match c {
            c if c.is_whitespace() => {}
            '—' | '–' | '-' | '_' | '*' => {}
            '«' | '“' | '‘' | '(' | '[' => return true,
            '"' | '\'' | '’' => match it.peek() {
                None => return true,
                Some((_, p)) if p.is_whitespace() => return true,
                Some((_, p)) if p.is_alphanumeric() => return false,
                _ => {}
            },
            '”' | '»' | ')' | ']' => {}
            '!' | '?' | '…' | ':' => return true,
            '.' => {
                let word: String = before[..pos]
                    .chars()
                    .rev()
                    .take_while(|c| c.is_alphabetic())
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                return !ABBREVIATIONS.contains(&word.to_lowercase().as_str());
            }
            _ => return false,
        }
    }
    true
}

fn titled_name(t: &str, ws: &[Word], i: usize) -> Option<usize> {
    let w = &ws[i];
    if w.elided() {
        return None;
    }
    let (_, dot) = title_word(w.text(t))?;
    let mut j = i + 1;
    let gap = &t[w.end..ws.get(j)?.start];
    let gap = if dot {
        gap.strip_prefix('.').unwrap_or(gap)
    } else {
        gap
    };
    if !blank(gap) {
        return None;
    }
    let lower = |k: usize| ws.get(k).map(|w| w.text(t));
    if lower(j) == Some("de")
        && lower(j + 1) == Some("la")
        && blank(&t[ws[j].end..ws[j + 1].start])
        && ws
            .get(j + 2)
            .is_some_and(|n| blank(&t[ws[j + 1].end..n.start]))
    {
        j += 2;
    } else if lower(j).is_some_and(|p| PARTICLES.contains(&p))
        && ws.get(j + 1).is_some_and(|n| blank(&t[ws[j].end..n.start]))
    {
        j += 1;
    }
    let first = ws.get(j)?;
    let elided_particle =
        first.elided() && ["d'", "d’"].contains(&&t[first.start..first.cap_start.unwrap()]);
    if first.cap_start.is_none() || (first.elided() && !elided_particle) {
        return None;
    }
    let name_word = |n: &Word| {
        let s = n.name(t);
        title_word(s).is_none() && !form_of_address(s) && !stopped(s)
    };
    if !name_word(first) {
        return None;
    }
    let mut end = j;
    while end + 1 < ws.len()
        && end + 1 - j < 3
        && blank(&t[ws[end].end..ws[end + 1].start])
        && ws[end + 1].cap_start == Some(ws[end + 1].start)
        && name_word(&ws[end + 1])
    {
        end += 1;
    }
    Some(end)
}

fn slice_names(blocks: &[&SliceBlock]) -> Vec<(String, Range)> {
    let parsed: Vec<(&SliceBlock, Vec<Word>)> =
        blocks.iter().map(|b| (*b, words(&b.text))).collect();
    let mut inside: HashSet<String> = HashSet::new();
    for (b, ws) in &parsed {
        for w in ws {
            if let Some(c) = w.cap_start {
                if !sentence_initial(&b.text, c) {
                    inside.insert(w.name(&b.text).nfc().collect());
                }
            }
        }
    }
    let cut_after = |k: usize| -> bool {
        let Some((prev, ws)) = k.checked_sub(1).map(|j| &parsed[j]) else {
            return false;
        };
        ws.last().is_some_and(|w| {
            let rest = prev.text[w.end..].trim_end();
            let word = w.text(&prev.text);
            (rest.is_empty() || rest == ".")
                && (title_word(word).is_some_and(|(t, _)| !MASCULINE_CIVIL.contains(&t))
                    || ADDRESS_POSSESSIVES.contains(&word.to_lowercase().as_str()))
        })
    };
    let mut out = vec![];
    for (k, (b, ws)) in parsed.iter().enumerate() {
        let t = b.text.as_str();
        let mut i = 0;
        if cut_after(k) && ws.first().is_some_and(|w| w.cap_start == Some(w.start)) {
            i = 1;
            while i < ws.len().min(3)
                && blank(&t[ws[i - 1].end..ws[i].start])
                && ws[i].cap_start == Some(ws[i].start)
            {
                i += 1;
            }
        }
        while i < ws.len() {
            let w = &ws[i];
            if !w.elided() && title_word(w.text(t)).is_some() {
                match titled_name(t, ws, i) {
                    Some(end) => {
                        out.push((
                            b.block_id.clone(),
                            Range {
                                start: w.start,
                                end: ws[end].end,
                            },
                        ));
                        i = end + 1;
                    }
                    None => i += 1,
                }
                continue;
            }
            if w.cap_start.is_none() || form_of_address(w.name(t)) {
                i += 1;
                continue;
            }
            let mut end = i;
            while end + 1 < ws.len()
                && end + 1 - i < 3
                && blank(&t[ws[end].end..ws[end + 1].start])
                && ws[end + 1].cap_start == Some(ws[end + 1].start)
                && title_word(ws[end + 1].text(t)).is_none()
                && !form_of_address(ws[end + 1].text(t))
            {
                end += 1;
            }
            if end == i && ADDRESS_POSSESSIVES.contains(&w.name(t).to_lowercase().as_str()) {
                match ws.get(i + 1) {
                    Some(n) if blank(&t[w.end..n.start]) && form_of_address(n.text(t)) => {
                        i += 2;
                        continue;
                    }
                    None if t[w.end..].trim().is_empty() => break,
                    _ => {}
                }
            }
            for run in ws[i..=end].split(|w| stopped(w.name(t))) {
                let run = match run.first() {
                    Some(first)
                        if sentence_initial(t, first.cap_start.unwrap_or(first.start))
                            && !inside.contains(&first.name(t).nfc().collect::<String>()) =>
                    {
                        &run[1..]
                    }
                    _ => run,
                };
                let Some(first) = run.first() else { continue };
                let start = first.cap_start.unwrap_or(first.start);
                if run.len() == 1 && first.name(t).chars().count() == 1 {
                    continue;
                }
                out.push((
                    b.block_id.clone(),
                    Range {
                        start,
                        end: run.last().unwrap().end,
                    },
                ));
            }
            i = end + 1;
        }
    }
    out
}

fn titled_name_pattern() -> String {
    let titles: Vec<String> = TITLES
        .iter()
        .map(|(t, dot, lowercase)| {
            let mut c = t.chars();
            let first = c.next().unwrap();
            let cap = format!("{}{}", first.to_uppercase(), regex::escape(c.as_str()));
            let word = if *lowercase {
                format!("(?:{cap}|{})", regex::escape(t))
            } else {
                cap
            };
            if *dot {
                format!(r"{word}\.?")
            } else {
                word
            }
        })
        .collect();
    format!(
        r"(?:\b(?:{})[ \t\u{{a0}}]+(?:(?:de[ \t]+la|de|du|des|von|van)[ \t]+|d['’])?)?{}",
        titles.join("|"),
        name_pattern()
    )
}

fn stopped(t: &str) -> bool {
    let lower = t.nfc().collect::<String>().to_lowercase();
    matches!(
        lower.as_str(),
        "i" | "je"
            | "he"
            | "she"
            | "we"
            | "they"
            | "you"
            | "it"
            | "the"
            | "a"
            | "an"
            | "this"
            | "that"
            | "hello"
            | "hi"
            | "yes"
            | "no"
            | "oh"
            | "my"
            | "me"
            | "his"
            | "her"
            | "le"
            | "la"
            | "les"
            | "un"
            | "une"
            | "des"
            | "il"
            | "elle"
            | "nous"
            | "vous"
            | "tu"
            | "ils"
            | "elles"
            | "bonjour"
            | "salut"
            | "oui"
            | "non"
            | "mon"
            | "ma"
            | "mes"
            | "ce"
            | "cette"
            | "mais"
            | "puis"
            | "alors"
            | "ensuite"
            | "chapter"
            | "chapitre"
            | "when"
            | "then"
            | "and"
            | "but"
            | "said"
            | "tell"
            | "please"
            | "what"
            | "who"
            | "where"
            | "why"
            | "how"
            | "do"
            | "don"
            | "don’t"
            | "don't"
            | "can"
            | "could"
            | "would"
            | "will"
            | "not"
            | "now"
            | "here"
            | "there"
            | "let"
            | "let’s"
            | "let's"
            | "look"
            | "listen"
            | "good"
            | "merci"
            | "pourquoi"
            | "comment"
            | "quand"
            | "où"
            | "moi"
            | "toi"
            | "maman"
            | "papa"
    )
}

pub(crate) fn mentions(
    slice: &ChapterSlice,
    seg: &Segmentation,
    descriptions: bool,
) -> Result<Vec<Mention>, Error> {
    mentions_indexed(slice, &SliceIndex::new(slice), seg, descriptions)
}

pub(crate) fn mentions_indexed(
    slice: &ChapterSlice,
    _index: &SliceIndex,
    seg: &Segmentation,
    descriptions: bool,
) -> Result<Vec<Mention>, Error> {
    static PRONOUNS: OnceLock<Regex> = OnceLock::new();
    let pronouns = PRONOUNS.get_or_init(|| {
        Regex::new(r"(?i)\b(?:I|he|she|they|we|you|je|il|elle|ils|elles|nous|vous|tu)\b").unwrap()
    });
    let mut out = vec![];
    let span_blocks: HashSet<_> = seg.spans.iter().map(|s| s.block_id.as_str()).collect();
    let sources: Vec<&SliceBlock> = slice
        .blocks
        .iter()
        .filter(|b| cast_source_block(b) && span_blocks.contains(b.block_id.as_str()))
        .collect();
    let found_names = slice_names(&sources);
    let mut named: HashMap<&str, Vec<&Range>> = HashMap::new();
    for (block, r) in &found_names {
        named.entry(block.as_str()).or_default().push(r);
    }
    let mut spans: HashMap<&str, Vec<&Range>> = HashMap::new();
    let mut dialogue: HashMap<&str, Vec<Range>> = HashMap::new();
    for span in &seg.spans {
        spans.entry(&span.block_id).or_default().push(&span.range);
        if descriptions && span.kind == "dialogue" {
            dialogue
                .entry(&span.block_id)
                .or_default()
                .push(span.range.clone());
        }
    }
    for b in &sources {
        let bid = &b.block_id;
        let within = spans.get(bid.as_str());
        let found: Vec<Range> = named
            .get(bid.as_str())
            .into_iter()
            .flatten()
            .filter(|r| {
                within.is_some_and(|ranges| {
                    ranges.iter().any(|s| s.start <= r.start && r.end <= s.end)
                })
            })
            .map(|r| (*r).clone())
            .collect();

        if descriptions {
            let described_here: Vec<(Range, String)> = crate::descriptions::find(
                &b.text,
                dialogue.get(bid.as_str()).map(Vec::as_slice).unwrap_or(&[]),
            )
            .into_iter()
            .filter(|(r, _)| {
                !found.iter().any(|n| n.start < r.end && r.start < n.end)
                    && within.is_some_and(|ranges| {
                        ranges.iter().any(|s| s.start <= r.start && r.end <= s.end)
                    })
            })
            .collect();
            for (r, _) in described_here {
                out.push(Mention {
                    mention_id: id(
                        "mention",
                        &[
                            &seg.chapter_slice.sha256,
                            bid,
                            &r.start.to_string(),
                            &r.end.to_string(),
                        ],
                    ),
                    block_id: bid.clone(),
                    text: b.text[r.start..r.end].into(),
                    range: r,
                    kind: "description".into(),
                });
            }
        }
        for r in found {
            out.push(Mention {
                mention_id: id(
                    "mention",
                    &[
                        &seg.chapter_slice.sha256,
                        bid,
                        &r.start.to_string(),
                        &r.end.to_string(),
                    ],
                ),
                block_id: bid.clone(),
                text: b.text[r.start..r.end].into(),
                range: r,
                kind: "name".into(),
            });
        }
        for m in pronouns.find_iter(&b.text) {
            if within.is_some_and(|ranges| {
                ranges
                    .iter()
                    .any(|s| s.start <= m.start() && m.end() <= s.end)
            }) {
                out.push(Mention {
                    mention_id: id(
                        "mention",
                        &[
                            &seg.chapter_slice.sha256,
                            bid,
                            &m.start().to_string(),
                            &m.end().to_string(),
                        ],
                    ),
                    block_id: bid.clone(),
                    range: Range {
                        start: m.start(),
                        end: m.end(),
                    },
                    text: m.as_str().into(),
                    kind: "pronoun".into(),
                });
            }
        }
    }
    out.sort_by(|a, b| {
        (&a.block_id, a.range.start, &a.mention_id).cmp(&(
            &b.block_id,
            b.range.start,
            &b.mention_id,
        ))
    });
    Ok(out)
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum GroupKey {
    /// Name scoped across all reconciled mention sets via Unicode NFC `slice_name_key`.
    Name(String),
    /// Description scoped strictly to its chapter slice.
    Description(String, String, String),
}

const TITLE_NAMES: [&str; 42] = [
    "m",
    "mr",
    "mrs",
    "ms",
    "miss",
    "dr",
    "sir",
    "lady",
    "lord",
    "madam",
    "madame",
    "mme",
    "mademoiselle",
    "mlle",
    "monsieur",
    "mgr",
    "docteur",
    "maître",
    "me",
    "abbé",
    "père",
    "frère",
    "sœur",
    "comte",
    "comtesse",
    "duc",
    "duchesse",
    "baron",
    "baronne",
    "marquis",
    "marquise",
    "capitaine",
    "colonel",
    "général",
    "captain",
    "major",
    "reverend",
    "father",
    "uncle",
    "aunt",
    "oncle",
    "tante",
];

fn title_or_initial(key: &str) -> bool {
    key.chars().count() == 1 || TITLE_NAMES.contains(&key)
}

impl GroupKey {
    fn candidate_id(&self) -> String {
        match self {
            Self::Name(key) => id("candidate", &["slice-name", key]),
            Self::Description(slice, chapter, key) => {
                id("candidate", &["slice-description", slice, chapter, key])
            }
        }
    }
}

pub(crate) fn reconcile(mut sets: Vec<(ArtifactRef, Mentions)>) -> Result<Candidates, Error> {
    reconcile_sets(&mut sets)
}

pub(crate) fn reconcile_sets(sets: &mut Vec<(ArtifactRef, Mentions)>) -> Result<Candidates, Error> {
    sets.sort_by(|a, b| a.0.sha256.cmp(&b.0.sha256));
    sets.dedup_by(|a, b| a.0 == b.0);
    let mut groups: BTreeMap<GroupKey, Vec<(String, MentionEvidence)>> = BTreeMap::new();
    for (r, set) in sets.iter() {
        let mut ids = HashSet::new();
        for m in &set.mentions {
            if !ids.insert(&m.mention_id) {
                return Err(Error::new("invalid_artifact", "duplicate mention_id"));
            }
            if m.text.trim().is_empty() {
                continue;
            }
            let group = match m.kind.as_str() {
                "name" => match slice_name_key(&m.text) {
                    Some(key) => GroupKey::Name(key),
                    None => continue,
                },
                "description" => GroupKey::Description(
                    set.chapter_slice.sha256.clone(),
                    set.chapter_id.clone(),
                    m.text.nfc().collect::<String>().to_lowercase(),
                ),
                _ => continue,
            };
            groups.entry(group).or_default().push((
                m.text.clone(),
                MentionEvidence {
                    mentions: r.clone(),
                    mention_id: m.mention_id.clone(),
                },
            ));
        }
    }
    let mut candidates = vec![];
    for (group, mut entries) in groups {
        entries.sort_by(|a, b| {
            (&a.1.mentions.sha256, &a.1.mention_id).cmp(&(&b.1.mentions.sha256, &b.1.mention_id))
        });
        let mut labels: Vec<_> = entries.iter().map(|e| e.0.clone()).collect();
        labels.sort();
        labels.dedup();
        candidates.push(Candidate {
            candidate_id: group.candidate_id(),
            labels,
            evidence: entries.into_iter().map(|e| e.1).collect(),
            gender: Gender::Unknown,
        });
    }
    Ok(Candidates {
        schema_id: "whisperbook.cast_candidates".into(),
        schema_version: ARTIFACT_SCHEMA_VERSION,
        mention_sets: sets.iter().map(|s| s.0.clone()).collect(),
        base_cast: None,
        candidates,
        storyteller_gender: Gender::Unknown,
    })
}

const REPORTING_VERBS: &str = "said|asked|replied|whispered|shouted|cried|murmured|muttered|added|answered|announced|exclaimed|snapped|inquired|demanded|interrupted|sighed|continued|dit|disait|demanda|répondit|murmura|cria|s['’]écria|ajouta|déclara|annonça|reprit|souffla|interrogea|répliqua|chuchota|hurla|soupira|continua|poursuivit";

fn reporting_patterns(name: &str) -> Vec<Regex> {
    [
        format!(r"(?P<name>{name})\s+(?:{REPORTING_VERBS})\b"),
        format!(r"\b(?:{REPORTING_VERBS})\s+(?P<name>{name})"),
    ]
    .iter()
    .map(|pattern| Regex::new(pattern).unwrap())
    .collect()
}

/// Reporting subjects in narration (`Alice said`, `said Mrs. Bennet`, `dit M. de Villefort`).
pub(crate) fn explicit_subjects(t: &str) -> Vec<(String, Range)> {
    static PATTERNS: OnceLock<Vec<Regex>> = OnceLock::new();
    let patterns = PATTERNS.get_or_init(|| reporting_patterns(&titled_name_pattern()));
    let mut out = vec![];
    for p in patterns {
        for cap in p.captures_iter(t) {
            let n = cap.name("name").unwrap();
            let mut ws: Vec<&str> = n.as_str().split_whitespace().collect();
            if ws.len() > 1 && title_word(ws[0].strip_suffix('.').unwrap_or(ws[0])).is_some() {
                ws.remove(0);
                ws.retain(|w| !PARTICLES.contains(w) && *w != "la");
            }
            if !ws.iter().any(|w| stopped(w)) {
                let whole = cap.get(0).unwrap();
                out.push((
                    n.as_str().into(),
                    Range {
                        start: whole.start(),
                        end: whole.end(),
                    },
                ));
            }
        }
    }
    out
}

/// Bilingual EN/FR adjacent pronoun speech-tag gender hint for unresolved `unknown` decisions
/// (`she said`, `he whispered`, `dit-il`, `répondit-elle`, `s’écria-t-elle`, `elle murmura`).
pub(crate) fn pronoun_gender_hint(
    preceding: Option<&str>,
    following: Option<&str>,
) -> Option<GenderHint> {
    static AFTER: OnceLock<Regex> = OnceLock::new();
    static BEFORE: OnceLock<Regex> = OnceLock::new();
    let after = AFTER.get_or_init(|| {
        Regex::new(&format!(
            r"^[\s,;:—–-]{{0,12}}(?:(?P<p1>he|she|il|elle)\s+(?:[a-z]+ly\s+)?(?:{REPORTING_VERBS})\b|(?:{REPORTING_VERBS})(?:(?:-t)?-(?P<p2>il|elle)|\s+(?P<p3>he|she|il|elle))\b)"
        ))
        .unwrap()
    });
    let before = BEFORE.get_or_init(|| {
        Regex::new(&format!(
            r#"(?i)(?:\b(?P<p1>he|she|il|elle)\s+(?:[a-z]+ly\s+)?(?:{REPORTING_VERBS})|\b(?:{REPORTING_VERBS})(?:(?:-t)?-(?P<p2>il|elle)|\s+(?P<p3>he|she|il|elle)))[^\n“”"«»‘’]{{0,12}}$"#
        ))
        .unwrap()
    });
    let classify = |cap: regex::Captures<'_>| -> Option<GenderHint> {
        let p = cap
            .name("p1")
            .or_else(|| cap.name("p2"))
            .or_else(|| cap.name("p3"))?
            .as_str()
            .to_lowercase();
        match p.as_str() {
            "she" | "elle" => Some(GenderHint::Female),
            "he" | "il" => Some(GenderHint::Male),
            _ => None,
        }
    };
    following
        .and_then(|t| after.captures(t).and_then(classify))
        .or_else(|| preceding.and_then(|t| before.captures(t).and_then(classify)))
}

pub(crate) fn attribute(
    slice: &ChapterSlice,
    seg: &Segmentation,
    cast: &Candidates,
) -> Result<Vec<Decision>, Error> {
    attribute_indexed(slice, &SliceIndex::new(slice), seg, cast)
}

pub(crate) fn attribute_indexed(
    slice: &ChapterSlice,
    index: &SliceIndex,
    seg: &Segmentation,
    cast: &Candidates,
) -> Result<Vec<Decision>, Error> {
    let mut labels: HashMap<String, Vec<&Candidate>> = HashMap::new();
    for candidate in &cast.candidates {
        let mut seen = HashSet::new();
        for label in &candidate.labels {
            let Some(key) = slice_name_key(label) else {
                continue;
            };
            if seen.insert(key.clone()) {
                labels.entry(key).or_default().push(candidate);
            }
        }
    }
    let mut out = vec![];
    let mut i = 0;
    while i < seg.spans.len() {
        let s = &seg.spans[i];
        if s.kind != "dialogue" {
            out.push(Decision::narrator(s.span_id.clone()));
            i += 1;
            continue;
        }
        let b = index.block(slice, &s.block_id).unwrap();
        let mut subjects = vec![];
        let run_start = i;
        let mut run_end = i;
        while run_end + 1 < seg.spans.len()
            && seg.spans[run_end + 1].block_id == s.block_id
            && seg.spans[run_end + 1].kind == "dialogue"
        {
            run_end += 1;
        }
        let prev_span = run_start
            .checked_sub(1)
            .map(|idx| &seg.spans[idx])
            .filter(|n| n.block_id == s.block_id && n.kind == "narration");
        let next_span = run_end
            .checked_add(1)
            .filter(|&idx| idx < seg.spans.len())
            .map(|idx| &seg.spans[idx])
            .filter(|n| n.block_id == s.block_id && n.kind == "narration");

        for (is_before, n) in [(true, prev_span), (false, next_span)] {
            let Some(n) = n else { continue };
            let t = &b.text[n.range.start..n.range.end];
            for (name, r) in explicit_subjects(t) {
                let distance = if is_before { t.len() - r.end } else { r.start };
                if distance <= 12 {
                    subjects.push((
                        name,
                        Range {
                            start: n.range.start + r.start,
                            end: n.range.start + r.end,
                        },
                    ));
                }
            }
        }
        let mut matches = vec![];
        for (name, r) in subjects {
            if let Some(candidates) = slice_name_key(&name).and_then(|key| labels.get(&key)) {
                for candidate in candidates {
                    matches.push((candidate.candidate_id.clone(), r.clone()));
                }
            }
        }
        matches.sort_by(|a, b| (&a.0, a.1.start).cmp(&(&b.0, b.1.start)));
        matches.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
        let unique: HashSet<_> = matches.iter().map(|m| &m.0).collect();

        let evidence: Vec<SupportingSpan> = matches
            .iter()
            .map(|m| SupportingSpan {
                block_id: s.block_id.clone(),
                range: m.1.clone(),
            })
            .collect();

        let template = if unique.len() == 1 {
            Decision::candidate(
                s.span_id.clone(),
                matches[0].0.clone(),
                None,
                vec![],
                evidence,
            )
        } else {
            let preceding = prev_span.map(|n| &b.text[n.range.start..n.range.end]);
            let following = next_span.map(|n| &b.text[n.range.start..n.range.end]);
            let gender_hint = pronoun_gender_hint(preceding, following);
            let alternatives = matches
                .iter()
                .map(|m| Alternative {
                    candidate_id: m.0.clone(),
                    confidence: None,
                })
                .collect();
            Decision::unknown(s.span_id.clone(), gender_hint, alternatives, evidence)
        };
        for span in &seg.spans[run_start..=run_end] {
            let mut decision = template.clone();
            decision.span_id = span.span_id.clone();
            out.push(decision);
        }
        i = run_end + 1;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r() -> ArtifactRef {
        ArtifactRef {
            schema_id: "whisperbook.chapter_slice".into(),
            schema_version: ARTIFACT_SCHEMA_VERSION,
            sha256: "a".repeat(64),
            media_type: "application/json".into(),
            byte_length: 1,
        }
    }

    fn slice_of(language: &str, texts: &[&str]) -> ChapterSlice {
        ChapterSlice {
            schema_id: "whisperbook.chapter_slice".into(),
            schema_version: ARTIFACT_SCHEMA_VERSION,
            chapter_id: "ch".into(),
            title: "".into(),
            language: language.into(),
            extent: "chapter".into(),
            blocks: texts
                .iter()
                .enumerate()
                .map(|(i, t)| SliceBlock {
                    block_id: format!("b{i}"),
                    text: (*t).into(),
                    role: "narration".into(),
                    language: None,
                    language_ranges: None,
                    style_ranges: None,
                })
                .collect(),
        }
    }

    fn seg(slice: &ChapterSlice) -> Segmentation {
        Segmentation {
            schema_id: "whisperbook.segmentation".into(),
            schema_version: ARTIFACT_SCHEMA_VERSION,
            chapter_slice: r(),
            chapter_id: "ch".into(),
            spans: segment(slice, "ch").unwrap(),
        }
    }

    fn names(texts: &[&str]) -> Vec<String> {
        let sl = slice_of("fr", texts);
        let s = seg(&sl);
        mentions(&sl, &s, false)
            .unwrap()
            .into_iter()
            .filter(|m| m.kind == "name")
            .map(|m| m.text)
            .collect()
    }

    #[test]
    fn unicode_partition_and_interruption() {
        for t in [
            "Élodie dit : « Bonjour, dit Élodie, déjà là ? » Puis elle partit.",
            "Alice said, “Hello ‘friend’.” Then Bob replied, \"Bye.\"",
            "— Salut, dit Élodie.\n— À demain !",
        ] {
            let sl = slice_of("fr", &[t]);
            let s = seg(&sl);
            let joined: String = s
                .spans
                .iter()
                .map(|s| &t[s.range.start..s.range.end])
                .collect();
            assert_eq!(joined, t);
            assert!(s.spans.iter().any(|s| s.kind == "dialogue"));
            assert!(s.spans.iter().all(|s| valid_range(t, &s.range)));
        }
    }

    #[test]
    fn french_hyphenated_incises_and_curly_apostrophe() {
        let t = "« Bonjour, dit-il, déjà là ? »";
        let sl = slice_of("fr", &[t]);
        let s = seg(&sl);
        let parts: Vec<(&str, &str)> = s
            .spans
            .iter()
            .map(|sp| (sp.kind.as_str(), &t[sp.range.start..sp.range.end]))
            .collect();
        assert_eq!(
            parts,
            vec![
                ("dialogue", "« Bonjour"),
                ("narration", ", dit-il,"),
                ("dialogue", " déjà là ? »"),
            ]
        );

        let t2 = "« Impossible, s’écria-t-elle ! »";
        let sl2 = slice_of("fr", &[t2]);
        let s2 = seg(&sl2);
        let narr: Vec<&str> = s2
            .spans
            .iter()
            .filter(|sp| sp.kind == "narration")
            .map(|sp| &t2[sp.range.start..sp.range.end])
            .collect();
        assert_eq!(narr, vec![", s’écria-t-elle !"]);
        // Closing guillemet stays outside the narration tag.
        let last = s2.spans.last().unwrap();
        assert_eq!(&t2[last.range.start..last.range.end], " »");

        let t3 = "— Silence, murmura-t-on.";
        let sl3 = slice_of("fr", &[t3]);
        let s3 = seg(&sl3);
        let narr3: Vec<&str> = s3
            .spans
            .iter()
            .filter(|sp| sp.kind == "narration")
            .map(|sp| &t3[sp.range.start..sp.range.end])
            .collect();
        assert_eq!(narr3, vec![", murmura-t-on."]);
    }

    #[test]
    fn uk_single_quotes_and_apostrophes() {
        let t = "‘I don’t think so,’ said Alice. ‘Wait!’";
        let sl = slice_of("en-GB", &[t]);
        let s = seg(&sl);
        let dial: Vec<&str> = s
            .spans
            .iter()
            .filter(|sp| sp.kind == "dialogue")
            .map(|sp| &t[sp.range.start..sp.range.end])
            .collect();
        assert_eq!(dial, vec!["‘I don’t think so,’", "‘Wait!’"]);

        // Scare-quoted single word in narration stays narration.
        let t2 = "He called it ‘progress’ and walked away.";
        let sl2 = slice_of("en-GB", &[t2]);
        let s2 = seg(&sl2);
        assert!(s2.spans.iter().all(|sp| sp.kind == "narration"));
    }

    #[test]
    fn multi_paragraph_open_quotes_continue_across_blocks() {
        let sl = slice_of(
            "en",
            &[
                "Alice said, “First paragraph of a long speech.",
                "“Second paragraph continues and closes.”",
                "Then silence fell.",
            ],
        );
        let s = seg(&sl);
        let kinds: Vec<(&str, &str, &str)> = s
            .spans
            .iter()
            .map(|sp| {
                let b = sl
                    .blocks
                    .iter()
                    .find(|b| b.block_id == sp.block_id)
                    .unwrap();
                (
                    sp.block_id.as_str(),
                    sp.kind.as_str(),
                    &b.text[sp.range.start..sp.range.end],
                )
            })
            .collect();
        assert_eq!(
            kinds,
            vec![
                ("b0", "narration", "Alice said, "),
                ("b0", "dialogue", "“First paragraph of a long speech."),
                ("b1", "dialogue", "“Second paragraph continues and closes.”"),
                ("b2", "narration", "Then silence fell."),
            ]
        );
    }

    #[test]
    fn pronoun_gender_hints_on_unknown_decisions_only() {
        let sl = slice_of(
            "fr",
            &[
                "« Pars vite, » répondit-elle.",
                "“Stay here,” he whispered.",
                "“Hello,” said Alice.",
            ],
        );
        let s = seg(&sl);
        let m = mentions(&sl, &s, false).unwrap();
        let c = reconcile(vec![(
            r(),
            Mentions {
                schema_id: "whisperbook.mentions".into(),
                schema_version: ARTIFACT_SCHEMA_VERSION,
                chapter_slice: r(),
                segmentation: r(),
                chapter_id: "ch".into(),
                mentions: m,
            },
        )])
        .unwrap();
        let d = attribute(&sl, &s, &c).unwrap();
        let dial: Vec<&Decision> = s
            .spans
            .iter()
            .zip(&d)
            .filter(|(sp, _)| sp.kind == "dialogue")
            .map(|(_, dec)| dec)
            .collect();
        assert_eq!(dial[0].speaker_kind, SpeakerKind::Unknown);
        assert_eq!(dial[0].gender_hint, Some(GenderHint::Female));
        assert_eq!(dial[1].speaker_kind, SpeakerKind::Unknown);
        assert_eq!(dial[1].gender_hint, Some(GenderHint::Male));
        // Resolved candidate decision MUST NOT carry gender_hint!
        assert_eq!(dial[2].speaker_kind, SpeakerKind::Candidate);
        assert_eq!(dial[2].gender_hint, None);
    }

    #[test]
    fn nfc_normalisation_merges_decomposed_accented_names() {
        assert_eq!(slice_name_key("Élodie"), slice_name_key("E\u{0301}lodie"));
        assert_eq!(
            slice_name_key("Mme de Saint-Me\u{0301}ran"),
            slice_name_key("madame Saint-Méran")
        );
    }

    #[test]
    fn nested_quotes_are_one_dialogue() {
        let sl = slice_of("en", &["She said, “I heard « go » yesterday.”"]);
        let s = seg(&sl);
        assert_eq!(s.spans.iter().filter(|s| s.kind == "dialogue").count(), 1);
    }

    #[test]
    fn quoted_i_never_becomes_narrator() {
        let sl = slice_of("en", &["\"I am here.\""]);
        let s = seg(&sl);
        let m = mentions(&sl, &s, false).unwrap();
        let c = reconcile(vec![(
            r(),
            Mentions {
                schema_id: "whisperbook.mentions".into(),
                schema_version: ARTIFACT_SCHEMA_VERSION,
                chapter_slice: r(),
                segmentation: r(),
                chapter_id: "ch".into(),
                mentions: m,
            },
        )])
        .unwrap();
        assert!(c.candidates.is_empty());
        let d = attribute(&sl, &s, &c).unwrap();
        assert_eq!(d[0].speaker_kind, SpeakerKind::Unknown);
        assert!(d[0].confidence.is_none());
    }

    #[test]
    fn a_title_and_the_name_after_it_are_one_mention() {
        assert_eq!(
            names(&["Mr. Bennet left. Then M. de Villefort spoke to Mme de Saint-Méran."]),
            ["Mr. Bennet", "M. de Villefort", "Mme de Saint-Méran"]
        );
        assert_eq!(
            names(&["Then Lady Catherine came, and le comte de Salvieux, and M. d'Avrigny."]),
            ["Lady Catherine", "comte de Salvieux", "M. d'Avrigny"]
        );
        assert_eq!(
            names(&["“Mr. Darcy is all politeness,” said Elizabeth."]),
            ["Mr. Darcy", "Elizabeth"]
        );
        assert_eq!(
            names(&["They would miss Jane, said Kitty."]),
            ["Jane", "Kitty"]
        );
    }

    #[test]
    fn the_key_drops_plain_masculine_titles_and_particles_only() {
        assert_eq!(slice_name_key("Mr. Darcy"), slice_name_key("Darcy"));
        assert_eq!(
            slice_name_key("M. de Villefort"),
            slice_name_key("Villefort")
        );
        assert_eq!(slice_name_key("M. d'Avrigny"), slice_name_key("Avrigny"));
        assert_eq!(
            slice_name_key("Mme Dantès"),
            slice_name_key("madame Dantès")
        );
        assert_ne!(slice_name_key("Mrs. Bennet"), slice_name_key("Mr. Bennet"));
        assert_ne!(slice_name_key("Miss Bennet"), slice_name_key("Mrs. Bennet"));
        assert_ne!(
            slice_name_key("Lady Catherine"),
            slice_name_key("Catherine")
        );
        assert_ne!(slice_name_key("père Dantès"), slice_name_key("Dantès"));
    }

    #[test]
    fn a_title_or_form_of_address_alone_is_never_a_name() {
        for t in [
            "Mr", "Mrs", "M", "M.", "Monsieur", "Madame", "Sire", "Miss", "J", "Mr.",
        ] {
            assert_eq!(slice_name_key(t), None, "{t}");
        }
        assert!(names(&[
            "— Monsieur, dit-il.",
            "Oui, Sire, répondit-il; Votre Majesté le sait. Monsieur, Madame.",
            "And Mr said nothing to Miss, nor to Mrs.",
        ])
        .is_empty());
    }

    #[test]
    fn a_description_inside_a_name_is_dropped() {
        let sl = slice_of(
            "en",
            &["Then this Nurse came in, and the old nurse with her."],
        );
        let s = seg(&sl);
        let found: Vec<(String, String)> = mentions(&sl, &s, true)
            .unwrap()
            .into_iter()
            .filter(|m| m.kind != "pronoun")
            .map(|m| (m.kind, m.text))
            .collect();
        assert!(
            found.contains(&("name".into(), "Nurse".into())),
            "{found:?}"
        );
        assert!(
            found.contains(&("description".into(), "old nurse".into())),
            "{found:?}"
        );
        assert!(
            !found
                .iter()
                .any(|(k, t)| k == "description" && t.eq_ignore_ascii_case("nurse")),
            "{found:?}"
        );
    }

    #[test]
    fn a_reporting_clause_names_the_titled_candidate() {
        let sl = slice_of(
            "en",
            &[
                "“Dining out,” said Mrs. Bennet.",
                "“Not I,” said Mr. Bennet.",
                "Then Bennet left, and Mrs. Bennet too.",
            ],
        );
        let s = seg(&sl);
        let c = reconcile(vec![(
            r(),
            Mentions {
                schema_id: "whisperbook.mentions".into(),
                schema_version: ARTIFACT_SCHEMA_VERSION,
                chapter_slice: r(),
                segmentation: r(),
                chapter_id: "ch".into(),
                mentions: mentions(&sl, &s, false).unwrap(),
            },
        )])
        .unwrap();
        let label_of = |id: &str| -> Vec<String> {
            c.candidates
                .iter()
                .find(|cand| cand.candidate_id == id)
                .unwrap()
                .labels
                .clone()
        };
        let speakers: Vec<Vec<String>> = attribute(&sl, &s, &c)
            .unwrap()
            .iter()
            .filter_map(|d| d.candidate_id.as_deref().map(label_of))
            .collect();
        assert_eq!(
            speakers,
            [vec!["Mrs. Bennet"], vec!["Bennet", "Mr. Bennet"]]
        );
    }
}

#[cfg(test)]
#[path = "rules_perf_tests.rs"]
mod performance_tests;
