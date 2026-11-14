use crate::*;
use regex::Regex;
use std::collections::{BTreeMap, HashSet};

pub(crate) fn cast_source_block(block: &Block) -> bool {
    !matches!(block.role.as_str(), "heading" | "note" | "furniture")
}

pub(crate) fn validate_book(book: &ReadingBook) -> Result<(), Error> {
    if !language_supported(&book.language) {
        return Err(Error::new("unsupported", "rule engine supports EN/FR only"));
    }
    let mut ids = HashSet::new();
    for b in &book.blocks {
        if !ids.insert(&b.block_id) {
            return Err(Error::new("invalid_artifact", "duplicate block_id"));
        }
    }
    let mut chapters = HashSet::new();
    for c in &book.chapters {
        let unique: HashSet<_> = c.block_ids.iter().collect();
        if unique.len() != c.block_ids.len() {
            return Err(Error::new("invalid_artifact", "duplicate chapter block_id"));
        }
        if !chapters.insert(&c.chapter_id) || c.block_ids.iter().any(|id| !ids.contains(id)) {
            return Err(Error::new(
                "invalid_artifact",
                "duplicate chapter or missing block",
            ));
        }
    }
    Ok(())
}
pub(crate) fn validate_segmentation(
    book: &ReadingBook,
    seg: &Segmentation,
    r: &ArtifactRef,
) -> Result<(), Error> {
    if &seg.reading_book != r {
        return Err(Error::new(
            "incompatible_inputs",
            "segmentation belongs to another reading book",
        ));
    }
    let chapter = book
        .chapters
        .iter()
        .find(|c| c.chapter_id == seg.chapter_id)
        .ok_or_else(|| Error::new("invalid_artifact", "chapter not found"))?;
    let mut ids = HashSet::new();
    let mut ends = BTreeMap::new();
    for s in &seg.spans {
        let b = book
            .blocks
            .iter()
            .find(|b| b.block_id == s.block_id)
            .ok_or_else(|| Error::new("invalid_artifact", "span block missing"))?;
        if !chapter.block_ids.contains(&s.block_id)
            || !ids.insert(&s.span_id)
            || !matches!(s.kind.as_str(), "narration" | "dialogue")
            || !valid_range(&b.text, &s.range)
            || s.range.start < *ends.get(&s.block_id).unwrap_or(&0)
        {
            return Err(Error::new(
                "invalid_artifact",
                "invalid, overlapping, or duplicate span",
            ));
        }
        ends.insert(s.block_id.clone(), s.range.end);
    }
    Ok(())
}
pub(crate) fn validate_mentions(
    book: &ReadingBook,
    seg: &Segmentation,
    m: &Mentions,
) -> Result<(), Error> {
    if m.chapter_id != seg.chapter_id || m.reading_book != seg.reading_book {
        return Err(Error::new(
            "incompatible_inputs",
            "mentions refer to a different reading chapter",
        ));
    }
    let mut ids = HashSet::new();
    for mention in &m.mentions {
        let b = book
            .blocks
            .iter()
            .find(|b| b.block_id == mention.block_id)
            .ok_or_else(|| Error::new("invalid_artifact", "mention block missing"))?;
        if !ids.insert(&mention.mention_id)
            || !matches!(mention.kind.as_str(), "name" | "pronoun" | "description")
            || !valid_range(&b.text, &mention.range)
            || b.text[mention.range.start..mention.range.end] != mention.text
            || !seg.spans.iter().any(|s| {
                s.block_id == mention.block_id
                    && s.range.start <= mention.range.start
                    && s.range.end >= mention.range.end
            })
        {
            return Err(Error::new(
                "invalid_artifact",
                "mention evidence does not match reading span",
            ));
        }
    }
    Ok(())
}
fn valid_range(t: &str, r: &Range) -> bool {
    r.start < r.end && r.end <= t.len() && t.is_char_boundary(r.start) && t.is_char_boundary(r.end)
}
fn id(prefix: &str, parts: &[&str]) -> String {
    format!(
        "{prefix}-{}",
        &store::digest(parts.join("\0").as_bytes())[..24]
    )
}

pub(crate) fn segment(book: &ReadingBook, chapter_id: &str) -> Result<Vec<Span>, Error> {
    let chapter = book
        .chapters
        .iter()
        .find(|c| c.chapter_id == chapter_id)
        .ok_or_else(|| Error::new("invalid_request", "chapter_id not found"))?;
    let mut spans = vec![];
    for bid in &chapter.block_ids {
        let b = book
            .blocks
            .iter()
            .find(|b| &b.block_id == bid)
            .ok_or_else(|| Error::new("invalid_artifact", "chapter block missing"))?;
        if b.text.is_empty() {
            continue;
        }
        if !cast_source_block(b) {
            // Retain exact text for reversible host inclusion. Such blocks never
            // establish dialogue, name mentions, or speaker context.
            spans.push(make_span(b, 0, b.text.len(), false));
            continue;
        }
        let mut dialogue = vec![false; b.text.len()];
        let mut stack: Vec<(char, usize)> = vec![];
        for (pos, c) in b.text.char_indices() {
            let closing = match c {
                '“' => '”',
                '«' => '»',
                '"' => '"',
                _ => '\0',
            };
            if stack.last().is_some_and(|(end, _)| *end == c) {
                let (_, start) = stack.pop().unwrap();
                if stack.is_empty() {
                    dialogue[start..pos + c.len_utf8()].fill(true);
                }
            } else if closing != '\0' {
                stack.push((closing, pos));
            }
        }
        // Unbalanced quotes cannot establish a dialogue span: retain narration.
        let mut line_start = 0;
        for line in b.text.split_inclusive('\n') {
            let trimmed = line.trim_start();
            if trimmed.starts_with('—') || trimmed.starts_with('–') || trimmed.starts_with("- ")
            {
                let offset = line.len() - trimmed.len();
                dialogue[line_start + offset..line_start + line.len()].fill(true);
            }
            line_start += line.len();
        }
        // Explicit French reporting clauses inside guillemets/dash speech are narration.
        let tags = french_tags();
        for m in tags.find_iter(&b.text) {
            if dialogue[m.start()..m.end()].iter().any(|v| *v) {
                dialogue[m.start()..m.end()].fill(false);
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
    for span in spans {
        let block = book
            .blocks
            .iter()
            .find(|b| b.block_id == span.block_id)
            .unwrap();
        sentences.extend(split_sentences(block, &span));
    }
    Ok(sentences)
}
fn split_sentences(block: &Block, span: &Span) -> Vec<Span> {
    let text = &block.text[span.range.start..span.range.end];
    let chars: Vec<_> = text.char_indices().collect();
    // French typography permits whitespace before closing guillemets. Track
    // actual closers so a following opening quotation stays with its own sentence.
    let closing_quotes = closing_quote_positions(&block.text);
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
                .last()
                .unwrap_or("")
                .to_lowercase();
            if matches!(
                word.as_str(),
                "mr" | "mrs" | "ms" | "dr" | "mme" | "mlle" | "m" | "prof" | "st" | "etc"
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
fn make_span(b: &Block, start: usize, end: usize, dialogue: bool) -> Span {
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
fn french_tags() -> Regex {
    Regex::new(&format!(r"(?:,\s*|[—–]\s*)(?:dit|demanda|répondit|s'écria|ajouta|murmura|cria|souffla|déclara|reprit|disait)\s+(?:{}|il|elle)(?:\s*[,.;!?]|\s*[—–])",name_pattern())).unwrap()
}
fn stopped(t: &str) -> bool {
    matches!(
        t.to_lowercase().as_str(),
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
pub(crate) fn mentions(book: &ReadingBook, seg: &Segmentation) -> Result<Vec<Mention>, Error> {
    let names = Regex::new(name_pattern()).unwrap();
    let pronouns =
        Regex::new(r"(?i)\b(?:I|he|she|they|we|you|je|il|elle|ils|elles|nous|vous|tu)\b").unwrap();
    let mut out = vec![];
    for bid in &book
        .chapters
        .iter()
        .find(|c| c.chapter_id == seg.chapter_id)
        .unwrap()
        .block_ids
    {
        let b = book.blocks.iter().find(|b| &b.block_id == bid).unwrap();
        if !cast_source_block(b) || !seg.spans.iter().any(|s| s.block_id == *bid) {
            continue;
        }
        for m in names.find_iter(&b.text) {
            if m.as_str().split_whitespace().any(stopped) {
                continue;
            }
            out.push(Mention {
                mention_id: id(
                    "mention",
                    &[
                        &seg.reading_book.sha256,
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
                kind: "name".into(),
            });
        }
        for m in pronouns.find_iter(&b.text) {
            out.push(Mention {
                mention_id: id(
                    "mention",
                    &[
                        &seg.reading_book.sha256,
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
    out.sort_by(|a, b| {
        (&a.block_id, a.range.start, &a.mention_id).cmp(&(
            &b.block_id,
            b.range.start,
            &b.mention_id,
        ))
    });
    Ok(out)
}
/// Where a group of mentions lives. Whole-book mode scopes a name to its reading book and
/// chapter, as it always has. Slice mode (version 2 mention sets) scopes a name to the set
/// of mention sets in the request, so the same name in two chapters is one candidate, and
/// scopes a description to the chapter that carries it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum GroupKey {
    /// Version 1: (reading book digest, chapter id, lowercased text).
    ChapterName(String, String, String),
    /// Version 2 name: the lowercased text alone.
    Name(String),
    /// Version 2 name that is only a title or a single letter: (slice digest, chapter id,
    /// lowercased text). Scoped to its chapter like a description, never across chapters.
    ScopedName(String, String, String),
    /// Version 2 description: (slice digest, chapter id, lowercased text).
    Description(String, String, String),
}
/// Lowercased names that are only a title or an honorific. Such a name ("M" left by
/// "M. Dupont", "Mr" left by "Mr. Bennet") says nothing about who is meant, so in slice
/// mode it never groups across chapters. A single letter is treated the same way.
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
            Self::ChapterName(reading, chapter, key) => id("candidate", &[reading, chapter, key]),
            Self::Name(key) => id("candidate", &["slice-name", key]),
            Self::ScopedName(slice, chapter, key) => {
                id("candidate", &["slice-scoped-name", slice, chapter, key])
            }
            Self::Description(slice, chapter, key) => {
                id("candidate", &["slice-description", slice, chapter, key])
            }
        }
    }
}
pub(crate) fn reconcile(mut sets: Vec<(ArtifactRef, Mentions)>) -> Result<Candidates, Error> {
    sets.sort_by(|a, b| a.0.sha256.cmp(&b.0.sha256));
    sets.dedup_by(|a, b| a.0 == b.0);
    let slices = sets.iter().filter(|(r, _)| r.schema_version == 2).count();
    if slices != 0 && slices != sets.len() {
        return Err(Error::new(
            "incompatible_inputs",
            "mention sets of version 1 and version 2 cannot be reconciled together",
        ));
    }
    let slice_mode = slices != 0;
    let mut groups: BTreeMap<GroupKey, Vec<(String, CandidateEvidence)>> = BTreeMap::new();
    for (r, set) in &sets {
        let mut ids = HashSet::new();
        for m in &set.mentions {
            if !ids.insert(&m.mention_id) {
                return Err(Error::new("invalid_artifact", "duplicate mention_id"));
            }
            if m.text.trim().is_empty() {
                continue;
            }
            let key = m.text.to_lowercase();
            let group = match (m.kind.as_str(), slice_mode) {
                ("name", false) => GroupKey::ChapterName(
                    set.reading_book.sha256.clone(),
                    set.chapter_id.clone(),
                    key,
                ),
                ("name", true) if title_or_initial(&key) => GroupKey::ScopedName(
                    set.reading_book.sha256.clone(),
                    set.chapter_id.clone(),
                    key,
                ),
                ("name", true) => GroupKey::Name(key),
                ("description", true) => GroupKey::Description(
                    set.reading_book.sha256.clone(),
                    set.chapter_id.clone(),
                    key,
                ),
                _ => continue,
            };
            groups.entry(group).or_default().push((
                m.text.clone(),
                CandidateEvidence {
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
        });
    }
    Ok(Candidates {
        schema_id: "whisperbook.cast_candidates".into(),
        schema_version: 1,
        mention_sets: sets.into_iter().map(|s| s.0).collect(),
        base_cast: None,
        candidates,
    })
}
pub(crate) fn explicit_subjects(t: &str) -> Vec<(String, Range)> {
    static PATTERNS: std::sync::OnceLock<Vec<Regex>> = std::sync::OnceLock::new();
    let patterns=PATTERNS.get_or_init(|| {
        let name=name_pattern();
        [format!(r"(?P<name>{name})\s+(?:said|asked|replied|whispered|shouted|cried|murmured|added|answered|announced|dit|demanda|répondit|murmura|cria|ajouta|déclara|annonça)\b"),format!(r"\b(?:said|asked|replied|whispered|shouted|cried|murmured|added|answered|announced|dit|demanda|répondit|murmura|cria|ajouta|déclara|annonça)\s+(?P<name>{name})")].iter().map(|pattern|Regex::new(pattern).unwrap()).collect()
    });
    let mut out = vec![];
    for p in patterns {
        for cap in p.captures_iter(t) {
            let n = cap.name("name").unwrap();
            if !n.as_str().split_whitespace().any(stopped) {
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
pub(crate) fn attribute(
    book: &ReadingBook,
    seg: &Segmentation,
    cast: &Candidates,
) -> Result<Vec<Value>, Error> {
    let mut out = vec![];
    for (i, s) in seg.spans.iter().enumerate() {
        if s.kind == "narration" {
            out.push(json!({"span_id":s.span_id,"speaker_kind":"narrator","confidence":null,"alternatives":[],"evidence":[]}));
            continue;
        }
        let b = book
            .blocks
            .iter()
            .find(|b| b.block_id == s.block_id)
            .unwrap();
        let mut subjects = vec![];
        // Only adjacent reporting narration, never names inside quoted speech.
        let mut run_start = i;
        let mut run_end = i;
        while run_start > 0
            && seg.spans[run_start - 1].block_id == s.block_id
            && seg.spans[run_start - 1].kind == "dialogue"
        {
            run_start -= 1;
        }
        while run_end + 1 < seg.spans.len()
            && seg.spans[run_end + 1].block_id == s.block_id
            && seg.spans[run_end + 1].kind == "dialogue"
        {
            run_end += 1;
        }
        for adjacent in [
            run_start.checked_sub(1),
            run_end.checked_add(1).filter(|n| *n < seg.spans.len()),
        ]
        .into_iter()
        .flatten()
        {
            let n = &seg.spans[adjacent];
            if n.block_id != s.block_id || n.kind != "narration" {
                continue;
            }
            let t = &b.text[n.range.start..n.range.end];
            for (name, r) in explicit_subjects(t) {
                let distance = if adjacent < i {
                    t.len() - r.end
                } else {
                    r.start
                };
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
            for c in &cast.candidates {
                if c.labels
                    .iter()
                    .any(|l| l.to_lowercase() == name.to_lowercase())
                {
                    matches.push((c.candidate_id.clone(), r.clone()));
                }
            }
        }
        matches.sort_by(|a, b| (&a.0, a.1.start).cmp(&(&b.0, b.1.start)));
        matches.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
        let unique: HashSet<_> = matches.iter().map(|m| &m.0).collect();
        if unique.len() == 1 {
            out.push(json!({"span_id":s.span_id,"speaker_kind":"candidate","candidate_id":matches[0].0,"confidence":null,"alternatives":[],"evidence":matches.iter().map(|m|json!({"block_id":s.block_id,"range":m.1})).collect::<Vec<_>>()}));
        } else {
            out.push(json!({"span_id":s.span_id,"speaker_kind":"unknown","confidence":null,"alternatives":matches.iter().map(|m|json!({"candidate_id":m.0,"confidence":null})).collect::<Vec<_>>(),"evidence":matches.iter().map(|m|json!({"block_id":s.block_id,"range":m.1})).collect::<Vec<_>>()}));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn r() -> ArtifactRef {
        ArtifactRef {
            schema_id: "whisperbook.reading_book".into(),
            schema_version: 1,
            sha256: "a".repeat(64),
            media_type: "application/json".into(),
            byte_length: 1,
        }
    }
    fn book(text: &str) -> ReadingBook {
        ReadingBook {
            schema_id: "whisperbook.reading_book".into(),
            schema_version: 1,
            raw_book: r(),
            source_map: vec![],
            language: "fr".into(),
            chapters: vec![Chapter {
                chapter_id: "ch".into(),
                title: "".into(),
                block_ids: vec!["b".into()],
            }],
            blocks: vec![Block {
                block_id: "b".into(),
                text: text.into(),
                role: "narration".into(),
                source_ranges: vec![],
            }],
            coverage: json!({"status":"complete"}),
        }
    }
    fn seg(b: &ReadingBook) -> Segmentation {
        Segmentation {
            schema_id: "whisperbook.segmentation".into(),
            schema_version: 1,
            reading_book: r(),
            chapter_id: "ch".into(),
            spans: segment(b, "ch").unwrap(),
        }
    }
    #[test]
    fn unicode_partition_and_interruption() {
        for t in [
            "Élodie dit : « Bonjour, dit Élodie, déjà là ? » Puis elle partit.",
            "Alice said, “Hello ‘friend’.” Then Bob replied, \"Bye.\"",
            "— Salut, dit Élodie.\n— À demain !",
        ] {
            let b = book(t);
            let s = seg(&b);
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
    fn nested_quotes_are_one_dialogue() {
        let b = book("She said, “I heard « go » yesterday.”");
        let s = seg(&b);
        assert_eq!(s.spans.iter().filter(|s| s.kind == "dialogue").count(), 1);
    }
    #[test]
    fn quoted_i_never_becomes_narrator() {
        let b = book("\"I am here.\"");
        let s = seg(&b);
        let m = mentions(&b, &s).unwrap();
        let c = reconcile(vec![(
            r(),
            Mentions {
                schema_id: "whisperbook.mentions".into(),
                schema_version: 1,
                reading_book: r(),
                segmentation: r(),
                chapter_id: "ch".into(),
                mentions: m,
            },
        )])
        .unwrap();
        assert!(c.candidates.is_empty());
        let d = attribute(&b, &s, &c).unwrap();
        assert_eq!(d[0]["speaker_kind"], "unknown");
        assert!(d[0]["confidence"].is_null());
    }
    #[test]
    fn exact_reporting_subject_only() {
        let b = book("Alice said, \"Hello.\" Bob listened.");
        let s = seg(&b);
        let m = mentions(&b, &s).unwrap();
        let c = reconcile(vec![(
            r(),
            Mentions {
                schema_id: "whisperbook.mentions".into(),
                schema_version: 1,
                reading_book: r(),
                segmentation: r(),
                chapter_id: "ch".into(),
                mentions: m,
            },
        )])
        .unwrap();
        let a = attribute(&b, &s, &c).unwrap();
        let d = a.iter().find(|d| d["speaker_kind"] == "candidate").unwrap();
        let ca = c
            .candidates
            .iter()
            .find(|c| json!(c.candidate_id) == d["candidate_id"])
            .unwrap();
        assert_eq!(ca.labels, ["Alice"]);
    }
    #[test]
    fn aliases_do_not_merge_short_name_with_full_names() {
        let b = book("John Smith met John Jones. John said, \"Hi.\"");
        let s = seg(&b);
        let m = mentions(&b, &s).unwrap();
        let c = reconcile(vec![(
            r(),
            Mentions {
                schema_id: "whisperbook.mentions".into(),
                schema_version: 1,
                reading_book: r(),
                segmentation: r(),
                chapter_id: "ch".into(),
                mentions: m,
            },
        )])
        .unwrap();
        assert_eq!(c.candidates.len(), 3);
    }
}
