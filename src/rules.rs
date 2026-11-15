use crate::*;
use regex::Regex;
use std::collections::{BTreeMap, HashMap, HashSet};

/// Invocation-local indexes refer to positions, never copies or mutable book
/// state. They are built only for a validated ReadingBook in the wire path.
pub(crate) struct BookIndex {
    blocks: HashMap<String, usize>,
    chapters: HashMap<String, HashSet<String>>,
}
impl BookIndex {
    pub(crate) fn retained_bytes(&self) -> usize {
        fn table_bytes<T>(capacity: usize) -> usize {
            if capacity == 0 {
                return 0;
            }
            // Hash tables allocate a power-of-two bucket count, with extra
            // control bytes. Capacity excludes the reserved empty buckets.
            (capacity + 1).next_power_of_two() * (std::mem::size_of::<T>() + 1) + 32
        }
        table_bytes::<(String, usize)>(self.blocks.capacity())
            + self.blocks.keys().map(String::capacity).sum::<usize>()
            + table_bytes::<(String, HashSet<String>)>(self.chapters.capacity())
            + self
                .chapters
                .iter()
                .map(|(id, blocks)| {
                    id.capacity()
                        + table_bytes::<String>(blocks.capacity())
                        + blocks.iter().map(String::capacity).sum::<usize>()
                })
                .sum::<usize>()
    }
    pub(crate) fn new(book: &ReadingBook) -> Self {
        Self {
            blocks: book
                .blocks
                .iter()
                .enumerate()
                .map(|(i, b)| (b.block_id.clone(), i))
                .collect(),
            chapters: book
                .chapters
                .iter()
                .map(|c| (c.chapter_id.clone(), c.block_ids.iter().cloned().collect()))
                .collect(),
        }
    }
    fn block<'a>(&self, book: &'a ReadingBook, id: &str) -> Option<&'a Block> {
        self.blocks.get(id).map(|&i| &book.blocks[i])
    }
}

pub(crate) fn cast_source_block(block: &Block) -> bool {
    !matches!(block.role.as_str(), "heading" | "note" | "furniture")
}

pub(crate) fn validate_book(book: &ReadingBook) -> Result<(), Error> {
    if !matches!(
        book.language.as_str(),
        "en" | "fr" | "en-US" | "en-GB" | "fr-FR"
    ) {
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
    validate_segmentation_indexed(book, &BookIndex::new(book), seg, r)
}
pub(crate) fn validate_segmentation_indexed(
    book: &ReadingBook,
    index: &BookIndex,
    seg: &Segmentation,
    r: &ArtifactRef,
) -> Result<(), Error> {
    if &seg.reading_book != r {
        return Err(Error::new(
            "incompatible_inputs",
            "segmentation belongs to another reading book",
        ));
    }
    let chapter = index
        .chapters
        .get(&seg.chapter_id)
        .ok_or_else(|| Error::new("invalid_artifact", "chapter not found"))?;
    let mut ids = HashSet::new();
    let mut ends = BTreeMap::new();
    for s in &seg.spans {
        let b = index
            .block(book, &s.block_id)
            .ok_or_else(|| Error::new("invalid_artifact", "span block missing"))?;
        if !chapter.contains(&s.block_id)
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
    index: &BookIndex,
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
    let mut spans: HashMap<&str, Vec<&Range>> = HashMap::new();
    for span in &seg.spans {
        spans.entry(&span.block_id).or_default().push(&span.range);
    }
    for mention in &m.mentions {
        let b = index
            .block(book, &mention.block_id)
            .ok_or_else(|| Error::new("invalid_artifact", "mention block missing"))?;
        if !ids.insert(&mention.mention_id)
            || !matches!(mention.kind.as_str(), "name" | "pronoun" | "description")
            || !valid_range(&b.text, &mention.range)
            || b.text[mention.range.start..mention.range.end] != mention.text
            || !spans.get(mention.block_id.as_str()).is_some_and(|ranges| {
                // Segmentation was already checked for ordered, nonoverlapping
                // ranges in each block before mention validation.
                let position = ranges.partition_point(|r| r.start <= mention.range.start);
                position > 0 && ranges[position - 1].end >= mention.range.end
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
    segment_indexed(book, &BookIndex::new(book), chapter_id)
}
pub(crate) fn segment_indexed(
    book: &ReadingBook,
    index: &BookIndex,
    chapter_id: &str,
) -> Result<Vec<Span>, Error> {
    let chapter = book
        .chapters
        .iter()
        .find(|c| c.chapter_id == chapter_id)
        .ok_or_else(|| Error::new("invalid_request", "chapter_id not found"))?;
    let mut spans = vec![];
    let tags = french_tags();
    for bid in &chapter.block_ids {
        let b = index
            .block(book, bid)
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
    let mut previous_block = None;
    let mut closing_quotes = HashSet::new();
    for span in spans {
        let block = index.block(book, &span.block_id).unwrap();
        // Preliminary spans are emitted in block order. Retain quote positions
        // only for the current block, so long alternating speech stays linear.
        if previous_block != Some(block.block_id.as_str()) {
            closing_quotes = closing_quote_positions(&block.text);
            previous_block = Some(block.block_id.as_str());
        }
        sentences.extend(split_sentences(block, &span, &closing_quotes));
    }
    Ok(sentences)
}
fn split_sentences(block: &Block, span: &Span, closing_quotes: &HashSet<usize>) -> Vec<Span> {
    let text = &block.text[span.range.start..span.range.end];
    let chars: Vec<_> = text.char_indices().collect();
    // French typography permits whitespace before closing guillemets. Track
    // actual closers so a following opening quotation stays with its own sentence.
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
    mentions_indexed(book, &BookIndex::new(book), seg)
}
pub(crate) fn mentions_indexed(
    book: &ReadingBook,
    index: &BookIndex,
    seg: &Segmentation,
) -> Result<Vec<Mention>, Error> {
    let names = Regex::new(name_pattern()).unwrap();
    let pronouns =
        Regex::new(r"(?i)\b(?:I|he|she|they|we|you|je|il|elle|ils|elles|nous|vous|tu)\b").unwrap();
    let mut out = vec![];
    let span_blocks: HashSet<_> = seg.spans.iter().map(|s| s.block_id.as_str()).collect();
    for bid in &book
        .chapters
        .iter()
        .find(|c| c.chapter_id == seg.chapter_id)
        .unwrap()
        .block_ids
    {
        let b = index.block(book, bid).unwrap();
        if !cast_source_block(b) || !span_blocks.contains(bid.as_str()) {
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
pub(crate) fn reconcile(mut sets: Vec<(ArtifactRef, Mentions)>) -> Result<Candidates, Error> {
    sets.sort_by(|a, b| a.0.sha256.cmp(&b.0.sha256));
    sets.dedup_by(|a, b| a.0 == b.0);
    let mut groups: BTreeMap<(String, String, String), Vec<(String, CandidateEvidence)>> =
        BTreeMap::new();
    for (r, set) in &sets {
        let mut ids = HashSet::new();
        for m in &set.mentions {
            if !ids.insert(&m.mention_id) {
                return Err(Error::new("invalid_artifact", "duplicate mention_id"));
            }
            if m.kind == "name" && !m.text.trim().is_empty() {
                groups
                    .entry((
                        set.reading_book.sha256.clone(),
                        set.chapter_id.clone(),
                        m.text.to_lowercase(),
                    ))
                    .or_default()
                    .push((
                        m.text.clone(),
                        CandidateEvidence {
                            mentions: r.clone(),
                            mention_id: m.mention_id.clone(),
                        },
                    ));
            }
        }
    }
    let mut candidates = vec![];
    for ((reading, chapter, key), mut entries) in groups {
        entries.sort_by(|a, b| {
            (&a.1.mentions.sha256, &a.1.mention_id).cmp(&(&b.1.mentions.sha256, &b.1.mention_id))
        });
        let mut labels: Vec<_> = entries.iter().map(|e| e.0.clone()).collect();
        labels.sort();
        labels.dedup();
        candidates.push(Candidate {
            candidate_id: id("candidate", &[&reading, &chapter, &key]),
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
    attribute_indexed(book, &BookIndex::new(book), seg, cast)
}
pub(crate) fn attribute_indexed(
    book: &ReadingBook,
    index: &BookIndex,
    seg: &Segmentation,
    cast: &Candidates,
) -> Result<Vec<Value>, Error> {
    // Each normalized label keeps candidate order and contributes each
    // candidate only once, exactly like the previous labels.iter().any().
    let mut labels: HashMap<String, Vec<&Candidate>> = HashMap::new();
    for candidate in &cast.candidates {
        let mut seen = HashSet::new();
        for label in &candidate.labels {
            let normalized = label.to_lowercase();
            if seen.insert(normalized.clone()) {
                labels.entry(normalized).or_default().push(candidate);
            }
        }
    }
    let mut out = vec![];
    let mut i = 0;
    while i < seg.spans.len() {
        let s = &seg.spans[i];
        if s.kind == "narration" {
            out.push(json!({"span_id":s.span_id,"speaker_kind":"narrator","confidence":null,"alternatives":[],"evidence":[]}));
            i += 1;
            continue;
        }
        let b = index.block(book, &s.block_id).unwrap();
        let mut subjects = vec![];
        // Only adjacent reporting narration, never names inside quoted speech.
        // All sentences in one same-block dialogue run share the same
        // reporting boundaries. Find and classify those boundaries once.
        let run_start = i;
        let mut run_end = i;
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
            if let Some(candidates) = labels.get(&name.to_lowercase()) {
                for candidate in candidates {
                    matches.push((candidate.candidate_id.clone(), r.clone()));
                }
            }
        }
        matches.sort_by(|a, b| (&a.0, a.1.start).cmp(&(&b.0, b.1.start)));
        matches.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
        let unique: HashSet<_> = matches.iter().map(|m| &m.0).collect();
        let template = if unique.len() == 1 {
            json!({"span_id":s.span_id,"speaker_kind":"candidate","candidate_id":matches[0].0,"confidence":null,"alternatives":[],"evidence":matches.iter().map(|m|json!({"block_id":s.block_id,"range":m.1})).collect::<Vec<_>>()})
        } else {
            json!({"span_id":s.span_id,"speaker_kind":"unknown","confidence":null,"alternatives":matches.iter().map(|m|json!({"candidate_id":m.0,"confidence":null})).collect::<Vec<_>>(),"evidence":matches.iter().map(|m|json!({"block_id":s.block_id,"range":m.1})).collect::<Vec<_>>()} )
        };
        for span in &seg.spans[run_start..=run_end] {
            let mut decision = template.clone();
            decision["span_id"] = json!(span.span_id);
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

#[cfg(test)]
#[path = "rules_perf_tests.rs"]
mod performance_tests;
