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
    pub(crate) fn block<'a>(&self, book: &'a ReadingBook, id: &str) -> Option<&'a Block> {
        self.blocks.get(id).map(|&i| &book.blocks[i])
    }
}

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
pub(crate) fn id(prefix: &str, parts: &[&str]) -> String {
    format!(
        "{prefix}-{}",
        &store::digest(parts.join("\0").as_bytes())[..24]
    )
}

/// Which generation of artefacts a rule runs for. Whole-book mode (version 1 artefacts)
/// is pinned byte for byte; chapter-slice mode (version 2) carries the name rules of
/// `slice_names` and recognises a line-initial `--` as a dialogue opener.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Book,
    Slice,
}
pub(crate) fn segment(book: &ReadingBook, chapter_id: &str) -> Result<Vec<Span>, Error> {
    segment_indexed(book, &BookIndex::new(book), chapter_id, Mode::Book)
}
/// `segment_indexed` over a book that has no index yet.
#[cfg(test)]
pub(crate) fn segment_in(
    book: &ReadingBook,
    chapter_id: &str,
    mode: Mode,
) -> Result<Vec<Span>, Error> {
    segment_indexed(book, &BookIndex::new(book), chapter_id, mode)
}
/// Opens a dialogue line: an em or en dash, a spaced hyphen and, in slice mode only, the
/// double hyphen Project Gutenberg's French texts use in place of the em dash.
fn dialogue_opener(trimmed: &str, mode: Mode) -> bool {
    trimmed.starts_with('—')
        || trimmed.starts_with('–')
        || trimmed.starts_with("- ")
        || (mode == Mode::Slice && trimmed.starts_with("--"))
}
/// The one segmentation path of both modes: block lookups go through the index, and the
/// reporting pattern is compiled (whole-book) or fetched (slice) once per invocation.
pub(crate) fn segment_indexed(
    book: &ReadingBook,
    index: &BookIndex,
    chapter_id: &str,
    mode: Mode,
) -> Result<Vec<Span>, Error> {
    let chapter = book
        .chapters
        .iter()
        .find(|c| c.chapter_id == chapter_id)
        .ok_or_else(|| Error::new("invalid_request", "chapter_id not found"))?;
    let mut spans = vec![];
    let tags = match mode {
        Mode::Book => french_tags(),
        Mode::Slice => slice_french_tags(),
    };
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
            if dialogue_opener(trimmed, mode) {
                let offset = line.len() - trimmed.len();
                dialogue[line_start + offset..line_start + line.len()].fill(true);
            }
            line_start += line.len();
        }
        // Explicit French reporting clauses inside guillemets/dash speech are narration.
        let mut narrate = |start: usize, end: usize| {
            if dialogue[start..end].iter().any(|v| *v) {
                dialogue[start..end].fill(false);
            }
        };
        match mode {
            Mode::Book => {
                for m in tags.find_iter(&b.text) {
                    narrate(m.start(), m.end());
                }
            }
            Mode::Slice => {
                for c in tags.captures_iter(&b.text) {
                    // A title alone ("dit M.") is not a speaker: no reporting clause.
                    if c.name("name")
                        .is_some_and(|n| slice_name_key(n.as_str()).is_none())
                    {
                        continue;
                    }
                    let m = c.get(0).unwrap();
                    narrate(m.start(), m.end());
                }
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
        sentences.extend(split_sentences(block, &span, &closing_quotes, mode));
    }
    Ok(sentences)
}
fn split_sentences(
    block: &Block,
    span: &Span,
    closing_quotes: &HashSet<usize>,
    mode: Mode,
) -> Vec<Span> {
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
            let word = before.split_whitespace().next_back().unwrap_or("");
            // Slice mode reads the abbreviation behind an opening quote or dash ("“Mr.").
            let word = match mode {
                Mode::Book => word,
                Mode::Slice => word.trim_start_matches(|c: char| !c.is_alphanumeric()),
            }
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
fn french_tags() -> &'static Regex {
    static TAGS: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    TAGS.get_or_init(|| {
        Regex::new(&format!(r"(?:,\s*|[—–]\s*)(?:dit|demanda|répondit|s'écria|ajouta|murmura|cria|souffla|déclara|reprit|disait)\s+(?:{}|il|elle)(?:\s*[,.;!?]|\s*[—–])", name_pattern())).unwrap()
    })
}
/// Slice mode: a title written before a name, as (lowercase form, may end with a full stop,
/// may be written in lowercase). Abbreviations take a full stop only where sentence
/// splitting does not cut after it, so "Mr. Bennet" stays inside one span. French titles
/// may be written in lowercase ("le comte de Salvieux", "le père Dantès"); English ones
/// only capitalised, so "to miss Jane" is not "Miss Jane".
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
/// Words that only address someone ("Sire", "Monseigneur"): never a name on their own,
/// and never part of one.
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
/// Possessives that open a form of address ("Votre Majesté", "Sa Majesté", "Your
/// Majesty"); before a form of address they are part of it, not a name.
const ADDRESS_POSSESSIVES: [&str; 8] = ["votre", "vos", "sa", "son", "ses", "notre", "your", "his"];
/// Plain masculine civil titles, left out of the grouping key: in these novels a bare
/// surname denotes the man, so "Mr. Darcy" and "Darcy" are one candidate.
const MASCULINE_CIVIL: [&str; 4] = ["m", "mr", "mister", "monsieur"];
/// Abbreviations after which a full stop does not end a sentence (as in `split_sentences`).
const ABBREVIATIONS: [&str; 9] = ["mr", "mrs", "ms", "dr", "mme", "mlle", "m", "prof", "st"];
/// Particles between a title and a name ("M. de Villefort"), never part of the key.
const PARTICLES: [&str; 5] = ["de", "du", "des", "von", "van"];

/// The title a written word is, if any: its lowercase form and whether it may take a
/// full stop. Capitalised titles ("Miss", "MISS") always count; lowercase ones only where
/// allowed.
fn title_word(word: &str) -> Option<(&'static str, bool)> {
    let lower = word.to_lowercase();
    let mut chars = word.chars();
    let first = chars.next()?;
    let rest = chars.as_str();
    let capitalised =
        first.is_uppercase() && (rest.to_lowercase() == rest || rest.to_uppercase() == rest);
    TITLES
        .iter()
        .find(|(t, _, lowercase)| *t == lower && (capitalised || (*lowercase && word == *t)))
        .map(|(t, dot, _)| (*t, *dot))
}
fn form_of_address(word: &str) -> bool {
    FORMS_OF_ADDRESS.contains(&word.to_lowercase().as_str())
}
/// The canonical title kept in a key, or `None` for a plain masculine civil title.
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
/// The grouping key of a slice-mode name mention, from its written text: a leading title
/// is normalised (`mme` = `madame`) or, for a plain masculine civil title, dropped; a
/// particle after it is dropped; the rest is lowercased. `None` when what is left is only
/// a title, an initial or a form of address: such a mention never makes a candidate.
pub(crate) fn slice_name_key(text: &str) -> Option<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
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
        text.to_lowercase()
    };
    (!key.trim().is_empty() && !title_only(key.trim_end_matches('.'))).then_some(key)
}
/// A key that is only a title, an initial or a form of address.
fn title_only(key: &str) -> bool {
    title_or_initial(key) || form_of_address(key) || TITLES.iter().any(|(t, _, _)| *t == key)
}
/// A word of running text: letters joined by inner apostrophes or hyphens.
#[derive(Clone, Debug)]
struct Word {
    start: usize,
    end: usize,
    /// Where the capitalised part starts: `start`, or after an elision ("qu'Edmond").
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
    static WORD: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let re = WORD.get_or_init(|| Regex::new(r"[\p{L}\p{M}]+(?:['’\-][\p{L}\p{M}]+)*").unwrap());
    re.find_iter(t)
        .map(|m| {
            let s = m.as_str();
            let cap_start = if s.chars().next().is_some_and(char::is_uppercase) {
                Some(m.start())
            } else {
                // An elision before a capital ("d'Avrigny", "qu'Edmond").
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
/// Only blanks between two words of a name.
fn blank(t: &str) -> bool {
    !t.is_empty()
        && t.chars()
            .all(|c| matches!(c, ' ' | '\t' | '\u{a0}' | '\u{202f}'))
}
/// Whether the word starting at `start` begins a sentence: the start of the block, after
/// `. ! ? … :` (not after an abbreviation such as "Mr."), after an opening quotation mark,
/// or after a dialogue dash at the start of a sentence. Closing quotation marks, dashes
/// and `_`/`*` emphasis marks are looked through.
fn sentence_initial(t: &str, start: usize) -> bool {
    let before = &t[..start];
    let mut it = before.char_indices().rev().peekable();
    while let Some((pos, c)) = it.next() {
        match c {
            // Blanks, dashes and the emphasis marks of plain-text editions are looked through.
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
/// A title followed by a name, starting at word `i`: the index of the name's last word.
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
    // An optional particle: "de la", "de", "du", "des", "von", "van", or "d'" in the name.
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
/// Slice-mode name mentions of one chapter, as byte ranges per block.
///
/// - A title, an optional full stop, an optional particle and a capitalised name are one
///   mention covering the whole written text ("Mr. Bennet", "M. de Villefort").
/// - A title or a form of address alone is never a mention ("Monsieur,", "Sire").
/// - Otherwise a mention is a run of up to three capitalised words; a stopword ("Then",
///   "Mais") is not part of it and splits it.
/// - A capitalised word that begins a sentence is a name only if the same word is also
///   written capitalised, not at the start of a sentence, in this chapter ("Et" and "Eh"
///   are not; "Dantès" is). Starting a run of capitalised words does not exempt it: in
///   "Et Villefort" the name is "Villefort".
/// - A possessive before a form of address ("Votre Majesté") is not a name either.
fn slice_names(blocks: &[&Block]) -> Vec<(String, Range)> {
    let parsed: Vec<(&Block, Vec<Word>)> = blocks.iter().map(|b| (*b, words(&b.text))).collect();
    let mut inside: HashSet<&str> = HashSet::new();
    for (b, ws) in &parsed {
        for w in ws {
            if let Some(c) = w.cap_start {
                if !sentence_initial(&b.text, c) {
                    inside.insert(w.name(&b.text));
                }
            }
        }
    }
    // A block that ends on a title ("…that of Mrs.") or a possessive of address ("que
    // Votre") was cut inside a name by the text preparation. The word that opens the
    // next block is the rest of that name ("Bennet", "Majesté"), not a name of its own:
    // read alone, "Mrs.|Bennet" would be counted as the man. After a plain masculine
    // civil title ("Mr.|Darcy") the bare name has the same key, so it is kept.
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
            // "Votre" in "Votre Majesté": the possessive of a form of address. At the end
            // of a block it is the possessive of a cut name, as above.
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
                // A sentence-initial first word that is not otherwise written capitalised
                // in the chapter ("Et Villefort", "In Meryton") is not part of the name.
                let run = match run.first() {
                    Some(first)
                        if sentence_initial(t, first.cap_start.unwrap_or(first.start))
                            && !inside.contains(first.name(t)) =>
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
/// `name_pattern` preceded by an optional title, full stop and particle, for reporting
/// clauses in slice mode ("said Mrs. Bennet", "dit M. de Villefort").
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
/// `french_tags` for slice mode: a titled name, and `--` as a dash.
fn slice_french_tags() -> &'static Regex {
    static TAGS: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    TAGS.get_or_init(|| {
        Regex::new(&format!(r"(?:,\s*|[—–]\s*|--\s*)(?:dit|demanda|répondit|s'écria|ajouta|murmura|cria|souffla|déclara|reprit|disait)\s+(?:(?P<name>{})|il|elle)(?:\s*[,.;!?]|\s*[—–]|\s*--)", titled_name_pattern())).unwrap()
    })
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
    mentions_indexed(book, &BookIndex::new(book), seg, Mode::Book, false)
}
/// `mentions_indexed` over a book that has no index yet.
#[cfg(test)]
pub(crate) fn mentions_in(
    book: &ReadingBook,
    seg: &Segmentation,
    mode: Mode,
) -> Result<Vec<Mention>, Error> {
    mentions_indexed(book, &BookIndex::new(book), seg, mode, false)
}
/// The one mention path of both modes. Whole-book mode proposes every capitalised run
/// that holds no stopword; slice mode proposes the names of `slice_names`. With
/// `descriptions` (the English speaker-ranker profiles), whole-book mode also proposes the
/// narration's descriptions of unnamed people (`descriptions::find`); every other profile
/// keeps its mention sets byte for byte.
pub(crate) fn mentions_indexed(
    book: &ReadingBook,
    index: &BookIndex,
    seg: &Segmentation,
    mode: Mode,
    descriptions: bool,
) -> Result<Vec<Mention>, Error> {
    static NAMES: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static PRONOUNS: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let names = NAMES.get_or_init(|| Regex::new(name_pattern()).unwrap());
    let pronouns = PRONOUNS.get_or_init(|| {
        Regex::new(r"(?i)\b(?:I|he|she|they|we|you|je|il|elle|ils|elles|nous|vous|tu)\b").unwrap()
    });
    let mut out = vec![];
    let span_blocks: HashSet<_> = seg.spans.iter().map(|s| s.block_id.as_str()).collect();
    let sources: Vec<&Block> = book
        .chapters
        .iter()
        .find(|c| c.chapter_id == seg.chapter_id)
        .unwrap()
        .block_ids
        .iter()
        .map(|bid| index.block(book, bid).unwrap())
        .filter(|b| cast_source_block(b) && span_blocks.contains(b.block_id.as_str()))
        .collect();
    // Slice names and spans are grouped by block once, so a chapter stays linear.
    let slice_names = match mode {
        Mode::Book => vec![],
        Mode::Slice => slice_names(&sources),
    };
    let mut named: HashMap<&str, Vec<&Range>> = HashMap::new();
    for (block, r) in &slice_names {
        named.entry(block.as_str()).or_default().push(r);
    }
    let described = descriptions && mode == Mode::Book;
    let mut spans: HashMap<&str, Vec<&Range>> = HashMap::new();
    let mut dialogue: HashMap<&str, Vec<Range>> = HashMap::new();
    if mode == Mode::Slice || described {
        for span in &seg.spans {
            spans.entry(&span.block_id).or_default().push(&span.range);
            if described && span.kind == "dialogue" {
                dialogue
                    .entry(&span.block_id)
                    .or_default()
                    .push(span.range.clone());
            }
        }
    }
    for b in &sources {
        let bid = &b.block_id;
        let found: Vec<Range> = match mode {
            Mode::Book => names
                .find_iter(&b.text)
                .filter(|m| !m.as_str().split_whitespace().any(stopped))
                .map(|m| Range {
                    start: m.start(),
                    end: m.end(),
                })
                .collect(),
            // A mention lies inside one span; slice names always do, this only guards it.
            Mode::Slice => {
                let within = spans.get(bid.as_str());
                named
                    .get(bid.as_str())
                    .into_iter()
                    .flatten()
                    .filter(|r| {
                        within.is_some_and(|ranges| {
                            ranges.iter().any(|s| s.start <= r.start && r.end <= s.end)
                        })
                    })
                    .map(|r| (*r).clone())
                    .collect()
            }
        };
        // A description never overlaps a name ("this Nurse" is the name "Nurse"), so mention
        // ids, which hash the range, stay distinct, and it lies inside one span, as every
        // mention must.
        let described_here: Vec<(Range, String)> = if described {
            let within = spans.get(bid.as_str());
            crate::descriptions::find(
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
            .collect()
        } else {
            vec![]
        };
        for (r, _) in described_here {
            out.push(Mention {
                mention_id: id(
                    "mention",
                    &[
                        &seg.reading_book.sha256,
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
        for r in found {
            out.push(Mention {
                mention_id: id(
                    "mention",
                    &[
                        &seg.reading_book.sha256,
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
/// chapter, as it always has, and a description (made under the speaker-ranker profiles) to
/// its mention set, which is one chapter of one book. Slice mode (version 2 mention sets) scopes a name to the set
/// of mention sets in the request, so the same name in two chapters is one candidate, and
/// scopes a description to the chapter that carries it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum GroupKey {
    /// Version 1: (reading book digest, chapter id, lowercased text).
    ChapterName(String, String, String),
    /// Version 2 name: its `slice_name_key` alone, so the same person keeps one candidate
    /// id across chapters.
    Name(String),
    /// Version 2 description: (slice digest, chapter id, lowercased text).
    Description(String, String, String),
    /// Version 1 description: (reading book digest, chapter id, lowercased text). Last, so the
    /// candidates of names keep their order.
    ChapterDescription(String, String, String),
}
/// Lowercased names that are only a title or an honorific. Such a name ("M", "Mr", "Sire")
/// says nothing about who is meant, so in slice mode it is never a candidate. A single
/// letter is treated the same way.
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
            Self::Description(slice, chapter, key) => {
                id("candidate", &["slice-description", slice, chapter, key])
            }
            // The extra "description" part keeps it apart from the name of the same text.
            Self::ChapterDescription(reading, chapter, key) => {
                id("candidate", &[reading, chapter, "description", key])
            }
        }
    }
}
pub(crate) fn reconcile(mut sets: Vec<(ArtifactRef, Mentions)>) -> Result<Candidates, Error> {
    reconcile_sets(&mut sets)
}
/// `reconcile`, leaving `sets` sorted by digest and without repeats, as the candidates
/// name them, for a later pass over the same mentions (`gender::annotate`).
pub(crate) fn reconcile_sets(sets: &mut Vec<(ArtifactRef, Mentions)>) -> Result<Candidates, Error> {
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
    for (r, set) in sets.iter() {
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
                // A title, an initial or a form of address alone is never a candidate.
                ("name", true) => match slice_name_key(&m.text) {
                    Some(key) => GroupKey::Name(key),
                    None => continue,
                },
                ("description", true) => GroupKey::Description(
                    set.reading_book.sha256.clone(),
                    set.chapter_id.clone(),
                    key,
                ),
                ("description", false) => GroupKey::ChapterDescription(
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
            gender: None,
        });
    }
    Ok(Candidates {
        schema_id: "whisperbook.cast_candidates".into(),
        schema_version: 1,
        mention_sets: sets.iter().map(|s| s.0.clone()).collect(),
        base_cast: None,
        candidates,
        storyteller_gender: None,
    })
}
fn reporting_patterns(name: &str) -> Vec<Regex> {
    [format!(r"(?P<name>{name})\s+(?:said|asked|replied|whispered|shouted|cried|murmured|added|answered|announced|dit|demanda|répondit|murmura|cria|ajouta|déclara|annonça)\b"),format!(r"\b(?:said|asked|replied|whispered|shouted|cried|murmured|added|answered|announced|dit|demanda|répondit|murmura|cria|ajouta|déclara|annonça)\s+(?P<name>{name})")].iter().map(|pattern|Regex::new(pattern).unwrap()).collect()
}
pub(crate) fn explicit_subjects(t: &str) -> Vec<(String, Range)> {
    explicit_subjects_in(t, Mode::Book)
}
/// Reporting subjects ("Alice said", "dit Dantès"). In slice mode the subject may be a
/// titled name ("said Mrs. Bennet", "dit M. de Villefort"), and only its name words are
/// checked against the stopwords.
fn explicit_subjects_in(t: &str, mode: Mode) -> Vec<(String, Range)> {
    static BOOK: std::sync::OnceLock<Vec<Regex>> = std::sync::OnceLock::new();
    static SLICE: std::sync::OnceLock<Vec<Regex>> = std::sync::OnceLock::new();
    let patterns = match mode {
        Mode::Book => BOOK.get_or_init(|| reporting_patterns(name_pattern())),
        Mode::Slice => SLICE.get_or_init(|| reporting_patterns(&titled_name_pattern())),
    };
    let mut out = vec![];
    for p in patterns {
        for cap in p.captures_iter(t) {
            let n = cap.name("name").unwrap();
            let mut words: Vec<&str> = n.as_str().split_whitespace().collect();
            if mode == Mode::Slice
                && words.len() > 1
                && title_word(words[0].strip_suffix('.').unwrap_or(words[0])).is_some()
            {
                words.remove(0);
                words.retain(|w| !PARTICLES.contains(w) && *w != "la");
            }
            if !words.iter().any(|w| stopped(w)) {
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
    attribute_indexed(book, &BookIndex::new(book), seg, cast, Mode::Book)
}
/// `attribute_indexed` over a book that has no index yet.
#[cfg(test)]
pub(crate) fn attribute_in(
    book: &ReadingBook,
    seg: &Segmentation,
    cast: &Candidates,
    mode: Mode,
) -> Result<Vec<Value>, Error> {
    attribute_indexed(book, &BookIndex::new(book), seg, cast, mode)
}
/// What a reporting subject and a candidate label are compared by: the lowercased text
/// in whole-book mode, the `slice_name_key` in slice mode ("said Mr. Darcy" names the
/// candidate of "Darcy"; "said Mrs. Bennet" does not name the candidate of "Bennet").
/// A slice-mode text that is only a title has no key and names nobody.
fn speaker_key(text: &str, mode: Mode) -> Option<String> {
    match mode {
        Mode::Book => Some(text.to_lowercase()),
        Mode::Slice => slice_name_key(text),
    }
}
/// The one attribution path of both modes; only `speaker_key` and the reporting patterns
/// differ between them.
pub(crate) fn attribute_indexed(
    book: &ReadingBook,
    index: &BookIndex,
    seg: &Segmentation,
    cast: &Candidates,
    mode: Mode,
) -> Result<Vec<Value>, Error> {
    // Each key keeps candidate order and contributes each candidate only once,
    // exactly like the previous labels.iter().any().
    let mut labels: HashMap<String, Vec<&Candidate>> = HashMap::new();
    for candidate in &cast.candidates {
        let mut seen = HashSet::new();
        for label in &candidate.labels {
            let Some(key) = speaker_key(label, mode) else {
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
            for (name, r) in explicit_subjects_in(t, mode) {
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
            if let Some(candidates) = speaker_key(&name, mode).and_then(|key| labels.get(&key)) {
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

    #[test]
    fn a_description_inside_a_name_is_dropped() {
        // "this Nurse" is the name "Nurse": the description over the same bytes is dropped,
        // while "the old nurse" in the same block stays.
        let b = book("Then this Nurse came in, and the old nurse with her.");
        let s = seg(&b);
        let found: Vec<(String, String)> =
            mentions_indexed(&b, &BookIndex::new(&b), &s, Mode::Book, true)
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

    // ------------------------------------------------------------ slice-mode name rules
    fn blocks_book(texts: &[&str]) -> ReadingBook {
        let mut b = book("");
        b.chapters[0].block_ids = (0..texts.len()).map(|i| format!("b{i}")).collect();
        b.blocks = texts
            .iter()
            .enumerate()
            .map(|(i, t)| Block {
                block_id: format!("b{i}"),
                text: (*t).into(),
                role: "narration".into(),
                source_ranges: vec![],
            })
            .collect();
        b
    }
    fn slice_seg(b: &ReadingBook) -> Segmentation {
        Segmentation {
            schema_id: "whisperbook.segmentation".into(),
            schema_version: 2,
            reading_book: r(),
            chapter_id: "ch".into(),
            spans: segment_in(b, "ch", Mode::Slice).unwrap(),
        }
    }
    /// The name mentions slice mode finds in one chapter made of these blocks.
    fn names(texts: &[&str]) -> Vec<String> {
        let b = blocks_book(texts);
        let s = slice_seg(&b);
        mentions_in(&b, &s, Mode::Slice)
            .unwrap()
            .into_iter()
            .filter(|m| m.kind == "name")
            .map(|m| m.text)
            .collect()
    }
    fn key(t: &str) -> Option<String> {
        slice_name_key(t)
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
            names(&["Puis Mme de la Tour vit le père Dantès et Sir William Lucas."]),
            ["Mme de la Tour", "père Dantès", "Sir William Lucas"]
        );
        // "“Mr." is not the end of a sentence: the mention stays in one span.
        assert_eq!(
            names(&["“Mr. Darcy is all politeness,” said Elizabeth."]),
            ["Mr. Darcy", "Elizabeth"]
        );
        // An English title is capitalised: "to miss Jane" has no title.
        assert_eq!(
            names(&["They would miss Jane, said Kitty."]),
            ["Jane", "Kitty"]
        );
    }
    #[test]
    fn the_key_drops_plain_masculine_titles_and_particles_only() {
        assert_eq!(key("Mr. Darcy"), key("Darcy"));
        assert_eq!(key("Mr Darcy"), key("Darcy"));
        assert_eq!(key("M. Morrel"), key("Morrel"));
        assert_eq!(key("monsieur Morrel"), key("Morrel"));
        assert_eq!(key("M. de Villefort"), key("Villefort"));
        assert_eq!(key("M. d'Avrigny"), key("Avrigny"));
        assert_eq!(key("Mme Dantès"), key("madame Dantès"));
        assert_eq!(key("Mlle de Saint-Méran"), key("Mademoiselle Saint-Méran"));
        let distinct = [
            "Mr. Bennet",
            "Mrs. Bennet",
            "Miss Bennet",
            "Lady Catherine",
            "Catherine",
            "père Dantès",
            "Dantès",
            "Mme Dantès",
            "Colonel Forster",
            "Forster",
            "comte de Salvieux",
        ];
        let keys: HashSet<_> = distinct.iter().map(|t| key(t).unwrap()).collect();
        assert_eq!(keys.len(), distinct.len(), "{keys:?}");
        assert_eq!(key("Mr. Bennet"), key("Bennet"));
        assert_ne!(key("Mrs. Bennet"), key("Mr. Bennet"));
        assert_ne!(key("Miss Bennet"), key("Mr. Bennet"));
        assert_ne!(key("Miss Bennet"), key("Mrs. Bennet"));
        assert_ne!(key("Lady Catherine"), key("Catherine"));
        assert_ne!(key("père Dantès"), key("Dantès"));
    }
    #[test]
    fn a_title_or_form_of_address_alone_is_never_a_name() {
        for t in [
            "Mr", "Mrs", "M", "M.", "Monsieur", "Madame", "Sire", "Miss", "J", "Mr.",
        ] {
            assert_eq!(key(t), None, "{t}");
        }
        assert!(names(&[
            "— Monsieur, dit-il.",
            "Oui, Sire, répondit-il; Votre Majesté le sait. Monsieur, Madame.",
            "And Mr said nothing to Miss, nor to Mrs.",
        ])
        .is_empty());
    }
    #[test]
    fn a_sentence_initial_word_is_a_name_only_if_written_so_elsewhere() {
        // "Et", "Eh", "En", "Ah", "C'est" only ever open a sentence; Dantès does not.
        assert_eq!(
            names(&[
                "Et voilà. Eh bien! En effet. Ah! C'est fini.",
                "Dantès arriva. Puis il vit Dantès.",
                "«Et Villefort?» Il pensait à Villefort.",
            ]),
            ["Dantès", "Dantès", "Villefort", "Villefort"]
        );
        // A word after a title, an opening quote or a dash counts where it stands.
        assert_eq!(
            names(&["Elizabeth smiled. “Elizabeth!” Then Elizabeth left."]),
            ["Elizabeth", "Elizabeth", "Elizabeth"]
        );
        assert!(names(&["Mathilde ne répondit pas."]).is_empty());
        assert!(
            names(&["In Meryton, nothing. At Netherfield, nothing either."])
                .iter()
                .all(|n| n == "Meryton" || n == "Netherfield")
        );
    }
    #[test]
    fn a_name_cut_after_a_title_by_the_block_split_is_not_read_alone() {
        // "…that of Mrs." / "Bennet perhaps…": the cut "Bennet" is not the man.
        assert_eq!(
            names(&[
                "The astonishment of Mrs.",
                "Bennet perhaps surpassing. Then Bennet left."
            ]),
            ["Bennet"]
        );
        // After "Mr." the bare name has the man's key anyway, so it is kept.
        assert_eq!(
            names(&["Then said Mr.", "Darcy, smiling.", "It was Darcy."]),
            ["Darcy", "Darcy"]
        );
        assert!(names(&["l'attention de Votre", "Majesté, dit-il."]).is_empty());
    }
    #[test]
    fn a_double_hyphen_opens_dialogue_in_slice_mode_only() {
        let b = blocks_book(&[
            "--Oui, dit Dantès, je pars.",
            "--Mais, dit M. de Villefort, attendez.",
        ]);
        let kinds = |mode: Mode| -> Vec<(String, String)> {
            segment_in(&b, "ch", mode)
                .unwrap()
                .iter()
                .map(|s| {
                    let t = &b
                        .blocks
                        .iter()
                        .find(|x| x.block_id == s.block_id)
                        .unwrap()
                        .text;
                    (s.kind.clone(), t[s.range.start..s.range.end].to_string())
                })
                .collect()
        };
        assert!(kinds(Mode::Book).iter().all(|(k, _)| k == "narration"));
        let slice = kinds(Mode::Slice);
        let narration: Vec<_> = slice
            .iter()
            .filter(|(k, _)| k == "narration")
            .map(|(_, t)| t.as_str())
            .collect();
        assert_eq!(narration, [", dit Dantès,", ", dit M. de Villefort,"]);
        assert_eq!(slice.iter().filter(|(k, _)| k == "dialogue").count(), 4);
    }
    #[test]
    fn a_reporting_clause_names_the_titled_candidate() {
        let b = blocks_book(&[
            "“Dining out,” said Mrs. Bennet.",
            "“Not I,” said Mr. Bennet.",
            "Then Bennet left, and Mrs. Bennet too.",
        ]);
        let s = slice_seg(&b);
        let mut v2 = r();
        v2.schema_version = 2;
        let c = reconcile(vec![(
            v2.clone(),
            Mentions {
                schema_id: "whisperbook.mentions".into(),
                schema_version: 2,
                reading_book: r(),
                segmentation: r(),
                chapter_id: "ch".into(),
                mentions: mentions_in(&b, &s, Mode::Slice).unwrap(),
            },
        )])
        .unwrap();
        let label_of = |id: &Value| -> Vec<String> {
            c.candidates
                .iter()
                .find(|c| json!(c.candidate_id) == *id)
                .unwrap()
                .labels
                .clone()
        };
        let speakers: Vec<Vec<String>> = attribute_in(&b, &s, &c, Mode::Slice)
            .unwrap()
            .iter()
            .filter(|d| d["speaker_kind"] == "candidate")
            .map(|d| label_of(&d["candidate_id"]))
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
