//! Gender of each candidate, and of a first-person storyteller, from the book's own text
//! (`cast.candidate_gender.v1`, cast_candidates version 2).
//!
//! The contract asks for `unknown` whenever the text does not decide, so every cue here is
//! one a reader would point at: a title or a kin noun written against the name ("Mrs.
//! Bennet", "my brother Random"), an apposition ("Flora, my sister"), and a subject pronoun
//! that follows a name opening its sentence ("Random stood. He..."). Nothing is read from
//! the name itself or from any list of first names. A candidate whose explicit cues
//! disagree ("Mr. Bennet" and "Mrs. Bennet" share the whole-book key "bennet") is
//! `unknown`, and pronouns decide only by a clear majority.
use crate::rules::BookIndex;
use crate::{ArtifactRef, Candidates, Mention, Mentions, ReadingBook, Span};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Gender {
    Female,
    Male,
    Unknown,
}

/// One mention set's text: the reading (a book, or a slice's one-chapter view) and the
/// segmentation its mentions were found in.
pub(crate) struct SetText<'a> {
    pub(crate) book: &'a ReadingBook,
    pub(crate) index: &'a BookIndex,
    pub(crate) spans: &'a [Span],
}

/// What the cues of one person add up to. Explicit cues (titles, kin nouns, appositions,
/// self-descriptions) weigh [`EXPLICIT`]; a pronoun or an inflection weighs 1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tally {
    pub(crate) explicit_female: u32,
    pub(crate) explicit_male: u32,
    pub(crate) female: u32,
    pub(crate) male: u32,
    /// Of `explicit_female`, the female civil titles before a surname ("Mrs. Archer").
    pub(crate) female_civil: u32,
    /// Name mentions with no title or kin noun of their own ("Archer").
    pub(crate) bare: u32,
}
const EXPLICIT: u32 = 3;
impl Tally {
    fn add(&mut self, g: Gender, explicit: bool) {
        match (g, explicit) {
            (Gender::Female, true) => self.explicit_female += 1,
            (Gender::Male, true) => self.explicit_male += 1,
            (Gender::Female, false) => self.female += 1,
            (Gender::Male, false) => self.male += 1,
            (Gender::Unknown, _) => {}
        }
    }
    /// A gender when its score is at least `minimum` and the other's is at most a fifth of
    /// the whole; `unknown` when explicit cues point both ways.
    pub(crate) fn decide(&self, minimum: u32) -> Gender {
        // A bare surname denotes the man of the family in these books ("Archer" beside
        // "Mrs. Archer"; see `MASCULINE_CIVIL` in rules.rs), so a woman's civil title on a
        // name also written bare is about someone else.
        let explicit_female = if self.bare > 0 {
            self.explicit_female - self.female_civil
        } else {
            self.explicit_female
        };
        if explicit_female > 0 && self.explicit_male > 0 {
            return Gender::Unknown;
        }
        let f = EXPLICIT * explicit_female + self.female;
        let m = EXPLICIT * self.explicit_male + self.male;
        if f >= minimum && m * 4 <= f {
            Gender::Female
        } else if m >= minimum && f * 4 <= m {
            Gender::Male
        } else {
            Gender::Unknown
        }
    }
}

/// Lowercase words that, written right before a name, say the person's gender. Civil
/// titles count only capitalised ("Mrs Bennet", not "mrs"); kin and rank nouns also in
/// lowercase ("my brother Random", "le comte de Morcerf").
const FEMALE_TITLES: [&str; 18] = [
    "mrs",
    "ms",
    "miss",
    "lady",
    "dame",
    "madam",
    "madame",
    "mme",
    "mlle",
    "mademoiselle",
    "queen",
    "princess",
    "duchess",
    "countess",
    "baroness",
    "marchioness",
    "empress",
    "señora",
];
const MALE_TITLES: [&str; 19] = [
    "mr", "mister", "sir", "lord", "king", "prince", "duke", "earl", "count", "baron", "marquis",
    "emperor", "monsieur", "comte", "duc", "roi", "empereur", "messire", "señor",
];
/// The women's titles that go before a family name, which a wife and daughters share.
const FEMALE_CIVIL: [&str; 10] = [
    "mrs",
    "ms",
    "miss",
    "madam",
    "madame",
    "mme",
    "mlle",
    "mademoiselle",
    "dame",
    "señora",
];
/// Nouns that say a person's gender, before a name ("his sister Flora") or in an
/// apposition after it ("Flora, my sister").
pub(crate) const FEMALE_NOUNS: [&str; 34] = [
    "sister",
    "daughter",
    "mother",
    "wife",
    "aunt",
    "niece",
    "queen",
    "princess",
    "duchess",
    "countess",
    "lady",
    "woman",
    "girl",
    "widow",
    "grandmother",
    "stepmother",
    "mistress",
    "sœur",
    "soeur",
    "fille",
    "mère",
    "femme",
    "tante",
    "nièce",
    "reine",
    "princesse",
    "duchesse",
    "comtesse",
    "baronne",
    "marquise",
    "dame",
    "veuve",
    "grand-mère",
    "demoiselle",
];
pub(crate) const MALE_NOUNS: [&str; 33] = [
    "brother",
    "son",
    "father",
    "husband",
    "uncle",
    "nephew",
    "king",
    "prince",
    "duke",
    "earl",
    "lord",
    "man",
    "boy",
    "gentleman",
    "widower",
    "grandfather",
    "stepfather",
    "frère",
    "frere",
    "fils",
    "père",
    "mari",
    "oncle",
    "neveu",
    "roi",
    "duc",
    "comte",
    "baron",
    "marquis",
    "homme",
    "garçon",
    "veuf",
    "grand-père",
];
/// Nouns before a name that count only in lowercase or capitalised, as for titles.
fn noun_gender(word: &str) -> Option<Gender> {
    let lower = word.to_lowercase();
    if FEMALE_NOUNS.contains(&lower.as_str()) {
        Some(Gender::Female)
    } else if MALE_NOUNS.contains(&lower.as_str()) {
        Some(Gender::Male)
    } else {
        None
    }
}
/// The gender a word written right before a name gives it: a capitalised civil title
/// (with or without its full stop, "M." only with one) or a kin or rank noun.
fn title_gender(word: &str, dotted: bool) -> Option<Gender> {
    let lower = word.to_lowercase();
    let capitalised = word.chars().next().is_some_and(char::is_uppercase);
    if lower == "m" {
        return (capitalised && dotted).then_some(Gender::Male);
    }
    if capitalised && FEMALE_TITLES.contains(&lower.as_str()) {
        return Some(Gender::Female);
    }
    if capitalised && MALE_TITLES.contains(&lower.as_str()) {
        return Some(Gender::Male);
    }
    noun_gender(word)
}

fn word_before() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    // The last word before the name, with an optional full stop, then only white space,
    // past a particle ("M. de Villefort").
    R.get_or_init(|| {
        Regex::new(r"([\p{L}\p{M}][\p{L}\p{M}\-]*)(\.?)[ \t\u{a0}]+(?:(?:de|du|des|von|van)[ \t\u{a0}]+)?$").unwrap()
    })
}
fn apposition() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    // ", my sister,", ", the queen.", ", son frère,", with at most one word between,
    // closed by punctuation, "of" or a relative clause (", the last woman I had loved"):
    // ", his sister and I" lists someone else.
    R.get_or_init(|| {
        Regex::new(
            r#"^[ \t\u{a0}]*,[ \t\u{a0}]*(?i:my|his|her|their|our|your|the|a|an|mon|ma|son|sa|leur|notre|votre|le|la|un|une)[ \t\u{a0}]+(?:([\p{L}\p{M}\-]+)[ \t\u{a0}]+)?([\p{L}\p{M}\-]+)[ \t\u{a0}]*(?:[,.;:!?—–)"”»]|$|(?:of|who|whom|whose|that|I|we|you|he|she|they|de|du|des|qui|que|dont)\b)"#,
        )
        .unwrap()
    })
}
fn words() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"[\p{L}\p{M}]+").unwrap())
}

/// Explicit cues around one name mention: a title or kin noun right before it, its own
/// leading title ("Mrs. Bennet" as one mention), and an apposition after it. Returns where
/// the narration after the name goes on: past an apposition, whose words ("Flora, his
/// sister,") are about someone else.
fn explicit_cues(text: &str, m: &Mention, tally: &mut Tally) -> usize {
    let before = &text[..m.range.start];
    let mut from = before.len().saturating_sub(64);
    while !before.is_char_boundary(from) {
        from += 1;
    }
    let mut titled = false;
    let mut title = |word: &str, dotted: bool, tally: &mut Tally| {
        if let Some(g) = title_gender(word, dotted) {
            tally.add(g, true);
            titled = true;
            if g == Gender::Female && FEMALE_CIVIL.contains(&word.to_lowercase().as_str()) {
                tally.female_civil += 1;
            }
        }
    };
    if let Some(c) = word_before().captures(&before[from..]) {
        title(&c[1], !c[2].is_empty(), tally);
    }
    let mut own = m.text.split_whitespace();
    if let (Some(first), Some(_)) = (own.next(), own.next()) {
        title(first.trim_end_matches('.'), first.ends_with('.'), tally);
    }
    if !titled {
        tally.bare += 1;
    }
    let after = &text[m.range.end..];
    match apposition().captures(after) {
        Some(c) => {
            if let Some(g) = phrase_noun(after, c.get(1), c.get(2)) {
                tally.add(g, true);
            }
            m.range.end + c.get(0).unwrap().end()
        }
        None => m.range.end,
    }
}
/// The gender of a short noun phrase's noun ("my dear sister", "the king"): its first
/// gendered word that is not a possessive ("the king's son" says nothing of the king's).
fn phrase_noun(
    text: &str,
    first: Option<regex::Match>,
    second: Option<regex::Match>,
) -> Option<Gender> {
    [first, second].into_iter().flatten().find_map(|w| {
        let rest = &text[w.end()..];
        if rest.starts_with("'s") || rest.starts_with("’s") {
            return None;
        }
        noun_gender(w.as_str())
    })
}

/// Whether the word after "her" makes it a possessive: a lowercase word that is not a
/// preposition, conjunction, determiner or adverb ("her head", not "her to", "her and").
fn possessive(after: &str) -> bool {
    let rest = after.trim_start_matches([' ', '\t', '\u{a0}']);
    if rest.len() == after.len() || !rest.starts_with(|c: char| c.is_lowercase()) {
        return false;
    }
    let next = words().find(rest).map(|w| w.as_str()).unwrap_or_default();
    !next.is_empty()
        && !matches!(
            next,
            "to" | "at"
                | "in"
                | "on"
                | "with"
                | "and"
                | "but"
                | "or"
                | "nor"
                | "as"
                | "for"
                | "from"
                | "that"
                | "the"
                | "a"
                | "an"
                | "up"
                | "down"
                | "out"
                | "off"
                | "away"
                | "back"
                | "again"
                | "too"
                | "so"
                | "than"
                | "then"
                | "into"
                | "onto"
                | "over"
                | "by"
                | "of"
                | "about"
                | "before"
                | "after"
                | "if"
                | "when"
                | "while"
                | "because"
                | "until"
                | "now"
                | "here"
                | "there"
                | "very"
                | "all"
                | "once"
                | "twice"
                | "through"
                | "across"
                | "toward"
                | "towards"
                | "around"
                | "along"
                | "behind"
                | "beside"
                | "against"
                | "under"
                | "upon"
                | "what"
                | "how"
                | "why"
                | "where"
                | "who"
                | "whom"
                | "which"
                | "this"
                | "these"
                | "those"
                | "his"
                | "her"
                | "him"
                | "me"
                | "us"
                | "them"
                | "it"
                | "is"
                | "was"
                | "be"
                | "had"
                | "has"
                | "have"
                | "would"
                | "could"
                | "should"
                | "will"
                | "might"
                | "must"
                | "not"
                | "no"
                | "yet"
                | "just"
                | "still"
                | "never"
                | "always"
                | "only"
                | "well"
                | "even"
                | "almost"
                | "quite"
                | "rather"
                | "s"
                | "t"
                | "d"
                | "ll"
                | "ve"
                | "re"
                | "m"
        )
}

/// A personal subject pronoun, of any person ("I", "she", "nous").
fn subject_pronoun(word: &str) -> bool {
    word == "I"
        || matches!(
            word.to_lowercase().as_str(),
            "we" | "you"
                | "he"
                | "she"
                | "they"
                | "je"
                | "j"
                | "tu"
                | "nous"
                | "vous"
                | "il"
                | "elle"
                | "ils"
                | "elles"
        )
}

/// French "il" that is no one: "il y a", "il faut", "il semble"...
fn impersonal(next: &str) -> bool {
    matches!(
        next,
        "y" | "faut"
            | "fallait"
            | "fallut"
            | "faudra"
            | "faudrait"
            | "semble"
            | "semblait"
            | "sembla"
            | "paraît"
            | "paraissait"
            | "parut"
            | "pleut"
            | "pleuvait"
            | "suffit"
            | "suffisait"
            | "vaut"
            | "valait"
            | "importe"
            | "importait"
            | "agit"
            | "agissait"
            | "s"
    )
}

/// What a word in narration says about who is meant: a pronoun of one gender, or the
/// arrival of someone else (an object pronoun, a gendered noun), which ends the search.
enum Word {
    Pronoun(Gender),
    Someone,
    Nothing,
}
fn narration_word(text: &str, start: usize, end: usize, opens: bool) -> Word {
    let w = &text[start..end];
    let lower = w.to_lowercase();
    let next = || {
        words()
            .find(&text[end..])
            .map(|m| text[end + m.start()..end + m.end()].to_lowercase())
            .unwrap_or_default()
    };
    match lower.as_str() {
        "he" | "his" | "himself" => Word::Pronoun(Gender::Male),
        "she" | "herself" | "hers" => Word::Pronoun(Gender::Female),
        // "Her hands shook.", "Flora shook her head": before a noun, "her" is a
        // possessive, as "his" is; elsewhere it is someone else, as "him" always is.
        "her" if opens || possessive(&text[end..]) => Word::Pronoun(Gender::Female),
        "her" | "him" | "lui" => Word::Someone,
        "il" if !impersonal(&next()) => Word::Pronoun(Gender::Male),
        "elle" => Word::Pronoun(Gender::Female),
        "man" | "woman" | "boy" | "girl" | "lady" | "gentleman" | "homme" | "femme" | "garçon"
        | "fille" | "dame" => Word::Someone,
        _ => Word::Nothing,
    }
}

/// Pronoun cues for a name that opens its narration sentence: the first subject pronoun
/// after it in that sentence or the next narration sentence of the block, unless another
/// name or person comes first.
fn pronoun_cue(
    text: &str,
    spans: &[&Span],
    names: &[&Mention],
    m: &Mention,
    resume: usize,
) -> Option<Gender> {
    let at = spans
        .iter()
        .position(|s| s.range.start <= m.range.start && m.range.end <= s.range.end)?;
    let span = spans[at];
    if span.kind != "narration" {
        return None;
    }
    // The name is the first person of its sentence, so likely its subject: no other name
    // and no subject pronoun before it ("I fetched Flora a drink while he...").
    if names
        .iter()
        .any(|n| n.range.start >= span.range.start && n.range.start < m.range.start)
        || words()
            .find_iter(&text[span.range.start..m.range.start])
            .any(|w| subject_pronoun(w.as_str()))
    {
        return None;
    }
    let next = spans[at + 1..].iter().find(|s| s.kind == "narration");
    let windows = std::iter::once((resume.min(span.range.end), span.range.end, false))
        .chain(next.map(|s| (s.range.start, s.range.end, true)));
    for (n, (from, to, own)) in windows.enumerate() {
        let mut first = own;
        for (k, w) in words().find_iter(&text[from..to]).enumerate() {
            let (start, end) = (from + w.start(), from + w.end());
            if names
                .iter()
                .any(|n| n.range.start <= start && start < n.range.end)
            {
                return None;
            }
            // "Her" opening the next sentence is a possessive.
            match narration_word(text, start, end, first) {
                // A pronoun right after the name is not about it: a subject is not followed
                // by another ("If he", "In his"), so the "name" was a sentence opener.
                Word::Pronoun(_) if n == 0 && k == 0 && resume == m.range.end => return None,
                Word::Pronoun(g) => return Some(g),
                Word::Someone => return None,
                Word::Nothing => {}
            }
            first = false;
        }
    }
    None
}

/// Per mention set: name mentions and sentence spans grouped by block, in order.
struct Grouped<'a> {
    names: HashMap<&'a str, Vec<&'a Mention>>,
    spans: HashMap<&'a str, Vec<&'a Span>>,
    by_id: HashMap<&'a str, &'a Mention>,
}
fn group<'a>(set: &'a Mentions, text: &SetText<'a>) -> Grouped<'a> {
    let mut names: HashMap<&str, Vec<&Mention>> = HashMap::new();
    let mut by_id = HashMap::new();
    for m in &set.mentions {
        by_id.insert(m.mention_id.as_str(), m);
        if m.kind == "name" {
            names.entry(m.block_id.as_str()).or_default().push(m);
        }
    }
    for list in names.values_mut() {
        list.sort_by_key(|m| m.range.start);
    }
    let mut spans: HashMap<&str, Vec<&Span>> = HashMap::new();
    for s in text.spans {
        spans.entry(s.block_id.as_str()).or_default().push(s);
    }
    for list in spans.values_mut() {
        list.sort_by_key(|s| s.range.start);
    }
    Grouped {
        names,
        spans,
        by_id,
    }
}

/// The tally of one name mention's cues.
fn mention_tally(text: &SetText<'_>, grouped: &Grouped<'_>, m: &Mention, tally: &mut Tally) {
    let Some(block) = text.index.block(text.book, &m.block_id) else {
        return;
    };
    if m.range.end > block.text.len() || !block.text.is_char_boundary(m.range.start) {
        return;
    }
    if m.kind == "description" {
        // "the old woman": the description's own noun.
        let found: Vec<regex::Match> = words().find_iter(&m.text).collect();
        if let Some(g) = found.iter().rev().find_map(|w| noun_gender(w.as_str())) {
            tally.add(g, true);
        }
        return;
    }
    let resume = explicit_cues(&block.text, m, tally);
    let spans = grouped
        .spans
        .get(m.block_id.as_str())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let names = grouped
        .names
        .get(m.block_id.as_str())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let others: Vec<&Mention> = names
        .iter()
        .copied()
        .filter(|n| n.mention_id != m.mention_id)
        .collect();
    let cue = pronoun_cue(&block.text, spans, &others, m, resume);
    if let Some(g) = cue {
        tally.add(g, false);
    }
}

/// Fills `gender` on every candidate and `storyteller_gender`, and makes `candidates`
/// version 2. `sets` and `texts` are parallel, in the order `rules::reconcile_sets` left
/// the sets.
pub(crate) fn annotate(
    candidates: &mut Candidates,
    sets: &[(ArtifactRef, Mentions)],
    texts: &[SetText<'_>],
) {
    let grouped: Vec<Grouped> = sets
        .iter()
        .zip(texts)
        .map(|((_, s), t)| group(s, t))
        .collect();
    let position: HashMap<&ArtifactRef, usize> =
        sets.iter().enumerate().map(|(i, (r, _))| (r, i)).collect();
    // Whole-book mode keeps one candidate per chapter and name; what the text says of a
    // name is read across the proposal, as slice mode groups it, so "Random" has one
    // gender in every chapter. Mixed explicit cues still give unknown.
    // A whole-book description ("nurse") keeps a tally of its own: it is never the named
    // person whose label reads the same ("Nurse"), and must not change that person's gender.
    let key = |candidate: &crate::Candidate| {
        let described = candidate.evidence.first().is_some_and(|e| {
            position.get(&e.mentions).is_some_and(|&i| {
                sets[i].0.schema_version == 1
                    && grouped[i]
                        .by_id
                        .get(e.mention_id.as_str())
                        .is_some_and(|m| m.kind == "description")
            })
        });
        if described {
            format!("description\u{1f}{}", name_key(candidate))
        } else {
            name_key(candidate)
        }
    };
    let keys: Vec<String> = candidates.candidates.iter().map(key).collect();
    let mut tallies: HashMap<String, Tally> = HashMap::new();
    for (candidate, key) in candidates.candidates.iter().zip(&keys) {
        let tally = tallies.entry(key.clone()).or_default();
        for e in &candidate.evidence {
            let Some(&i) = position.get(&e.mentions) else {
                continue;
            };
            if let Some(m) = grouped[i].by_id.get(e.mention_id.as_str()) {
                mention_tally(&texts[i], &grouped[i], m, tally);
            }
        }
    }
    for (candidate, key) in candidates.candidates.iter_mut().zip(&keys) {
        candidate.gender = Some(if candidate.labels.iter().all(|l| not_a_name(l)) {
            Gender::Unknown
        } else {
            tallies[key].decide(2)
        });
    }
    candidates.storyteller_gender = Some(storyteller(texts, &grouped).decide(3));
    candidates.schema_version = 2;
}

/// A capitalised word that whole-book mode proposes but that names no one: a sentence
/// opener ("If", "After", "Quand") or a pronoun's contraction ("I'd", "It's").
fn not_a_name(label: &str) -> bool {
    let lower = label.to_lowercase().replace('’', "'");
    let first = lower.split_whitespace().next().unwrap_or_default();
    if let Some((head, _)) = first.split_once('\'') {
        if matches!(
            head,
            "i" | "you"
                | "he"
                | "she"
                | "it"
                | "we"
                | "they"
                | "that"
                | "there"
                | "what"
                | "who"
                | "let"
                | "don"
                | "can"
                | "won"
                | "didn"
                | "isn"
                | "wasn"
                | "j"
                | "c"
                | "qu"
                | "n"
                | "l"
                | "d"
                | "s"
        ) {
            return true;
        }
    }
    lower.split_whitespace().count() == 1 && OPENERS.contains(&first)
}
/// Function words that open sentences, in English and French.
const OPENERS: [&str; 161] = [
    "if",
    "so",
    "after",
    "all",
    "in",
    "for",
    "as",
    "at",
    "by",
    "of",
    "to",
    "well",
    "okay",
    "ok",
    "very",
    "perhaps",
    "nothing",
    "one",
    "then",
    "when",
    "while",
    "but",
    "and",
    "or",
    "not",
    "now",
    "there",
    "here",
    "where",
    "what",
    "why",
    "how",
    "who",
    "which",
    "whose",
    "whom",
    "this",
    "that",
    "these",
    "those",
    "some",
    "any",
    "every",
    "each",
    "both",
    "either",
    "neither",
    "no",
    "yes",
    "on",
    "off",
    "up",
    "down",
    "out",
    "over",
    "under",
    "before",
    "behind",
    "beyond",
    "into",
    "through",
    "with",
    "without",
    "within",
    "from",
    "about",
    "against",
    "among",
    "around",
    "because",
    "since",
    "until",
    "though",
    "although",
    "unless",
    "whether",
    "once",
    "still",
    "yet",
    "just",
    "only",
    "even",
    "also",
    "again",
    "never",
    "always",
    "sometimes",
    "often",
    "soon",
    "later",
    "finally",
    "meanwhile",
    "suddenly",
    "something",
    "someone",
    "somebody",
    "everything",
    "everyone",
    "anything",
    "anyone",
    "nobody",
    "none",
    "maybe",
    "sure",
    "good",
    "right",
    "oh",
    "ah",
    "hey",
    "hello",
    "please",
    "thanks",
    "thank",
    "quand",
    "puis",
    "alors",
    "mais",
    "et",
    "ou",
    "donc",
    "car",
    "si",
    "comme",
    "pendant",
    "après",
    "avant",
    "dans",
    "pour",
    "par",
    "sur",
    "sous",
    "avec",
    "sans",
    "chez",
    "vers",
    "depuis",
    "enfin",
    "ensuite",
    "cependant",
    "pourtant",
    "ainsi",
    "aussi",
    "encore",
    "jamais",
    "toujours",
    "rien",
    "personne",
    "tout",
    "tous",
    "toute",
    "toutes",
    "ce",
    "cet",
    "cette",
    "ces",
    "voici",
    "voilà",
    "oui",
    "non",
    "bien",
    "peut-être",
];

/// What candidates share a tally by: their written name, case aside, or for a candidate
/// with several labels, all of them.
fn name_key(candidate: &crate::Candidate) -> String {
    let mut labels: Vec<String> = candidate.labels.iter().map(|l| l.to_lowercase()).collect();
    labels.sort();
    labels.dedup();
    labels.join("\u{1f}")
}

/// First-person pronouns of the narration, and third-person ones, to tell a first-person
/// storyteller from a third-person one.
fn person_counts(text: &str) -> (u32, u32) {
    let (mut first, mut third) = (0, 0);
    for w in words().find_iter(text) {
        let s = w.as_str();
        let elided = text[w.end()..].starts_with('\'') || text[w.end()..].starts_with('’');
        match s {
            "I" => first += 1,
            _ => match s.to_lowercase().as_str() {
                "me" | "my" | "myself" | "je" | "moi" | "mon" | "ma" | "mes" => first += 1,
                "j" | "m" if elided => first += 1,
                "he" | "she" | "him" | "his" | "her" | "himself" | "herself" | "il" | "elle" => {
                    third += 1
                }
                _ => {}
            },
        }
    }
    (first, third)
}

fn self_description() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        Regex::new(
            r"(?:\bI(?:'m|’m|[ \t]+am|[ \t]+was|[ \t]+had[ \t]+been)|(?i:\bje[ \t]+(?:suis|étais|fus|serai|serais)|\bj['’](?:étais|ai[ \t]+été)))[ \t]+(?i:a|an|the|your|his|her|their|our|only|un|une|le|la|votre|ton|ta|son|sa|leur|notre|seul|seule)[ \t]+(?:([\p{L}\p{M}\-]+)[ \t]+)?([\p{L}\p{M}\-]+)",
        )
        .unwrap()
    })
}
fn called_me() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        Regex::new(
            r"(?i:\b(?:called|call|calls|calling)[ \t]+me[ \t]+(?:(?:a|an|his|her|their|my|your|the|little|old|dear|young)[ \t]+)*([\p{L}\p{M}\-]+)|\bm['’]appel(?:ait|ais|le|lent|èrent|a)[ \t]+(?:(?:mon|ma|son|sa|leur|petit|petite|cher|chère)[ \t]+)*([\p{L}\p{M}\-]+))",
        )
        .unwrap()
    })
}
/// "je suis allée", "je me suis levée", "j'étais seule": what agrees with the speaker.
fn french_agreement() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        Regex::new(r"(?i:\b(?:je[ \t]+(?:me[ \t]+|m['’])?(?:suis|serai|serais|fus)|j['’]étais|je[ \t]+m['’]étais)[ \t]+(?:(?:si|très|toute?|bien|déjà|encore|pas|plus|jamais|trop)[ \t]+)*([\p{L}\p{M}]+))").unwrap()
    })
}
/// Words that agree with their subject, with both forms written out, so a masculine
/// form is one only where the feminine differs.
const AGREEMENT: [(&str, &str); 40] = [
    ("allé", "allée"),
    ("venu", "venue"),
    ("né", "née"),
    ("parti", "partie"),
    ("sorti", "sortie"),
    ("entré", "entrée"),
    ("arrivé", "arrivée"),
    ("resté", "restée"),
    ("tombé", "tombée"),
    ("monté", "montée"),
    ("descendu", "descendue"),
    ("devenu", "devenue"),
    ("revenu", "revenue"),
    ("retourné", "retournée"),
    ("rentré", "rentrée"),
    ("mort", "morte"),
    ("levé", "levée"),
    ("assis", "assise"),
    ("couché", "couchée"),
    ("réveillé", "réveillée"),
    ("endormi", "endormie"),
    ("habillé", "habillée"),
    ("approché", "approchée"),
    ("arrêté", "arrêtée"),
    ("seul", "seule"),
    ("heureux", "heureuse"),
    ("fatigué", "fatiguée"),
    ("persuadé", "persuadée"),
    ("certain", "certaine"),
    ("désolé", "désolée"),
    ("content", "contente"),
    ("prêt", "prête"),
    ("sûr", "sûre"),
    ("surpris", "surprise"),
    ("étonné", "étonnée"),
    ("inquiet", "inquiète"),
    ("perdu", "perdue"),
    ("blessé", "blessée"),
    ("épuisé", "épuisée"),
    ("convaincu", "convaincue"),
];
fn agreement_gender(word: &str) -> Option<Gender> {
    let lower = word.to_lowercase();
    AGREEMENT.iter().find_map(|(m, f)| {
        if lower == *f {
            Some(Gender::Female)
        } else if lower == *m {
            Some(Gender::Male)
        } else {
            None
        }
    })
}
fn vocative() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    // A form of address set off in speech: ", sir." "Brother," "« Monsieur, »".
    R.get_or_init(|| {
        Regex::new(
            r#"(?:^|[,—–;:]|["“«‹][ \t\u{a0}]*)[ \t\u{a0}]*((?i:my[ \t]+lord|my[ \t]+lady|sir|mister|madam|ma'am|ma’am|miss|brother|sister|milord|milady|sire|monsieur|madame|mademoiselle|mon[ \t]+frère|ma[ \t]+sœur|mon[ \t]+fils|ma[ \t]+fille|mon[ \t]+seigneur|monseigneur))[ \t\u{a0}]*(?:[,.!?;…]|$)"#,
        )
        .unwrap()
    })
}
fn vocative_gender(word: &str) -> Gender {
    match word
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .as_str()
    {
        "my lady" | "madam" | "ma'am" | "ma’am" | "miss" | "sister" | "milady" | "madame"
        | "mademoiselle" | "ma sœur" | "ma fille" => Gender::Female,
        _ => Gender::Male,
    }
}
fn narrator_speaks() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        Regex::new(r"(?:\bI[ \t]+(?:said|asked|replied|answered|told|cried|shouted|whispered|murmured|added|called|went[ \t]+on|continued)\b|\b(?:said|asked|replied)[ \t]+I\b|(?i:\b(?:dis|demandai|répondis|ajoutai|repris|murmurai|criai)[ \t]*-?[ \t]*je\b|\bje[ \t]+(?:dis|demandai|répondis|ajoutai|repris|murmurai|criai)\b))").unwrap()
    })
}

/// The storyteller's tally: nothing unless the narration is told in the first person,
/// then self-descriptions ("I was a woman"), what others call the narrator ("they called
/// me a boy"), French agreement with "je", and forms of address in speech the narrator
/// does not speak.
fn storyteller(texts: &[SetText<'_>], grouped: &[Grouped<'_>]) -> Tally {
    let mut tally = Tally::default();
    let (mut first, mut third) = (0, 0);
    let mut seen = std::collections::HashSet::new();
    for (i, text) in texts.iter().enumerate() {
        for (block_id, spans) in &grouped[i].spans {
            if !seen.insert((text.book as *const ReadingBook, *block_id)) {
                continue;
            }
            let Some(block) = text.index.block(text.book, block_id) else {
                continue;
            };
            for (k, span) in spans.iter().enumerate() {
                if span.range.end > block.text.len() {
                    continue;
                }
                let s = &block.text[span.range.start..span.range.end];
                if span.kind == "narration" {
                    let (f, t) = person_counts(s);
                    first += f;
                    third += t;
                    for c in self_description().captures_iter(s) {
                        if let Some(g) = phrase_noun(s, c.get(1), c.get(2)) {
                            tally.add(g, true);
                        }
                    }
                    for c in called_me().captures_iter(s) {
                        if let Some(g) = c.get(1).or(c.get(2)).and_then(|w| noun_gender(w.as_str()))
                        {
                            tally.add(g, true);
                        }
                    }
                    for c in french_agreement().captures_iter(s) {
                        if let Some(g) = agreement_gender(&c[1]) {
                            tally.add(g, false);
                        }
                    }
                } else {
                    // Speech the narrator reports as their own says nothing of them.
                    let around = |j: Option<usize>| {
                        j.and_then(|j| spans.get(j))
                            .filter(|s| s.kind == "narration" && s.range.end <= block.text.len())
                            .is_some_and(|s| {
                                narrator_speaks().is_match(&block.text[s.range.start..s.range.end])
                            })
                    };
                    if around(k.checked_sub(1)) || around(Some(k + 1)) {
                        continue;
                    }
                    for c in vocative().captures_iter(s) {
                        tally.add(vocative_gender(&c[1]), false);
                    }
                }
            }
        }
    }
    // A first-person storyteller says "I" in the narration at least as often as anyone
    // is "he" or "she" there.
    if first < 20 || first < third {
        return Tally::default();
    }
    tally
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_cues_that_disagree_decide_nothing() {
        let t = Tally {
            explicit_female: 3,
            explicit_male: 1,
            ..Default::default()
        };
        assert_eq!(t.decide(2), Gender::Unknown);
    }
    #[test]
    fn a_womans_civil_title_on_a_name_also_written_bare_is_someone_else() {
        let mrs = Tally {
            explicit_female: 1,
            female_civil: 1,
            ..Default::default()
        };
        assert_eq!(mrs.decide(2), Gender::Female);
        assert_eq!(Tally { bare: 4, ..mrs }.decide(2), Gender::Unknown);
        assert_eq!(
            Tally {
                bare: 4,
                male: 2,
                ..mrs
            }
            .decide(2),
            Gender::Male
        );
        // A queen is not a family name.
        let queen = Tally {
            explicit_female: 1,
            bare: 4,
            ..Default::default()
        };
        assert_eq!(queen.decide(2), Gender::Female);
    }
    #[test]
    fn one_title_decides_and_one_pronoun_does_not() {
        let title = Tally {
            explicit_female: 1,
            ..Default::default()
        };
        assert_eq!(title.decide(2), Gender::Female);
        let pronoun = Tally {
            male: 1,
            ..Default::default()
        };
        assert_eq!(pronoun.decide(2), Gender::Unknown);
    }
    #[test]
    fn pronouns_decide_by_four_to_one_only() {
        assert_eq!(
            Tally {
                male: 4,
                female: 1,
                ..Default::default()
            }
            .decide(2),
            Gender::Male
        );
        assert_eq!(
            Tally {
                male: 3,
                female: 1,
                ..Default::default()
            }
            .decide(2),
            Gender::Unknown
        );
        assert_eq!(
            Tally {
                explicit_male: 1,
                female: 1,
                ..Default::default()
            }
            .decide(2),
            Gender::Unknown
        );
        assert_eq!(
            Tally {
                explicit_male: 1,
                male: 2,
                female: 1,
                ..Default::default()
            }
            .decide(2),
            Gender::Male
        );
    }
    #[test]
    fn titles_count_capitalised_and_kin_nouns_in_lowercase() {
        assert_eq!(title_gender("Mrs", true), Some(Gender::Female));
        assert_eq!(title_gender("mrs", false), None);
        assert_eq!(title_gender("M", true), Some(Gender::Male));
        assert_eq!(title_gender("M", false), None);
        assert_eq!(title_gender("brother", false), Some(Gender::Male));
        assert_eq!(title_gender("Reine", false), Some(Gender::Female));
        assert_eq!(title_gender("Doctor", false), None);
    }
    #[test]
    fn sentence_openers_and_contractions_name_no_one() {
        for label in ["If", "After", "I'd", "It’s", "Quand", "J'ai"] {
            assert!(not_a_name(label), "{label}");
        }
        for label in ["Random", "Flora", "Mrs Bennet", "Will", "Grace"] {
            assert!(!not_a_name(label), "{label}");
        }
    }
    #[test]
    fn french_agreement_reads_the_feminine_and_the_masculine() {
        assert_eq!(agreement_gender("allée"), Some(Gender::Female));
        assert_eq!(agreement_gender("Allé"), Some(Gender::Male));
        assert_eq!(agreement_gender("dit"), None);
    }
    #[test]
    fn first_person_counts_elided_forms() {
        assert_eq!(
            person_counts("J'étais là, et je m'en allais. Il partit."),
            (3, 1)
        );
        assert_eq!(person_counts("I said my piece; he left her."), (2, 2));
    }
}
