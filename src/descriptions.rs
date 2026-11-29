//! Unnamed speakers in whole-book mode: "a nurse", "the old woman".
//!
//! Whole-book mode proposes capitalised names only, so a speaker the book never names ("the
//! nurse") has no candidate and no ranker answer can reach it. Under the English speaker-ranker
//! profiles `cast.mentions` also emits a `description` mention for each determiner + role noun
//! of the narration; reconcile scopes it to its chapter (contracts: book-reconcile.json). The
//! ranker's roster still reads name mentions only, as v3 was trained.

use crate::gender::{FEMALE_NOUNS, MALE_NOUNS};
use crate::Range;
use regex::Regex;
use std::sync::{LazyLock, OnceLock};

/// The adjectives a key keeps before its noun: they tell two unnamed people of one chapter
/// apart ("the old woman", "the young woman"). Any other adjective ("the pretty nurse") is
/// dropped, so the same person written two ways stays one key.
const AGE_SIZE: [&str; 9] = [
    "old", "young", "little", "elder", "younger", "tall", "fat", "thin", "stout",
];

/// Nouns of a person's role or calling, beyond those that also say a gender. "guy" is here
/// for Amber's "a  beefy  guy" (the brief's double-space case). Words that refer back to
/// someone already in the scene ("the other", "the one", "a voice", "a figure", "a person")
/// are never role nouns: they describe no one new.
const OTHER_ROLES: [&str; 40] = [
    "nurse",
    "doctor",
    "stranger",
    "servant",
    "clerk",
    "cook",
    "child",
    "officer",
    "visitor",
    "attendant",
    "orderly",
    "guard",
    "jailer",
    "porter",
    "driver",
    "keeper",
    "physician",
    "surgeon",
    "professor",
    "inspector",
    "detective",
    "traveller",
    "traveler",
    "croupier",
    "undertaker",
    "mariner",
    "robber",
    "thief",
    "matron",
    "beadle",
    "waiter",
    "landlord",
    "landlady",
    "constable",
    "policeman",
    "coachman",
    "butler",
    "maid",
    "housemaid",
    "guy",
];

/// Every noun a description may end on: gender.rs's gendered nouns, then [`OTHER_ROLES`].
pub(crate) static ROLE_NOUNS: LazyLock<Vec<&'static str>> = LazyLock::new(|| {
    FEMALE_NOUNS
        .iter()
        .chain(MALE_NOUNS.iter())
        .chain(OTHER_ROLES.iter())
        .copied()
        .collect()
});

/// A determiner, at most two modifier words (a comma may follow each), then a role noun, with
/// any run of whitespace between words: PDF text often has two spaces.
fn pattern() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        let mut nouns: Vec<&str> = ROLE_NOUNS.clone();
        // Longest first, so no noun is cut short by a shorter one it starts with.
        nouns.sort_by_key(|n| std::cmp::Reverse(n.len()));
        let nouns: Vec<String> = nouns.iter().map(|n| regex::escape(n)).collect();
        Regex::new(&format!(
            r"(?i)\b(?:the|a|an|this|that)\s+(?P<mods>(?:[a-z][\w-]*,?\s+){{0,2}})(?P<noun>{})\b",
            nouns.join("|")
        ))
        .unwrap()
    })
}

/// Each description in `block_text` outside the `dialogue` ranges, as the byte range of its key
/// words and its key. The range starts at the kept adjective, if any, else at the noun, so the
/// mention's text is that slice and lowercases to the key. A description is never read across
/// a dialogue boundary: what a character says ("Call the nurse") describes no speaker.
pub(crate) fn find(block_text: &str, dialogue: &[Range]) -> Vec<(Range, String)> {
    let mut quotes: Vec<&Range> = dialogue.iter().collect();
    quotes.sort_by_key(|r| r.start);
    let mut narration = vec![];
    let mut from = 0;
    for q in quotes {
        if q.start > from {
            narration.push(from..q.start);
        }
        from = from.max(q.end);
    }
    if from < block_text.len() {
        narration.push(from..block_text.len());
    }
    let mut out = vec![];
    for part in narration {
        let Some(text) = block_text.get(part.clone()) else {
            continue;
        };
        for c in pattern().captures_iter(text) {
            let mods = c.name("mods").unwrap();
            let noun = c.name("noun").unwrap();
            // Only the word right before the noun, written without a comma, can be kept.
            let last = mods.as_str().trim_end();
            let adjective = last.rfind(char::is_whitespace).map_or(0, |i| i + 1);
            let word = &last[adjective..];
            let start = if !word.is_empty() && AGE_SIZE.contains(&word.to_lowercase().as_str()) {
                mods.start() + adjective
            } else {
                noun.start()
            };
            out.push((
                Range {
                    start: part.start + start,
                    end: part.start + noun.end(),
                },
                text[start..noun.end()].to_lowercase(),
            ));
        }
    }
    out
}

/// The key of the first description in `phrase` ("the old woman" -> "old woman", "A nurse" ->
/// "nurse"), as [`find`] gives it; `None` when the phrase holds none. For a speech tag's subject
/// ("said the nurse"), which no rule reads yet.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn key(phrase: &str) -> Option<String> {
    find(phrase, &[]).into_iter().next().map(|(_, k)| k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn description_key_strips_determiner() {
        assert_eq!(key("A nurse"), Some("nurse".into()));
        assert_eq!(key("the nurse"), Some("nurse".into()));
        assert_eq!(key("the old woman"), Some("old woman".into()));
    }

    #[test]
    fn drops_other_adjectives() {
        assert_eq!(key("the pretty nurse"), Some("nurse".into()));
        let text = "Then the old, wrinkled nurse sat down.";
        let found = find(text, &[]);
        assert_eq!(found.len(), 1);
        let (r, k) = &found[0];
        assert_eq!(&text[r.start..r.end], "nurse");
        assert_eq!(k, "nurse");
    }

    #[test]
    fn no_description_inside_dialogue() {
        let text = "\"Call the nurse,\" he said.";
        let quote = Range {
            start: 0,
            end: text.rfind('"').unwrap() + 1,
        };
        assert!(find(text, &[quote]).is_empty());
    }

    #[test]
    fn no_description_for_anaphora() {
        assert!(find("the other said; a voice called; the one who", &[]).is_empty());
        for word in [
            "other", "one", "voice", "figure", "person", "creature", "elder", "younger",
        ] {
            assert!(!ROLE_NOUNS.contains(&word), "{word}");
        }
    }

    #[test]
    fn double_spaces_from_pdf() {
        let text = "Behind her stood a  beefy  guy.";
        let found = find(text, &[]);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].1, "guy");
        assert_eq!(&text[found[0].0.start..found[0].0.end], "guy");
        assert_eq!(key("a  beefy  guy"), Some("guy".into()));
    }
}
