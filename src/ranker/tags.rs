//! Speech tags whose subject is a pronoun: `“Rash,” she said`, `I said, “Sit down,”`.
//!
//! The rules name a speaker only from a name in an adjacent reporting clause ("Flora said"). A
//! pronoun names nobody, but it still says something the ranker can use: "she" and "he" give the
//! speaker's gender, and "I" says the speaker is the one telling the story. A tag counts only when
//! it is adjacent to the quote, as the rules count names: it starts within 12 bytes after the
//! quote, or ends within 12 bytes before it, in the same block.

use regex::Regex;
use std::sync::OnceLock;

/// What a pronoun speech tag says of the speaker of the quote next to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tag {
    /// "I said": the first-person storyteller.
    First,
    /// "he said".
    Male,
    /// "she said".
    Female,
}

const VERBS: &str = r"said|says|asked|replied|answered|whispered|shouted|cried|murmured|muttered|added|announced|told|continued|went\s+on|finished|inquired|enquired|repeated|called|began|explained|insisted|admitted|agreed|observed|remarked|suggested|exclaimed|snapped|demanded|retorted|responded|returned|rejoined|protested|sighed|laughed|growled|interrupted|resumed|declared|stammered|urged|pleaded|faltered|fibbed";

/// The tag that opens narration following a quote: `she said,`, `said he`, `I replied softly`.
fn after() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        Regex::new(&format!(
            r"^[\s,;:—–-]{{0,12}}(?:(?P<p1>I|he|she)\s+(?:[a-z]+ly\s+)?(?:{VERBS})\b|(?:{VERBS})\s+(?P<p2>I|he|she)\b)"
        ))
        .unwrap()
    })
}

/// The tag that closes narration before a quote: `she said, ` before `“but possible.`
fn before() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        Regex::new(&format!(
            r#"(?:\b(?P<p1>I|he|she)\s+(?:[a-z]+ly\s+)?(?:{VERBS})|\b(?:{VERBS})\s+(?P<p2>I|he|she))[^\n“”"]{{0,12}}$"#
        ))
        .unwrap()
    })
}

fn pronoun(c: regex::Captures<'_>) -> Option<Tag> {
    match c.name("p1").or_else(|| c.name("p2"))?.as_str() {
        "I" => Some(Tag::First),
        "he" => Some(Tag::Male),
        "she" => Some(Tag::Female),
        _ => None,
    }
}

/// The pronoun tag of the narration that follows a quote (`following`) and of the narration that
/// precedes it (`preceding`), the following one first: `“Rash,” she said, “but possible.` gives
/// both quotes "she".
pub(crate) fn tag(preceding: Option<&str>, following: Option<&str>) -> Option<Tag> {
    following
        .and_then(|t| after().captures(t).and_then(pronoun))
        .or_else(|| preceding.and_then(|t| before().captures(t).and_then(pronoun)))
}

/// How a span's roster name was chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum How {
    /// The model's own best name, at the threshold.
    Model,
    /// Another sentence of the same quote: the one speaker its other sentences were given.
    Quote,
}

/// What the ranker answers for one sentence, rules aside.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Answer {
    /// A roster name.
    Name(usize, How),
    /// "I said": the storyteller speaks, whoever the model names. In narration, "I" is the one
    /// telling the story (all 126 such lines of PDNC's *The Sign of the Four* are Watson's),
    /// while the model often names the one spoken to (Random, for Corwin's lines in *Nine
    /// Princes in Amber*).
    Narrator,
}

/// One dialogue run (the sentences of one quote, consecutive in one block) as `answers` reads it.
pub(crate) struct RunInput<'a> {
    pub(crate) tag: Option<Tag>,
    /// The rules left it open (they name nobody on the roster).
    pub(crate) open: bool,
    /// Per sentence, the model's softmax row (roster names, then "none"), if it kept tokens.
    pub(crate) rows: Vec<Option<&'a [f32]>>,
}

/// The best roster index of `row` (the first of equal maxima; "none of them" never wins) and its
/// probability.
fn best(row: &[f32]) -> Option<(usize, f64)> {
    let names = row.len().checked_sub(1)?;
    let mut best: Option<usize> = None;
    for k in 0..names {
        if best.is_none_or(|b| row[k] > row[b]) {
            best = Some(k);
        }
    }
    best.map(|k| (k, f64::from(row[k])))
}

/// For each run and sentence, what the ranker answers, rules aside: the model's best name at
/// `threshold`, unless the run's tag says otherwise. "I said" is the storyteller's line. "she
/// said" / "he said" drops a name whose candidate is known to be of the other gender. Then a quote
/// whose answered sentences all name one speaker gives that speaker to its other sentences. Runs
/// the rules answered get `None` throughout.
///
/// Measured against PDNC's labels (rules first, then the model at 0.977, CPU path): on *Pride and
/// Prejudice*, a held-out novel, 1,136 right and 16 wrong of 3,558 lines become 1,246 and 16; on
/// *The Sign of the Four* (told by Watson, a training novel), 409 and 1 become 557 and 1, all
/// 126 "I said" lines among them. Taking the best name of the tag's gender when the model is
/// unsure was tried and left out: on *Pride and Prejudice* it gained 19 lines and lost 19.
pub(crate) fn answers(
    runs: &[RunInput<'_>],
    genders: &[Option<crate::gender::Gender>],
    threshold: f64,
) -> Vec<Vec<Option<Answer>>> {
    use crate::gender::Gender;
    runs.iter()
        .map(|run| {
            if !run.open {
                return vec![None; run.rows.len()];
            }
            let g = match run.tag {
                Some(Tag::First) => return vec![Some(Answer::Narrator); run.rows.len()],
                Some(Tag::Male) => Some(Gender::Male),
                Some(Tag::Female) => Some(Gender::Female),
                None => None,
            };
            let other = |k: usize| {
                g.is_some_and(|g| genders.get(k).copied().flatten().is_some_and(|x| x != g))
            };
            let mut out: Vec<Option<Answer>> = run
                .rows
                .iter()
                .map(|row| {
                    best((*row)?)
                        .filter(|(k, p)| *p >= threshold && !other(*k))
                        .map(|(k, _)| Answer::Name(k, How::Model))
                })
                .collect();
            let named: std::collections::BTreeSet<usize> = out
                .iter()
                .filter_map(|c| match c {
                    Some(Answer::Name(k, _)) => Some(*k),
                    _ => None,
                })
                .collect();
            if let [k] = named.into_iter().collect::<Vec<_>>()[..] {
                for (c, row) in out.iter_mut().zip(&run.rows) {
                    if c.is_none() && row.is_some() {
                        *c = Some(Answer::Name(k, How::Quote));
                    }
                }
            }
            out
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pronoun_tag_after_the_quote() {
        assert_eq!(tag(None, Some(" she said, ")), Some(Tag::Female));
        assert_eq!(tag(None, Some(" I said.")), Some(Tag::First));
        assert_eq!(tag(None, Some(" he replied quietly.")), Some(Tag::Male));
        assert_eq!(tag(None, Some("  she  finally said,")), Some(Tag::Female));
        assert_eq!(
            tag(None, Some(" said she, returning the irony,")),
            Some(Tag::Female)
        );
        assert_eq!(
            tag(None, Some(" I said, for whatever that was worth.")),
            Some(Tag::First)
        );
        assert_eq!(tag(None, Some(" she went on, ")), Some(Tag::Female));
    }

    #[test]
    fn a_pronoun_tag_before_the_quote() {
        assert_eq!(tag(Some("I  asked, "), None), Some(Tag::First));
        assert_eq!(tag(Some("Then she said, "), None), Some(Tag::Female));
        assert_eq!(tag(Some("I sat there and smiled and said,"), None), None);
    }

    #[test]
    fn the_tag_after_the_quote_wins() {
        assert_eq!(
            tag(Some("she said, "), Some(" I replied.")),
            Some(Tag::First)
        );
    }

    #[test]
    fn only_an_adjacent_tag_counts() {
        // Too far from the quote, or not a speech verb, or a name the rules read instead.
        assert_eq!(
            tag(None, Some(" and then, after a long silence, she said")),
            None
        );
        assert_eq!(tag(None, Some(" She leaned her head to one side.")), None);
        assert_eq!(tag(None, Some(" Random said.")), None);
        assert_eq!(
            tag(
                Some("she said that it was late, and that nobody would come. "),
                None
            ),
            None
        );
        // A capitalised "She" opens a new sentence, not a tag.
        assert_eq!(tag(None, Some(" She said nothing.")), None);
    }
}

#[cfg(test)]
mod choice_tests {
    use super::*;
    use crate::gender::Gender;

    const T: f64 = 0.977;
    // Roster: 0 Corwin (male), 1 Flora (female), 2 Evelyn (female), 3 Random (male); then "none".
    fn genders() -> Vec<Option<Gender>> {
        vec![
            Some(Gender::Male),
            Some(Gender::Female),
            Some(Gender::Female),
            Some(Gender::Male),
        ]
    }
    fn row(p: [f32; 5]) -> Vec<f32> {
        p.to_vec()
    }
    fn names(out: &[Vec<Option<Answer>>]) -> Vec<Vec<Option<usize>>> {
        out.iter()
            .map(|r| {
                r.iter()
                    .map(|c| match c {
                        Some(Answer::Name(k, _)) => Some(*k),
                        _ => None,
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn she_said_never_picks_among_the_women_when_the_model_is_unsure() {
        // On Pride and Prejudice, the best woman of an unsure row was wrong as often as right.
        let r = row([0.40, 0.594, 0.002, 0.0, 0.004]);
        let runs = [RunInput {
            tag: Some(Tag::Female),
            open: true,
            rows: vec![Some(&r)],
        }];
        assert_eq!(answers(&runs, &genders(), T)[0][0], None);
    }

    #[test]
    fn a_tag_of_the_same_gender_keeps_a_confident_answer() {
        let r = row([0.004, 0.99, 0.003, 0.0, 0.003]);
        let runs = [RunInput {
            tag: Some(Tag::Female),
            open: true,
            rows: vec![Some(&r)],
        }];
        assert_eq!(
            answers(&runs, &genders(), T)[0][0],
            Some(Answer::Name(1, How::Model))
        );
    }

    #[test]
    fn a_tag_vetoes_a_confident_answer_of_the_other_gender() {
        let r = row([0.99, 0.004, 0.003, 0.0, 0.003]);
        let runs = [RunInput {
            tag: Some(Tag::Female),
            open: true,
            rows: vec![Some(&r)],
        }];
        assert_eq!(answers(&runs, &genders(), T)[0][0], None);
    }

    #[test]
    fn a_vetoed_sentence_does_not_take_the_quotes_speaker() {
        // "he said" after a quote whose first sentence the model gives to Flora: the veto leaves
        // nothing to spread.
        let flora = row([0.004, 0.99, 0.003, 0.0, 0.003]);
        let unsure = row([0.30, 0.30, 0.2, 0.1, 0.1]);
        let runs = [RunInput {
            tag: Some(Tag::Male),
            open: true,
            rows: vec![Some(&flora), Some(&unsure)],
        }];
        assert_eq!(
            names(&answers(&runs, &genders(), T)),
            vec![vec![None, None]]
        );
    }

    #[test]
    fn without_a_tag_nothing_changes() {
        let sure = row([0.99, 0.004, 0.003, 0.0, 0.003]);
        let unsure = row([0.40, 0.594, 0.002, 0.0, 0.004]);
        let runs = [RunInput {
            tag: None,
            open: true,
            rows: vec![Some(&sure), Some(&unsure)],
        }];
        let out = answers(&runs, &genders(), T);
        assert_eq!(out[0][0], Some(Answer::Name(0, How::Model)));
        // One quote: its other sentence takes the same speaker.
        assert_eq!(out[0][1], Some(Answer::Name(0, How::Quote)));
    }

    #[test]
    fn a_quote_keeps_one_speaker_only_when_its_sentences_agree() {
        let corwin = row([0.99, 0.004, 0.003, 0.0, 0.003]);
        let flora = row([0.004, 0.99, 0.003, 0.0, 0.003]);
        let unsure = row([0.30, 0.30, 0.2, 0.1, 0.1]);
        let runs = [RunInput {
            tag: None,
            open: true,
            rows: vec![Some(&corwin), Some(&unsure), Some(&flora)],
        }];
        assert_eq!(
            names(&answers(&runs, &genders(), T)),
            vec![vec![Some(0), None, Some(1)]]
        );
    }

    #[test]
    fn i_said_is_the_storytellers_line_whatever_the_model_says() {
        // The model is sure it is Random, the one spoken to (Amber, chapter 4): the tag decides.
        let random = row([0.02, 0.0, 0.0, 0.98, 0.0]);
        let runs = [RunInput {
            tag: Some(Tag::First),
            open: true,
            rows: vec![Some(&random), None],
        }];
        assert_eq!(
            answers(&runs, &genders(), T),
            vec![vec![Some(Answer::Narrator); 2]]
        );
    }

    #[test]
    fn a_run_the_rules_answered_is_left_to_the_rules() {
        let flora = row([0.004, 0.99, 0.003, 0.0, 0.003]);
        let runs = [
            RunInput {
                tag: Some(Tag::Female),
                open: false,
                rows: vec![Some(&flora)],
            },
            RunInput {
                tag: Some(Tag::First),
                open: false,
                rows: vec![Some(&flora)],
            },
        ];
        assert_eq!(answers(&runs, &genders(), T), vec![vec![None], vec![None]]);
    }

    #[test]
    fn an_unknown_gender_is_never_vetoed() {
        let r = row([0.99, 0.004, 0.003, 0.0, 0.003]);
        let runs = [RunInput {
            tag: Some(Tag::Female),
            open: true,
            rows: vec![Some(&r)],
        }];
        assert_eq!(
            answers(&runs, &[None, None, None, None], T)[0][0],
            Some(Answer::Name(0, How::Model))
        );
    }
}
