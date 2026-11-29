//! Speech tags the rules cannot read: those whose subject is a pronoun (`“Rash,” she said`, `I
//! said, “Sit down,”`) or a description (`“Lie still,” said the nurse`).
//!
//! The rules name a speaker only from a name in an adjacent reporting clause ("Flora said"). A
//! pronoun names nobody, but it still says something the ranker can use: "she" and "he" give the
//! speaker's gender, and "I" says the speaker is the one telling the story. A description names
//! the chapter's description candidate of the same key (`crate::descriptions`). A tag counts only
//! when it is adjacent to the quote, as the rules count names: it starts within 12 bytes after the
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

/// The description tag that opens narration following a quote: `, said the nurse.`, `the old
/// woman cried`, `the nurse said softly`.
fn description_after() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        let d = crate::descriptions::phrase();
        Regex::new(&format!(
            r"^[\s,;:—–-]{{0,12}}(?:(?P<d1>{d})\s+(?:[a-z]+ly\s+)?(?:{VERBS})\b|(?:{VERBS})\s+(?P<d2>{d}))"
        ))
        .unwrap()
    })
}

/// The description tag that closes narration before a quote: `The old woman cried: `, and, as
/// the whole narration between two quotes only, `said the nurse, ` (in "She asked the nurse, “…”"
/// the nurse is the one spoken to).
fn description_before() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        let d = crate::descriptions::phrase();
        Regex::new(&format!(
            r#"(?:(?P<d1>{d})\s+(?:[a-z]+ly\s+)?(?:{VERBS})|^[\s,;:—–-]{{0,12}}(?:{VERBS})\s+(?P<d2>{d}))[^\n“”"]{{0,12}}$"#
        ))
        .unwrap()
    })
}

/// Where the subject of the description tag next to a quote is: in the following narration
/// (`true`) or the preceding one, and its byte range there. A possessive ("said the doctor's
/// wife") names someone else, a capitalised word after the determiner ("said the Invisible Man")
/// makes it a name (`descriptions::capitalised`), and after the quote, a capitalised "The nurse
/// said nothing." opens a new sentence, as "She" does. The following narration first, as for [`tag`], and the preceding
/// one only when the following one holds no speech tag at all: in `“A,” said the nurse. “B,” he
/// said.` B is his, and a tag that names someone else ("said the doctor's wife") still is B's own.
fn description_phrase<'a>(
    preceding: Option<&'a str>,
    following: Option<&'a str>,
) -> Option<(bool, &'a str, std::ops::Range<usize>)> {
    let subject = |text: &str, c: regex::Captures<'_>, after: bool| {
        let d = c.name("d1").or_else(|| c.name("d2"))?;
        let possessive = text[d.end()..].starts_with(['\'', '’']);
        let new_sentence = after && d.as_str().starts_with(char::is_uppercase);
        let name = crate::descriptions::capitalised(d.as_str());
        (!possessive && !new_sentence && !name).then(|| d.range())
    };
    if let Some(t) = following {
        if let Some(c) = description_after().captures(t) {
            return Some((true, t, subject(t, c, true)?));
        }
        if after().is_match(t) {
            return None;
        }
    }
    let t = preceding?;
    let c = description_before().captures(t)?;
    Some((false, t, subject(t, c, false)?))
}

/// The key (`descriptions::key`) of the description tag next to a quote: `“Hush,” said the
/// nurse` gives "nurse". Adjacent as a pronoun tag is, with the same verbs.
pub(crate) fn description_tag(preceding: Option<&str>, following: Option<&str>) -> Option<String> {
    let (_, text, r) = description_phrase(preceding, following)?;
    crate::descriptions::key(&text[r])
}

/// Where the key words of that tag's description are ("nurse" in `said the nurse`): in the
/// following narration (`true`) or the preceding one, and their byte range there.
pub(crate) fn description_subject(
    preceding: Option<&str>,
    following: Option<&str>,
) -> Option<(bool, std::ops::Range<usize>)> {
    let (after, text, r) = description_phrase(preceding, following)?;
    let (key, _) = crate::descriptions::find(&text[r.clone()], &[])
        .into_iter()
        .next()?;
    Some((after, r.start + key.start..r.start + key.end))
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
    /// The run's description tag ("said the nurse"): the chapter's description candidate it
    /// names, by the caller's index (`RunInput::description`).
    Description(usize),
}

/// One dialogue run (the sentences of one quote, consecutive in one block) as `answers` reads it.
pub(crate) struct RunInput<'a> {
    pub(crate) tag: Option<Tag>,
    /// The caller's index of the description candidate its description tag names, if any.
    pub(crate) description: Option<usize>,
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
/// whose answered sentences all name one speaker gives that speaker to its other sentences. Then,
/// in a quote the model named no one in, the run's description tag, if it names a candidate,
/// takes every sentence, whether the model scored it or not. Runs the rules answered get `None`
/// throughout.
///
/// Measured against PDNC's labels (rules first, then the model at 0.977, CPU path; the table is in
/// docs/journal.md): on four third-person novels, 291 lines gained and 20 lost (all by the quote
/// rule); on the two first-person ones, every "I said" line (250) is the storyteller's. Taking the best name of the tag's gender when the model is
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
            // One quote, one speaker: a quote the model gave a name keeps it, even where the
            // spread could not reach (a sentence without tokens).
            let named = out.iter().any(|c| matches!(c, Some(Answer::Name(..))));
            if let (Some(d), false) = (run.description, named) {
                for c in out.iter_mut().filter(|c| c.is_none()) {
                    *c = Some(Answer::Description(d));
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
mod description_tests {
    use super::*;

    #[test]
    fn description_tag_after() {
        assert_eq!(
            description_tag(None, Some(", said the nurse.")),
            Some("nurse".into())
        );
    }

    #[test]
    fn description_tag_before() {
        assert_eq!(
            description_tag(Some("The old woman cried: "), None),
            Some("old woman".into())
        );
    }

    #[test]
    fn description_tag_adverb() {
        assert_eq!(
            description_tag(None, Some(", the nurse said softly")),
            Some("nurse".into())
        );
    }

    #[test]
    fn description_tag_far() {
        // 20 bytes between the quote and the tag, or between the tag and the quote.
        assert_eq!(
            description_tag(None, Some(", after some delay, said the nurse.")),
            None
        );
        assert_eq!(
            description_tag(Some("The nurse said that it was later: "), None),
            None
        );
    }

    #[test]
    fn the_quotes_own_tag_wins_over_a_preceding_description() {
        // “A,” said the nurse. “B,” he said. — B is his.
        assert_eq!(
            description_tag(Some(" said the nurse. "), Some(" he said.")),
            None
        );
        // A following tag rejected as a possessive still is the quote's own tag.
        assert_eq!(
            description_tag(Some(" said the nurse. "), Some(" said the doctor’s wife.")),
            None
        );
        assert_eq!(
            description_subject(Some(" said the nurse. "), Some(" he said.")),
            None
        );
        // With no tag after the quote, the preceding one still counts.
        assert_eq!(
            description_tag(Some(" said the nurse. "), Some(" It was late.")),
            Some("nurse".into())
        );
    }

    #[test]
    fn a_description_tag_names_the_speaker_only() {
        // Between two quotes, "said the nurse, " closes the narration before the second.
        assert_eq!(
            description_tag(Some(" said the nurse, "), None),
            Some("nurse".into())
        );
        // The one spoken to, and someone the description only belongs to.
        assert_eq!(description_tag(Some("She asked the nurse, "), None), None);
        assert_eq!(
            description_tag(None, Some(" said the doctor’s wife.")),
            None
        );
        // A pronoun tag is not a description tag.
        assert_eq!(description_tag(None, Some(" she told the nurse.")), None);
        // A capitalised "The" after the quote opens a new sentence.
        assert_eq!(
            description_tag(None, Some(" The nurse said nothing.")),
            None
        );
        assert_eq!(
            description_tag(Some("He waited. The nurse said: "), None),
            Some("nurse".into())
        );
        assert_eq!(
            description_subject(None, Some(", said the old  woman.")),
            Some((true, 11..21))
        );
    }

    #[test]
    fn a_capitalised_phrase_is_never_a_description_tag() {
        // "the Invisible Man" and "the Doctor" are names, not descriptions.
        assert_eq!(
            description_tag(None, Some(", said the Invisible Man.")),
            None
        );
        assert_eq!(description_tag(None, Some(", said the Doctor.")), None);
        assert_eq!(description_tag(Some("The Doctor said: "), None), None);
        assert_eq!(
            description_subject(None, Some(", said the Invisible Man.")),
            None
        );
        // A capitalised determiner alone still counts.
        assert_eq!(
            description_tag(None, Some(", said the nurse.")),
            Some("nurse".into())
        );
        assert_eq!(
            description_tag(Some("The nurse said: "), None),
            Some("nurse".into())
        );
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
            description: None,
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
            description: None,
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
            description: None,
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
            description: None,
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
            description: None,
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
            description: None,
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
            description: None,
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
                description: None,
                tag: Some(Tag::Female),
                open: false,
                rows: vec![Some(&flora)],
            },
            RunInput {
                description: None,
                tag: Some(Tag::First),
                open: false,
                rows: vec![Some(&flora)],
            },
        ];
        assert_eq!(answers(&runs, &genders(), T), vec![vec![None], vec![None]]);
    }

    #[test]
    fn a_description_answers_only_what_the_rules_i_said_and_the_model_leave_open() {
        let sure = row([0.004, 0.99, 0.003, 0.0, 0.003]);
        let unsure = row([0.30, 0.30, 0.2, 0.1, 0.1]);
        fn run(tag: Option<Tag>, open: bool, rows: Vec<Option<&[f32]>>) -> RunInput<'_> {
            RunInput {
                tag,
                description: Some(7),
                open,
                rows,
            }
        }
        let out = answers(
            &[
                run(None, false, vec![Some(&unsure)]),
                run(Some(Tag::First), true, vec![Some(&unsure)]),
                run(None, true, vec![Some(&sure), Some(&unsure)]),
                run(None, true, vec![Some(&unsure), None]),
                // "he said" drops Flora; the tag that names the person is not vetoed.
                run(Some(Tag::Male), true, vec![Some(&sure)]),
            ],
            &genders(),
            T,
        );
        assert_eq!(
            out,
            vec![
                vec![None],
                vec![Some(Answer::Narrator)],
                vec![
                    Some(Answer::Name(1, How::Model)),
                    Some(Answer::Name(1, How::Quote))
                ],
                vec![Some(Answer::Description(7)); 2],
                vec![Some(Answer::Description(7))],
            ]
        );
    }

    #[test]
    fn a_description_never_splits_a_quote_the_model_gave_a_name() {
        // The second sentence kept no tokens, so the quote spread cannot reach it.
        let sure = row([0.004, 0.99, 0.003, 0.0, 0.003]);
        let runs = [RunInput {
            tag: None,
            description: Some(7),
            open: true,
            rows: vec![Some(&sure), None],
        }];
        assert_eq!(
            answers(&runs, &genders(), T),
            vec![vec![Some(Answer::Name(1, How::Model)), None]]
        );
    }

    #[test]
    fn an_unknown_gender_is_never_vetoed() {
        let r = row([0.99, 0.004, 0.003, 0.0, 0.003]);
        let runs = [RunInput {
            description: None,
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
