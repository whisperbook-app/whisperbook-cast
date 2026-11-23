//! Frozen 1.0.1 attribution oracle: preserve exact decisions while removing repeated work.
use super::*;
fn legacy_attribute(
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

fn legacy_segment(book: &ReadingBook, chapter_id: &str) -> Result<Vec<Span>, Error> {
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
        sentences.extend(legacy_split_sentences(block, &span));
    }
    Ok(sentences)
}
fn legacy_split_sentences(block: &Block, span: &Span) -> Vec<Span> {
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

fn reference() -> ArtifactRef {
    ArtifactRef {
        schema_id: "whisperbook.reading_book".into(),
        schema_version: 1,
        sha256: "a".repeat(64),
        media_type: "application/json".into(),
        byte_length: 1,
    }
}
fn manual_fixture(parts: Vec<Vec<(String, &str)>>) -> (ReadingBook, Segmentation) {
    let mut blocks = vec![];
    let mut spans = vec![];
    for (i, parts) in parts.into_iter().enumerate() {
        let block_id = format!("b{i}");
        let mut text = String::new();
        for (j, (part, kind)) in parts.into_iter().enumerate() {
            let start = text.len();
            text.push_str(&part);
            spans.push(Span {
                span_id: format!("s{i}-{j}"),
                block_id: block_id.clone(),
                range: Range {
                    start,
                    end: text.len(),
                },
                kind: kind.into(),
            });
        }
        blocks.push(Block {
            block_id,
            text,
            role: "narration".into(),
            source_ranges: vec![],
        });
    }
    let book = ReadingBook {
        schema_id: "whisperbook.reading_book".into(),
        schema_version: 1,
        raw_book: reference(),
        source_map: vec![],
        language: "fr".into(),
        chapters: vec![Chapter {
            chapter_id: "ch".into(),
            title: "Synthetic".into(),
            block_ids: blocks.iter().map(|b| b.block_id.clone()).collect(),
        }],
        blocks,
        coverage: json!({"status":"partial"}),
    };
    let seg = Segmentation {
        schema_id: "whisperbook.segmentation".into(),
        schema_version: 1,
        reading_book: reference(),
        chapter_id: "ch".into(),
        spans,
    };
    (book, seg)
}
fn candidates() -> Candidates {
    Candidates {
        schema_id: "whisperbook.cast_candidates".into(),
        schema_version: 1,
        mention_sets: vec![],
        base_cast: None,
        candidates: vec![
            Candidate {
                candidate_id: "z-alice".into(),
                labels: vec!["Alice".into(), "ALICE".into(), "alice".into()],
                evidence: vec![],
                gender: None,
            },
            Candidate {
                candidate_id: "a-alice".into(),
                labels: vec!["Alice".into()],
                evidence: vec![],
                gender: None,
            },
            Candidate {
                candidate_id: "elodie".into(),
                labels: vec!["ÉLODIE".into(), "E\u{301}LODIE".into()],
                evidence: vec![],
                gender: None,
            },
            Candidate {
                candidate_id: "ipek".into(),
                labels: vec!["i\u{307}pek".into()],
                evidence: vec![],
                gender: None,
            },
            Candidate {
                candidate_id: "bob".into(),
                labels: vec!["Bob".into()],
                evidence: vec![],
                gender: None,
            },
            Candidate {
                candidate_id: "alias".into(),
                labels: vec!["Alice".into(), "Élodie".into(), "Bob".into()],
                evidence: vec![],
                gender: None,
            },
        ],
        storyteller_gender: None,
    }
}

#[test]
fn attribution_matches_frozen_decisions_order_evidence_and_ambiguity() {
    for run in [1, 2, 5, 17, 64] {
        for distance in [0, 12, 13] {
            let mut first = vec![(format!("Alice said{}", " ".repeat(distance)), "narration")];
            first.extend((0..run).map(|_| ("« Hé ! » ".into(), "dialogue")));
            first.push((" répondit Élodie. ".into(), "narration"));
            first.push(("« Encore ? »".into(), "dialogue"));
            let second = vec![("« Sans attribution. »".into(), "dialogue")];
            let third = vec![
                ("İpek said, ".into(), "narration"),
                ("“Bonjour.” ".into(), "dialogue"),
                (" Bob said, ".into(), "narration"),
                ("“Salut.”".into(), "dialogue"),
            ];
            let (book, seg) = manual_fixture(vec![first, second, third]);
            validate_book(&book).unwrap();
            validate_segmentation(&book, &seg, &reference()).unwrap();
            for count in [0, 1, 2, 6] {
                let mut cast = candidates();
                cast.candidates.truncate(count);
                let expected = legacy_attribute(&book, &seg, &cast).unwrap();
                let actual = attribute(&book, &seg, &cast).unwrap();
                assert_eq!(
                    serde_jcs::to_vec(&actual).unwrap(),
                    serde_jcs::to_vec(&expected).unwrap(),
                    "run={run}, distance={distance}, candidates={count}"
                );
            }
        }
    }
}

#[test]
fn segmentation_matches_frozen_unicode_offsets_abbreviations_and_block_order() {
    let texts = [
        "Élodie dit : « Bonjour, dit Élodie, déjà là ? » Puis elle partit.",
        "Alice said, “One. Two! Three?” Bob replied, \"Four.\"",
        "— Salut, dit Élodie.\n— À demain !\n— Oui…",
        "Dr. Smith saw 3.14. Mr. Dupont répondit : « D'accord. »",
        "« Bonjour ! »\u{2003}“Nouvelle phrase ?” ‘Oui.’",
        "She said, “I heard « go » yesterday.”\nHe didn't answer.",
        "No closing quotation: \"Still narration. Next sentence.",
    ];
    let (mut book, _) = manual_fixture(
        texts
            .iter()
            .map(|text| vec![(text.to_string(), "narration")])
            .collect(),
    );
    for role in ["narration", "heading", "note", "furniture"] {
        for block in &mut book.blocks {
            block.role = role.into();
        }
        let expected = legacy_segment(&book, "ch").unwrap();
        let actual = segment(&book, "ch").unwrap();
        assert_eq!(
            serde_jcs::to_vec(&actual).unwrap(),
            serde_jcs::to_vec(&expected).unwrap(),
            "role={role}"
        );
    }
}

#[test]
fn long_dialogue_run_preserves_every_span_and_boundary_evidence() {
    let run = 32768;
    let mut parts = vec![("Alice said, ".into(), "narration")];
    parts.extend((0..run).map(|_| ("“Hi.” ".into(), "dialogue")));
    let (book, seg) = manual_fixture(vec![parts]);
    let mut cast = candidates();
    cast.candidates.truncate(1);
    let actual = RuleEngine.attribute(&book, &seg, &cast).unwrap();
    assert_eq!(actual.len(), seg.spans.len());
    for (span, decision) in seg.spans.iter().zip(actual.iter()).skip(1) {
        assert_eq!(decision.span_id, span.span_id);
        assert_eq!(decision.candidate_id.as_deref(), Some("z-alice"));
        assert_eq!(decision.evidence.len(), 1);
        assert_eq!(decision.evidence[0].range, Range { start: 0, end: 10 });
    }
}
