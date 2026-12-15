//! Titled names as their own people (owner, 2026-11-19: "Yes, keep apart").
//!
//! Cast's name rule stops at an abbreviated title's period: "Mr. Bennet" is mentioned as a bare
//! "Mr" and a separate "Bennet", and reconcile puts every "Bennet" of a chapter, Mr., Mrs. or
//! neither, into one candidate. Under this profile, `cast.mentions` joins a bare "Mr", "Mrs",
//! "Ms" or "Dr" mention, its period and the spaces after it to the name mention that follows, so
//! reconcile keeps "Mr. Bennet", "Mrs. Bennet" and a bare "Bennet" apart.
//!
//! The ranker itself reads Cast's default mentions, as v3 was trained: `strip` splits each joined
//! mention back into the two it came from, with the same ranges, texts, ids (they hash the book,
//! block and range) and order. That is exact because Cast's default name mentions never begin
//! with these four titles and their period (checked on the 99,837 name mentions of the 21
//! training and evaluation books), so every such mention of this profile is a joined one.

use crate::{Mention, Mentions, Range};

const ABBREVIATED: [&str; 4] = ["Mr", "Mrs", "Ms", "Dr"];

fn mention_id(reading_sha: &str, block: &str, start: usize, end: usize) -> String {
    crate::rules::id(
        "mention",
        &[reading_sha, block, &start.to_string(), &end.to_string()],
    )
}

/// The bare-title mention `t` that `m` joins: same block, an abbreviated title, then its period
/// and only spaces up to `m`.
fn joins(t: &Mention, m: &Mention, text: &str) -> bool {
    t.kind == "name"
        && t.block_id == m.block_id
        && ABBREVIATED.contains(&t.text.as_str())
        && t.range.end < m.range.start
        && text.get(t.range.end..m.range.start).is_some_and(|gap| {
            gap.starts_with('.') && gap.len() > 1 && gap[1..].chars().all(char::is_whitespace)
        })
}

/// `cast.mentions` under this profile: each name mention right after a bare abbreviated title
/// mention takes it in ("Mr" + ". " + "Bennet" -> "Mr. Bennet"); the title mention goes. Only
/// inside one segmentation span (`one_span(block, start, end)`), as every mention must be: the
/// segmenter sometimes ends a span at the title's period, and those pairs stay apart.
pub(crate) fn extend(
    reading_sha: &str,
    block_text: impl Fn(&str) -> Option<String>,
    one_span: impl Fn(&str, usize, usize) -> bool,
    mentions: Vec<Mention>,
) -> Vec<Mention> {
    let mut drop = vec![false; mentions.len()];
    let mut joined: Vec<Option<usize>> = vec![None; mentions.len()];
    // Group mention indices by block in O(M) instead of scanning all mentions per mention (O(M^2)).
    let mut by_block: std::collections::HashMap<&str, Vec<usize>> =
        std::collections::HashMap::new();
    for (idx, m) in mentions.iter().enumerate() {
        by_block.entry(m.block_id.as_str()).or_default().push(idx);
    }
    for indices in by_block.values_mut() {
        indices.sort_by_key(|&i| (mentions[i].range.end, mentions[i].range.start));
    }
    for (j, m) in mentions.iter().enumerate() {
        if m.kind != "name" || ABBREVIATED.contains(&m.text.as_str()) {
            continue;
        }
        let Some(text) = block_text(&m.block_id) else {
            continue;
        };
        // Find the closest preceding mention in this block via binary search: O(log M_block).
        let Some(indices) = by_block.get(m.block_id.as_str()) else {
            continue;
        };
        let pos = indices.partition_point(|&i| mentions[i].range.end <= m.range.start);
        if let Some(prev_idx) = pos.checked_sub(1).map(|k| indices[k]) {
            let t = &mentions[prev_idx];
            if !drop[prev_idx]
                && joins(t, m, &text)
                && one_span(&m.block_id, t.range.start, m.range.end)
            {
                drop[prev_idx] = true;
                joined[j] = Some(prev_idx);
            }
        }
    }
    let mut out = Vec::with_capacity(mentions.len());
    let titles: Vec<Range> = mentions.iter().map(|m| m.range.clone()).collect();
    for (j, mut m) in mentions.into_iter().enumerate() {
        if drop[j] {
            continue;
        }
        if let Some(i) = joined[j] {
            if let Some(text) = block_text(&m.block_id) {
                m.range.start = titles[i].start;
                m.text = text[m.range.start..m.range.end].to_string();
                m.mention_id = mention_id(reading_sha, &m.block_id, m.range.start, m.range.end);
            }
        }
        out.push(m);
    }
    out
}

/// A joined mention's title and the bytes from the title to the name ("Mrs.  Bennet" -> "Mrs", 6).
fn split(text: &str) -> Option<(&'static str, usize)> {
    for t in ABBREVIATED {
        if let Some(rest) = text.strip_prefix(t).and_then(|r| r.strip_prefix('.')) {
            let name = rest.trim_start();
            if name.len() < rest.len() && !name.is_empty() {
                return Some((t, text.len() - name.len()));
            }
        }
    }
    None
}

/// Cast's default mention set, from one made under this profile. Descriptions ("a nurse") are
/// this profile's too and go: the default set has none.
pub(crate) fn strip(set: &Mentions) -> Mentions {
    let sha = &set.chapter_slice.sha256;
    let mut out = set.clone();
    out.mentions = Vec::with_capacity(set.mentions.len());
    for m in &set.mentions {
        match (m.kind == "name").then(|| split(&m.text)).flatten() {
            Some((title, cut)) => {
                let t_end = m.range.start + title.len();
                out.mentions.push(Mention {
                    mention_id: mention_id(sha, &m.block_id, m.range.start, t_end),
                    block_id: m.block_id.clone(),
                    range: Range {
                        start: m.range.start,
                        end: t_end,
                    },
                    text: title.to_string(),
                    kind: "name".into(),
                });
                let start = m.range.start + cut;
                out.mentions.push(Mention {
                    mention_id: mention_id(sha, &m.block_id, start, m.range.end),
                    block_id: m.block_id.clone(),
                    range: Range {
                        start,
                        end: m.range.end,
                    },
                    text: m.text[cut..].to_string(),
                    kind: "name".into(),
                });
            }
            None if m.kind == "description" => {}
            None => out.mentions.push(m.clone()),
        }
    }
    out
}

/// A name mention of this profile that overlaps `[start, end)` of `block` and, without its
/// title, reads one of `labels` (case aside): "Mrs. Welland" for a rule's "Welland murmured".
pub(crate) fn names<'m>(
    set: &'m Mentions,
    block: &str,
    start: usize,
    end: usize,
    labels: &[String],
) -> Option<&'m Mention> {
    set.mentions.iter().find(|m| {
        let bare = split(&m.text).map_or(m.text.as_str(), |(_, cut)| &m.text[cut..]);
        m.kind == "name"
            && m.block_id == block
            && m.range.start < end
            && start < m.range.end
            && labels
                .iter()
                .any(|l| l.to_lowercase() == bare.to_lowercase())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mention(text: &str, block: &str, s: usize, e: usize) -> Mention {
        Mention {
            mention_id: mention_id("book", block, s, e),
            block_id: block.into(),
            range: Range { start: s, end: e },
            text: text[s..e].to_string(),
            kind: "name".into(),
        }
    }

    #[test]
    fn titles_join_and_split_back_exactly() {
        let text = "“My dear Mr.  Bennet,” said Mrs. Bennet to Dr Watson and Bennet.";
        let at = |s: &str, from: usize| text[from..].find(s).unwrap() + from;
        let mr = at("Mr", 0);
        let b1 = at("Bennet", 0);
        let mrs = at("Mrs", 0);
        let b2 = at("Bennet", mrs);
        let dr = at("Dr", 0);
        let w = at("Watson", 0);
        let b3 = text.rfind("Bennet").unwrap();
        let default = vec![
            mention(text, "b", mr, mr + 2),
            mention(text, "b", b1, b1 + 6),
            mention(text, "b", mrs, mrs + 3),
            mention(text, "b", b2, b2 + 6),
            mention(text, "b", dr, dr + 2),
            mention(text, "b", w, w + 6),
            mention(text, "b", b3, b3 + 6),
        ];
        let joined = extend(
            "book",
            |_| Some(text.to_string()),
            |_, _, _| true,
            default.clone(),
        );
        // A span boundary between title and name keeps them apart.
        let apart = extend(
            "book",
            |_| Some(text.to_string()),
            |_, s, _| s != mr,
            default.clone(),
        );
        assert_eq!(apart.iter().filter(|m| m.text == "Mr").count(), 1);
        let texts: Vec<_> = joined.iter().map(|m| m.text.as_str()).collect();
        // "Dr Watson" has no period: Cast's own rule already keeps such titles, nothing is joined.
        assert_eq!(
            texts,
            ["Mr.  Bennet", "Mrs. Bennet", "Dr", "Watson", "Bennet"]
        );
        let set = Mentions {
            schema_id: "whisperbook.mentions".into(),
            schema_version: 2,
            chapter_slice: crate::ArtifactRef {
                schema_id: "whisperbook.chapter_slice".into(),
                schema_version: 2,
                sha256: "book".into(),
                media_type: "application/json".into(),
                byte_length: 1,
            },
            segmentation: crate::ArtifactRef {
                schema_id: "whisperbook.segmentation".into(),
                schema_version: 2,
                sha256: "seg".into(),
                media_type: "application/json".into(),
                byte_length: 1,
            },
            chapter_id: "c".into(),
            mentions: joined,
        };
        let back = strip(&set).mentions;
        let key = |m: &Mention| {
            (
                m.mention_id.clone(),
                m.text.clone(),
                m.range.start,
                m.range.end,
            )
        };
        assert_eq!(
            back.iter().map(key).collect::<Vec<_>>(),
            default.iter().map(key).collect::<Vec<_>>()
        );
    }
}
