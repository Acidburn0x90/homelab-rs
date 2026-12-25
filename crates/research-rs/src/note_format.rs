use std::collections::HashSet;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use homelab_core::{QualityVerdict, escape_yaml_str};

use crate::repair::{extract_first_sentence_boundary_safe, truncate_summary_boundary_safe};
use crate::{NoveltyReport, normalize_wikilink_target, truncate_chars};

pub(super) fn slugify(s: &str, max_len: usize) -> String {
    let mut out = String::new();
    let mut prev_dash = true;
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash {
            out.push('-');
            prev_dash = true;
        }
        if out.len() >= max_len {
            break;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() {
        "topic".to_string()
    } else {
        out
    }
}

pub(super) fn hash_8hex(s: &str) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    // Mix upper and lower bits down to 32 bits.
    let mixed = (h ^ (h >> 32)) as u32;
    format!("{mixed:08x}")
}

pub(super) fn current_utc_ymd() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let days = secs.div_euclid(86_400);
    // Howard Hinnant's civil_from_days algorithm.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}")
}

pub(super) fn fallback_sections(topic: &str, count: usize) -> Vec<String> {
    let short_topic: String = topic
        .split_whitespace()
        .take(8)
        .collect::<Vec<_>>()
        .join(" ");
    let prefix = if short_topic.is_empty() {
        "Topic"
    } else {
        short_topic.as_str()
    };
    let suffixes = [
        "architecture and mechanics",
        "empirical benchmarks and trade-offs",
        "configuration and failure modes",
        "implementation patterns and case studies",
        "security, reliability, and operational risks",
        "hardware and cost considerations",
        "evaluation methodology and metrics",
        "future directions and ecosystem trends",
    ];
    suffixes
        .iter()
        .take(count.clamp(1, suffixes.len()))
        .map(|s| format!("{prefix}: {s}"))
        .collect()
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(super) struct GraphEdges {
    pub(super) cites: Vec<String>,
    pub(super) supports: Vec<String>,
    pub(super) contradicts: Vec<String>,
    pub(super) applies_to: Vec<String>,
}

pub(super) fn push_unique_str(vec: &mut Vec<String>, item: String) {
    if !vec.iter().any(|existing| existing == &item) {
        vec.push(item);
    }
}

pub(super) fn format_yaml_str_array(items: &[String]) -> String {
    if items.is_empty() {
        return "[]".to_string();
    }
    let inner = items
        .iter()
        .map(|s| format!("\"{}\"", escape_yaml_str(s)))
        .collect::<Vec<_>>()
        .join(", ");
    format!("[{inner}]")
}

pub(super) fn extract_markdown_subsection(markdown: &str, heading: &str) -> String {
    let target = heading.trim().to_ascii_lowercase();
    let mut in_section = false;
    let mut out = String::new();
    for line in markdown.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('#') {
            if in_section {
                break;
            }
            if trimmed.to_ascii_lowercase() == target {
                in_section = true;
            }
            continue;
        }
        if in_section {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

pub(super) fn extract_graph_edges(
    atlas_dir: &Path,
    _domain: &str,
    topic: &str,
    novelty: Option<&NoveltyReport>,
) -> GraphEdges {
    let mut edges = GraphEdges::default();

    if let Some(nov) = novelty {
        let contradictions_sec =
            extract_markdown_subsection(&nov.markdown, "### Contradictions or Updates");
        for raw in &nov.compared_notes {
            let base = raw.split('|').next().unwrap_or(raw);
            let target = normalize_wikilink_target(base);
            if target.is_empty() {
                continue;
            }
            if !atlas_dir.join(format!("{target}.md")).is_file() {
                continue;
            }
            let wikilink = format!("[[{target}]]");
            push_unique_str(&mut edges.cites, wikilink.clone());

            let needle_exact = format!("[[{target}]]");
            let needle_alias = format!("[[{target}|");
            let needle_md = format!("[[{target}.md");
            let is_mentioned_in = |text: &str| {
                text.contains(&needle_exact)
                    || text.contains(&needle_alias)
                    || text.contains(&needle_md)
            };
            if is_mentioned_in(&contradictions_sec) {
                push_unique_str(&mut edges.contradicts, wikilink);
            } else if is_mentioned_in(&nov.markdown) {
                push_unique_str(&mut edges.supports, wikilink);
            }
        }
    }

    let tl = topic.to_ascii_lowercase();
    if ["r740", "homelab", "openzfs", "tailscale", "portal"]
        .iter()
        .any(|kw| tl.contains(kw))
        && atlas_dir.join("30-projects/homeserver/_index.md").is_file()
    {
        push_unique_str(
            &mut edges.applies_to,
            "[[30-projects/homeserver/_index|homeserver]]".to_string(),
        );
    }
    if ["homelab-rs", "research-rs", "atlas-rs"]
        .iter()
        .any(|kw| tl.contains(kw))
        && atlas_dir.join("30-projects/homelab-rs/_index.md").is_file()
    {
        push_unique_str(
            &mut edges.applies_to,
            "[[30-projects/homelab-rs/_index|homelab-rs]]".to_string(),
        );
    }

    edges
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_l3_note(
    id: &str,
    title: &str,
    domain: &str,
    parent_link: &str,
    summary: &str,
    updated: &str,
    quality: &QualityVerdict,
    edges: &GraphEdges,
    body: &str,
) -> String {
    let short_sum = truncate_summary_boundary_safe(summary, 180);
    format!(
        "---\n\
id: \"{}\"\n\
title: \"{}\"\n\
layer: L3\n\
domain: \"{}\"\n\
summary: \"{}\"\n\
status: {}\n\
private: false\n\
updated: \"{}\"\n\
parents: [\"{}\"]\n\
cites: {}\n\
supports: {}\n\
contradicts: {}\n\
applies_to: {}\n\
confidence: {:.3}\n\
---\n\
{body}\n",
        escape_yaml_str(id),
        escape_yaml_str(title),
        escape_yaml_str(domain),
        escape_yaml_str(&short_sum),
        quality.status,
        escape_yaml_str(updated),
        escape_yaml_str(parent_link),
        format_yaml_str_array(&edges.cites),
        format_yaml_str_array(&edges.supports),
        format_yaml_str_array(&edges.contradicts),
        format_yaml_str_array(&edges.applies_to),
        quality.confidence,
    )
}

pub(super) fn clean_display_title(label: &str, topic: &str) -> String {
    let trimmed_label = label.trim();
    if !trimmed_label.is_empty() && trimmed_label.chars().count() <= 72 {
        return trimmed_label.to_string();
    }
    let normalized = topic.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed_topic = normalized.trim();
    if trimmed_topic.chars().count() <= 72 {
        return trimmed_topic.to_string();
    }
    let slice = truncate_chars(trimmed_topic, 72);
    let cut = match slice.rfind(char::is_whitespace) {
        Some(idx) if idx > 0 => &slice[..idx],
        _ => slice,
    };
    cut.trim_end_matches(|c: char| {
        c.is_whitespace() || matches!(c, ',' | ';' | ':' | '.' | '-' | '—' | '–' | '/' | '(')
    })
    .to_string()
}

pub(super) fn strip_inline_markdown_noise(s: &str) -> String {
    let no_bold = s.replace("**", "").replace("__", "").replace("$$", "");
    let no_math_parens = no_bold.replace("\\(", "").replace("\\)", "");
    let mut out = String::with_capacity(no_math_parens.len());
    let mut chars = no_math_parens.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '`' => {}
            '\\' if chars.peek() == Some(&'$') => {
                out.push('$');
                chars.next();
            }
            '$' => {}
            _ => out.push(c),
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub(super) fn extract_tldr_summary(exec_summary: &str, topic: &str, unique_urls: usize) -> String {
    let short_title = clean_display_title("", topic);
    let fallback =
        format!("Deep research dossier on {short_title} ({unique_urls} unique sources).");
    if exec_summary.trim().is_empty()
        || exec_summary
            .to_ascii_lowercase()
            .contains("final synthesis failed")
    {
        return fallback;
    }

    let mut prose_lines: Vec<&str> = Vec::new();
    let mut in_fence = false;
    for line in exec_summary.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            if !prose_lines.is_empty() {
                break;
            }
            continue;
        }
        if in_fence {
            continue;
        }
        if trimmed.is_empty() {
            if !prose_lines.is_empty() {
                break;
            }
            continue;
        }
        if trimmed.starts_with('#')
            || trimmed.starts_with('|')
            || trimmed
                .to_ascii_lowercase()
                .contains("final synthesis failed")
        {
            if !prose_lines.is_empty() {
                break;
            }
            continue;
        }
        prose_lines.push(trimmed);
    }

    if prose_lines.is_empty() {
        return fallback;
    }

    let cleaned = strip_inline_markdown_noise(&prose_lines.join(" "));
    if cleaned.is_empty() {
        return fallback;
    }

    let first_sentence = extract_first_sentence_boundary_safe(&cleaned);
    let safe = truncate_summary_boundary_safe(first_sentence, 180);
    if safe.is_empty() {
        truncate_summary_boundary_safe(&fallback, 180)
    } else {
        safe
    }
}

pub(super) fn short_topic_label(topic: &str) -> String {
    let joined = topic
        .split_whitespace()
        .take(8)
        .collect::<Vec<_>>()
        .join(" ");
    if joined.chars().count() <= 60 {
        joined
    } else {
        joined
            .chars()
            .take(60)
            .collect::<String>()
            .trim_end()
            .to_string()
    }
}

pub(super) fn normalize_heading_key(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

pub(super) fn heading_tokens(s: &str) -> HashSet<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|tok| !tok.is_empty())
        .map(|tok| tok.to_ascii_lowercase())
        .collect()
}

pub(super) fn heading_jaccard(a: &str, b: &str) -> f64 {
    let ta = heading_tokens(a);
    let tb = heading_tokens(b);
    if ta.is_empty() || tb.is_empty() {
        return 0.0;
    }
    let inter = ta.intersection(&tb).count();
    let union = ta.union(&tb).count();
    if union == 0 {
        0.0
    } else {
        inter as f64 / union as f64
    }
}

pub(super) fn strip_single_leading_duplicate_heading<'a>(
    body: &'a str,
    target: &str,
    section_title: &str,
) -> &'a str {
    let mut rest = body;
    loop {
        let line_end = rest.find('\n');
        let line = match line_end {
            Some(idx) => &rest[..idx],
            None => rest,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            match line_end {
                Some(idx) => {
                    rest = &rest[idx + 1..];
                    continue;
                }
                None => return body,
            }
        }

        let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
        if !(1..=3).contains(&hashes) {
            return body;
        }
        let after_hashes = &trimmed[hashes..];
        if !after_hashes.starts_with(char::is_whitespace) {
            return body;
        }
        let heading_text = after_hashes.trim();
        if normalize_heading_key(heading_text) != target
            && heading_jaccard(heading_text, section_title) < 0.55
        {
            return body;
        }

        let mut after_heading = match line_end {
            Some(idx) => &rest[idx + 1..],
            None => "",
        };
        while let Some(nl) = after_heading.find('\n') {
            if after_heading[..nl].trim().is_empty() {
                after_heading = &after_heading[nl + 1..];
            } else {
                break;
            }
        }
        return if after_heading.trim().is_empty() {
            ""
        } else {
            after_heading
        };
    }
}

pub(super) fn strip_leading_duplicate_heading(body: &str, section_title: &str) -> String {
    let target = normalize_heading_key(section_title);
    if target.is_empty() {
        return body.to_string();
    }
    let mut current = body;
    loop {
        let next = strip_single_leading_duplicate_heading(current, &target, section_title);
        if next.len() == current.len() {
            return current.to_string();
        }
        current = next;
    }
}
