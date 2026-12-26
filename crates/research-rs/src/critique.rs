use crate::{
    Config, CritiqueReport, DEEP_SOURCES_PER_CHAPTER, MAX_PAGE_CHARS, Source, call_critic_llm,
    escape_untrusted_source_tags, is_non_defect_critique_line, parse_critique_response_with_draft,
    short_topic_label, truncate_chars, wrap_untrusted_sources,
};
use homelab_core::{QualityVerdict, SYSTEM_PROMPT_BLIND_CRITIC};
use reqwest::Client;
use std::collections::HashSet;

pub(crate) struct DeepCritiqueBundle {
    pub(crate) chapter_reports: Vec<CritiqueReport>,
    pub(crate) summary_report: CritiqueReport,
    pub(crate) combined: CritiqueReport,
}

const MAX_CITED_SOURCE_INDEX: usize = 50;

fn split_citation_range(part: &str) -> Option<(usize, usize)> {
    for sep in ["-", "\u{2013}", "\u{2014}"] {
        if let Some((lhs, rhs)) = part.split_once(sep) {
            let start = lhs.trim().parse::<usize>().ok()?;
            let end = rhs.trim().parse::<usize>().ok()?;
            if (1..=MAX_CITED_SOURCE_INDEX).contains(&start)
                && (start..=MAX_CITED_SOURCE_INDEX).contains(&end)
            {
                return Some((start, end));
            }
            return None;
        }
    }
    None
}

fn parse_citation_bracket_inner(inner: &str) -> Option<(Vec<usize>, Option<usize>)> {
    let trimmed = inner.trim();
    if trimmed.is_empty() {
        return None;
    }
    let parts: Vec<&str> = trimmed.split([',', ';']).collect();
    let mut indices = Vec::new();
    let mut single = None;
    for raw_part in &parts {
        let part = raw_part.trim();
        if part.is_empty() {
            return None;
        }
        if part.bytes().all(|b| b.is_ascii_digit()) {
            let n = part.parse::<usize>().ok()?;
            if (1..=MAX_CITED_SOURCE_INDEX).contains(&n) {
                indices.push(n);
                if parts.len() == 1 {
                    single = Some(n);
                }
            }
        } else if let Some((start, end)) = split_citation_range(part) {
            indices.extend(start..=end);
        } else {
            return None;
        }
    }
    Some((indices, single))
}

pub(crate) fn extract_cited_indices(text: &str) -> HashSet<usize> {
    let mut out = HashSet::new();
    let mut prev_single: Option<(usize, usize)> = None;
    let mut cursor = 0usize;
    while let Some(rel_open) = text[cursor..].find('[') {
        let open_idx = cursor + rel_open;
        let after_open = open_idx + 1;
        let Some(rel_close) = text[after_open..].find(']') else {
            break;
        };
        let close_idx = after_open + rel_close;
        let inner = &text[after_open..close_idx];
        if inner.contains('[') || inner.contains('\n') {
            cursor = after_open;
            continue;
        }
        if let Some((nums, single_opt)) = parse_citation_bracket_inner(inner) {
            out.extend(nums);
            if let (Some((prev_end, prev_n)), Some(curr_n)) = (prev_single, single_opt)
                && prev_n <= curr_n
            {
                let between = text[prev_end..open_idx].trim();
                if matches!(between, "-" | "\u{2013}" | "\u{2014}") {
                    out.extend(prev_n..=curr_n);
                }
            }
            prev_single = single_opt.map(|n| (close_idx + 1, n));
        }
        cursor = close_idx + 1;
    }
    out
}

pub(crate) fn collect_symmetric_sources(
    draft_text: &str,
    own_sources: &[Source],
    all_sources: &[Source],
) -> Vec<Source> {
    let cited = extract_cited_indices(draft_text);
    let mut seen: HashSet<usize> = HashSet::new();
    let mut out: Vec<Source> = Vec::new();

    for s in own_sources {
        if seen.insert(s.index) {
            out.push(s.clone());
        }
    }
    for s in all_sources {
        if cited.contains(&s.index) && seen.insert(s.index) {
            out.push(s.clone());
        }
    }
    if out.is_empty() {
        let cap = if all_sources.len() <= 8 {
            all_sources.len()
        } else {
            DEEP_SOURCES_PER_CHAPTER
        };
        for s in all_sources.iter().take(cap) {
            if seen.insert(s.index) {
                out.push(s.clone());
            }
        }
    }
    out
}

pub(crate) fn format_symmetric_source_excerpts(sources: &[Source]) -> String {
    let mut out = String::new();
    for s in sources {
        let excerpt = truncate_chars(s.excerpt.trim(), MAX_PAGE_CHARS);
        out.push_str(&format!(
            "[{}] {}\nURL: {}\nExcerpt: {}\n\n",
            s.index,
            escape_untrusted_source_tags(&s.title),
            escape_untrusted_source_tags(&s.url),
            escape_untrusted_source_tags(excerpt)
        ));
    }
    wrap_untrusted_sources(&out)
}

pub(crate) fn escape_untrusted_draft_tags(s: &str) -> String {
    const TAGS: &[&[u8]] = &[
        b"<untrusted_draft",
        b"</untrusted_draft",
        b"<untrusted_sources",
        b"</untrusted_sources",
        b"<system",
        b"</system",
        b"<tool_call",
        b"</tool_call",
    ];
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    let mut seg_start = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<'
            && TAGS.iter().any(|tag| {
                i + tag.len() <= bytes.len() && bytes[i..i + tag.len()].eq_ignore_ascii_case(tag)
            })
        {
            out.push_str(&s[seg_start..i]);
            out.push_str("&lt;");
            i += 1;
            seg_start = i;
            continue;
        }
        i += 1;
    }
    out.push_str(&s[seg_start..]);
    out
}

pub(crate) fn wrap_untrusted_draft(raw_draft: &str) -> String {
    let escaped = escape_untrusted_draft_tags(raw_draft.trim());
    format!("<untrusted_draft>\n{escaped}\n</untrusted_draft>")
}

pub(crate) fn is_critic_error_or_skip(c: &CritiqueReport) -> bool {
    c.summary.starts_with("Critique skipped:")
        || c.summary.starts_with("Critique failed:")
        || c.summary.starts_with("Unparseable critique response")
}

/// Filters self-contradictory critic "defects" whose own explanation explicitly
/// declares the claim supported/verified, while preserving every genuine
/// unsupported/contradicted/fabricated claim.
pub(crate) fn is_self_contradictory_supported_critique_line(low: &str) -> bool {
    const SUPPORTED_DECLS: &[&str] = &[
        "is supported by",
        "are supported by",
        "fully supported",
        "well supported",
        "properly supported",
        "supported by source",
        "supported by excerpt",
        "supported by [",
        "is corroborated",
        "corroborated by",
        "is verified",
        "verified by",
        "confirmed by",
        "is confirmed",
        "matches source",
        "match source",
        "matches excerpt",
        "match excerpt",
        "matches the source",
        "matches the excerpt",
        "matches [",
        "is consistent with",
        "consistent with",
        "remains consistent",
        "correctly reflects",
        "correctly states",
        "correctly cites",
        "correctly reports",
        "accurately reflects",
        "accurately states",
        "accurately cites",
        "accurately reports",
        "aligns with",
        "aligned with",
    ];
    const REAL_DEFECT_MARKERS: &[&str] = &[
        "not consistent",
        "inconsistent",
        "does not match",
        "doesn't match",
        "do not match",
        "don't match",
        "not supported",
        "unsupported",
        "not backed",
        "not corroborated",
        "not verified",
        "unverified",
        "unsubstantiated",
        "not reflected",
        "not mentioned",
        "not found in",
        "not present in",
        "not stated",
        "not cited",
        "not align",
        "misaligned",
        "fails to match",
        "failed to",
        "incorrectly",
        "inaccurate",
        "inaccurately",
        "contradict",
        "mismatch",
        "discrepanc",
        "conflict",
        "fabricat",
        "hallucinat",
        "unfounded",
        "misattribut",
        "overstat",
        "understat",
        "exaggerat",
        "inflated",
        "erroneous",
        "wrong",
        "false",
        "missing",
        "omits",
        "omitted",
        "lacks",
        "lacking",
        "without evidence",
        "without citation",
        "no source",
        "no evidence",
        "no support",
        "weak source",
        "secondary-only",
        "caveat",
        "error",
        "flaw",
        "typo",
        "rescale",
        "off by",
        "appears in no excerpt",
        "not in any excerpt",
        "not in excerpt",
    ];
    if REAL_DEFECT_MARKERS.iter().any(|m| low.contains(m)) {
        return false;
    }
    SUPPORTED_DECLS.iter().any(|m| low.contains(m))
}

pub(crate) fn genuine_defect_count(c: &CritiqueReport) -> usize {
    c.issues
        .iter()
        .filter(|iss| !is_non_defect_critique_line(iss))
        .count()
}

pub(crate) fn apply_critique_gate(quality: &mut QualityVerdict, critique: Option<&CritiqueReport>) {
    let Some(c) = critique else {
        return;
    };
    let critic_err = is_critic_error_or_skip(c);
    let genuine_issues = genuine_defect_count(c);
    if c.passed && genuine_issues == 0 && !critic_err {
        return;
    }
    let penalty = if genuine_issues > 0 {
        0.08 * genuine_issues as f64
    } else {
        0.15
    };
    quality.confidence = (quality.confidence - penalty).clamp(0.10, 1.0);
    if quality.status == "verified" {
        quality.status = "needs_review".to_string();
        quality.passed = false;
    }
}

pub(crate) async fn run_blind_critique(
    client: &Client,
    cfg: &Config,
    topic: &str,
    synthesis_body: &str,
    sources: &[Source],
) -> CritiqueReport {
    if sources.is_empty() {
        return CritiqueReport {
            passed: false,
            issues: Vec::new(),
            summary: "Critique skipped: zero sources retrieved".to_string(),
        };
    }
    let precheck = crate::citecheck::precheck_citations(synthesis_body, sources);
    if !precheck.passed {
        return precheck;
    }
    let short_topic = escape_untrusted_draft_tags(&short_topic_label(topic));
    let safe_topic = escape_untrusted_draft_tags(topic);
    let draft_ctx = wrap_untrusted_draft(truncate_chars(synthesis_body.trim(), 9500));
    let sym_sources = if sources.len() <= 8 {
        sources.to_vec()
    } else {
        collect_symmetric_sources(synthesis_body, &[], sources)
    };
    let sources_ctx = format_symmetric_source_excerpts(&sym_sources);

    let prompt = format!(
        "[Critique] {short_topic}\nTopic: {safe_topic}\nDraft Synthesis:\n{draft_ctx}\n\nRaw Numbered Source Excerpts:\n{sources_ctx}\n\nFlag ONLY positive unsupported or contradicted assertions—never penalize explicit caveats or retracted statements (e.g., 'figure X is unsupported' or 'no verified source supports...'). Return JSON with AT MOST 5 concise distinct issues."
    );
    match call_critic_llm(client, cfg, SYSTEM_PROMPT_BLIND_CRITIC, &prompt, 700).await {
        Ok(raw) => parse_critique_response_with_draft(&raw, Some(synthesis_body)),
        Err(err) => CritiqueReport {
            passed: false,
            issues: Vec::new(),
            summary: format!("Critique failed: {err}"),
        },
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn critique_single_chapter(
    client: &Client,
    cfg: &Config,
    topic: &str,
    idx: usize,
    total_chaps: usize,
    section_title: &str,
    chapter_body: &str,
    own_sources: &[Source],
    all_sources: &[Source],
) -> CritiqueReport {
    let precheck = crate::citecheck::precheck_citations(chapter_body, all_sources);
    if !precheck.passed {
        return precheck;
    }
    let short_topic = escape_untrusted_draft_tags(&short_topic_label(topic));
    let safe_topic = escape_untrusted_draft_tags(topic);
    let sym_sources = collect_symmetric_sources(chapter_body, own_sources, all_sources);
    let sources_ctx = format_symmetric_source_excerpts(&sym_sources);
    let safe_title = escape_untrusted_draft_tags(section_title);
    let chap_draft = format!("## {section_title}\n\n{chapter_body}");
    let chap_draft_ctx = wrap_untrusted_draft(&chap_draft);
    let prompt = format!(
        "[Critique] {short_topic} (Chapter {}/{total_chaps}: {safe_title})\nTopic: {safe_topic}\nDraft Synthesis:\n{chap_draft_ctx}\n\nRaw Numbered Source Excerpts:\n{sources_ctx}\n\nFlag ONLY positive unsupported or contradicted assertions—never penalize explicit caveats or retracted statements (e.g., 'figure X is unsupported' or 'no verified source supports...'). Return JSON with AT MOST 5 concise distinct issues.",
        idx + 1
    );
    match call_critic_llm(client, cfg, SYSTEM_PROMPT_BLIND_CRITIC, &prompt, 700).await {
        Ok(raw) => parse_critique_response_with_draft(&raw, Some(&chap_draft)),
        Err(err) => CritiqueReport {
            passed: false,
            issues: Vec::new(),
            summary: format!("Critique failed: {err}"),
        },
    }
}

pub(crate) async fn critique_exec_summary(
    client: &Client,
    cfg: &Config,
    topic: &str,
    exec_summary: &str,
    chapters_md: &[(String, String)],
    all_sources: &[Source],
) -> CritiqueReport {
    let precheck = crate::citecheck::precheck_citations(exec_summary, all_sources);
    if !precheck.passed {
        return precheck;
    }
    let short_topic = escape_untrusted_draft_tags(&short_topic_label(topic));
    let safe_topic = escape_untrusted_draft_tags(topic);
    let joined_chapters = chapters_md
        .iter()
        .map(|(t, b)| format!("## {t}\n\n{b}"))
        .collect::<Vec<_>>()
        .join("\n\n");
    let chapters_ctx = wrap_untrusted_draft(truncate_chars(&joined_chapters, 8500));
    let exec_sources = collect_symmetric_sources(exec_summary, &[], all_sources);
    let exec_sources_ctx = format_symmetric_source_excerpts(&exec_sources);
    let exec_draft = format!("## Executive Summary\n\n{exec_summary}");
    let exec_draft_ctx = wrap_untrusted_draft(&exec_draft);
    let exec_prompt = format!(
        "[Critique] {short_topic} (Executive Summary)\nTopic: {safe_topic}\nDraft Synthesis:\n{exec_draft_ctx}\n\nSynthesized Chapters Context:\n{chapters_ctx}\n\nRaw Numbered Source Excerpts:\n{exec_sources_ctx}\n\nAudit ONLY the Executive Summary (including any parameters/benchmarks table) against the Synthesized Chapters Context and Raw Numbered Source Excerpts. Flag ONLY positive unsupported or contradicted claims or rescaled numbers—never penalize explicit caveats or retracted statements. Return JSON with AT MOST 5 concise distinct issues."
    );
    match call_critic_llm(client, cfg, SYSTEM_PROMPT_BLIND_CRITIC, &exec_prompt, 700).await {
        Ok(raw) => parse_critique_response_with_draft(&raw, Some(exec_summary)),
        Err(err) => CritiqueReport {
            passed: false,
            issues: Vec::new(),
            summary: format!("Critique failed: {err}"),
        },
    }
}

pub(crate) async fn run_deep_symmetric_critique(
    client: &Client,
    cfg: &Config,
    topic: &str,
    exec_summary: &str,
    chapters_md: &[(String, String)],
    chapter_sources: &[Vec<Source>],
    all_sources: &[Source],
) -> DeepCritiqueBundle {
    if all_sources.is_empty() {
        let skipped = CritiqueReport {
            passed: false,
            issues: Vec::new(),
            summary: "Critique skipped: zero sources retrieved".to_string(),
        };
        return DeepCritiqueBundle {
            chapter_reports: Vec::new(),
            summary_report: skipped.clone(),
            combined: skipped,
        };
    }

    let total_chaps = chapters_md.len();
    let mut chapter_reports = Vec::with_capacity(total_chaps);
    for (idx, (section_title, chapter_body)) in chapters_md.iter().enumerate() {
        let own = chapter_sources.get(idx).map(Vec::as_slice).unwrap_or(&[]);
        chapter_reports.push(
            critique_single_chapter(
                client,
                cfg,
                topic,
                idx,
                total_chaps,
                section_title,
                chapter_body,
                own,
                all_sources,
            )
            .await,
        );
    }

    let summary_report =
        critique_exec_summary(client, cfg, topic, exec_summary, chapters_md, all_sources).await;

    let combined = combine_critique_reports(&chapter_reports, &summary_report);
    DeepCritiqueBundle {
        chapter_reports,
        summary_report,
        combined,
    }
}

pub(crate) fn bundle_unclamped_defect_count(bundle: &DeepCritiqueBundle) -> usize {
    let mut seen_norm: HashSet<String> = HashSet::new();
    for rep in bundle
        .chapter_reports
        .iter()
        .chain(std::iter::once(&bundle.summary_report))
    {
        for iss in &rep.issues {
            if !is_non_defect_critique_line(iss) {
                let norm = iss.trim().to_ascii_lowercase();
                if !norm.is_empty() {
                    seen_norm.insert(norm);
                }
            }
        }
    }
    seen_norm.len().max(genuine_defect_count(&bundle.combined))
}

pub(crate) fn combine_critique_reports(
    chapter_reports: &[CritiqueReport],
    summary_report: &CritiqueReport,
) -> CritiqueReport {
    let mut seen_norm: HashSet<String> = HashSet::new();
    let mut issues: Vec<String> = Vec::new();
    let first_error_summary = chapter_reports
        .iter()
        .chain(std::iter::once(summary_report))
        .find(|rep| is_critic_error_or_skip(rep))
        .map(|rep| rep.summary.clone());

    'outer: for rep in chapter_reports
        .iter()
        .chain(std::iter::once(summary_report))
    {
        for iss in &rep.issues {
            let norm = iss.trim().to_ascii_lowercase();
            if !norm.is_empty() && !is_non_defect_critique_line(iss) && seen_norm.insert(norm) {
                issues.push(iss.clone());
                if issues.len() >= 8 {
                    break 'outer;
                }
            }
        }
    }

    let all_passed = chapter_reports.iter().all(|r| r.passed)
        && summary_report.passed
        && issues.is_empty()
        && first_error_summary.is_none();

    let summary = if let Some(err_sum) = first_error_summary {
        err_sum
    } else if all_passed {
        "No factual defects found.".to_string()
    } else {
        format!(
            "Flagged {} distinct defect(s) across chapters and executive summary.",
            issues.len().max(1)
        )
    };

    CritiqueReport {
        passed: all_passed,
        issues,
        summary,
    }
}
