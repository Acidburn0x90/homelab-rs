use crate::{
    Config, CritiqueReport, DEEP_SOURCES_PER_CHAPTER, MAX_PAGE_CHARS, Source, call_fast_llm,
    escape_untrusted_source_tags, extract_bracket_citations, is_non_defect_critique_line,
    parse_critique_response_with_draft, short_topic_label, truncate_chars, wrap_untrusted_sources,
};
use homelab_core::{QualityVerdict, SYSTEM_PROMPT_BLIND_CRITIC};
use reqwest::Client;
use std::collections::HashSet;

pub(crate) struct DeepCritiqueBundle {
    pub(crate) chapter_reports: Vec<CritiqueReport>,
    pub(crate) summary_report: CritiqueReport,
    pub(crate) combined: CritiqueReport,
}

fn extract_cited_indices(text: &str) -> HashSet<usize> {
    extract_bracket_citations(text)
        .into_iter()
        .filter_map(|tag| {
            tag.trim_start_matches('[')
                .trim_end_matches(']')
                .parse::<usize>()
                .ok()
        })
        .collect()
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
    match call_fast_llm(client, cfg, SYSTEM_PROMPT_BLIND_CRITIC, &prompt, 450).await {
        Ok(raw) => parse_critique_response_with_draft(&raw, Some(synthesis_body)),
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

    let short_topic = escape_untrusted_draft_tags(&short_topic_label(topic));
    let safe_topic = escape_untrusted_draft_tags(topic);
    let total_chaps = chapters_md.len();
    let mut chapter_reports = Vec::with_capacity(total_chaps);

    for (idx, (section_title, chapter_body)) in chapters_md.iter().enumerate() {
        let own = chapter_sources.get(idx).map(Vec::as_slice).unwrap_or(&[]);
        let sym_sources = collect_symmetric_sources(chapter_body, own, all_sources);
        let sources_ctx = format_symmetric_source_excerpts(&sym_sources);
        let safe_title = escape_untrusted_draft_tags(section_title);
        let chap_draft = format!("## {section_title}\n\n{chapter_body}");
        let chap_draft_ctx = wrap_untrusted_draft(&chap_draft);
        let prompt = format!(
            "[Critique] {short_topic} (Chapter {}/{total_chaps}: {safe_title})\nTopic: {safe_topic}\nDraft Synthesis:\n{chap_draft_ctx}\n\nRaw Numbered Source Excerpts:\n{sources_ctx}\n\nFlag ONLY positive unsupported or contradicted assertions—never penalize explicit caveats or retracted statements (e.g., 'figure X is unsupported' or 'no verified source supports...'). Return JSON with AT MOST 5 concise distinct issues.",
            idx + 1
        );
        let rep = match call_fast_llm(client, cfg, SYSTEM_PROMPT_BLIND_CRITIC, &prompt, 450).await {
            Ok(raw) => parse_critique_response_with_draft(&raw, Some(&chap_draft)),
            Err(err) => CritiqueReport {
                passed: false,
                issues: Vec::new(),
                summary: format!("Critique failed: {err}"),
            },
        };
        chapter_reports.push(rep);
    }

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
    let summary_report =
        match call_fast_llm(client, cfg, SYSTEM_PROMPT_BLIND_CRITIC, &exec_prompt, 450).await {
            Ok(raw) => parse_critique_response_with_draft(&raw, Some(exec_summary)),
            Err(err) => CritiqueReport {
                passed: false,
                issues: Vec::new(),
                summary: format!("Critique failed: {err}"),
            },
        };

    let combined = combine_critique_reports(&chapter_reports, &summary_report);
    DeepCritiqueBundle {
        chapter_reports,
        summary_report,
        combined,
    }
}

fn combine_critique_reports(
    chapter_reports: &[CritiqueReport],
    summary_report: &CritiqueReport,
) -> CritiqueReport {
    let mut seen_norm: HashSet<String> = HashSet::new();
    let mut issues: Vec<String> = Vec::new();
    let mut first_error_summary: Option<String> = None;

    for rep in chapter_reports
        .iter()
        .chain(std::iter::once(summary_report))
    {
        if first_error_summary.is_none() && is_critic_error_or_skip(rep) {
            first_error_summary = Some(rep.summary.clone());
        }
        for iss in &rep.issues {
            let norm = iss.trim().to_ascii_lowercase();
            if !norm.is_empty() && seen_norm.insert(norm) {
                issues.push(iss.clone());
                if issues.len() >= 8 {
                    break;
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
