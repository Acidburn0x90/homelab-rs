use crate::critique::{
    DeepCritiqueBundle, bundle_unclamped_defect_count, collect_symmetric_sources,
    combine_critique_reports, critique_exec_summary, critique_single_chapter,
    format_symmetric_source_excerpts, genuine_defect_count, is_critic_error_or_skip,
    run_deep_symmetric_critique,
};
use crate::{
    Config, CritiqueReport, MAX_REPAIR_CONCURRENCY, Source, call_primary_llm,
    escape_untrusted_source_tags, extract_bracket_citations, short_topic_label,
    strip_leading_duplicate_heading, truncate_chars,
};
use homelab_core::SYSTEM_PROMPT_CRITIC_REPAIR;
use reqwest::Client;
use tokio::task::JoinSet;

pub(crate) const EXEC_SUMMARY_MAX_TOKENS_REASONING: u32 = 2000;
pub(crate) const EXEC_SUMMARY_MAX_TOKENS_DIRECT: u32 = 1500;
const MAX_REPAIR_PASSES: usize = 2;

pub(crate) fn truncate_summary_boundary_safe(s: &str, max_chars: usize) -> String {
    let norm = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if norm.is_empty() || max_chars == 0 {
        return String::new();
    }
    let mut cut = if norm.chars().count() <= max_chars {
        norm.as_str()
    } else {
        let slice = truncate_chars(&norm, max_chars);
        match slice.rfind(char::is_whitespace) {
            Some(idx) if idx > 0 => &slice[..idx],
            _ => slice,
        }
    };
    let mut stack: Vec<(char, usize)> = Vec::new();
    for (idx, ch) in cut.char_indices() {
        match ch {
            '(' => stack.push((')', idx)),
            '[' => stack.push((']', idx)),
            '{' => stack.push(('}', idx)),
            ')' | ']' | '}' if stack.last().is_some_and(|(exp, _)| *exp == ch) => {
                stack.pop();
            }
            _ => {}
        }
    }
    if let Some(&(_, open_idx)) = stack.first()
        && open_idx > 0
    {
        cut = &cut[..open_idx];
    }
    cut.trim_end_matches(|c: char| {
        c.is_whitespace() || matches!(c, ',' | ';' | ':' | '-' | '—' | '–' | '/' | '(' | '[' | '{')
    })
    .to_string()
}

pub(crate) fn extract_first_sentence_boundary_safe(cleaned: &str) -> &str {
    let bytes = cleaned.as_bytes();
    let mut bracket_depth = 0usize;
    for (idx, &b) in bytes.iter().enumerate() {
        match b {
            b'(' | b'[' | b'{' => bracket_depth += 1,
            b')' | b']' | b'}' => bracket_depth = bracket_depth.saturating_sub(1),
            b'.' | b'!' | b'?'
                if bracket_depth == 0
                    && idx + 1 < bytes.len()
                    && bytes[idx + 1].is_ascii_whitespace() =>
            {
                let prev_tok = cleaned[..idx]
                    .rsplit(|c: char| c.is_whitespace() || matches!(c, '(' | '['))
                    .next()
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if !matches!(
                    prev_tok.as_str(),
                    "vs" | "cf"
                        | "al"
                        | "fig"
                        | "sec"
                        | "eq"
                        | "no"
                        | "vol"
                        | "approx"
                        | "ca"
                        | "e.g"
                        | "i.e"
                ) {
                    return &cleaned[..=idx];
                }
            }
            _ => {}
        }
    }
    cleaned
}

pub(crate) fn format_primary_paper_anchor_with_excerpt(s1: &Source, max_chars: usize) -> String {
    let header = format_primary_paper_anchor(s1);
    let trimmed = s1.excerpt.trim();
    if trimmed.is_empty() || max_chars == 0 {
        return header;
    }
    let bounded = truncate_chars(trimmed, max_chars);
    let safe_excerpt = escape_untrusted_source_tags(bounded);
    format!("{header}\n<untrusted_sources>\n[1] Excerpt: {safe_excerpt}\n</untrusted_sources>")
}

pub(crate) fn format_primary_paper_anchor(s1: &Source) -> String {
    let title = escape_untrusted_source_tags(&s1.title)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let url = escape_untrusted_source_tags(&s1.url)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join("");
    format!("Primary paper [1]: {title} ({url})")
}

fn scrub_repaired_chapters_leak(s: &str) -> String {
    const NEEDLE: &[u8] = b"repaired chapters";
    let mut cleaned_lines = Vec::new();
    for line in s.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('#')
            && trimmed
                .trim_start_matches('#')
                .trim()
                .eq_ignore_ascii_case("repaired chapters")
        {
            continue;
        }
        cleaned_lines.push(line);
    }
    let joined = cleaned_lines.join("\n");
    let bytes = joined.as_bytes();
    let mut out = String::with_capacity(joined.len());
    let mut i = 0usize;
    let mut seg_start = 0usize;
    while i + NEEDLE.len() <= bytes.len() {
        if bytes[i..i + NEEDLE.len()].eq_ignore_ascii_case(NEEDLE) {
            out.push_str(&joined[seg_start..i]);
            if bytes[i].is_ascii_uppercase() && bytes[i + 9].is_ascii_uppercase() {
                out.push_str("chapters");
            } else if bytes[i].is_ascii_uppercase() {
                out.push_str("Chapters");
            } else {
                out.push_str("chapters");
            }
            i += NEEDLE.len();
            seg_start = i;
            continue;
        }
        i += 1;
    }
    out.push_str(&joined[seg_start..]);
    out.trim().to_string()
}

fn has_valid_markdown_table(md: &str) -> bool {
    md.lines().any(|line| {
        let t = line.trim();
        t.starts_with('|') && t.ends_with('|') && t.len() >= 3
    })
}

pub(crate) fn has_malformed_or_oversized_table(md: &str) -> bool {
    let mut rows = 0usize;
    let mut expected_cols: Option<usize> = None;
    for line in md.lines() {
        let t = line.trim();
        if !t.starts_with('|') {
            continue;
        }
        if !t.ends_with('|') || t.len() < 3 {
            return true;
        }
        let cols = t.matches('|').count();
        if cols < 3 {
            return true;
        }
        match expected_cols {
            Some(exp) if exp != cols => return true,
            None => expected_cols = Some(cols),
            _ => {}
        }
        rows += 1;
        if rows > 10 {
            return true;
        }
    }
    false
}

pub(crate) fn repair_preserves_table_rows(old: &str, new: &str) -> bool {
    if has_malformed_or_oversized_table(new) {
        return false;
    }
    !has_valid_markdown_table(old) || has_valid_markdown_table(new)
}

pub(crate) fn clean_exec_summary_output(raw: &str, topic: &str) -> String {
    let no_topic = strip_leading_duplicate_heading(raw.trim(), topic);
    let no_exec = strip_leading_duplicate_heading(no_topic.trim(), "Executive Summary");
    scrub_repaired_chapters_leak(&no_exec)
}

pub(crate) fn select_chapters_for_repair(
    chapters: &[(String, String)],
    issues: &[String],
    max_chapters: usize,
) -> Vec<usize> {
    if chapters.is_empty() || issues.is_empty() || max_chapters == 0 {
        return Vec::new();
    }
    let mut flagged = vec![false; chapters.len()];
    let mut has_untargeted_defect = false;
    for issue in issues {
        let issue_low = issue.to_ascii_lowercase();
        let cites = extract_bracket_citations(issue);
        let nums: Vec<String> = issue_low
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '.' && c != ',')
            .filter(|t| t.bytes().any(|b| b.is_ascii_digit()))
            .map(str::to_string)
            .collect();

        let mut matched_any = false;
        for (idx, (title, body)) in chapters.iter().enumerate() {
            let body_low = body.to_ascii_lowercase();
            let title_low = title.to_ascii_lowercase();
            let num_label_ch = format!("chapter {}", idx + 1);
            let num_label_sec = format!("section {}", idx + 1);

            let cite_hit = cites.iter().any(|c| body.contains(c));
            let num_hit = nums.iter().any(|n| body_low.contains(n));
            let title_hit = issue_low.contains(&num_label_ch)
                || issue_low.contains(&num_label_sec)
                || title_low
                    .split(|c: char| !c.is_ascii_alphanumeric())
                    .filter(|w| w.len() >= 4)
                    .any(|w| issue_low.contains(w));

            if cite_hit || num_hit || title_hit {
                flagged[idx] = true;
                matched_any = true;
            }
        }
        if !matched_any && !issue_low.contains("executive summary") {
            has_untargeted_defect = true;
        }
    }

    let mut out: Vec<usize> = flagged
        .iter()
        .enumerate()
        .filter_map(|(i, &hit)| hit.then_some(i))
        .take(max_chapters)
        .collect();
    if has_untargeted_defect && out.len() < max_chapters {
        for (i, &hit) in flagged.iter().enumerate() {
            if !hit {
                out.push(i);
                if out.len() >= max_chapters {
                    break;
                }
            }
        }
    }
    out
}

pub(crate) async fn repair_single_chapter(
    client: &Client,
    cfg: &Config,
    section_title: &str,
    repair_chap_prompt: &str,
) -> Option<String> {
    let repaired_raw = match call_primary_llm(
        client,
        cfg,
        SYSTEM_PROMPT_CRITIC_REPAIR,
        repair_chap_prompt,
        256,
        1200,
    )
    .await
    {
        Ok(txt) if !txt.trim().is_empty() => Some(txt),
        _ => call_primary_llm(
            client,
            cfg,
            SYSTEM_PROMPT_CRITIC_REPAIR,
            repair_chap_prompt,
            0,
            1200,
        )
        .await
        .ok(),
    };
    let raw = repaired_raw?;
    let cleaned = strip_leading_duplicate_heading(raw.trim(), section_title);
    if !cleaned.is_empty()
        && !cleaned
            .to_ascii_lowercase()
            .contains("final synthesis failed")
    {
        Some(cleaned)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_bounded_repair_loop(
    client: &Client,
    cfg: &Config,
    topic: &str,
    exec_summary: &mut String,
    chapters_md: &mut [(String, String)],
    chapter_sources: &[Vec<Source>],
    all_sources: &[Source],
    mut bundle: DeepCritiqueBundle,
) -> (CritiqueReport, bool) {
    let short_topic = short_topic_label(topic);
    let mut ever_repaired = false;
    let mut prev_defects = bundle_unclamped_defect_count(&bundle);

    for _pass in 0..MAX_REPAIR_PASSES {
        if bundle.combined.passed || prev_defects == 0 || is_critic_error_or_skip(&bundle.combined)
        {
            break;
        }

        let mut target_chapters: Vec<usize> = bundle
            .chapter_reports
            .iter()
            .enumerate()
            .filter_map(|(i, rep)| (!rep.passed && !rep.issues.is_empty()).then_some(i))
            .take(cfg.max_repair_chapters)
            .collect();
        if target_chapters.len() < cfg.max_repair_chapters {
            for idx in
                select_chapters_for_repair(chapters_md, &bundle.combined.issues, chapters_md.len())
            {
                if !target_chapters.contains(&idx)
                    && bundle.chapter_reports.get(idx).is_none_or(|r| !r.passed)
                {
                    target_chapters.push(idx);
                    if target_chapters.len() >= cfg.max_repair_chapters {
                        break;
                    }
                }
            }
        }

        let total_chaps = chapters_md.len();
        let repair_jobs: Vec<(usize, String, String)> = target_chapters
            .into_iter()
            .filter_map(|idx| {
                let (section_title, current_body) = chapters_md.get(idx)?;
                if current_body
                    .to_ascii_lowercase()
                    .contains("final synthesis failed")
                {
                    return None;
                }
                let chap_issues = bundle
                    .chapter_reports
                    .get(idx)
                    .filter(|r| !r.issues.is_empty())
                    .map(|r| r.issues.as_slice())
                    .unwrap_or(&bundle.combined.issues);
                let issues_md = chap_issues
                    .iter()
                    .enumerate()
                    .map(|(i, iss)| format!("{}. {iss}", i + 1))
                    .collect::<Vec<_>>()
                    .join("\n");
                let own = chapter_sources.get(idx).map(Vec::as_slice).unwrap_or(&[]);
                let sym_sources = collect_symmetric_sources(current_body, own, all_sources);
                let excerpts = format_symmetric_source_excerpts(&sym_sources);
                let prompt = format!(
                    "[Repair Chapter {}/{}] {section_title}\nTopic: {topic}\n\nCurrent Chapter (## {section_title}):\n{current_body}\n\nFlagged Critique Issues:\n{issues_md}\n\nRaw Numbered Source Excerpts:\n{excerpts}\n\nRevise ONLY the flagged claims in this chapter strictly against these source excerpts. Preserve valid inline [n] citations and Markdown formatting without repeating the `## {section_title}` heading.",
                    idx + 1,
                    total_chaps
                );
                Some((idx, section_title.clone(), prompt))
            })
            .collect();

        let concurrency = cfg
            .repair_concurrency
            .clamp(1, MAX_REPAIR_CONCURRENCY)
            .min(repair_jobs.len().max(1));
        let mut repaired_results: Vec<(usize, String)> = Vec::new();
        if concurrency <= 1 {
            for (idx, title, prompt) in repair_jobs {
                if let Some(cleaned) = repair_single_chapter(client, cfg, &title, &prompt).await {
                    repaired_results.push((idx, cleaned));
                }
            }
        } else {
            let mut pending = repair_jobs.into_iter();
            let mut join_set = JoinSet::new();
            for _ in 0..concurrency {
                if let Some((idx, title, prompt)) = pending.next() {
                    let c = client.clone();
                    let cfg_cl = cfg.clone();
                    join_set.spawn(async move {
                        (
                            idx,
                            repair_single_chapter(&c, &cfg_cl, &title, &prompt).await,
                        )
                    });
                }
            }
            while let Some(res) = join_set.join_next().await {
                if let Ok((idx, Some(cleaned))) = res {
                    repaired_results.push((idx, cleaned));
                }
                if let Some((idx, title, prompt)) = pending.next() {
                    let c = client.clone();
                    let cfg_cl = cfg.clone();
                    join_set.spawn(async move {
                        (
                            idx,
                            repair_single_chapter(&c, &cfg_cl, &title, &prompt).await,
                        )
                    });
                }
            }
        }
        let prev_exec_summary = exec_summary.clone();
        let prev_chapters = chapters_md.to_vec();
        let prev_chapter_reports = bundle.chapter_reports.clone();
        let prev_summary_report = bundle.summary_report.clone();
        let prev_combined = bundle.combined.clone();
        repaired_results.sort_by_key(|(idx, _)| *idx);
        let mut modified_chapters: Vec<usize> = Vec::new();
        for (idx, cleaned) in repaired_results {
            if let Some(slot) = chapters_md.get_mut(idx)
                && repair_preserves_table_rows(&slot.1, &cleaned)
            {
                slot.1 = cleaned;
                modified_chapters.push(idx);
            }
        }
        let chapters_repaired_this_pass = !modified_chapters.is_empty();

        let mut pass_repaired = chapters_repaired_this_pass;
        if chapters_repaired_this_pass || !bundle.summary_report.passed {
            let valid_repaired_chapters = chapters_md
                .iter()
                .filter(|(_, b)| !b.to_ascii_lowercase().contains("final synthesis failed"))
                .map(|(t, b)| format!("## {t}\n\n{b}"))
                .collect::<Vec<_>>()
                .join("\n\n");
            let sum_issues = if !bundle.summary_report.issues.is_empty() {
                bundle.summary_report.issues.as_slice()
            } else {
                bundle.combined.issues.as_slice()
            };
            let issues_md = sum_issues
                .iter()
                .enumerate()
                .map(|(i, iss)| format!("{}. {iss}", i + 1))
                .collect::<Vec<_>>()
                .join("\n");
            let exec_sources = collect_symmetric_sources(exec_summary, &[], all_sources);
            let excerpts = format_symmetric_source_excerpts(&exec_sources);
            let repair_prompt = format!(
                "[Repair Summary] {short_topic}\nTopic: {topic}\n\nCurrent Executive Summary:\n{exec_summary}\n\nChapters:\n{valid_repaired_chapters}\n\nFlagged Critique Issues:\n{issues_md}\n\nRaw Numbered Source Excerpts:\n{excerpts}\n\nSynchronize and revise the Executive Summary (including any concise `### Actionable Parameters & Benchmarks` Markdown table of <= 8 complete, untruncated rows focused strictly on the primary target system and direct baselines) strictly against the Chapters and Raw Numbered Source Excerpts. Never leak internal repair labels (such as \"Repaired Chapters\" or \"Flagged Critique Issues\") into user-facing text, preserve valid inline [n] citations, and do NOT repeat the `## Executive Summary` heading."
            );
            let exec_repaired_raw = match call_primary_llm(
                client,
                cfg,
                SYSTEM_PROMPT_CRITIC_REPAIR,
                &repair_prompt,
                256,
                EXEC_SUMMARY_MAX_TOKENS_REASONING,
            )
            .await
            {
                Ok(txt) if !txt.trim().is_empty() => Some(txt),
                _ => call_primary_llm(
                    client,
                    cfg,
                    SYSTEM_PROMPT_CRITIC_REPAIR,
                    &repair_prompt,
                    0,
                    EXEC_SUMMARY_MAX_TOKENS_DIRECT,
                )
                .await
                .ok(),
            };
            if let Some(raw) = exec_repaired_raw {
                let repaired = clean_exec_summary_output(&raw, topic);
                if !repaired.is_empty()
                    && !repaired
                        .to_ascii_lowercase()
                        .contains("final synthesis failed")
                    && repair_preserves_table_rows(&prev_exec_summary, &repaired)
                {
                    *exec_summary = repaired;
                    pass_repaired = true;
                }
            }
        }

        if !pass_repaired {
            break;
        }
        if bundle.chapter_reports.len() == chapters_md.len() && !all_sources.is_empty() {
            let mut any_chapter_accepted = false;
            for &idx in &modified_chapters {
                if let Some((section_title, chapter_body)) = chapters_md.get(idx) {
                    let own = chapter_sources.get(idx).map(Vec::as_slice).unwrap_or(&[]);
                    let new_rep = critique_single_chapter(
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
                    .await;
                    let old_d = genuine_defect_count(&prev_chapter_reports[idx]);
                    let new_d = genuine_defect_count(&new_rep);
                    let chap_improved = (new_rep.passed && !is_critic_error_or_skip(&new_rep))
                        || (!is_critic_error_or_skip(&new_rep) && new_d < old_d);
                    if chap_improved {
                        bundle.chapter_reports[idx] = new_rep;
                        any_chapter_accepted = true;
                    } else {
                        chapters_md[idx] = prev_chapters[idx].clone();
                        bundle.chapter_reports[idx] = prev_chapter_reports[idx].clone();
                    }
                }
            }
            let exec_summary_changed = *exec_summary != prev_exec_summary;
            let mut summary_accepted = false;
            if exec_summary_changed || !prev_summary_report.passed {
                let new_sum_rep = critique_exec_summary(
                    client,
                    cfg,
                    topic,
                    exec_summary,
                    chapters_md,
                    all_sources,
                )
                .await;
                let old_sd = genuine_defect_count(&prev_summary_report);
                let new_sd = genuine_defect_count(&new_sum_rep);
                let sum_err = is_critic_error_or_skip(&new_sum_rep);
                let sum_improved = (new_sum_rep.passed && !sum_err)
                    || (!sum_err && new_sd < old_sd)
                    || (any_chapter_accepted && !sum_err && new_sd <= old_sd);
                if sum_improved {
                    bundle.summary_report = new_sum_rep;
                    summary_accepted =
                        exec_summary_changed || new_sd < old_sd || bundle.summary_report.passed;
                } else {
                    *exec_summary = prev_exec_summary;
                    bundle.summary_report = prev_summary_report;
                }
            }
            if !any_chapter_accepted && !summary_accepted {
                bundle.combined = prev_combined;
                break;
            }
            bundle.combined =
                combine_critique_reports(&bundle.chapter_reports, &bundle.summary_report);
            ever_repaired = true;
            let new_defects = bundle_unclamped_defect_count(&bundle);
            if bundle.combined.passed || new_defects == 0 {
                break;
            }
            prev_defects = new_defects;
        } else {
            bundle = run_deep_symmetric_critique(
                client,
                cfg,
                topic,
                exec_summary,
                chapters_md,
                chapter_sources,
                all_sources,
            )
            .await;
            let new_defects = bundle_unclamped_defect_count(&bundle);
            let crit_err = is_critic_error_or_skip(&bundle.combined);
            let accepted = !crit_err
                && (bundle.combined.passed || new_defects == 0 || new_defects < prev_defects);
            if !accepted {
                *exec_summary = prev_exec_summary;
                chapters_md.clone_from_slice(&prev_chapters);
                bundle.chapter_reports = prev_chapter_reports;
                bundle.summary_report = prev_summary_report;
                bundle.combined = prev_combined;
                break;
            }
            ever_repaired = true;
            if bundle.combined.passed || new_defects == 0 {
                break;
            }
            prev_defects = new_defects;
        }
    }

    (bundle.combined, ever_repaired)
}
