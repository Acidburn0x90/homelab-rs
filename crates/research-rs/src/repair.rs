use crate::critique::{
    DeepCritiqueBundle, bundle_unclamped_defect_count, collect_symmetric_sources,
    format_symmetric_source_excerpts, is_critic_error_or_skip, run_deep_symmetric_critique,
};
use crate::{
    Config, CritiqueReport, MAX_REPAIR_CONCURRENCY, Source, call_primary_llm,
    extract_bracket_citations, short_topic_label, strip_leading_duplicate_heading,
};
use homelab_core::SYSTEM_PROMPT_CRITIC_REPAIR;
use reqwest::Client;
use tokio::task::JoinSet;

pub(crate) const EXEC_SUMMARY_MAX_TOKENS_REASONING: u32 = 1500;
pub(crate) const EXEC_SUMMARY_MAX_TOKENS_DIRECT: u32 = 1100;
const MAX_REPAIR_PASSES: usize = 2;

pub(crate) fn clean_exec_summary_output(raw: &str, topic: &str) -> String {
    let no_topic = strip_leading_duplicate_heading(raw.trim(), topic);
    strip_leading_duplicate_heading(no_topic.trim(), "Executive Summary")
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
        2048,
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
            2048,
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
            for idx in select_chapters_for_repair(
                chapters_md,
                &bundle.combined.issues,
                cfg.max_repair_chapters,
            ) {
                if !target_chapters.contains(&idx) {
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
        repaired_results.sort_by_key(|(idx, _)| *idx);
        let mut chapters_repaired_this_pass = false;
        for (idx, cleaned) in repaired_results {
            if let Some(slot) = chapters_md.get_mut(idx) {
                slot.1 = cleaned;
                chapters_repaired_this_pass = true;
            }
        }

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
                "[Repair Summary] {short_topic}\nTopic: {topic}\n\nCurrent Executive Summary:\n{exec_summary}\n\nRepaired Chapters:\n{valid_repaired_chapters}\n\nFlagged Critique Issues:\n{issues_md}\n\nRaw Numbered Source Excerpts:\n{excerpts}\n\nSynchronize and revise the Executive Summary (including any `### Actionable Parameters & Benchmarks` Markdown table, ensuring complete rows without truncation) strictly against the Repaired Chapters and Raw Numbered Source Excerpts. Preserve valid inline [n] citations and do NOT repeat the `## Executive Summary` heading."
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
                {
                    *exec_summary = repaired;
                    pass_repaired = true;
                }
            }
        }

        if !pass_repaired {
            break;
        }
        ever_repaired = true;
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
        if bundle.combined.passed || new_defects == 0 || new_defects >= prev_defects {
            break;
        }
        prev_defects = new_defects;
    }

    (bundle.combined, ever_repaired)
}
