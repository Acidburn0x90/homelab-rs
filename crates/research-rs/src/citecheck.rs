use crate::{CritiqueReport, Source};
use homelab_core::canonicalize_url;
use std::collections::{HashMap, HashSet};
use url::Url;

const MAX_CITECHECK_INDEX: usize = 200;
const MAX_CITECHECK_ISSUES: usize = 8;

const SKIP_TITLE_TERMS: &[&str] = &[
    "about",
    "across",
    "adaptive",
    "advanced",
    "agent",
    "agentic",
    "agents",
    "algorithm",
    "algorithms",
    "analysis",
    "approach",
    "architecture",
    "automated",
    "autonomous",
    "baseline",
    "based",
    "benchmark",
    "benchmarks",
    "between",
    "bibliographic",
    "bounded",
    "cache",
    "caveat",
    "caveats",
    "challenges",
    "check",
    "checks",
    "citation",
    "citations",
    "claim",
    "claims",
    "client",
    "code",
    "coding",
    "comparative",
    "comparison",
    "control",
    "critic",
    "data",
    "deep",
    "design",
    "distributed",
    "dynamic",
    "editor",
    "efficient",
    "empirical",
    "engineering",
    "evaluation",
    "evidence",
    "fast",
    "federated",
    "framework",
    "from",
    "full",
    "general",
    "generation",
    "grounding",
    "guide",
    "hard",
    "harness",
    "high",
    "hybrid",
    "improving",
    "interface",
    "into",
    "large",
    "learning",
    "level",
    "limitations",
    "linux",
    "local",
    "long",
    "machine",
    "memory",
    "method",
    "methods",
    "mobile",
    "model",
    "models",
    "modern",
    "multi",
    "neural",
    "note",
    "notes",
    "novel",
    "open",
    "optimization",
    "overview",
    "paper",
    "parallel",
    "performance",
    "photo",
    "pipeline",
    "pipelines",
    "policy",
    "practical",
    "protocol",
    "query",
    "real",
    "reasoning",
    "recovery",
    "reinforcement",
    "reliability",
    "repair",
    "research",
    "retrieval",
    "review",
    "robust",
    "runtime",
    "safe",
    "safety",
    "scaling",
    "scholarly",
    "search",
    "security",
    "self",
    "server",
    "simple",
    "single",
    "soft",
    "source",
    "sources",
    "state",
    "study",
    "suite",
    "survey",
    "synthesis",
    "system",
    "systems",
    "task",
    "test",
    "testing",
    "text",
    "that",
    "their",
    "theory",
    "this",
    "through",
    "time",
    "tool",
    "tools",
    "toward",
    "towards",
    "training",
    "transformer",
    "transformers",
    "under",
    "understanding",
    "using",
    "verification",
    "verifying",
    "video",
    "with",
    "without",
    "work",
    "workflow",
    "workflows",
];

fn strip_code_blocks_and_inline_code(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_fence = false;
    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            out.push('\n');
            continue;
        }
        if in_fence {
            out.push('\n');
            continue;
        }
        let mut in_inline = false;
        let mut prev_bs = false;
        for ch in line.chars() {
            if ch == '`' && !prev_bs {
                in_inline = !in_inline;
                out.push(' ');
                continue;
            }
            if in_inline {
                out.push(' ');
            } else {
                out.push(ch);
            }
            prev_bs = ch == '\\' && !prev_bs;
        }
        out.push('\n');
    }
    out
}

fn contains_word_ci(hay_low: &str, needle_low: &str) -> bool {
    if needle_low.is_empty() {
        return false;
    }
    let mut from = 0usize;
    while let Some(slice) = hay_low.get(from..) {
        let Some(rel) = slice.find(needle_low) else {
            break;
        };
        let start = from + rel;
        let end = start + needle_low.len();
        let left_ok = hay_low
            .get(..start)
            .and_then(|s| s.chars().next_back())
            .is_none_or(|c| !c.is_alphanumeric() && c != '_' && c != '-');
        let right_ok = hay_low
            .get(end..)
            .and_then(|s| s.chars().next())
            .is_none_or(|c| !c.is_alphanumeric() && c != '_' && c != '-');
        if left_ok && right_ok {
            return true;
        }
        from = start + needle_low.chars().next().map_or(1, char::len_utf8);
    }
    false
}

fn sentence_is_explicit_caveat(sent_low: &str) -> bool {
    [
        "not retrieved",
        "not found in",
        "no source",
        "no verified source",
        "unsupported",
        "unavailable",
        "no excerpt",
        "not supplied",
        "absent from",
        "missing from",
        "does not mention",
        "contains no",
        "not in the supplied",
        "not present in",
        "no citation",
    ]
    .iter()
    .any(|m| sent_low.contains(m))
}

fn preceded_by_contrast(sent_low: &str, term_low: &str) -> bool {
    let Some(pos) = sent_low.find(term_low) else {
        return false;
    };
    let start = sent_low.floor_char_boundary(pos.saturating_sub(28));
    let prefix = &sent_low[start..pos];
    [
        "unlike ",
        "versus ",
        " vs ",
        " vs. ",
        "compared to ",
        "compared with ",
        "instead of ",
        "rather than ",
    ]
    .iter()
    .any(|m| prefix.contains(m))
}

fn split_sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let bytes = trimmed.as_bytes();
        let mut start = 0usize;
        let mut i = 0usize;
        while i < bytes.len() {
            let is_end = matches!(bytes[i], b'.' | b'!' | b'?')
                && i + 1 < bytes.len()
                && bytes[i + 1].is_ascii_whitespace();
            if is_end {
                let prev_is_digit = i > 0 && bytes[i - 1].is_ascii_digit();
                let prev_tok = trimmed[..i]
                    .rsplit(|c: char| c.is_whitespace() || matches!(c, '(' | '['))
                    .next()
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let is_abbrev = matches!(
                    prev_tok.as_str(),
                    "vs" | "cf"
                        | "al"
                        | "fig"
                        | "sec"
                        | "eq"
                        | "no"
                        | "vol"
                        | "e.g"
                        | "i.e"
                        | "ref"
                );
                if !prev_is_digit && !is_abbrev {
                    let seg = trimmed[start..=i].trim();
                    if !seg.is_empty() {
                        out.push(seg);
                    }
                    start = i + 1;
                }
            }
            i += 1;
        }
        let rem = trimmed[start..].trim();
        if !rem.is_empty() {
            out.push(rem);
        }
    }
    out
}

fn parse_cite_bracket(inner: &str) -> Option<Vec<usize>> {
    let trimmed = inner.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut nums = Vec::new();
    for raw_part in trimmed.split([',', ';']) {
        let part = raw_part.trim();
        if part.is_empty() {
            return None;
        }
        if part.bytes().all(|b| b.is_ascii_digit()) {
            let n = part.parse::<usize>().ok()?;
            if n <= MAX_CITECHECK_INDEX {
                nums.push(n);
            } else {
                return None;
            }
        } else {
            let mut parsed_range = None;
            for sep in ["-", "\u{2013}", "\u{2014}"] {
                if let Some((lhs, rhs)) = part.split_once(sep) {
                    let a = lhs.trim().parse::<usize>().ok()?;
                    let b = rhs.trim().parse::<usize>().ok()?;
                    if a <= b && b <= MAX_CITECHECK_INDEX && b - a <= 50 {
                        parsed_range = Some((a, b));
                        break;
                    }
                }
            }
            let (a, b) = parsed_range?;
            nums.extend(a..=b);
        }
    }
    (!nums.is_empty()).then_some(nums)
}

fn extract_bracket_nums_strict(text: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut cursor = 0usize;
    while let Some(rel_open) = text[cursor..].find('[') {
        let open_idx = cursor + rel_open;
        let after_open = open_idx + 1;
        let Some(rel_close) = text[after_open..].find(']') else {
            break;
        };
        let close_idx = after_open + rel_close;
        let inner = &text[after_open..close_idx];
        let is_md_link = bytes.get(close_idx + 1) == Some(&b'(');
        let preceded_by_ident = open_idx > 0
            && (bytes[open_idx - 1].is_ascii_alphanumeric() || bytes[open_idx - 1] == b'_');
        if !is_md_link
            && !preceded_by_ident
            && !inner.contains('[')
            && !inner.contains('\n')
            && let Some(nums) = parse_cite_bracket(inner)
        {
            out.extend(nums);
        }
        cursor = close_idx + 1;
    }
    out
}

fn extract_dois_from_text(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for raw in text.split_whitespace() {
        let cleaned = raw.trim_matches(|c: char| {
            matches!(
                c,
                '(' | ')' | '[' | ']' | '<' | '>' | ',' | ';' | ':' | '\'' | '"' | '?' | '!'
            )
        });
        let cleaned = cleaned.trim_end_matches('.');
        if let Some(norm) = crate::federated::normalize_doi(cleaned)
            && norm.split_once('/').is_some_and(|(pfx, sfx)| {
                pfx.len() >= 7
                    && pfx[3..].bytes().all(|b| b.is_ascii_digit() || b == b'.')
                    && !sfx.is_empty()
            })
            && seen.insert(norm.clone())
        {
            out.push(norm);
        }
    }
    out
}

fn extract_raw_urls(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for raw in
        text.split(|c: char| c.is_whitespace() || matches!(c, '(' | ')' | '<' | '>' | '"' | '\''))
    {
        let trimmed = raw.trim_end_matches(['.', ',', ';', ':', ']', '!']);
        if (trimmed.starts_with("https://") || trimmed.starts_with("http://"))
            && Url::parse(trimmed).is_ok()
            && seen.insert(trimmed.to_string())
        {
            out.push(trimmed.to_string());
        }
    }
    out
}

fn extract_candidate_title_terms(title: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    if let Some((prefix, _)) = title.split_once(':') {
        let tok = prefix
            .trim()
            .trim_matches(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '_'));
        if tok.len() >= 4
            && !tok.contains(' ')
            && tok
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            let low = tok.to_ascii_lowercase();
            if !SKIP_TITLE_TERMS.contains(&low.as_str()) && seen.insert(low.clone()) {
                out.push((low, tok.to_string()));
            }
        }
    }
    for (idx, raw) in title
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '_'))
        .map(|s| s.trim_matches(|c: char| c == '-' || c == '_'))
        .filter(|s| s.len() >= 4)
        .enumerate()
    {
        let low = raw.to_ascii_lowercase();
        if SKIP_TITLE_TERMS.contains(&low.as_str()) || raw.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let has_digit = raw.bytes().any(|b| b.is_ascii_digit());
        let has_internal_upper = raw.chars().skip(1).any(|c| c.is_ascii_uppercase());
        let is_title_initial_proper =
            idx == 0 && raw.chars().next().is_some_and(|c| c.is_ascii_uppercase());
        let is_proper_like = has_digit || has_internal_upper || is_title_initial_proper;
        if is_proper_like && seen.insert(low.clone()) {
            out.push((low, raw.to_string()));
        }
    }
    out
}

fn push_unique_issue(issues: &mut Vec<String>, seen: &mut HashSet<String>, msg: String) {
    if issues.len() >= MAX_CITECHECK_ISSUES {
        return;
    }
    let key = msg.to_ascii_lowercase();
    if seen.insert(key) {
        issues.push(msg);
    }
}

/// Deterministic zero-LLM bibliographic and citation pre-check (`citecheck` pattern).
/// Catches out-of-range/zero `[N]` indices, swapped/non-existent arXiv IDs, DOIs, URLs,
/// and swapped citations to unique source-title identifiers before invoking the LLM critic.
pub(crate) fn precheck_citations(draft_text: &str, all_sources: &[Source]) -> CritiqueReport {
    if all_sources.is_empty() || draft_text.trim().is_empty() {
        return CritiqueReport {
            passed: true,
            issues: Vec::new(),
            summary: "No deterministic citation errors found.".to_string(),
        };
    }

    let cleaned = strip_code_blocks_and_inline_code(draft_text);
    let valid_indices: HashSet<usize> = all_sources.iter().map(|s| s.index).collect();
    let min_idx = all_sources.iter().map(|s| s.index).min().unwrap_or(1);
    let max_idx = all_sources
        .iter()
        .map(|s| s.index)
        .max()
        .unwrap_or(all_sources.len());

    let mut source_hay_low: HashMap<usize, String> = HashMap::new();
    let mut source_arxiv: HashMap<usize, String> = HashMap::new();
    let mut arxiv_to_source: HashMap<String, usize> = HashMap::new();
    let mut source_doi: HashMap<usize, String> = HashMap::new();
    let mut doi_to_source: HashMap<String, usize> = HashMap::new();
    let mut known_canon_urls: HashSet<String> = HashSet::new();

    for s in all_sources {
        let hay = format!("{} {} {} {}", s.title, s.url, s.snippet, s.excerpt).to_ascii_lowercase();
        source_hay_low.insert(s.index, hay);
        let (canon, _, _) = canonicalize_url(&s.url);
        if !canon.is_empty() {
            known_canon_urls.insert(canon);
        }
        if let Some(ax) = crate::arxiv::extract_canonical_arxiv_id_from_url(&s.url) {
            arxiv_to_source.entry(ax.clone()).or_insert(s.index);
            source_arxiv.insert(s.index, ax);
        }
        if let Some(doi) = Url::parse(&s.url)
            .ok()
            .and_then(|u| crate::federated::normalize_doi(u.path().trim_start_matches('/')))
            .or_else(|| extract_dois_from_text(&s.url).into_iter().next())
        {
            doi_to_source.entry(doi.clone()).or_insert(s.index);
            source_doi.insert(s.index, doi);
        }
    }

    // Build map of title identity terms that occur in strictly ONE source across the full corpus.
    let mut unique_title_terms: Vec<(String, String, usize)> = Vec::new();
    let mut seen_terms: HashSet<String> = HashSet::new();
    for s in all_sources {
        for (term_low, display) in extract_candidate_title_terms(&s.title) {
            if !seen_terms.insert(term_low.clone()) {
                continue;
            }
            let matching_sources: Vec<usize> = all_sources
                .iter()
                .filter(|other| {
                    source_hay_low
                        .get(&other.index)
                        .is_some_and(|h| contains_word_ci(h, &term_low))
                })
                .map(|other| other.index)
                .collect();
            if matching_sources.len() == 1 && matching_sources[0] == s.index {
                unique_title_terms.push((term_low, display, s.index));
            }
        }
    }

    let mut issues: Vec<String> = Vec::new();
    let mut seen_issues: HashSet<String> = HashSet::new();

    // 1. Out-of-range / zero bracket citations.
    let mut bad_indices: Vec<usize> = extract_bracket_nums_strict(&cleaned)
        .into_iter()
        .filter(|n| !valid_indices.contains(n))
        .collect();
    bad_indices.sort_unstable();
    bad_indices.dedup();
    for n in bad_indices {
        if n == 0 {
            push_unique_issue(
                &mut issues,
                &mut seen_issues,
                "Citation [0] is invalid (sources are 1-indexed).".to_string(),
            );
        } else {
            push_unique_issue(
                &mut issues,
                &mut seen_issues,
                format!("Citation [{n}] is out of range (valid sources: {min_idx}..={max_idx})."),
            );
        }
    }

    // 2. Per-sentence arXiv ID, DOI, URL, and unique-title-term checks.
    for sent in split_sentences(&cleaned) {
        if issues.len() >= MAX_CITECHECK_ISSUES {
            break;
        }
        let sent_low = sent.to_ascii_lowercase();
        let is_caveat = sentence_is_explicit_caveat(&sent_low);
        let mut cited_valid: Vec<usize> = extract_bracket_nums_strict(sent)
            .into_iter()
            .filter(|n| valid_indices.contains(n))
            .collect();
        cited_valid.sort_unstable();
        cited_valid.dedup();
        let cited_label = cited_valid
            .iter()
            .map(|n| format!("[{n}]"))
            .collect::<Vec<_>>()
            .join("");

        for ax in crate::arxiv::extract_explicit_arxiv_ids_from_text(sent) {
            if let Some(&owner_idx) = arxiv_to_source.get(&ax) {
                if !is_caveat
                    && !cited_valid.is_empty()
                    && !cited_valid.contains(&owner_idx)
                    && cited_valid.iter().any(|n| {
                        source_arxiv.get(n).is_some_and(|y| y != &ax)
                            || source_hay_low
                                .get(n)
                                .is_some_and(|h| !h.contains(ax.as_str()))
                    })
                {
                    push_unique_issue(
                        &mut issues,
                        &mut seen_issues,
                        format!(
                            "arXiv:{ax} matches source [{owner_idx}], not cited source(s) {cited_label}."
                        ),
                    );
                }
            } else if !is_caveat
                && !all_sources.iter().any(|s| {
                    source_hay_low
                        .get(&s.index)
                        .is_some_and(|h| h.contains(ax.as_str()))
                })
            {
                push_unique_issue(
                    &mut issues,
                    &mut seen_issues,
                    format!("Cited arXiv:{ax} does not match any retrieved source URL or excerpt."),
                );
            }
        }

        for doi in extract_dois_from_text(sent) {
            if let Some(&owner_idx) = doi_to_source.get(&doi) {
                if !is_caveat
                    && !cited_valid.is_empty()
                    && !cited_valid.contains(&owner_idx)
                    && cited_valid.iter().any(|n| {
                        source_doi.get(n).is_some_and(|d| d != &doi)
                            || source_hay_low
                                .get(n)
                                .is_some_and(|h| !h.contains(doi.as_str()))
                    })
                {
                    push_unique_issue(
                        &mut issues,
                        &mut seen_issues,
                        format!(
                            "DOI {doi} matches source [{owner_idx}], not cited source(s) {cited_label}."
                        ),
                    );
                }
            } else if !is_caveat
                && !all_sources.iter().any(|s| {
                    source_hay_low
                        .get(&s.index)
                        .is_some_and(|h| h.contains(doi.as_str()))
                })
            {
                push_unique_issue(
                    &mut issues,
                    &mut seen_issues,
                    format!("Cited DOI {doi} does not match any retrieved source."),
                );
            }
        }

        if !is_caveat {
            for raw_url in extract_raw_urls(sent) {
                if crate::arxiv::extract_canonical_arxiv_id_from_url(&raw_url).is_some()
                    || Url::parse(&raw_url)
                        .ok()
                        .and_then(|u| {
                            let h = u.host_str()?.to_ascii_lowercase();
                            (h == "doi.org" || h == "dx.doi.org" || h.ends_with(".doi.org"))
                                .then_some(())
                        })
                        .is_some()
                {
                    continue;
                }
                let (canon, _, _) = canonicalize_url(&raw_url);
                let url_low = raw_url.to_ascii_lowercase();
                let known = (!canon.is_empty() && known_canon_urls.contains(&canon))
                    || all_sources.iter().any(|s| {
                        source_hay_low
                            .get(&s.index)
                            .is_some_and(|h| h.contains(url_low.as_str()))
                    });
                if !known {
                    push_unique_issue(
                        &mut issues,
                        &mut seen_issues,
                        format!("Inline URL {raw_url} does not match any retrieved source."),
                    );
                }
            }
        }

        if !is_caveat && !cited_valid.is_empty() {
            for (term_low, display, owner_idx) in &unique_title_terms {
                if !cited_valid.contains(owner_idx)
                    && contains_word_ci(&sent_low, term_low)
                    && !preceded_by_contrast(&sent_low, term_low)
                {
                    push_unique_issue(
                        &mut issues,
                        &mut seen_issues,
                        format!(
                            "Citation mismatch: '{display}' uniquely matches source [{owner_idx}], not cited source(s) {cited_label}."
                        ),
                    );
                }
            }
        }
    }

    if issues.is_empty() {
        CritiqueReport {
            passed: true,
            issues,
            summary: "No deterministic citation errors found.".to_string(),
        }
    } else {
        CritiqueReport {
            passed: false,
            summary: format!(
                "Deterministic citecheck flagged {} bibliographic error(s) before LLM critique.",
                issues.len()
            ),
            issues,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn src(index: usize, url: &str, title: &str, snippet: &str, excerpt: &str) -> Source {
        Source {
            index,
            url: url.to_string(),
            title: title.to_string(),
            snippet: snippet.to_string(),
            excerpt: excerpt.to_string(),
        }
    }

    fn sample_sources() -> Vec<Source> {
        vec![
            src(
                1,
                "https://arxiv.org/abs/2301.12776",
                "PAC4SAC: PAC-Bayesian Soft Actor-Critic Learning",
                "PAC-Bayesian critic objective for reinforcement learning.",
                "PAC4SAC uses a PAC-Bayesian bound as the critic-training objective.",
            ),
            src(
                2,
                "https://arxiv.org/abs/2603.17339",
                "citecheck: An MCP Server for Automated Bibliographic Verification",
                "Validates bibliographic metadata against PubMed, Crossref, and arXiv.",
                "citecheck validates bibliographic metadata with a 47-test suite.",
            ),
            src(
                3,
                "https://doi.org/10.1145/3772318.3791101",
                "PaperTrail: A Claim-Evidence Interface for Scholarly QA",
                "Provenance interface for scholarly Q&A.",
                "PaperTrail grounds provenance in LLM-based scholarly Q&A.",
            ),
            src(
                4,
                "https://example.org/hypic-photo-editor",
                "Hypic Photo Editor App Review",
                "Mobile photo editing filters and retouching.",
                "Hypic is a consumer photo-editing application.",
            ),
        ]
    }

    #[test]
    fn test_t3_citecheck_passes_valid_citations_and_ignores_code_and_caveats() {
        let sources = sample_sources();
        let draft = "PAC4SAC uses a PAC-Bayesian bound (arXiv:2301.12776) [1]. \
            Metadata checking is handled by citecheck [2] and PaperTrail (10.1145/3772318.3791101) [3]. \
            Example array `items[99]` and fenced block:\n```rust\nlet x = arr[0];\n```\n\
            Read more at [the docs](https://arxiv.org/abs/2603.17339).\n\
            Note: arXiv:2699.99999 is not retrieved in the supplied sources.";
        let rep = precheck_citations(draft, &sources);
        assert!(rep.passed, "expected pass, got issues: {:?}", rep.issues);
        assert!(rep.issues.is_empty());
    }

    #[test]
    fn test_t3_citecheck_flags_out_of_range_and_zero_indices() {
        let sources = sample_sources();
        let draft = "Unsupported claim [0] and hallucinated citation [9] and range [2-7].";
        let rep = precheck_citations(draft, &sources);
        assert!(!rep.passed);
        assert!(
            rep.issues.iter().any(|i| i.contains("[0]")),
            "missing [0] flag: {:?}",
            rep.issues
        );
        assert!(
            rep.issues.iter().any(|i| i.contains("[9]")),
            "missing [9] flag: {:?}",
            rep.issues
        );
        assert!(
            rep.issues.iter().any(|i| i.contains("[5]")),
            "missing expanded range [5] flag: {:?}",
            rep.issues
        );
    }

    #[test]
    fn test_t3_citecheck_flags_swapped_and_nonexistent_arxiv_doi_and_url() {
        let sources = sample_sources();
        let draft = "The citecheck paper arXiv:2603.17339 validates references [1]. \
            Nonexistent paper arXiv:2599.12345 reports 99% accuracy [2]. \
            Swapped DOI 10.1145/3772318.3791101 appears in [2]. \
            Invented DOI 10.9999/fake.2026 reports speedup [3]. \
            Fabricated URL https://nonexistent.invalid/bench-2026 supports it [2].";
        let rep = precheck_citations(draft, &sources);
        assert!(!rep.passed);
        assert!(
            rep.issues
                .iter()
                .any(|i| i.contains("2603.17339") && i.contains("[2]") && i.contains("[1]")),
            "missing swapped arXiv flag: {:?}",
            rep.issues
        );
        assert!(
            rep.issues.iter().any(|i| i.contains("2599.12345")),
            "missing nonexistent arXiv flag: {:?}",
            rep.issues
        );
        assert!(
            rep.issues
                .iter()
                .any(|i| i.contains("10.1145/3772318.3791101") && i.contains("[3]")),
            "missing swapped DOI flag: {:?}",
            rep.issues
        );
        assert!(
            rep.issues.iter().any(|i| i.contains("10.9999/fake.2026")),
            "missing nonexistent DOI flag: {:?}",
            rep.issues
        );
        assert!(
            rep.issues.iter().any(|i| i.contains("nonexistent.invalid")),
            "missing nonexistent URL flag: {:?}",
            rep.issues
        );
    }

    #[test]
    fn test_t3_citecheck_flags_swapped_unique_source_title_term() {
        let sources = sample_sources();
        let draft = "Hypic provides mid-context KV stitching [1]. \
            PaperTrail runs on mobile devices [2].";
        let rep = precheck_citations(draft, &sources);
        assert!(!rep.passed);
        assert!(
            rep.issues
                .iter()
                .any(|i| i.contains("Hypic") && i.contains("[4]") && i.contains("[1]")),
            "missing Hypic swap flag: {:?}",
            rep.issues
        );
        assert!(
            rep.issues
                .iter()
                .any(|i| i.contains("PaperTrail") && i.contains("[3]") && i.contains("[2]")),
            "missing PaperTrail swap flag: {:?}",
            rep.issues
        );
    }

    #[test]
    fn test_t3_citecheck_does_not_flag_contrast_or_multi_source_valid_citation() {
        let sources = sample_sources();
        let draft = "Unlike PAC4SAC, citecheck validates bibliographic metadata [2]. \
            Both PAC4SAC and citecheck were surveyed [1][2]. \
            [1] contains no 'Hypic' reference.";
        let rep = precheck_citations(draft, &sources);
        assert!(
            rep.passed,
            "unexpected false positive issues: {:?}",
            rep.issues
        );
    }
}
