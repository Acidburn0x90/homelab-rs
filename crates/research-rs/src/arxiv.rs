use crate::SearchCandidate;
pub(crate) use crate::arxiv_excerpt::{
    MAX_PDF_FETCH_BYTES, arxiv_pdf_url_for, extract_pdf_text_bounded, section_aware_arxiv_excerpt,
};
use crate::federated::{FederatedConfig, parse_arxiv_atom};
use crate::http_retry::{MAX_SEARCH_BODY_BYTES, send_get_capped_with_retry};
use reqwest::Client;
use std::collections::HashSet;
use url::Url;

pub(crate) fn strip_arxiv_version(raw: &str) -> &str {
    let trimmed = raw.trim().trim_end_matches('/');
    if let Some(pos) = trimmed.rfind(['v', 'V']) {
        let suffix = &trimmed[pos + 1..];
        if !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()) {
            return &trimmed[..pos];
        }
    }
    trimmed
}

pub(crate) fn looks_like_modern_arxiv_id(id: &str) -> bool {
    if let Some((left, right)) = id.split_once('.')
        && left.len() == 4
        && (4..=5).contains(&right.len())
        && left.bytes().all(|b| b.is_ascii_digit())
        && right.bytes().all(|b| b.is_ascii_digit())
    {
        return true;
    }
    false
}

pub(crate) fn looks_like_arxiv_id(id: &str) -> bool {
    if id.is_empty() || id.len() > 40 {
        return false;
    }
    if looks_like_modern_arxiv_id(id) {
        return true;
    }
    if let Some((cat, num)) = id.split_once('/')
        && !cat.is_empty()
        && num.len() == 7
        && cat
            .bytes()
            .all(|b| b.is_ascii_alphabetic() || b == b'-' || b == b'.')
        && num.bytes().all(|b| b.is_ascii_digit())
    {
        return true;
    }
    false
}

pub(crate) fn clean_candidate_id_segment(seg: &str) -> Option<String> {
    let trimmed = seg.trim().trim_matches(|c: char| {
        matches!(
            c,
            '(' | ')' | '[' | ']' | '<' | '>' | ',' | ';' | '\'' | '"'
        )
    });
    let trimmed = trimmed.trim_end_matches('.');
    let no_ext = trimmed
        .strip_suffix(".pdf")
        .or_else(|| trimmed.strip_suffix(".PDF"))
        .or_else(|| trimmed.strip_suffix(".html"))
        .or_else(|| trimmed.strip_suffix(".HTML"))
        .unwrap_or(trimmed);
    let base = strip_arxiv_version(no_ext).to_ascii_lowercase();
    looks_like_arxiv_id(&base).then_some(base)
}

fn is_arxiv_family_host(host: &str) -> bool {
    let h = host.strip_prefix("www.").unwrap_or(host);
    h == "arxiv.org"
        || h.ends_with(".arxiv.org")
        || h == "ar5iv.org"
        || h.ends_with(".ar5iv.org")
        || h == "arxivb.org"
        || h.ends_with(".arxivb.org")
        || h == "papers.cool"
        || h.ends_with(".papers.cool")
        || h == "arxiv.deeppaper.ai"
        || h.ends_with(".deeppaper.ai")
        || h == "arxiv.science"
        || h.ends_with(".arxiv.science")
        || h == "alphaxiv.org"
        || h.ends_with(".alphaxiv.org")
}

pub(crate) fn is_ephemeral_arxiv_listing_url(raw_url: &str) -> bool {
    let Ok(parsed) = Url::parse(raw_url.trim()) else {
        return false;
    };
    let Some(raw_host) = parsed.host_str() else {
        return false;
    };
    let host = raw_host.trim_end_matches('.').to_ascii_lowercase();
    if !is_arxiv_family_host(&host) {
        return false;
    }
    let path = parsed.path().trim_end_matches('/').to_ascii_lowercase();
    path == "/list"
        || path.starts_with("/list/")
        || path == "/catchup"
        || path.starts_with("/catchup/")
        || path == "/search"
        || path.starts_with("/search/")
        || path.starts_with("/year/")
}

fn extract_id_from_prefixed_rest(rest: &str) -> Option<String> {
    let trimmed = rest.trim_matches('/');
    if trimmed.is_empty() {
        return None;
    }
    if let Some(direct) = clean_candidate_id_segment(trimmed) {
        return Some(direct);
    }
    let mut parts = trimmed.split('/');
    let first = parts.next()?;
    if let Some(modern) = clean_candidate_id_segment(first) {
        return Some(modern);
    }
    if let Some(second) = parts.next() {
        let legacy = format!("{first}/{second}");
        if let Some(id) = clean_candidate_id_segment(&legacy) {
            return Some(id);
        }
    }
    None
}

pub(crate) fn extract_canonical_arxiv_id_from_url(raw_url: &str) -> Option<String> {
    if is_ephemeral_arxiv_listing_url(raw_url) {
        return None;
    }
    let parsed = Url::parse(raw_url.trim()).ok()?;
    let raw_host = parsed
        .host_str()?
        .trim_end_matches('.')
        .to_ascii_lowercase();
    let host = raw_host.strip_prefix("www.").unwrap_or(&raw_host);
    let path = parsed.path().trim_end_matches('/');

    if host == "arxiv.org"
        || host.ends_with(".arxiv.org")
        || host == "ar5iv.org"
        || host.ends_with(".ar5iv.org")
    {
        for prefix in ["/abs/", "/pdf/", "/html/", "/e-print/", "/format/", "/src/"] {
            if let Some(rest) = path.strip_prefix(prefix) {
                return extract_id_from_prefixed_rest(rest);
            }
        }
        return None;
    }

    if host == "papers.cool" || host.ends_with(".papers.cool") {
        return path
            .strip_prefix("/arxiv/")
            .and_then(extract_id_from_prefixed_rest);
    }

    if host == "huggingface.co" || host.ends_with(".huggingface.co") {
        let rest = path.strip_prefix("/papers/")?;
        let first = rest.split('/').next()?;
        return clean_candidate_id_segment(first).filter(|id| looks_like_modern_arxiv_id(id));
    }

    if host == "paperswithcode.co"
        || host.ends_with(".paperswithcode.co")
        || host == "paperswithcode.com"
        || host.ends_with(".paperswithcode.com")
    {
        for (_, v) in parsed.query_pairs() {
            if let Some(id) =
                clean_candidate_id_segment(&v).filter(|s| looks_like_modern_arxiv_id(s))
            {
                return Some(id);
            }
        }
        for seg in path.split('/').filter(|s| !s.is_empty()) {
            if let Some(id) =
                clean_candidate_id_segment(seg).filter(|s| looks_like_modern_arxiv_id(s))
            {
                return Some(id);
            }
        }
        return None;
    }

    if host == "arxivb.org"
        || host.ends_with(".arxivb.org")
        || host == "arxiv.deeppaper.ai"
        || host.ends_with(".deeppaper.ai")
        || host == "arxiv.science"
        || host.ends_with(".arxiv.science")
        || host == "alphaxiv.org"
        || host.ends_with(".alphaxiv.org")
    {
        for prefix in [
            "/abs/",
            "/pdf/",
            "/html/",
            "/paper/",
            "/papers/",
            "/arxiv/",
            "/overview/",
            "/resources/",
        ] {
            if let Some(rest) = path.strip_prefix(prefix)
                && let Some(id) = extract_id_from_prefixed_rest(rest)
            {
                return Some(id);
            }
        }
        return extract_id_from_prefixed_rest(path);
    }

    None
}

fn parse_leading_modern_arxiv_id(s: &str) -> Option<(String, usize)> {
    let bytes = s.as_bytes();
    if bytes.len() < 9 || !bytes[..4].iter().all(u8::is_ascii_digit) || bytes[4] != b'.' {
        return None;
    }
    let mut digits_after = 0usize;
    while 5 + digits_after < bytes.len() && bytes[5 + digits_after].is_ascii_digit() {
        digits_after += 1;
    }
    if !(4..=5).contains(&digits_after) {
        return None;
    }
    let base_end = 5 + digits_after;
    let base = s[..base_end].to_ascii_lowercase();
    let mut end = base_end;
    if end < bytes.len() && matches!(bytes[end], b'v' | b'V') {
        let mut v_digits = 0usize;
        while end + 1 + v_digits < bytes.len() && bytes[end + 1 + v_digits].is_ascii_digit() {
            v_digits += 1;
        }
        if v_digits > 0 {
            end += 1 + v_digits;
        }
    }
    if end < bytes.len() && bytes[end].is_ascii_alphanumeric() {
        return None;
    }
    Some((base, end))
}

pub(crate) fn extract_explicit_arxiv_ids_from_text(text: &str) -> Vec<String> {
    let mut hits: Vec<(usize, String)> = Vec::new();
    for raw_tok in text.split_whitespace() {
        let off = raw_tok.as_ptr() as usize - text.as_ptr() as usize;
        let tok = raw_tok.trim_matches(|c: char| {
            matches!(
                c,
                '(' | ')' | '[' | ']' | '<' | '>' | ',' | ';' | '\'' | '"' | '?' | '!'
            )
        });
        if (tok.starts_with("http://") || tok.starts_with("https://"))
            && let Some(id) = extract_canonical_arxiv_id_from_url(tok)
        {
            hits.push((off, id));
        }
    }
    let low = text.to_ascii_lowercase();
    let mut search_from = 0usize;
    while let Some(rel) = low[search_from..].find("arxiv") {
        let pos = search_from + rel;
        let prev_ok = pos == 0 || !low.as_bytes()[pos - 1].is_ascii_alphanumeric();
        let after_arxiv = pos + 5;
        search_from = after_arxiv;
        if !prev_ok || after_arxiv >= low.len() {
            continue;
        }
        let rest = &text[after_arxiv..];
        let trimmed = rest.trim_start_matches(|c: char| c == ':' || c.is_ascii_whitespace());
        if trimmed.len() < rest.len()
            && let Some((id, _)) = parse_leading_modern_arxiv_id(trimmed)
        {
            hits.push((pos, id));
        }
    }
    hits.sort_by_key(|(off, _)| *off);
    let mut seen = HashSet::new();
    hits.into_iter()
        .filter_map(|(_, id)| seen.insert(id.clone()).then_some(id))
        .collect()
}

pub(crate) fn strip_arxiv_designators_from_query(query: &str) -> String {
    let mut scrubbed = String::with_capacity(query.len());
    for raw_tok in query.split_whitespace() {
        let clean = raw_tok.trim_matches(|c: char| {
            matches!(
                c,
                '(' | ')' | '[' | ']' | '<' | '>' | ',' | ';' | '\'' | '"' | ':' | '?' | '!'
            )
        });
        if (clean.starts_with("http://") || clean.starts_with("https://"))
            && (extract_canonical_arxiv_id_from_url(clean).is_some()
                || is_ephemeral_arxiv_listing_url(clean))
        {
            continue;
        }
        if !scrubbed.is_empty() {
            scrubbed.push(' ');
        }
        scrubbed.push_str(raw_tok);
    }

    let mut out = String::with_capacity(scrubbed.len());
    let low = scrubbed.to_ascii_lowercase();
    let mut i = 0usize;
    while i < scrubbed.len() {
        let prev_ok = i == 0 || !low.as_bytes()[i - 1].is_ascii_alphanumeric();
        if prev_ok && low[i..].starts_with("arxiv") {
            let after = i + 5;
            let next_boundary =
                after >= low.len() || !low.as_bytes()[after].is_ascii_alphanumeric();
            if next_boundary {
                let rest = &scrubbed[after..];
                let sep_trimmed =
                    rest.trim_start_matches(|c: char| c == ':' || c.is_ascii_whitespace());
                if sep_trimmed.len() < rest.len()
                    && let Some((_, id_len)) = parse_leading_modern_arxiv_id(sep_trimmed)
                {
                    let consumed_sep = rest.len() - sep_trimmed.len();
                    i = after + consumed_sep + id_len;
                    out.push(' ');
                    continue;
                }
                i = after;
                out.push(' ');
                continue;
            }
        }
        if prev_ok && let Some((_, id_len)) = parse_leading_modern_arxiv_id(&scrubbed[i..]) {
            i += id_len;
            out.push(' ');
            continue;
        }
        if let Some(ch) = scrubbed[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub(crate) async fn fetch_seeded_arxiv_candidates(
    client: &Client,
    cfg: &FederatedConfig,
    ids: &[String],
) -> Vec<SearchCandidate> {
    if ids.is_empty() || !cfg.enabled {
        return Vec::new();
    }
    let mut parsed: Vec<SearchCandidate> = Vec::new();
    if let Ok(mut url) = Url::parse(&cfg.arxiv_base_url) {
        {
            let mut qp = url.query_pairs_mut();
            qp.append_pair("id_list", &ids.join(","))
                .append_pair("max_results", &ids.len().to_string());
        }
        if let Some(bytes) =
            send_get_capped_with_retry("arxiv_seed", cfg.timeout, MAX_SEARCH_BODY_BYTES, || {
                client
                    .get(url.clone())
                    .header(
                        reqwest::header::USER_AGENT,
                        "research-rs/0.1 (academic-arxiv-seed)",
                    )
                    .timeout(cfg.timeout)
            })
            .await
            && let Ok(xml) = String::from_utf8(bytes)
        {
            parsed = parse_arxiv_atom(&xml);
            for c in &mut parsed {
                c.provider = Some("arxiv".to_string());
            }
        }
    }
    let mut present: HashSet<String> = parsed
        .iter()
        .filter_map(|c| extract_canonical_arxiv_id_from_url(&c.canonical_url))
        .collect();
    for raw_id in ids {
        let canon_id = strip_arxiv_version(raw_id).to_ascii_lowercase();
        if looks_like_arxiv_id(&canon_id) && present.insert(canon_id.clone()) {
            parsed.push(SearchCandidate {
                canonical_url: format!("https://arxiv.org/abs/{canon_id}"),
                title: format!("arXiv:{canon_id}"),
                snippet: String::new(),
                provider: Some("arxiv".to_string()),
                corroboration_count: 1,
                ..Default::default()
            });
        }
    }
    parsed
}
