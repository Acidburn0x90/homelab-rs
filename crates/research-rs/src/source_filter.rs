use crate::SearchCandidate;
use url::Url;

const WEB_DEV_TOPIC_TERMS: &[&str] = &[
    "html",
    "css",
    "javascript",
    "typescript",
    "ecmascript",
    "document object model",
    " dom ",
    "browser",
    "frontend",
    "front-end",
    "react.js",
    "reactjs",
    "vue.js",
    "vuejs",
    "angular.js",
    "angularjs",
    "svelte",
    "webpack",
    "vitejs",
    "vite ",
    "code splitting",
    "code-splitting",
    "w3c",
    "mdn",
];

const WEB_DEV_DOC_HOSTS: &[&str] = &[
    "developer.mozilla.org",
    "mdn.mozilla.net",
    "w3schools.com",
    "webpack.js.org",
    "vitejs.dev",
    "rollupjs.org",
    "esbuild.github.io",
    "javascript.info",
    "css-tricks.com",
    "developer.chrome.com",
];

const WEB_DEV_DOC_MARKERS: &[&str] = &[
    "canvasrenderingcontext2d",
    "htmlelement",
    "document object model",
    "code splitting",
    "code-splitting",
    "javascript modules",
    "html elements",
    "css grid",
    "css flexbox",
    "flexbox layout",
    "w3schools",
    "/docs/web/",
];

fn topic_is_web_dev(topic: &str) -> bool {
    let low = format!("{} ", topic.to_ascii_lowercase());
    WEB_DEV_TOPIC_TERMS.iter().any(|term| low.contains(term))
}

fn candidate_host(raw_url: &str) -> String {
    let host = Url::parse(raw_url)
        .ok()
        .and_then(|u| {
            u.host_str()
                .map(|h| h.trim_end_matches('.').to_ascii_lowercase())
        })
        .unwrap_or_default();
    host.strip_prefix("www.").unwrap_or(&host).to_string()
}

/// Deterministically rejects web-development documentation that leaks into
/// non-web (academic/systems) topics via ambiguous acronym or keyword matches.
pub(crate) fn is_off_topic_web_dev_candidate(
    topic: &str,
    domain: &str,
    cand: &SearchCandidate,
) -> bool {
    if domain.contains("web") || topic_is_web_dev(topic) {
        return false;
    }
    let is_academic = matches!(
        cand.provider.as_deref(),
        Some("openalex" | "arxiv" | "crossref")
    ) || cand.doi.is_some();
    if is_academic {
        return false;
    }
    let host = candidate_host(&cand.canonical_url);
    if WEB_DEV_DOC_HOSTS
        .iter()
        .any(|doc_host| host == *doc_host || host.ends_with(&format!(".{doc_host}")))
    {
        return true;
    }
    let hay =
        format!("{} {} {}", cand.canonical_url, cand.title, cand.snippet).to_ascii_lowercase();
    WEB_DEV_DOC_MARKERS
        .iter()
        .any(|marker| hay.contains(marker))
}

fn contains_word_boundary(hay: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let mut search_from = 0usize;
    while let Some(slice) = hay.get(search_from..) {
        let Some(rel) = slice.find(needle) else {
            break;
        };
        let start = search_from + rel;
        let end = start + needle.len();
        let left_ok = hay
            .get(..start)
            .and_then(|s| s.chars().next_back())
            .is_none_or(|c| !c.is_alphanumeric());
        let right_ok = hay
            .get(end..)
            .and_then(|s| s.chars().next())
            .is_none_or(|c| !c.is_alphanumeric());
        if left_ok && right_ok {
            return true;
        }
        search_from = start + needle.chars().next().map_or(1, char::len_utf8);
    }
    false
}

/// Rejects candidates that match ONLY short all-alpha acronyms (e.g. `FDM`)
/// from a topic with >= 2 ordinary terms and zero ordinary word overlap,
/// unless the candidate is an explicitly pinned arXiv ID from the topic.
pub(crate) fn is_acronym_collision_candidate(topic: &str, cand: &SearchCandidate) -> bool {
    let pinned_ids = crate::arxiv::extract_explicit_arxiv_ids_from_text(topic);
    if !pinned_ids.is_empty()
        && let Some(id) = crate::arxiv::extract_canonical_arxiv_id_from_url(&cand.canonical_url)
        && pinned_ids.iter().any(|p| p == &id)
    {
        return false;
    }

    let entities = crate::topic_entity_tokens(topic);
    if entities.is_empty() {
        return false;
    }

    let mut ordinary_tokens: std::collections::HashSet<String> = std::collections::HashSet::new();
    for raw in topic.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-')) {
        let tok = raw
            .trim_matches(|c: char| c == '_' || c == '-')
            .to_ascii_lowercase();
        if tok.len() >= 3
            && !crate::RELEVANCE_STOPWORDS.contains(&tok.as_str())
            && !tok.chars().all(|c| c.is_ascii_digit())
            && !entities.contains(&tok)
        {
            ordinary_tokens.insert(tok);
        }
    }
    if ordinary_tokens.len() < 2 {
        return false;
    }

    let hay =
        format!("{} {} {}", cand.title, cand.canonical_url, cand.snippet).to_ascii_lowercase();
    let matched_entities: Vec<&String> = entities
        .iter()
        .filter(|tok| contains_word_boundary(&hay, tok.as_str()))
        .collect();
    if matched_entities.is_empty() {
        return false;
    }
    let only_short_acronyms = matched_entities
        .iter()
        .all(|tok| tok.len() <= 4 && tok.bytes().all(|b| b.is_ascii_alphabetic()));
    if !only_short_acronyms {
        return false;
    }
    let ordinary_hits = ordinary_tokens
        .iter()
        .filter(|tok| contains_word_boundary(&hay, tok.as_str()))
        .count();
    ordinary_hits == 0
}

/// Detects redirect/interstitial or ultra-short HTML stubs that carry less
/// signal than the search engine snippet.
pub(crate) fn is_redirect_or_stub_excerpt(text: &str) -> bool {
    let trimmed = text.trim();
    let char_len = trimmed.chars().count();
    if char_len < 60 {
        return true;
    }
    if char_len < 220 {
        let low = trimmed.to_ascii_lowercase();
        return [
            "redirecting",
            "301 moved",
            "moved permanently",
            "enable javascript",
            "javascript is required",
            "please wait while",
        ]
        .iter()
        .any(|m| low.contains(m));
    }
    false
}
