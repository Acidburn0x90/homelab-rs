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
