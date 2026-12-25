use crate::SearchCandidate;
use crate::http_retry::{MAX_SEARCH_BODY_BYTES, send_get_capped_with_retry};
use homelab_core::{canonicalize_url, html_to_clean_text, is_junk_host, source_host_tier};
use reqwest::Client;
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;
use std::time::UNIX_EPOCH;
use url::Url;

pub(crate) const FEDERATED_TIMEOUT: Duration = Duration::from_secs(5);
pub(crate) const EUROPEPMC_TIMEOUT: Duration = Duration::from_secs(10);
pub(crate) const EARLY_BARRIER_RAW_CANDIDATES: usize = 100;
pub(crate) const EARLY_BARRIER_PROVIDERS: usize = 3;
pub(crate) const EARLY_BARRIER_GRACE: Duration = Duration::from_millis(450);
const MAX_SNIPPET_CHARS: usize = 700;
pub(crate) const DEFAULT_OPENALEX_MAILTO: &str = "research-rs@localhost";

#[derive(Debug, Clone, Default, Serialize)]
pub(crate) struct RetrievalStats {
    pub(crate) federated_enabled: bool,
    pub(crate) raw_candidates: usize,
    pub(crate) unique_candidates: usize,
    pub(crate) selected_candidates: usize,
    pub(crate) elapsed_ms: u64,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(crate) early_cutoff: bool,
    pub(crate) provider_counts: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FederatedRoute {
    pub(crate) openalex: bool,
    pub(crate) arxiv: bool,
    pub(crate) crossref: bool,
    pub(crate) hn_algolia: bool,
    pub(crate) wikipedia: bool,
    pub(crate) wikinews: bool,
    pub(crate) europepmc: bool,
    pub(crate) pulse: bool,
    pub(crate) brave: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct FederatedConfig {
    pub(crate) enabled: bool,
    pub(crate) openalex_base_url: String,
    pub(crate) openalex_mailto: Option<String>,
    pub(crate) arxiv_base_url: String,
    pub(crate) crossref_base_url: String,
    pub(crate) hn_base_url: String,
    pub(crate) wikipedia_api_url: String,
    pub(crate) wikinews_api_url: String,
    pub(crate) europepmc_base_url: String,
    pub(crate) pulse_db_path: Option<PathBuf>,
    pub(crate) brave_base_url: String,
    pub(crate) brave_api_key: Option<String>,
    pub(crate) timeout: Duration,
    pub(crate) early_barrier_raw: usize,
    pub(crate) early_barrier_providers: usize,
    pub(crate) early_barrier_grace: Duration,
}

impl FederatedConfig {
    pub(crate) fn from_env_for(searxng_url: &str) -> Self {
        let home = env::var_os("HOME")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from("."));
        Self::from_sources(&home, |k| env::var(k).ok(), searxng_url)
    }

    pub(crate) fn from_sources<F>(home: &Path, get_env: F, searxng_url: &str) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let enabled = resolve_federated_enabled(
            get_env("RESEARCH_FEDERATED_PROVIDERS").as_deref(),
            searxng_url,
        );
        let openalex_mailto = Some(
            get_env("RESEARCH_OPENALEX_MAILTO")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| DEFAULT_OPENALEX_MAILTO.to_string()),
        );
        let pulse_db_path = Some(
            get_env("RESEARCH_PULSE_DB")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    home.join(".local")
                        .join("state")
                        .join("atlas")
                        .join("pulse.db")
                }),
        );
        let brave_api_key = get_env("BRAVE_SEARCH_API_KEY")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                let path = home
                    .join(".config")
                    .join("keys")
                    .join("brave_search_api_key");
                fs::read_to_string(path)
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            });
        Self {
            enabled,
            openalex_base_url: "https://api.openalex.org/works".to_string(),
            openalex_mailto,
            arxiv_base_url: "https://export.arxiv.org/api/query".to_string(),
            crossref_base_url: "https://api.crossref.org/works".to_string(),
            hn_base_url: "https://hn.algolia.com/api/v1/search".to_string(),
            wikipedia_api_url: "https://en.wikipedia.org/w/api.php".to_string(),
            wikinews_api_url: "https://en.wikinews.org/w/api.php".to_string(),
            europepmc_base_url: "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
                .to_string(),
            pulse_db_path,
            brave_base_url: "https://api.search.brave.com/res/v1/web/search".to_string(),
            brave_api_key,
            timeout: FEDERATED_TIMEOUT,
            early_barrier_raw: EARLY_BARRIER_RAW_CANDIDATES,
            early_barrier_providers: EARLY_BARRIER_PROVIDERS,
            early_barrier_grace: EARLY_BARRIER_GRACE,
        }
    }
}

pub(crate) fn is_loopback_url(raw: &str) -> bool {
    let Ok(parsed) = Url::parse(raw) else {
        return false;
    };
    match parsed.host() {
        Some(url::Host::Domain(d)) => d.eq_ignore_ascii_case("localhost"),
        Some(url::Host::Ipv4(v4)) => v4.is_loopback(),
        Some(url::Host::Ipv6(v6)) => v6.is_loopback(),
        None => false,
    }
}

pub(crate) fn resolve_federated_enabled(env_val: Option<&str>, searxng_url: &str) -> bool {
    if let Some(raw) = env_val {
        let norm = raw.trim().to_ascii_lowercase();
        if matches!(norm.as_str(), "0" | "false" | "off" | "no") {
            return false;
        }
        if matches!(norm.as_str(), "1" | "true" | "on" | "yes") {
            return true;
        }
    }
    !is_loopback_url(searxng_url)
}

fn polite_user_agent(mailto: Option<&str>) -> String {
    match mailto.map(str::trim).filter(|s| !s.is_empty()) {
        Some(addr) => format!("research-rs/0.1 (mailto:{addr})"),
        None => "research-rs/0.1 (academic-federated-retrieval)".to_string(),
    }
}

/// Removes `site:domain` / `-site:domain` search operators before forwarding a query to
/// structured APIs whose engines do not understand web-search operators.
pub(crate) fn strip_site_operators(query: &str) -> String {
    query
        .split_whitespace()
        .filter(|tok| {
            let low = tok.to_ascii_lowercase();
            let without_negation = low.strip_prefix('-').unwrap_or(&low);
            !without_negation.starts_with("site:")
        })
        .collect::<Vec<_>>()
        .join(" ")
}

pub(crate) fn extract_arxiv_id(raw_url: &str) -> Option<String> {
    crate::arxiv::extract_canonical_arxiv_id_from_url(raw_url)
}

pub(crate) fn extract_arxiv_id_from_doi(doi: &str) -> Option<String> {
    let norm = normalize_doi(doi)?;
    let rest = norm.strip_prefix("10.48550/arxiv.")?;
    let base = crate::arxiv::strip_arxiv_version(rest).to_ascii_lowercase();
    crate::arxiv::looks_like_arxiv_id(&base).then_some(base)
}

pub(crate) fn normalize_doi(raw: &str) -> Option<String> {
    let mut s = raw.trim();
    for prefix in [
        "https://doi.org/",
        "http://doi.org/",
        "https://dx.doi.org/",
        "http://dx.doi.org/",
        "doi:",
        "DOI:",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim();
            break;
        }
    }
    let s = s
        .split(['#', '?'])
        .next()
        .unwrap_or(s)
        .trim()
        .trim_end_matches(['/', '.']);
    let lower = s.to_ascii_lowercase();
    if lower.starts_with("10.") && lower.contains('/') && lower.len() >= 7 {
        Some(lower)
    } else {
        None
    }
}

fn extract_doi_from_url(raw_url: &str) -> Option<String> {
    let parsed = Url::parse(raw_url.trim()).ok()?;
    let host = parsed
        .host_str()?
        .trim_end_matches('.')
        .to_ascii_lowercase();
    if host == "doi.org" || host == "dx.doi.org" {
        normalize_doi(parsed.path().trim_start_matches('/'))
    } else {
        None
    }
}

/// Rewrites `https://arxiv.org/abs/<id>` or `/pdf/<id>[.pdf]` to `https://arxiv.org/html/<id>`
/// so `fetch_page_excerpt` can attempt full-text LaTeXML extraction first.
pub(crate) fn arxiv_html_url_for(raw_url: &str) -> Option<String> {
    let parsed = Url::parse(raw_url.trim()).ok()?;
    let host = parsed
        .host_str()?
        .trim_end_matches('.')
        .to_ascii_lowercase();
    if host != "arxiv.org" && !host.ends_with(".arxiv.org") {
        return None;
    }
    let path = parsed.path().trim_end_matches('/');
    if !(path.starts_with("/abs/") || path.starts_with("/pdf/")) {
        return None;
    }
    let id = extract_arxiv_id(raw_url)?;
    Some(format!("https://arxiv.org/html/{id}"))
}

pub(crate) fn is_arxiv_html_url(raw_url: &str) -> bool {
    let Ok(parsed) = Url::parse(raw_url.trim()) else {
        return false;
    };
    let Some(host) = parsed.host_str() else {
        return false;
    };
    let host_low = host.trim_end_matches('.').to_ascii_lowercase();
    (host_low == "arxiv.org" || host_low.ends_with(".arxiv.org"))
        && parsed.path().starts_with("/html/")
}

fn find_ascii_ci_tag_open(html: &str, tag_prefix: &str) -> Option<usize> {
    let h = html.as_bytes();
    let needle = tag_prefix.as_bytes();
    if needle.is_empty() || h.len() < needle.len() {
        return None;
    }
    let mut i = 0;
    while i + needle.len() <= h.len() {
        if h[i..i + needle.len()].eq_ignore_ascii_case(needle) {
            let next = h.get(i + needle.len()).copied();
            if matches!(
                next,
                None | Some(b'>' | b' ' | b'\t' | b'\n' | b'\r' | b'/')
            ) {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

fn find_latexml_page_main_start(html: &str) -> Option<usize> {
    let h = html.as_bytes();
    let needle = b"ltx_page_main";
    if h.len() < needle.len() {
        return None;
    }
    let mut i = 0;
    while i + needle.len() <= h.len() {
        if h[i..i + needle.len()].eq_ignore_ascii_case(needle) {
            // Walk backward to the opening `<` of the enclosing element without crossing `>`.
            let mut j = i;
            while j > 0 {
                j -= 1;
                if h[j] == b'>' {
                    break;
                }
                if h[j] == b'<' {
                    return Some(j);
                }
            }
        }
        i += 1;
    }
    None
}

fn find_ltx_title_h1_in_article(article_html: &str) -> Option<usize> {
    let limit = find_ascii_ci_tag_open(article_html, "</article").unwrap_or(article_html.len());
    let scope = &article_html[..limit];
    let bytes = scope.as_bytes();
    let mut i = 0usize;
    while i + 3 <= bytes.len() {
        if bytes[i..i + 3].eq_ignore_ascii_case(b"<h1") {
            let next = bytes.get(i + 3).copied();
            if matches!(next, Some(b' ' | b'\t' | b'\n' | b'\r'))
                && let Some(gt_rel) = bytes[i + 3..].iter().position(|&b| b == b'>')
            {
                let tag_open = &scope[i..i + 3 + gt_rel + 1];
                let tag_low = tag_open.to_ascii_lowercase();
                if tag_low.contains("class=") && tag_low.contains("ltx_title") {
                    return Some(i);
                }
                i += 3 + gt_rel + 1;
                continue;
            }
        }
        i += 1;
    }
    None
}

/// For arXiv LaTeXML HTML pages, slices `html` starting at `<h1 class="ltx_title...">` inside
/// `<article>` when present (stripping residual `\geometry` or LaTeXML preamble warnings),
/// falling back to `<article` or `ltx_page_main` so navigation/license boilerplate does not
/// consume `MAX_PAGE_CHARS`.
pub(crate) fn trim_latexml_boilerplate(html: &str) -> &str {
    if let Some(pos) = find_ascii_ci_tag_open(html, "<article") {
        let article_slice = &html[pos..];
        if let Some(h1_rel) = find_ltx_title_h1_in_article(article_slice) {
            return &article_slice[h1_rel..];
        }
        return article_slice;
    }
    if let Some(pos) = find_latexml_page_main_start(html) {
        return &html[pos..];
    }
    html
}

/// Selects federated providers based on topic and domain.
/// Skips academic indexes (OpenAlex, arXiv, Crossref) strictly on genuine local hardware,
/// Linux, and homelab troubleshooting queries unless academic/research intent is present,
/// while preserving academic providers for systems/networking research mentioning
/// `tailscale`, `wireguard`, `openzfs`, `zfs`, `ebpf`, or `kernel`.
pub(crate) fn route_federated_providers(
    topic: &str,
    domain: &str,
    has_brave: bool,
) -> FederatedRoute {
    let tl = topic.to_ascii_lowercase();
    const ACADEMIC_INTENT: &[&str] = &[
        "paper",
        "arxiv",
        "survey",
        "benchmark",
        "literature",
        "citation",
        "doi",
        "algorithm",
        "theorem",
        "proof",
        "stochastic",
        "queuing",
        "queueing",
        "formal verification",
        "formal methods",
        "verification",
        "neural",
        "transformer",
        "llm",
        "quantization",
        "speculative decoding",
        "eval harness",
        "evaluate",
        "evaluation",
        "analyze",
        "analysis",
        "synthesize",
        "synthesis",
        "investigate",
        "model ",
        "modeling",
        "modelling",
        "comparative",
        "empirical",
        "throughput",
        "latency",
        "p99",
        "write amplification",
        "heuristic",
        "scheduling",
        "cache coherence",
        "coherency",
        "io_uring",
        "async runtime",
        "concurrency",
        "sparse inference",
        "isolation",
        "telemetry",
        "vulnerability",
        "compiler",
        "ebpf",
        "kernel",
        "quic",
        "rf mesh",
        "tradeoff",
        "trade-off",
    ];
    let has_academic_intent = matches!(
        domain,
        "ai-and-ml" | "agentic-engineering" | "math-and-theory" | "math-and-simulations"
    ) || ACADEMIC_INTENT.iter().any(|kw| tl.contains(kw));

    // Strictly local admin / hardware / distro tooling (still overridden by academic intent).
    const STRICT_LOCAL_OPS_KEYWORDS: &[&str] = &[
        "idrac",
        "ipmi",
        "ipmitool",
        "poweredge",
        "r740",
        "hba330",
        "perc",
        "hyprland",
        "xdg-desktop-portal",
        "pipewire",
        "arch linux",
        "archwiki",
        "pacman",
        "mkinitcpio",
        "journalctl",
        "polkit",
        "udev",
        "smartctl",
        "nvme-cli",
        "fstab",
        "syncthing",
        "netplan",
        "networkmanager",
    ];
    // Dual-use systems/networking subjects: only treated as local ops when paired with
    // explicit troubleshooting/configuration signals and no academic intent.
    const DUAL_USE_OPS_KEYWORDS: &[&str] = &[
        "openzfs",
        "zpool",
        "zfs",
        "btrfs",
        "mdadm",
        "luks",
        "tailscale",
        "wireguard",
        "systemd",
        "docker compose",
        "podman",
        "proxmox",
        "truenas",
        "nftables",
        "iptables",
        "ufw",
        "openssh",
        "sshd",
        "wayland",
        "wlroots",
    ];
    const TROUBLESHOOTING_SIGNALS: &[&str] = &[
        "troubleshoot",
        "config",
        "configure",
        "setup",
        "install",
        "fix",
        "error",
        "not working",
        "fan speed",
        "firewall",
        "broken",
        "crash",
        "permission denied",
    ];

    let has_strict_local_ops = STRICT_LOCAL_OPS_KEYWORDS.iter().any(|kw| tl.contains(kw));
    let has_dual_use_ops = DUAL_USE_OPS_KEYWORDS.iter().any(|kw| tl.contains(kw));
    let has_troubleshooting = TROUBLESHOOTING_SIGNALS.iter().any(|kw| tl.contains(kw));

    let is_local_ops = !has_academic_intent
        && (has_strict_local_ops
            || (has_troubleshooting
                && (has_dual_use_ops
                    || matches!(domain, "systems-and-hardware" | "networking-and-protocols"))));

    FederatedRoute {
        openalex: !is_local_ops,
        arxiv: !is_local_ops,
        crossref: !is_local_ops,
        hn_algolia: true,
        wikipedia: true,
        wikinews: !is_local_ops,
        europepmc: !is_local_ops,
        pulse: true,
        brave: has_brave,
    }
}

fn normalize_candidate_url(raw_url: &str, doi_opt: Option<&str>) -> Option<String> {
    if crate::arxiv::is_ephemeral_arxiv_listing_url(raw_url) {
        return None;
    }
    if let Some(id) =
        extract_arxiv_id(raw_url).or_else(|| doi_opt.and_then(extract_arxiv_id_from_doi))
    {
        return Some(format!("https://arxiv.org/abs/{id}"));
    }
    let (canonical, host_lower, path_lower) = canonicalize_url(raw_url);
    if !(canonical.starts_with("http://") || canonical.starts_with("https://")) {
        return None;
    }
    if is_junk_host(&host_lower, &path_lower) || path_lower.ends_with(".pdf") {
        return None;
    }
    Some(canonical)
}

fn collapse_and_cap(raw: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(raw.len().min(max_chars));
    let mut chars = 0usize;
    let mut pending_space = false;
    for ch in raw.chars() {
        if ch.is_whitespace() {
            if chars > 0 {
                pending_space = true;
            }
            continue;
        }
        if pending_space {
            if chars + 1 >= max_chars {
                break;
            }
            out.push(' ');
            chars += 1;
            pending_space = false;
        }
        if chars >= max_chars {
            break;
        }
        out.push(ch);
        chars += 1;
    }
    out
}

pub(crate) fn decode_openalex_inverted_index(val: &Value, max_chars: usize) -> String {
    let Some(map) = val.as_object() else {
        return String::new();
    };
    let mut tokens: Vec<(usize, &str)> = Vec::new();
    for (word, positions) in map {
        let Some(arr) = positions.as_array() else {
            continue;
        };
        for pos_val in arr {
            if let Some(pos) = pos_val.as_u64()
                && pos <= 4096
            {
                tokens.push((pos as usize, word.as_str()));
                if tokens.len() >= 1024 {
                    break;
                }
            }
        }
        if tokens.len() >= 1024 {
            break;
        }
    }
    if tokens.is_empty() {
        return String::new();
    }
    tokens.sort_by_key(|(pos, _)| *pos);
    let mut joined = String::with_capacity(max_chars.min(1024));
    for (idx, (_, word)) in tokens.into_iter().enumerate() {
        if idx > 0 {
            joined.push(' ');
        }
        joined.push_str(word);
        if joined.len() >= max_chars.saturating_mul(2) {
            break;
        }
    }
    collapse_and_cap(&joined, max_chars)
}

fn decode_xml_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'&'
            && let Some(semi_rel) = bytes[i + 1..].iter().take(12).position(|&b| b == b';')
        {
            let entity = &input[i + 1..i + 1 + semi_rel];
            let decoded = match entity {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                    u32::from_str_radix(&entity[2..], 16)
                        .ok()
                        .and_then(char::from_u32)
                }
                _ if entity.starts_with('#') => {
                    entity[1..].parse::<u32>().ok().and_then(char::from_u32)
                }
                _ => None,
            };
            if let Some(ch) = decoded {
                out.push(ch);
                i += semi_rel + 2;
                continue;
            }
        }
        let Some(ch) = input[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn extract_xml_tag(block: &str, tag: &str) -> Option<String> {
    let open_prefix = format!("<{tag}");
    let close_tag = format!("</{tag}>");
    let mut search_from = 0usize;
    while let Some(rel) = block[search_from..].find(&open_prefix) {
        let start = search_from + rel;
        let after_name = start + open_prefix.len();
        let next_byte = block.as_bytes().get(after_name).copied();
        if !matches!(next_byte, Some(b'>' | b' ' | b'\t' | b'\n' | b'\r' | b'/')) {
            search_from = after_name;
            continue;
        }
        let open_end_rel = block[after_name..].find('>')?;
        let open_end = after_name + open_end_rel;
        if block.as_bytes().get(open_end.saturating_sub(1)) == Some(&b'/') {
            return None;
        }
        let content_start = open_end + 1;
        let close_rel = block[content_start..].find(&close_tag)?;
        let raw_inner = block[content_start..content_start + close_rel].trim();
        let inner = raw_inner
            .strip_prefix("<![CDATA[")
            .and_then(|s| s.strip_suffix("]]>"))
            .unwrap_or(raw_inner);
        return Some(decode_xml_entities(inner));
    }
    None
}

pub(crate) fn parse_arxiv_atom(xml: &str) -> Vec<SearchCandidate> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while let Some(entry_rel) = xml[cursor..].find("<entry") {
        let entry_start = cursor + entry_rel;
        let after_tag = entry_start + "<entry".len();
        if !matches!(
            xml.as_bytes().get(after_tag).copied(),
            Some(b'>' | b' ' | b'\t' | b'\n' | b'\r')
        ) {
            cursor = after_tag;
            continue;
        }
        let Some(end_rel) = xml[entry_start..].find("</entry>") else {
            break;
        };
        let block = &xml[entry_start..entry_start + end_rel + "</entry>".len()];
        cursor = entry_start + end_rel + "</entry>".len();

        let Some(raw_id) = extract_xml_tag(block, "id") else {
            continue;
        };
        let doi = extract_xml_tag(block, "arxiv:doi").and_then(|d| normalize_doi(&d));
        let Some(canonical_url) = normalize_candidate_url(&raw_id, doi.as_deref()) else {
            continue;
        };
        let title = extract_xml_tag(block, "title")
            .map(|t| collapse_and_cap(&t, 280))
            .filter(|t| !t.is_empty())
            .unwrap_or_else(|| canonical_url.clone());
        let snippet = extract_xml_tag(block, "summary")
            .map(|s| collapse_and_cap(&s, MAX_SNIPPET_CHARS))
            .unwrap_or_default();
        let publication_year = extract_xml_tag(block, "published")
            .and_then(|p| p.get(0..4).and_then(|y| y.parse::<u32>().ok()));

        out.push(SearchCandidate {
            canonical_url,
            title,
            snippet,
            provider: Some("arxiv".to_string()),
            citation_count: None,
            hn_points: None,
            corroboration_count: 1,
            doi,
            publication_year,
        });
    }
    out
}

const ACADEMIC_STOPWORDS: &[&str] = &[
    "arxiv",
    "a",
    "an",
    "the",
    "and",
    "or",
    "of",
    "in",
    "on",
    "to",
    "for",
    "with",
    "by",
    "at",
    "from",
    "into",
    "over",
    "under",
    "between",
    "across",
    "within",
    "during",
    "against",
    "without",
    "through",
    "about",
    "than",
    "that",
    "this",
    "these",
    "those",
    "how",
    "what",
    "why",
    "when",
    "where",
    "which",
    "who",
    "does",
    "do",
    "did",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "can",
    "could",
    "will",
    "would",
    "should",
    "may",
    "might",
    "its",
    "their",
    "our",
    "your",
    "vs",
    "versus",
    "using",
    "via",
    "survey",
    "evaluate",
    "evaluating",
    "evaluation",
    "analyze",
    "analyzing",
    "analysis",
    "synthesize",
    "synthesizing",
    "synthesis",
    "investigate",
    "investigating",
    "model",
    "modeling",
    "modelling",
    "develop",
    "developing",
    "design",
    "designing",
    "compile",
    "compare",
    "comparing",
    "compared",
    "comparison",
    "optimize",
    "optimizing",
    "optimization",
    "improve",
    "improving",
    "measure",
    "measuring",
    "predict",
    "predicting",
    "define",
    "defining",
    "ensure",
    "ensuring",
    "enforce",
    "enforcing",
    "apply",
    "applying",
    "study",
    "guide",
    "best",
    "practices",
    "modern",
    "diverse",
    "varying",
    "home",
    "lab",
    "homelab",
    "local",
    "conditions",
    "implementations",
    "implementation",
    "workflows",
    "workflow",
    "strategies",
    "strategy",
    "mechanisms",
    "mechanism",
    "methods",
    "method",
    "framework",
    "frameworks",
    "pipeline",
    "pipelines",
    "impact",
    "effect",
    "effects",
    "metrics",
    "metric",
    "approaches",
    "approach",
    "techniques",
    "technique",
    "automated",
    "authorized",
    "lightweight",
    "based",
    "driven",
    "level",
    "assisted",
    "single",
    "multiple",
    "stored",
    "operates",
    "mode",
    "hardware",
    "controls",
    "networks",
    "datasets",
    "speed",
    "parameter",
];

const ACADEMIC_TECH_TERMS: &[&str] = &[
    "rust",
    "linux",
    "tokio",
    "glommio",
    "monoio",
    "kernel",
    "async",
    "queueing",
    "queuing",
    "stochastic",
    "verification",
    "formal",
    "amplification",
    "write",
    "throughput",
    "latency",
    "isolation",
    "inference",
    "sparse",
    "scheduling",
    "cache",
    "coherence",
    "coherency",
    "quantization",
    "speculative",
    "decoding",
    "tunnel",
    "wireguard",
    "tailscale",
    "compiler",
    "telemetry",
    "embedded",
    "thermal",
    "simulation",
    "memory",
    "stripe",
    "storage",
    "mesh",
    "security",
    "vulnerability",
    "protocol",
    "benchmark",
    "benchmarks",
    "scheduler",
    "runtime",
];

fn normalize_academic_token(raw: &str) -> Option<String> {
    let stripped_poss = raw
        .strip_suffix("'s")
        .or_else(|| raw.strip_suffix("\u{2019}s"))
        .or_else(|| raw.strip_suffix("'S"))
        .unwrap_or(raw);
    let cleaned =
        stripped_poss.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_');
    if cleaned.len() < 2 || cleaned.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }

    let low = cleaned.to_ascii_lowercase();
    if ACADEMIC_STOPWORDS.contains(&low.as_str()) {
        return None;
    }

    if let Some((left, right)) = cleaned.split_once('-') {
        let left_low = left.to_ascii_lowercase();
        let right_low = right.to_ascii_lowercase();
        if matches!(
            right_low.as_str(),
            "based" | "driven" | "assisted" | "level" | "oriented" | "focused" | "aware"
        ) {
            if left.len() >= 2 && !ACADEMIC_STOPWORDS.contains(&left_low.as_str()) {
                return Some(if left_low == "openzfs" {
                    "ZFS".to_string()
                } else {
                    left.to_string()
                });
            }
            return None;
        }
        if matches!(
            left_low.as_str(),
            "high"
                | "low"
                | "real"
                | "cross"
                | "multi"
                | "long"
                | "short"
                | "full"
                | "fine"
                | "non"
                | "self"
                | "zero"
                | "single"
                | "dual"
                | "auto"
        ) {
            if matches!(
                right_low.as_str(),
                "time"
                    | "domain"
                    | "noise"
                    | "mode"
                    | "end"
                    | "step"
                    | "hop"
                    | "shot"
                    | "rate"
                    | "side"
                    | "wide"
                    | "scale"
            ) {
                return None;
            }
            if right.len() >= 2 && !ACADEMIC_STOPWORDS.contains(&right_low.as_str()) {
                return Some(right.to_string());
            }
            return None;
        }
    }

    if low == "openzfs" {
        return Some("ZFS".to_string());
    }
    Some(cleaned.to_string())
}

fn extract_academic_tokens(query: &str) -> Vec<(u8, usize, String)> {
    let stripped_query = crate::arxiv::strip_arxiv_designators_from_query(query);
    let mut seen: HashSet<String> = HashSet::new();
    let mut out = Vec::new();
    for (idx, raw) in stripped_query
        .split(|c: char| c.is_whitespace() || c == '/' || c == ':')
        .filter(|s| !s.is_empty())
        .enumerate()
    {
        let Some(tok) = normalize_academic_token(raw) else {
            continue;
        };
        let low = tok.to_ascii_lowercase();
        if !seen.insert(low.clone()) {
            continue;
        }
        let has_underscore = tok.contains('_');
        let has_internal_upper = tok.chars().any(|c| c.is_ascii_lowercase())
            && tok.chars().skip(1).any(|c| c.is_ascii_uppercase());
        let is_all_upper = tok.len() >= 3 && tok.chars().all(|c| c.is_ascii_uppercase());
        let has_digit = tok.chars().any(|c| c.is_ascii_digit());
        let tier = if has_underscore || has_internal_upper || is_all_upper || has_digit {
            3
        } else if (idx > 0 && tok.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
            || ACADEMIC_TECH_TERMS.contains(&low.as_str())
        {
            2
        } else {
            1
        };
        out.push((tier, idx, tok));
    }
    out
}

fn select_top_tokens(tokens: &[(u8, usize, String)], max_terms: usize) -> String {
    if tokens.is_empty() || max_terms == 0 {
        return String::new();
    }
    let mut ranked: Vec<&(u8, usize, String)> = tokens.iter().collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ranked.truncate(max_terms);
    ranked.sort_by_key(|t| t.1);
    ranked
        .into_iter()
        .map(|t| t.2.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Deterministically distills long natural-language prompts into compact high-signal
/// academic search queries so OpenAlex/Crossref avoid 0-hit multi-term AND cliffs.
pub(crate) fn concise_academic_query(query: &str, max_terms: usize) -> String {
    let stripped = crate::arxiv::strip_arxiv_designators_from_query(&strip_site_operators(query));
    let trimmed = stripped.trim();
    if trimmed.is_empty() || max_terms == 0 {
        return String::new();
    }
    let tokens = extract_academic_tokens(trimmed);
    if tokens.is_empty() {
        return trimmed
            .split_whitespace()
            .take(max_terms)
            .collect::<Vec<_>>()
            .join(" ");
    }
    select_top_tokens(&tokens, max_terms)
}

/// Splits long cross-domain academic prompts into up to 2 complementary keyword facets
/// (each <= `max_terms_per_facet`) so academic APIs retrieve papers covering both sub-topics.
pub(crate) fn distill_academic_facets(query: &str, max_terms_per_facet: usize) -> Vec<String> {
    let stripped = crate::arxiv::strip_arxiv_designators_from_query(&strip_site_operators(query));
    let trimmed = stripped.trim();
    if trimmed.is_empty() || max_terms_per_facet == 0 {
        return Vec::new();
    }
    let tokens = extract_academic_tokens(trimmed);
    if tokens.is_empty() {
        let fb = concise_academic_query(trimmed, max_terms_per_facet);
        return if fb.is_empty() { Vec::new() } else { vec![fb] };
    }
    if tokens.len() <= max_terms_per_facet {
        return vec![
            tokens
                .into_iter()
                .map(|(_, _, t)| t)
                .collect::<Vec<_>>()
                .join(" "),
        ];
    }
    let second_entity_pos = tokens
        .iter()
        .enumerate()
        .filter(|(_, (tier, _, _))| *tier == 3)
        .nth(1)
        .map(|(pos, _)| pos);
    let mid = match second_entity_pos {
        Some(pos) if pos >= 2 && tokens.len().saturating_sub(pos) >= 3 => pos,
        _ => tokens.len() / 2,
    };
    let mut facets = Vec::with_capacity(2);
    for half in [&tokens[..mid], &tokens[mid..]] {
        let q = select_top_tokens(half, max_terms_per_facet);
        if !q.is_empty() && !facets.iter().any(|e: &String| e.eq_ignore_ascii_case(&q)) {
            facets.push(q);
        }
    }
    facets
}

/// Builds a targeted arXiv Atom `search_query` string.
/// Short queries stay compact (`all:<terms>`), while long natural-language prompts are
/// distilled into Boolean facet pairs `(all:t1 AND all:t2) OR (all:t3 AND all:t4)` so
/// arXiv's parser does not bind `all:` solely to a leading filler verb like `Survey`.
pub(crate) fn build_arxiv_search_query(query: &str) -> String {
    let stripped = crate::arxiv::strip_arxiv_designators_from_query(&strip_site_operators(query));
    let trimmed = stripped.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let raw_words = trimmed.split_whitespace().count();
    let facets = distill_academic_facets(trimmed, 3);
    if facets.is_empty() {
        let clean = sanitize_arxiv_query(trimmed);
        return if clean.is_empty() {
            String::new()
        } else {
            format!("all:{clean}")
        };
    }
    if raw_words <= 4 && facets.len() == 1 {
        let clean = sanitize_arxiv_query(&facets[0]);
        return if clean.is_empty() {
            String::new()
        } else {
            format!("all:{clean}")
        };
    }

    let mut clauses: Vec<String> = Vec::with_capacity(2);
    for facet in facets.iter().take(2) {
        let terms: Vec<String> = facet
            .split_whitespace()
            .map(sanitize_arxiv_query)
            .filter(|t| !t.is_empty() && !t.contains(' '))
            .take(2)
            .collect();
        if terms.len() >= 2 {
            clauses.push(format!("(all:{} AND all:{})", terms[0], terms[1]));
        } else if let Some(single) = terms.first() {
            clauses.push(format!("all:{single}"));
        }
    }
    if clauses.is_empty() {
        let clean = sanitize_arxiv_query(trimmed);
        if clean.is_empty() {
            String::new()
        } else {
            format!("all:{clean}")
        }
    } else if clauses.len() == 1 {
        clauses.remove(0)
    } else {
        clauses.join(" OR ")
    }
}

pub(crate) async fn openalex_search(
    client: &Client,
    cfg: &FederatedConfig,
    query: &str,
) -> Vec<SearchCandidate> {
    let max_terms = if query.split_whitespace().count() > 4 {
        3
    } else {
        4
    };
    let distilled = concise_academic_query(query, max_terms);
    if distilled.is_empty() {
        return Vec::new();
    }
    let Ok(mut url) = Url::parse(&cfg.openalex_base_url) else {
        return Vec::new();
    };
    {
        let mut qp = url.query_pairs_mut();
        qp.append_pair("search", &distilled)
            .append_pair("per-page", "25")
            .append_pair(
                "select",
                "id,doi,title,display_name,publication_year,cited_by_count,abstract_inverted_index,primary_location,open_access,best_oa_location",
            );
        if let Some(mailto) = cfg.openalex_mailto.as_deref() {
            qp.append_pair("mailto", mailto);
        }
    }

    let ua = polite_user_agent(cfg.openalex_mailto.as_deref());
    let Some(bytes) =
        send_get_capped_with_retry("openalex", cfg.timeout, MAX_SEARCH_BODY_BYTES, || {
            client
                .get(url.clone())
                .header(reqwest::header::USER_AGENT, &ua)
                .timeout(cfg.timeout)
        })
        .await
    else {
        return Vec::new();
    };
    let val: Value = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("[research-rs] openalex JSON parse error: {e}");
            return Vec::new();
        }
    };
    let Some(results) = val.get("results").and_then(Value::as_array) else {
        return Vec::new();
    };

    let mut out = Vec::with_capacity(results.len());
    for item in results {
        let doi = item
            .get("doi")
            .and_then(Value::as_str)
            .and_then(normalize_doi);

        let candidate_urls = [
            item.pointer("/open_access/oa_url").and_then(Value::as_str),
            item.pointer("/best_oa_location/landing_page_url")
                .and_then(Value::as_str),
            item.pointer("/primary_location/landing_page_url")
                .and_then(Value::as_str),
            item.get("doi").and_then(Value::as_str),
            item.get("id").and_then(Value::as_str),
        ];
        let Some(canonical_url) = candidate_urls
            .into_iter()
            .flatten()
            .find_map(|raw| normalize_candidate_url(raw, doi.as_deref()))
        else {
            continue;
        };

        let title = item
            .get("title")
            .or_else(|| item.get("display_name"))
            .and_then(Value::as_str)
            .map(|t| collapse_and_cap(t, 280))
            .filter(|t| !t.is_empty())
            .unwrap_or_else(|| canonical_url.clone());

        let publication_year = item
            .get("publication_year")
            .and_then(Value::as_u64)
            .and_then(|y| u32::try_from(y).ok());
        let citation_count = item.get("cited_by_count").and_then(Value::as_u64);

        let mut snippet = item
            .get("abstract_inverted_index")
            .map(|idx| decode_openalex_inverted_index(idx, MAX_SNIPPET_CHARS))
            .unwrap_or_default();
        if snippet.is_empty() {
            snippet = match (publication_year, citation_count) {
                (Some(y), Some(c)) => format!("OpenAlex work ({y}, {c} citations): {title}"),
                (Some(y), None) => format!("OpenAlex work ({y}): {title}"),
                _ => title.clone(),
            };
        }

        out.push(SearchCandidate {
            canonical_url,
            title,
            snippet,
            provider: Some("openalex".to_string()),
            citation_count,
            hn_points: None,
            corroboration_count: 1,
            doi,
            publication_year,
        });
    }
    out
}

fn sanitize_arxiv_query(query: &str) -> String {
    let cleaned: String = query
        .chars()
        .map(|c| match c {
            ':' | '(' | ')' | '[' | ']' | '"' | '^' | '~' | '*' | '?' | '\\' | '\n' | '\r' => ' ',
            _ => c,
        })
        .collect();
    collapse_and_cap(&cleaned, 200)
}

pub(crate) async fn arxiv_search(
    client: &Client,
    cfg: &FederatedConfig,
    query: &str,
) -> Vec<SearchCandidate> {
    let search_q = build_arxiv_search_query(query);
    if search_q.is_empty() {
        return Vec::new();
    }
    let Ok(mut url) = Url::parse(&cfg.arxiv_base_url) else {
        return Vec::new();
    };
    {
        let mut qp = url.query_pairs_mut();
        qp.append_pair("search_query", &search_q)
            .append_pair("start", "0")
            .append_pair("max_results", "25")
            .append_pair("sortBy", "relevance")
            .append_pair("sortOrder", "descending");
    }

    let ua = polite_user_agent(cfg.openalex_mailto.as_deref());
    let Some(bytes) =
        send_get_capped_with_retry("arxiv", cfg.timeout, MAX_SEARCH_BODY_BYTES, || {
            client
                .get(url.clone())
                .header(reqwest::header::USER_AGENT, &ua)
                .timeout(cfg.timeout)
        })
        .await
    else {
        return Vec::new();
    };
    let Ok(xml) = String::from_utf8(bytes) else {
        eprintln!("[research-rs] arxiv UTF-8 decode error");
        return Vec::new();
    };
    parse_arxiv_atom(&xml)
}

pub(crate) async fn crossref_search(
    client: &Client,
    cfg: &FederatedConfig,
    query: &str,
) -> Vec<SearchCandidate> {
    let distilled = concise_academic_query(query, 5);
    if distilled.is_empty() {
        return Vec::new();
    }
    let Ok(mut url) = Url::parse(&cfg.crossref_base_url) else {
        return Vec::new();
    };
    {
        let mut qp = url.query_pairs_mut();
        qp.append_pair("query", &distilled)
            .append_pair("rows", "20")
            .append_pair(
                "select",
                "DOI,title,URL,is-referenced-by-count,abstract,published,issued",
            );
        if let Some(mailto) = cfg.openalex_mailto.as_deref() {
            qp.append_pair("mailto", mailto);
        }
    }

    let ua = polite_user_agent(cfg.openalex_mailto.as_deref());
    let Some(bytes) =
        send_get_capped_with_retry("crossref", cfg.timeout, MAX_SEARCH_BODY_BYTES, || {
            client
                .get(url.clone())
                .header(reqwest::header::USER_AGENT, &ua)
                .timeout(cfg.timeout)
        })
        .await
    else {
        return Vec::new();
    };
    let val: Value = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("[research-rs] crossref JSON parse error: {e}");
            return Vec::new();
        }
    };
    let Some(items) = val.pointer("/message/items").and_then(Value::as_array) else {
        return Vec::new();
    };

    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let doi = item
            .get("DOI")
            .and_then(Value::as_str)
            .and_then(normalize_doi);
        let fallback_doi_url = doi.as_ref().map(|d| format!("https://doi.org/{d}"));
        let raw_url = item
            .get("URL")
            .and_then(Value::as_str)
            .or(fallback_doi_url.as_deref());
        let Some(canonical_url) = raw_url.and_then(|u| normalize_candidate_url(u, doi.as_deref()))
        else {
            continue;
        };

        let title = item
            .get("title")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_str)
            .map(|t| collapse_and_cap(&html_to_clean_text(t, 280), 280))
            .filter(|t| !t.is_empty())
            .unwrap_or_else(|| canonical_url.clone());

        let citation_count = item.get("is-referenced-by-count").and_then(Value::as_u64);
        let publication_year = item
            .pointer("/published/date-parts/0/0")
            .or_else(|| item.pointer("/issued/date-parts/0/0"))
            .and_then(Value::as_u64)
            .and_then(|y| u32::try_from(y).ok());

        let mut snippet = item
            .get("abstract")
            .and_then(Value::as_str)
            .map(|raw| {
                let clean = html_to_clean_text(raw, MAX_SNIPPET_CHARS);
                clean
                    .strip_prefix("Abstract ")
                    .or_else(|| clean.strip_prefix("ABSTRACT "))
                    .unwrap_or(&clean)
                    .trim()
                    .to_string()
            })
            .unwrap_or_default();
        if snippet.is_empty() {
            snippet = match (publication_year, citation_count) {
                (Some(y), Some(c)) => format!("Crossref DOI work ({y}, {c} citations): {title}"),
                (Some(y), None) => format!("Crossref DOI work ({y}): {title}"),
                _ => title.clone(),
            };
        }

        out.push(SearchCandidate {
            canonical_url,
            title,
            snippet,
            provider: Some("crossref".to_string()),
            citation_count,
            hn_points: None,
            corroboration_count: 1,
            doi,
            publication_year,
        });
    }
    out
}

fn mediawiki_article_url(api_url: &str, title: &str) -> Option<String> {
    let mut url = Url::parse(api_url).ok()?;
    url.set_path(&format!("/wiki/{}", title.replace(' ', "_")));
    url.set_query(None);
    url.set_fragment(None);
    Some(url.to_string())
}

pub(crate) async fn mediawiki_search(
    client: &Client,
    cfg: &FederatedConfig,
    api_base_url: &str,
    query: &str,
    provider: &str,
    label: &str,
) -> Vec<SearchCandidate> {
    let query = strip_site_operators(query);
    if query.is_empty() {
        return Vec::new();
    }
    let Ok(mut url) = Url::parse(api_base_url) else {
        return Vec::new();
    };
    {
        let mut qp = url.query_pairs_mut();
        qp.append_pair("action", "query")
            .append_pair("list", "search")
            .append_pair("srsearch", &query)
            .append_pair("srlimit", "10")
            .append_pair("format", "json")
            .append_pair("srprop", "snippet|timestamp");
    }
    let ua = polite_user_agent(cfg.openalex_mailto.as_deref());
    let Some(bytes) =
        send_get_capped_with_retry(provider, cfg.timeout, MAX_SEARCH_BODY_BYTES, || {
            client
                .get(url.clone())
                .header(reqwest::header::USER_AGENT, &ua)
                .timeout(cfg.timeout)
        })
        .await
    else {
        return Vec::new();
    };
    let val: Value = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("[research-rs] {provider} JSON parse error: {e}");
            return Vec::new();
        }
    };
    let Some(items) = val.pointer("/query/search").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(title) = item
            .get("title")
            .and_then(Value::as_str)
            .map(|t| collapse_and_cap(t, 280))
            .filter(|t| !t.is_empty())
        else {
            continue;
        };
        let Some(canonical_url) = mediawiki_article_url(api_base_url, &title) else {
            continue;
        };
        let snippet_raw = item
            .get("snippet")
            .and_then(Value::as_str)
            .map(|s| html_to_clean_text(s, MAX_SNIPPET_CHARS))
            .unwrap_or_default();
        let snippet = if snippet_raw.is_empty() {
            format!("{label} article: {title}")
        } else {
            collapse_and_cap(&snippet_raw, MAX_SNIPPET_CHARS)
        };
        let publication_year = item
            .get("timestamp")
            .and_then(Value::as_str)
            .and_then(|s| s.get(0..4))
            .and_then(|y| y.parse::<u32>().ok());
        out.push(SearchCandidate {
            canonical_url,
            title,
            snippet,
            provider: Some(provider.to_string()),
            citation_count: None,
            hn_points: None,
            corroboration_count: 1,
            doi: None,
            publication_year,
        });
    }
    out
}

fn is_valid_europepmc_segment(s: &str) -> bool {
    !s.is_empty()
        && s != "."
        && s != ".."
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

pub(crate) fn europepmc_search_url(base: &str, query: &str) -> Option<Url> {
    let mut url = Url::parse(base).ok()?;
    {
        let mut qp = url.query_pairs_mut();
        qp.append_pair("query", query)
            .append_pair("format", "json")
            .append_pair("pageSize", "20")
            // lite omits abstracts but avoids the multi-second core payload; snippet falls back to metadata.
            .append_pair("resultType", "lite");
    }
    Some(url)
}

pub(crate) async fn europepmc_search(
    client: &Client,
    cfg: &FederatedConfig,
    query: &str,
) -> Vec<SearchCandidate> {
    let query = strip_site_operators(query);
    if query.is_empty() {
        return Vec::new();
    }
    let Some(url) = europepmc_search_url(&cfg.europepmc_base_url, &query) else {
        return Vec::new();
    };
    let timeout = cfg.timeout.max(EUROPEPMC_TIMEOUT);
    let ua = polite_user_agent(cfg.openalex_mailto.as_deref());
    let Some(bytes) =
        send_get_capped_with_retry("europepmc", timeout, MAX_SEARCH_BODY_BYTES, || {
            client
                .get(url.clone())
                .header(reqwest::header::USER_AGENT, &ua)
                .timeout(timeout)
        })
        .await
    else {
        return Vec::new();
    };
    let val: Value = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("[research-rs] europepmc JSON parse error: {e}");
            return Vec::new();
        }
    };
    let Some(items) = val
        .pointer("/resultList/result")
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let doi = item
            .get("doi")
            .and_then(Value::as_str)
            .and_then(normalize_doi);
        let pmcid = item
            .get("pmcid")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| is_valid_europepmc_segment(s));
        let source = item
            .get("source")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| is_valid_europepmc_segment(s));
        let id = item
            .get("id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| is_valid_europepmc_segment(s));
        let raw_url = pmcid
            .map(|p| format!("https://europepmc.org/articles/{p}"))
            .or_else(|| doi.as_ref().map(|d| format!("https://doi.org/{d}")))
            .or_else(|| {
                source
                    .zip(id)
                    .map(|(s, i)| format!("https://europepmc.org/article/{s}/{i}"))
            });
        let Some(canonical_url) =
            raw_url.and_then(|u| normalize_candidate_url(&u, doi.as_deref()))
        else {
            continue;
        };
        let title = item
            .get("title")
            .and_then(Value::as_str)
            .map(|t| collapse_and_cap(&html_to_clean_text(t, 280), 280))
            .filter(|t| !t.is_empty())
            .unwrap_or_else(|| canonical_url.clone());
        let citation_count = item.get("citedByCount").and_then(Value::as_u64);
        let publication_year = item
            .get("pubYear")
            .and_then(Value::as_str)
            .and_then(|s| s.trim().parse::<u32>().ok())
            .or_else(|| {
                item.get("pubYear")
                    .and_then(Value::as_u64)
                    .and_then(|y| u32::try_from(y).ok())
            });
        let mut snippet = item
            .get("abstractText")
            .and_then(Value::as_str)
            .map(|raw| {
                let clean = html_to_clean_text(raw, MAX_SNIPPET_CHARS);
                clean
                    .strip_prefix("Abstract ")
                    .or_else(|| clean.strip_prefix("ABSTRACT "))
                    .unwrap_or(&clean)
                    .trim()
                    .to_string()
            })
            .unwrap_or_default();
        if snippet.is_empty() {
            let authors = item
                .get("authorString")
                .and_then(Value::as_str)
                .map(|raw| collapse_and_cap(&html_to_clean_text(raw, 160), 160))
                .filter(|a| !a.is_empty());
            let meta = match (publication_year, citation_count) {
                (Some(y), Some(c)) => format!("Europe PMC paper ({y}, {c} citations)"),
                (Some(y), None) => format!("Europe PMC paper ({y})"),
                (None, Some(c)) => format!("Europe PMC paper ({c} citations)"),
                (None, None) => "Europe PMC paper".to_string(),
            };
            snippet = match authors {
                Some(a) => format!("{a}: {meta}: {title}"),
                None => format!("{meta}: {title}"),
            };
        }
        out.push(SearchCandidate {
            canonical_url,
            title,
            snippet,
            provider: Some("europepmc".to_string()),
            citation_count,
            hn_points: None,
            corroboration_count: 1,
            doi,
            publication_year,
        });
    }
    out
}

pub(crate) fn pulse_local_search(cfg: &FederatedConfig, query: &str) -> Vec<SearchCandidate> {
    let Some(db_path) = cfg.pulse_db_path.as_deref() else {
        return Vec::new();
    };
    let now = std::time::SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    crate::pulse::search_pulse(db_path, query, 8, now)
}

pub(crate) fn concise_hn_query(topic: &str, fallback_query: &str) -> String {
    const HN_STOPWORDS: &[&str] = &[
        "the",
        "and",
        "for",
        "with",
        "how",
        "what",
        "why",
        "does",
        "into",
        "from",
        "over",
        "that",
        "this",
        "using",
        "based",
        "compare",
        "vs",
        "versus",
        "analysis",
        "guide",
        "best",
        "practices",
        "benchmarks",
        "benchmark",
        "overhead",
        "tradeoff",
        "tradeoffs",
        "implementation",
        "details",
        "metrics",
        "reduction",
    ];
    let base = strip_site_operators(if !topic.trim().is_empty() {
        topic.trim()
    } else {
        fallback_query.trim()
    });
    let words: Vec<&str> = base.split_whitespace().collect();
    if words.len() <= 4 {
        return words.join(" ");
    }
    let filtered: Vec<&str> = words
        .iter()
        .copied()
        .map(|w| w.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_'))
        .filter(|w| w.len() >= 2 && !HN_STOPWORDS.contains(&w.to_ascii_lowercase().as_str()))
        .take(4)
        .collect();
    if filtered.is_empty() {
        words.into_iter().take(4).collect::<Vec<_>>().join(" ")
    } else {
        filtered.join(" ")
    }
}

pub(crate) async fn hn_algolia_search(
    client: &Client,
    cfg: &FederatedConfig,
    query: &str,
) -> Vec<SearchCandidate> {
    let query = strip_site_operators(query);
    if query.is_empty() {
        return Vec::new();
    }
    let Ok(mut url) = Url::parse(&cfg.hn_base_url) else {
        return Vec::new();
    };
    {
        let mut qp = url.query_pairs_mut();
        qp.append_pair("query", &query)
            .append_pair("tags", "story")
            .append_pair("hitsPerPage", "20");
    }

    let ua = polite_user_agent(cfg.openalex_mailto.as_deref());
    let Some(bytes) =
        send_get_capped_with_retry("hn_algolia", cfg.timeout, MAX_SEARCH_BODY_BYTES, || {
            client
                .get(url.clone())
                .header(reqwest::header::USER_AGENT, &ua)
                .timeout(cfg.timeout)
        })
        .await
    else {
        return Vec::new();
    };
    let val: Value = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("[research-rs] hn_algolia JSON parse error: {e}");
            return Vec::new();
        }
    };
    let Some(hits) = val.get("hits").and_then(Value::as_array) else {
        return Vec::new();
    };

    let mut out = Vec::with_capacity(hits.len());
    for hit in hits {
        let title = hit
            .get("title")
            .or_else(|| hit.get("story_title"))
            .and_then(Value::as_str)
            .map(|t| collapse_and_cap(t, 280))
            .unwrap_or_default();
        if title.is_empty() {
            continue;
        }
        let object_id = hit
            .get("objectID")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let story_url = hit
            .get("url")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let fallback_hn_url =
            object_id.map(|id| format!("https://news.ycombinator.com/item?id={id}"));

        let canonical_url = story_url
            .and_then(|u| normalize_candidate_url(u, None))
            .or_else(|| {
                fallback_hn_url
                    .as_deref()
                    .and_then(|u| normalize_candidate_url(u, None))
            });
        let Some(canonical_url) = canonical_url else {
            continue;
        };

        let points = hit.get("points").and_then(Value::as_u64);
        let num_comments = hit.get("num_comments").and_then(Value::as_u64);
        let publication_year = hit
            .get("created_at")
            .and_then(Value::as_str)
            .and_then(|s| s.get(0..4).and_then(|y| y.parse::<u32>().ok()));

        let story_text = hit
            .get("story_text")
            .and_then(Value::as_str)
            .map(|raw| html_to_clean_text(raw, 500))
            .filter(|s| !s.is_empty());
        let snippet = story_text.unwrap_or_else(|| {
            format!(
                "Hacker News ({} points, {} comments): {}",
                points.unwrap_or(0),
                num_comments.unwrap_or(0),
                title
            )
        });

        out.push(SearchCandidate {
            canonical_url,
            title,
            snippet,
            provider: Some("hn_algolia".to_string()),
            citation_count: None,
            hn_points: points,
            corroboration_count: 1,
            doi: None,
            publication_year,
        });
    }
    out
}

pub(crate) async fn brave_search(
    client: &Client,
    cfg: &FederatedConfig,
    query: &str,
) -> Vec<SearchCandidate> {
    let Some(api_key) = cfg
        .brave_api_key
        .as_deref()
        .map(str::trim)
        .filter(|k| !k.is_empty())
    else {
        return Vec::new();
    };
    let Ok(mut url) = Url::parse(&cfg.brave_base_url) else {
        return Vec::new();
    };
    {
        let mut qp = url.query_pairs_mut();
        qp.append_pair("q", query).append_pair("count", "20");
    }

    let ua = polite_user_agent(cfg.openalex_mailto.as_deref());
    let Some(bytes) =
        send_get_capped_with_retry("brave", cfg.timeout, MAX_SEARCH_BODY_BYTES, || {
            client
                .get(url.clone())
                .header("X-Subscription-Token", api_key)
                .header(reqwest::header::ACCEPT, "application/json")
                .header(reqwest::header::USER_AGENT, &ua)
                .timeout(cfg.timeout)
        })
        .await
    else {
        return Vec::new();
    };
    let val: Value = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("[research-rs] brave JSON parse error: {e}");
            return Vec::new();
        }
    };
    let Some(results) = val.pointer("/web/results").and_then(Value::as_array) else {
        return Vec::new();
    };

    let mut out = Vec::with_capacity(results.len());
    for item in results {
        let Some(raw_url) = item.get("url").and_then(Value::as_str).map(str::trim) else {
            continue;
        };
        let Some(canonical_url) = normalize_candidate_url(raw_url, None) else {
            continue;
        };
        let title = item
            .get("title")
            .and_then(Value::as_str)
            .map(|t| collapse_and_cap(&html_to_clean_text(t, 280), 280))
            .filter(|t| !t.is_empty())
            .unwrap_or_else(|| canonical_url.clone());
        let snippet = item
            .get("description")
            .and_then(Value::as_str)
            .map(|s| html_to_clean_text(s, MAX_SNIPPET_CHARS))
            .unwrap_or_default();

        out.push(SearchCandidate {
            canonical_url,
            title,
            snippet,
            provider: Some("brave".to_string()),
            citation_count: None,
            hn_points: None,
            corroboration_count: 1,
            doi: None,
            publication_year: None,
        });
    }
    out
}

/// Bounded log-scaled provenance boost from citations (`0..=5`), HN points (`0..=3`),
/// and multi-provider corroboration (`0..=3`), capped at `8` so topical relevance stays primary.
pub(crate) fn provenance_boost(cand: &SearchCandidate) -> i32 {
    let cite_boost = cand
        .citation_count
        .filter(|&c| c > 0)
        .map(|c| ((c as f64 + 1.0).log10() * 1.5).floor() as i32)
        .unwrap_or(0)
        .clamp(0, 5);
    let hn_boost = cand
        .hn_points
        .filter(|&p| p >= 10)
        .map(|p| ((p as f64).log10() * 1.2).floor() as i32)
        .unwrap_or(0)
        .clamp(0, 3);
    let corrob_boost = cand.corroboration_count.saturating_sub(1).min(3) as i32;
    (cite_boost + hn_boost + corrob_boost).clamp(0, 8)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn decode_percent_ascii(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn normalize_doc_segment(raw: &str) -> String {
    let decoded = decode_percent_ascii(raw).to_ascii_lowercase();
    let mut out = String::with_capacity(decoded.len());
    let mut last_dash = false;
    for ch in decoded.trim().chars() {
        if ch.is_whitespace() || ch == '_' || ch == '-' {
            if !out.is_empty() && !last_dash {
                out.push('-');
                last_dash = true;
            }
        } else {
            out.push(ch);
            last_dash = false;
        }
    }
    out.trim_matches('-').to_string()
}

fn is_rtd_lang(seg: &str) -> bool {
    let bytes = seg.as_bytes();
    (bytes.len() == 2 && bytes.iter().all(u8::is_ascii_alphabetic))
        || (bytes.len() == 5
            && bytes[2] == b'-'
            && bytes[..2].iter().all(u8::is_ascii_alphabetic)
            && bytes[3..].iter().all(u8::is_ascii_alphabetic))
}

fn is_doc_version_token(seg: &str) -> bool {
    if matches!(
        seg,
        "latest" | "stable" | "master" | "main" | "head" | "dev" | "next" | "current"
    ) {
        return true;
    }
    if seg.ends_with("-release") || seg.ends_with("-branch") || seg.ends_with("-stable") {
        return true;
    }
    if let Some(rest) = seg.strip_prefix('v')
        && rest.as_bytes().first().is_some_and(u8::is_ascii_digit)
    {
        return true;
    }
    if seg.as_bytes().first().is_some_and(u8::is_ascii_digit)
        && (seg.contains('.') || (seg.len() >= 4 && seg.bytes().all(|b| b.is_ascii_digit())))
    {
        return true;
    }
    seg.contains('.')
        && seg
            .split('-')
            .any(|part| part.as_bytes().first().is_some_and(u8::is_ascii_digit))
}

const GENERIC_DOC_LEAVES: &[&str] = &[
    "overview",
    "intro",
    "introduction",
    "about",
    "home",
    "readme",
    "faq",
    "changelog",
    "contributing",
    "license",
    "install",
    "installation",
    "quickstart",
    "getting-started",
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum DocMirrorHostKind {
    Rtd,
    GithubPages,
    CustomDocs,
}

fn classify_doc_mirror_host(host: &str) -> Option<(DocMirrorHostKind, &str)> {
    let (kind, project) = if let Some(p) = host
        .strip_suffix(".readthedocs.io")
        .or_else(|| host.strip_suffix(".readthedocs.org"))
        .or_else(|| host.strip_suffix(".rtfd.io"))
    {
        (DocMirrorHostKind::Rtd, p)
    } else if let Some(p) = host.strip_suffix(".github.io") {
        (DocMirrorHostKind::GithubPages, p)
    } else if let Some(rest) = host.strip_prefix("docs.")
        && let Some(p) = rest
            .strip_suffix(".org")
            .or_else(|| rest.strip_suffix(".io"))
            .or_else(|| rest.strip_suffix(".dev"))
            .or_else(|| rest.strip_suffix(".sh"))
    {
        (DocMirrorHostKind::CustomDocs, p)
    } else {
        return None;
    };
    if project.is_empty()
        || project.contains('.')
        || !project
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
    {
        return None;
    }
    Some((kind, project))
}

fn strip_leading_doc_prefix(segs: &mut Vec<String>, project: &str) {
    if !segs.is_empty()
        && (segs[0] == project
            || segs[0] == format!("{project}-docs")
            || segs[0] == format!("{project}-doc")
            || segs[0] == "docs"
            || segs[0] == "doc")
    {
        segs.remove(0);
    }
}

fn extract_doc_mirror_keys(raw_url: &str) -> Vec<String> {
    let Ok(parsed) = Url::parse(raw_url.trim()) else {
        return Vec::new();
    };
    let Some(raw_host) = parsed.host_str() else {
        return Vec::new();
    };
    let host = raw_host.trim_end_matches('.').to_ascii_lowercase();
    let Some((kind, project)) = classify_doc_mirror_host(&host) else {
        return Vec::new();
    };

    let mut segs: Vec<String> = parsed
        .path()
        .split('/')
        .map(normalize_doc_segment)
        .filter(|s| !s.is_empty())
        .collect();
    if let Some(last) = segs.last_mut() {
        for ext in [".html", ".htm", ".md"] {
            if let Some(stripped) = last.strip_suffix(ext)
                && !stripped.is_empty()
            {
                *last = stripped.trim_end_matches('-').to_string();
                break;
            }
        }
    }
    if segs.last().is_some_and(|s| s == "index") {
        segs.pop();
    }
    if segs.is_empty() {
        return Vec::new();
    }

    // Strip branch/version segment directly inside /man/<ver>/<section>/<page>.
    let mut i = 0;
    while i + 2 < segs.len() {
        if segs[i] == "man" && is_doc_version_token(&segs[i + 1]) {
            segs.remove(i + 1);
        } else {
            i += 1;
        }
    }

    let mut stripped_project_repo: Option<String> = None;
    match kind {
        DocMirrorHostKind::Rtd => {
            if segs.len() >= 2 && is_rtd_lang(&segs[0]) {
                segs.drain(0..2);
            } else if !segs.is_empty() && is_doc_version_token(&segs[0]) {
                segs.remove(0);
            }
            strip_leading_doc_prefix(&mut segs, project);
        }
        DocMirrorHostKind::GithubPages => {
            if !segs.is_empty() {
                if segs[0].ends_with("-docs") || segs[0].ends_with("-doc") {
                    stripped_project_repo = Some(segs.remove(0));
                } else if segs[0] == project || segs[0] == "docs" || segs[0] == "doc" {
                    segs.remove(0);
                }
            }
            if !segs.is_empty() && is_doc_version_token(&segs[0]) {
                segs.remove(0);
            }
        }
        DocMirrorHostKind::CustomDocs => {
            strip_leading_doc_prefix(&mut segs, project);
            if segs.len() >= 2 && is_rtd_lang(&segs[0]) && is_doc_version_token(&segs[1]) {
                segs.drain(0..2);
            } else if !segs.is_empty() && is_doc_version_token(&segs[0]) {
                segs.remove(0);
            }
            strip_leading_doc_prefix(&mut segs, project);
        }
    }

    if segs.is_empty() {
        return vec![format!("proj:{project}/__root__")];
    }

    let mut keys = Vec::with_capacity(2);
    keys.push(format!("proj:{project}/{}", segs.join("/")));
    // Custom domains (docs.<project>.org/.io/.dev) emit ONLY strict project-scoped keys so unrelated
    // sites sharing a path leaf/prefix never collide.
    if kind != DocMirrorHostKind::CustomDocs {
        if segs.len() >= 2 {
            let leaf = segs.last().map(String::as_str).unwrap_or("");
            if !GENERIC_DOC_LEAVES.contains(&leaf) && !is_doc_version_token(leaf) {
                let take_n = if segs.len() >= 3 && segs[segs.len() - 2].len() <= 2 {
                    3
                } else {
                    2
                };
                keys.push(format!("suffix:{}", segs[segs.len() - take_n..].join("/")));
            }
        } else if let Some(repo) = stripped_project_repo {
            keys.push(format!("suffix:{repo}/{}", segs[0]));
        }
    }
    keys
}

fn doc_mirror_host_priority(raw_url: &str) -> (i32, u8) {
    let Ok(parsed) = Url::parse(raw_url) else {
        return (0, 0);
    };
    let Some(raw_host) = parsed.host_str() else {
        return (0, 0);
    };
    let host = raw_host.trim_end_matches('.').to_ascii_lowercase();
    let tier = source_host_tier(&host);
    let kind_rank = match classify_doc_mirror_host(&host).map(|(k, _)| k) {
        Some(DocMirrorHostKind::CustomDocs) => 2,
        Some(DocMirrorHostKind::GithubPages) => 1,
        _ => 0,
    };
    (tier, kind_rank)
}

fn candidate_identity_keys(
    cand: &SearchCandidate,
) -> (String, Option<String>, Option<String>, Vec<String>) {
    let doi_key = cand
        .doi
        .as_deref()
        .and_then(normalize_doi)
        .or_else(|| extract_doi_from_url(&cand.canonical_url));
    let arxiv_key = extract_arxiv_id(&cand.canonical_url)
        .or_else(|| doi_key.as_deref().and_then(extract_arxiv_id_from_doi));
    let url_key = if let Some(ref id) = arxiv_key {
        format!("https://arxiv.org/abs/{id}")
    } else {
        cand.canonical_url.clone()
    };
    let doc_mirror_keys = if arxiv_key.is_none() && doi_key.is_none() {
        extract_doc_mirror_keys(&cand.canonical_url)
    } else {
        Vec::new()
    };
    (url_key, arxiv_key, doi_key, doc_mirror_keys)
}

fn is_synthetic_snippet(s: &str) -> bool {
    s.starts_with("Hacker News (")
        || s.starts_with("OpenAlex work (")
        || s.starts_with("Crossref DOI work (")
}

struct MergedEntry {
    rank: usize,
    cand: SearchCandidate,
    providers: HashSet<String>,
}

pub(crate) fn dedup_and_merge_candidates(
    batches: Vec<(usize, Vec<SearchCandidate>)>,
    global_seen: &HashSet<String>,
) -> (
    Vec<(usize, SearchCandidate)>,
    usize,
    BTreeMap<String, usize>,
) {
    let mut entries: Vec<MergedEntry> = Vec::new();
    let mut url_to_idx: HashMap<String, usize> = HashMap::new();
    let mut arxiv_to_idx: HashMap<String, usize> = HashMap::new();
    let mut doi_to_idx: HashMap<String, usize> = HashMap::new();
    let mut doc_mirror_to_idx: HashMap<String, usize> = HashMap::new();

    let mut raw_count = 0usize;
    let mut provider_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut rank = 0usize;

    for (_, list) in batches {
        for mut cand in list {
            if crate::arxiv::is_ephemeral_arxiv_listing_url(&cand.canonical_url) {
                continue;
            }
            raw_count += 1;
            let prov = cand
                .provider
                .clone()
                .unwrap_or_else(|| "searxng".to_string());
            *provider_counts.entry(prov.clone()).or_insert(0) += 1;

            let (url_key, arxiv_key, doi_key, doc_mirror_keys) = candidate_identity_keys(&cand);
            if global_seen.contains(&cand.canonical_url)
                || global_seen.contains(&url_key)
                || arxiv_key
                    .as_ref()
                    .is_some_and(|id| global_seen.contains(&format!("arxiv:{id}")))
                || doi_key
                    .as_ref()
                    .is_some_and(|d| global_seen.contains(&format!("doi:{d}")))
                || doc_mirror_keys
                    .iter()
                    .any(|k| global_seen.contains(&format!("docmirror:{k}")))
            {
                continue;
            }

            if let Some(ref id) = arxiv_key {
                cand.canonical_url = format!("https://arxiv.org/abs/{id}");
            }
            if cand.doi.is_none() {
                cand.doi = doi_key.clone();
            }

            let existing_idx = arxiv_key
                .as_ref()
                .and_then(|id| arxiv_to_idx.get(id).copied())
                .or_else(|| doi_key.as_ref().and_then(|d| doi_to_idx.get(d).copied()))
                .or_else(|| {
                    doc_mirror_keys
                        .iter()
                        .find_map(|k| doc_mirror_to_idx.get(k).copied())
                })
                .or_else(|| url_to_idx.get(&url_key).copied())
                .or_else(|| url_to_idx.get(&cand.canonical_url).copied());

            if let Some(idx) = existing_idx {
                let entry = &mut entries[idx];
                entry.providers.insert(prov);
                entry.cand.corroboration_count = entry.providers.len();

                // Prefer canonical arXiv URL so downstream /html/<id> extraction fires,
                // or prefer higher-tier primary doc mirror (e.g., openzfs.github.io > openzfs.readthedocs.io).
                if let Some(ref id) = arxiv_key {
                    entry.cand.canonical_url = format!("https://arxiv.org/abs/{id}");
                } else if !doc_mirror_keys.is_empty()
                    && doc_mirror_host_priority(&cand.canonical_url)
                        > doc_mirror_host_priority(&entry.cand.canonical_url)
                {
                    entry.cand.canonical_url = cand.canonical_url.clone();
                }
                // Retain richest non-synthetic snippet.
                let incoming_better = (!is_synthetic_snippet(&cand.snippet)
                    && is_synthetic_snippet(&entry.cand.snippet))
                    || (is_synthetic_snippet(&cand.snippet)
                        == is_synthetic_snippet(&entry.cand.snippet)
                        && cand.snippet.len() > entry.cand.snippet.len());
                if incoming_better {
                    entry.cand.snippet = cand.snippet;
                }
                if (entry.cand.title.is_empty()
                    || entry.cand.title == entry.cand.canonical_url
                    || cand.title.len() > entry.cand.title.len())
                    && !cand.title.is_empty()
                {
                    entry.cand.title = cand.title;
                }
                entry.cand.citation_count = match (entry.cand.citation_count, cand.citation_count) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    (a, b) => a.or(b),
                };
                entry.cand.hn_points = match (entry.cand.hn_points, cand.hn_points) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    (a, b) => a.or(b),
                };
                if entry.cand.doi.is_none() {
                    entry.cand.doi = doi_key.clone();
                }
                if entry.cand.publication_year.is_none() {
                    entry.cand.publication_year = cand.publication_year;
                }

                url_to_idx.insert(url_key, idx);
                url_to_idx.insert(entry.cand.canonical_url.clone(), idx);
                if let Some(id) = arxiv_key {
                    arxiv_to_idx.insert(id, idx);
                }
                if let Some(d) = doi_key {
                    doi_to_idx.insert(d, idx);
                }
                for k in doc_mirror_keys {
                    doc_mirror_to_idx.insert(k, idx);
                }
            } else {
                let idx = entries.len();
                let mut providers = HashSet::new();
                providers.insert(prov);
                cand.corroboration_count = cand.corroboration_count.max(1);
                url_to_idx.insert(url_key, idx);
                url_to_idx.insert(cand.canonical_url.clone(), idx);
                if let Some(id) = arxiv_key {
                    arxiv_to_idx.insert(id, idx);
                }
                if let Some(d) = doi_key {
                    doi_to_idx.insert(d, idx);
                }
                for k in doc_mirror_keys {
                    doc_mirror_to_idx.insert(k, idx);
                }
                entries.push(MergedEntry {
                    rank,
                    cand,
                    providers,
                });
                rank += 1;
            }
        }
    }

    let merged = entries.into_iter().map(|e| (e.rank, e.cand)).collect();
    (merged, raw_count, provider_counts)
}

pub(crate) fn record_global_seen(
    global_seen: &mut HashSet<String>,
    cand: &SearchCandidate,
) -> bool {
    let (url_key, arxiv_key, doi_key, doc_mirror_keys) = candidate_identity_keys(cand);
    let inserted = global_seen.insert(cand.canonical_url.clone());
    global_seen.insert(url_key);
    if let Some(id) = arxiv_key {
        global_seen.insert(format!("arxiv:{id}"));
    }
    if let Some(d) = doi_key {
        global_seen.insert(format!("doi:{d}"));
    }
    for k in doc_mirror_keys {
        global_seen.insert(format!("docmirror:{k}"));
    }
    inserted
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        build_http_client, concurrent_search_and_dedup_with_federated,
        fetch_page_excerpt_with_policy, rank_and_filter_candidates,
    };
    use serde_json::json;
    use std::net::SocketAddr;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn spawn_mock_http(
        status: &'static str,
        content_type: &'static str,
        body: String,
    ) -> (String, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
        let hits = Arc::new(AtomicUsize::new(0));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits_bg = hits.clone();
        let handle = tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                hits_bg.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).await;
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });
        (format!("http://{addr}"), hits, handle)
    }

    #[test]
    fn test_resolve_federated_enabled_respects_env_and_loopback() {
        assert!(!resolve_federated_enabled(None, "http://127.0.0.1:8081"));
        assert!(!resolve_federated_enabled(None, "http://localhost:8081"));
        assert!(!resolve_federated_enabled(None, "http://[::1]:8081"));
        assert!(resolve_federated_enabled(None, "http://198.51.100.10:8081"));
        assert!(!resolve_federated_enabled(
            Some("0"),
            "http://198.51.100.10:8081"
        ));
        assert!(resolve_federated_enabled(
            Some("1"),
            "http://127.0.0.1:8081"
        ));

        let tmp =
            std::env::temp_dir().join(format!("research_rs_fed_key_test_{}", std::process::id()));
        let key_dir = tmp.join(".config").join("keys");
        fs::create_dir_all(&key_dir).unwrap();
        fs::write(key_dir.join("brave_search_api_key"), "  file-brave-key\n").unwrap();

        let from_file = FederatedConfig::from_sources(&tmp, |_| None, "http://198.51.100.10:8081");
        assert!(from_file.enabled);
        assert_eq!(from_file.brave_api_key.as_deref(), Some("file-brave-key"));

        let from_env = FederatedConfig::from_sources(
            &tmp,
            |k| match k {
                "BRAVE_SEARCH_API_KEY" => Some("env-brave-key".to_string()),
                "RESEARCH_OPENALEX_MAILTO" => Some("research@example.org".to_string()),
                _ => None,
            },
            "http://198.51.100.10:8081",
        );
        assert_eq!(from_env.brave_api_key.as_deref(), Some("env-brave-key"));
        assert_eq!(
            from_env.openalex_mailto.as_deref(),
            Some("research@example.org")
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_concise_hn_query_avoids_overconstrained_algolia_and_queries() {
        assert_eq!(
            concise_hn_query("speculative decoding LLM", "long fallback query here"),
            "speculative decoding LLM"
        );
        assert_eq!(
            concise_hn_query(
                "How does speculative decoding reduce latency for Llama 3 70B benchmarks?",
                ""
            ),
            "speculative decoding reduce latency"
        );
        assert_eq!(
            concise_hn_query("", "sched_ext scx_lavd latency overhead benchmarks"),
            "sched_ext scx_lavd latency"
        );
    }

    #[test]
    fn test_decode_openalex_inverted_index() {
        let idx = json!({
            "Speculative": [0],
            "decoding": [1, 5],
            "accelerates": [2],
            "LLM": [3],
            "inference": [4]
        });
        let text = decode_openalex_inverted_index(&idx, 200);
        assert_eq!(
            text,
            "Speculative decoding accelerates LLM inference decoding"
        );
    }

    #[test]
    fn test_parse_arxiv_atom_extracts_entries_and_strips_version() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <title>ArXiv Query: all:speculative decoding</title>
  <entry>
    <id>http://arxiv.org/abs/2211.17192v2</id>
    <published>2022-11-30T18:00:00Z</published>
    <title>Fast Inference from Transformers via
      Speculative Decoding &amp; Verification</title>
    <summary>  We accelerate &lt;LLM&gt; decoding by 2x-3x without changing outputs.  </summary>
    <arxiv:doi>10.48550/arXiv.2211.17192</arxiv:doi>
  </entry>
</feed>"#;
        let out = parse_arxiv_atom(xml);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].canonical_url, "https://arxiv.org/abs/2211.17192");
        assert_eq!(
            out[0].title,
            "Fast Inference from Transformers via Speculative Decoding & Verification"
        );
        assert_eq!(
            out[0].snippet,
            "We accelerate <LLM> decoding by 2x-3x without changing outputs."
        );
        assert_eq!(out[0].provider.as_deref(), Some("arxiv"));
        assert_eq!(out[0].publication_year, Some(2022));
        assert_eq!(out[0].doi.as_deref(), Some("10.48550/arxiv.2211.17192"));
    }

    #[tokio::test]
    async fn test_openalex_crossref_hn_and_brave_providers() {
        let openalex_body = json!({
            "results": [{
                "id": "https://openalex.org/W4310658123",
                "doi": "https://doi.org/10.48550/arxiv.2211.17192",
                "title": "Fast Inference from Transformers via Speculative Decoding",
                "publication_year": 2023,
                "cited_by_count": 1450,
                "open_access": { "oa_url": "https://arxiv.org/pdf/2211.17192.pdf" },
                "abstract_inverted_index": {
                    "Speculative": [0],
                    "decoding": [1],
                    "yields": [2],
                    "speedups.": [3]
                }
            }]
        })
        .to_string();
        let (oa_url, _, oa_h) = spawn_mock_http("200 OK", "application/json", openalex_body).await;

        let crossref_body = json!({
            "message": {
                "items": [{
                    "DOI": "10.1145/3600006.3613165",
                    "title": ["Efficient Memory Management for LLM Serving with PagedAttention"],
                    "URL": "https://doi.org/10.1145/3600006.3613165",
                    "is-referenced-by-count": 890,
                    "abstract": "<jats:title>Abstract</jats:title><jats:p>We present <jats:italic>vLLM</jats:italic> &amp; PagedAttention.</jats:p>",
                    "published": { "date-parts": [[2023, 10, 23]] }
                }]
            }
        })
        .to_string();
        let (cr_url, _, cr_h) = spawn_mock_http("200 OK", "application/json", crossref_body).await;

        let hn_body = json!({
            "hits": [
                {
                    "objectID": "39912345",
                    "title": "Speculative Decoding Benchmarks on RTX 4090",
                    "url": "https://arxiv.org/pdf/2211.17192v1.pdf",
                    "points": 340,
                    "num_comments": 112,
                    "created_at": "2024-04-02T12:00:00Z"
                },
                {
                    "objectID": "39999999",
                    "title": "Ask HN: Best local speculative decoding setups?",
                    "url": null,
                    "story_text": "<p>What drafter models work best?</p>",
                    "points": 85,
                    "num_comments": 41,
                    "created_at": "2025-01-10T10:00:00Z"
                }
            ]
        })
        .to_string();
        let (hn_url, _, hn_h) = spawn_mock_http("200 OK", "application/json", hn_body).await;

        // Brave mock verifies X-Subscription-Token header explicitly.
        let brave_hits = Arc::new(AtomicUsize::new(0));
        let brave_token_seen = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let brave_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let brave_addr = brave_listener.local_addr().unwrap();
        let brave_hits_bg = brave_hits.clone();
        let brave_token_bg = brave_token_seen.clone();
        let brave_body = json!({
            "web": {
                "results": [{
                    "title": "Hugging Face Assisted Generation Guide",
                    "url": "https://huggingface.co/blog/assisted-generation",
                    "description": "Speculative decoding guide for transformers."
                }]
            }
        })
        .to_string();
        let brave_h = tokio::spawn(async move {
            while let Ok((mut sock, _)) = brave_listener.accept().await {
                brave_hits_bg.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 4096];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]).to_ascii_lowercase();
                if req.contains("x-subscription-token: test-brave-token") {
                    brave_token_bg.store(true, Ordering::SeqCst);
                }
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{brave_body}",
                    brave_body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });
        let brave_url = format!("http://{brave_addr}");

        let client = build_http_client();
        let mut cfg = FederatedConfig {
            enabled: true,
            openalex_base_url: oa_url,
            openalex_mailto: Some("bot@example.org".to_string()),
            arxiv_base_url: "http://127.0.0.1:1".to_string(),
            crossref_base_url: cr_url,
            hn_base_url: hn_url,
            wikipedia_api_url: "http://127.0.0.1:1/w/api.php".to_string(),
            wikinews_api_url: "http://127.0.0.1:1/w/api.php".to_string(),
            europepmc_base_url: "http://127.0.0.1:1/search".to_string(),
            pulse_db_path: None,
            brave_base_url: brave_url,
            brave_api_key: None,
            timeout: Duration::from_secs(3),
            early_barrier_raw: EARLY_BARRIER_RAW_CANDIDATES,
            early_barrier_providers: EARLY_BARRIER_PROVIDERS,
            early_barrier_grace: EARLY_BARRIER_GRACE,
        };

        let oa_res = openalex_search(&client, &cfg, "speculative decoding").await;
        assert_eq!(oa_res.len(), 1);
        assert_eq!(oa_res[0].canonical_url, "https://arxiv.org/abs/2211.17192");
        assert_eq!(oa_res[0].citation_count, Some(1450));
        assert_eq!(oa_res[0].snippet, "Speculative decoding yields speedups.");

        let cr_res = crossref_search(&client, &cfg, "PagedAttention").await;
        assert_eq!(cr_res.len(), 1);
        assert_eq!(cr_res[0].citation_count, Some(890));
        assert_eq!(cr_res[0].doi.as_deref(), Some("10.1145/3600006.3613165"));
        assert!(!cr_res[0].snippet.contains("<jats:"));
        assert!(cr_res[0].snippet.contains("vLLM & PagedAttention."));

        let hn_res = hn_algolia_search(&client, &cfg, "speculative decoding").await;
        assert_eq!(hn_res.len(), 2);
        assert_eq!(hn_res[0].canonical_url, "https://arxiv.org/abs/2211.17192");
        assert_eq!(hn_res[0].hn_points, Some(340));
        assert_eq!(
            hn_res[1].canonical_url,
            "https://news.ycombinator.com/item?id=39999999"
        );
        assert_eq!(hn_res[1].hn_points, Some(85));

        // Brave silent no-op when unconfigured: 0 HTTP requests.
        let brave_noop = brave_search(&client, &cfg, "speculative decoding").await;
        assert!(brave_noop.is_empty());
        assert_eq!(brave_hits.load(Ordering::SeqCst), 0);

        // Brave active when key configured.
        cfg.brave_api_key = Some("test-brave-token".to_string());
        let brave_live = brave_search(&client, &cfg, "speculative decoding").await;
        assert_eq!(brave_live.len(), 1);
        assert_eq!(
            brave_live[0].canonical_url,
            "https://huggingface.co/blog/assisted-generation"
        );
        assert_eq!(brave_hits.load(Ordering::SeqCst), 1);
        assert!(brave_token_seen.load(Ordering::SeqCst));

        oa_h.abort();
        cr_h.abort();
        hn_h.abort();
        brave_h.abort();
    }

    #[test]
    fn test_dedup_and_merge_cross_provider_arxiv_and_doi_and_citation_boost() {
        let batches = vec![
            (
                0,
                vec![SearchCandidate {
                    canonical_url: "https://arxiv.org/abs/2211.17192v1".to_string(),
                    title: "Speculative Decoding".to_string(),
                    snippet: "Short snippet".to_string(),
                    provider: Some("searxng".to_string()),
                    ..Default::default()
                }],
            ),
            (
                1,
                vec![SearchCandidate {
                    canonical_url: "https://doi.org/10.48550/arXiv.2211.17192".to_string(),
                    title: "Fast Inference from Transformers via Speculative Decoding".to_string(),
                    snippet: "Much richer full abstract from OpenAlex inverted index explaining speculative decoding speedups.".to_string(),
                    provider: Some("openalex".to_string()),
                    citation_count: Some(1500),
                    doi: Some("10.48550/arXiv.2211.17192".to_string()),
                    publication_year: Some(2023),
                    ..Default::default()
                }],
            ),
            (
                2,
                vec![SearchCandidate {
                    canonical_url: "https://arxiv.org/abs/2211.17192".to_string(),
                    title: "Fast Inference from Transformers via Speculative Decoding".to_string(),
                    snippet: "arXiv abstract".to_string(),
                    provider: Some("arxiv".to_string()),
                    ..Default::default()
                }],
            ),
            (
                3,
                vec![SearchCandidate {
                    canonical_url: "https://arxiv.org/pdf/2211.17192.pdf".to_string(),
                    title: "Speculative Decoding".to_string(),
                    snippet: "HN discussion".to_string(),
                    provider: Some("hn_algolia".to_string()),
                    hn_points: Some(420),
                    ..Default::default()
                }],
            ),
            (
                4,
                vec![SearchCandidate {
                    canonical_url: "https://example.com/speculative-blog".to_string(),
                    title: "Speculative Decoding Notes".to_string(),
                    snippet: "Personal notes on speculative decoding.".to_string(),
                    provider: Some("searxng".to_string()),
                    ..Default::default()
                }],
            ),
            // Non-arXiv DOI dedup across OpenAlex + Crossref
            (
                5,
                vec![
                    SearchCandidate {
                        canonical_url: "https://dl.acm.org/doi/10.1145/3600006.3613165".to_string(),
                        title: "PagedAttention".to_string(),
                        snippet: "OpenAlex abstract for PagedAttention speculative serving.".to_string(),
                        provider: Some("openalex".to_string()),
                        doi: Some("10.1145/3600006.3613165".to_string()),
                        citation_count: Some(700),
                        ..Default::default()
                    },
                    SearchCandidate {
                        canonical_url: "https://doi.org/10.1145/3600006.3613165".to_string(),
                        title: "Efficient Memory Management with PagedAttention".to_string(),
                        snippet: "Short Crossref.".to_string(),
                        provider: Some("crossref".to_string()),
                        doi: Some("10.1145/3600006.3613165".to_string()),
                        citation_count: Some(850),
                        ..Default::default()
                    },
                ],
            ),
        ];

        let mut global_seen = HashSet::new();
        let (merged, raw_count, _) = dedup_and_merge_candidates(batches, &global_seen);
        assert_eq!(raw_count, 7);
        assert_eq!(merged.len(), 3);

        let paper = merged
            .iter()
            .find(|(_, c)| c.canonical_url == "https://arxiv.org/abs/2211.17192")
            .expect("merged canonical arXiv URL");
        assert_eq!(paper.1.corroboration_count, 4);
        assert_eq!(paper.1.citation_count, Some(1500));
        assert_eq!(paper.1.hn_points, Some(420));
        assert!(paper.1.snippet.contains("OpenAlex inverted index"));

        let acm = merged
            .iter()
            .find(|(_, c)| c.doi.as_deref() == Some("10.1145/3600006.3613165"))
            .expect("merged DOI work");
        assert_eq!(acm.1.corroboration_count, 2);
        assert_eq!(acm.1.citation_count, Some(850));

        // Recording into global_seen prevents subsequent chapter re-selection via DOI alias.
        record_global_seen(&mut global_seen, &paper.1);
        let (next_chapter, _, _) = dedup_and_merge_candidates(
            vec![(
                0,
                vec![SearchCandidate {
                    canonical_url: "https://doi.org/10.48550/arxiv.2211.17192".to_string(),
                    title: "Dup via DOI".to_string(),
                    snippet: "dup".to_string(),
                    provider: Some("crossref".to_string()),
                    ..Default::default()
                }],
            )],
            &global_seen,
        );
        assert!(next_chapter.is_empty());

        // Reranking places high-citation corroborated paper above zero-citation blog.
        let ranked = rank_and_filter_candidates("speculative decoding LLM", "ai-and-ml", merged, 3);
        assert_eq!(ranked[0].canonical_url, "https://arxiv.org/abs/2211.17192");

        // Off-topic high-citation paper must NOT outrank an on-topic entity match.
        let topical_vs_offtopic = vec![
            (
                0,
                SearchCandidate {
                    canonical_url: "https://arxiv.org/abs/1706.03762".to_string(),
                    title: "Attention Is All You Need".to_string(),
                    snippet: "Transformers overview.".to_string(),
                    citation_count: Some(120_000),
                    corroboration_count: 4,
                    ..Default::default()
                },
            ),
            (
                1,
                SearchCandidate {
                    canonical_url: "https://github.com/sched-ext/scx".to_string(),
                    title: "scx_lavd scheduler implementation".to_string(),
                    snippet: "Linux sched_ext scx_lavd benchmark.".to_string(),
                    citation_count: None,
                    corroboration_count: 1,
                    ..Default::default()
                },
            ),
        ];
        let filtered = rank_and_filter_candidates(
            "scx_lavd sched_ext benchmarks",
            "systems-and-hardware",
            topical_vs_offtopic,
            2,
        );
        assert_eq!(filtered.len(), 1);
        assert_eq!(
            filtered[0].canonical_url,
            "https://github.com/sched-ext/scx"
        );
    }

    #[test]
    fn test_dedup_and_merge_doc_mirrors_intra_and_cross_chapter() {
        let mut global_seen = HashSet::new();
        let batches = vec![
            (
                0,
                vec![
                    // RTD arrives first; openzfs.github.io mirror should merge and upgrade URL tier.
                    SearchCandidate {
                        canonical_url: "https://openzfs.readthedocs.io/en/latest/Performance%20and%20Tuning/Module%20Parameters.html".to_string(),
                        title: "Module Parameters — OpenZFS".to_string(),
                        snippet: "Short RTD snippet.".to_string(),
                        provider: Some("searxng".to_string()),
                        ..Default::default()
                    },
                    SearchCandidate {
                        canonical_url: "https://openzfs.github.io/openzfs-docs/Performance%20and%20Tuning/Module%20Parameters.html".to_string(),
                        title: "Module Parameters — OpenZFS Documentation".to_string(),
                        snippet: "Detailed primary OpenZFS documentation for zfs_arc_max and eviction parameters.".to_string(),
                        provider: Some("searxng".to_string()),
                        ..Default::default()
                    },
                    SearchCandidate {
                        canonical_url: "https://mirror-fork.github.io/openzfs-docs/Performance%20and%20Tuning/Module%20Parameters.html".to_string(),
                        title: "Module Parameters mirror".to_string(),
                        snippet: "Fork mirror.".to_string(),
                        provider: Some("searxng".to_string()),
                        ..Default::default()
                    },
                    // Versioned man page mirrors across github.io + readthedocs.io must collapse to 1.
                    SearchCandidate {
                        canonical_url: "https://openzfs.github.io/openzfs-docs/man/master/4/zfs.4.html".to_string(),
                        title: "zfs.4 — OpenZFS man page".to_string(),
                        snippet: "ZFS kernel module parameters man page.".to_string(),
                        provider: Some("searxng".to_string()),
                        ..Default::default()
                    },
                    SearchCandidate {
                        canonical_url: "https://openzfs.github.io/openzfs-docs/man/v2.2/4/zfs.4.html".to_string(),
                        title: "zfs.4 v2.2".to_string(),
                        snippet: "ZFS 2.2 man page.".to_string(),
                        provider: Some("searxng".to_string()),
                        ..Default::default()
                    },
                    SearchCandidate {
                        canonical_url: "https://openzfs.readthedocs.io/en/zfs-2.2-release/man/4/zfs.4.html".to_string(),
                        title: "zfs.4 RTD".to_string(),
                        snippet: "RTD man page.".to_string(),
                        provider: Some("searxng".to_string()),
                        ..Default::default()
                    },
                    // Generic *.github.io matching multi-segment path suffix must collapse to 1.
                    SearchCandidate {
                        canonical_url: "https://alice.github.io/storage-docs/internals/arc-eviction.html".to_string(),
                        title: "ARC Eviction Internals".to_string(),
                        snippet: "ARC eviction details.".to_string(),
                        provider: Some("searxng".to_string()),
                        ..Default::default()
                    },
                    SearchCandidate {
                        canonical_url: "https://bob.github.io/mirror/internals/arc-eviction.html".to_string(),
                        title: "ARC Eviction Internals (mirror)".to_string(),
                        snippet: "Mirrored ARC eviction details.".to_string(),
                        provider: Some("searxng".to_string()),
                        ..Default::default()
                    },
                    // Distinct pages MUST remain separate (zero false-positive dedup).
                    SearchCandidate {
                        canonical_url: "https://openzfs.github.io/openzfs-docs/Performance%20and%20Tuning/Workload%20Tuning.html".to_string(),
                        title: "Workload Tuning — OpenZFS".to_string(),
                        snippet: "Workload tuning guide.".to_string(),
                        provider: Some("searxng".to_string()),
                        ..Default::default()
                    },
                    SearchCandidate {
                        canonical_url: "https://openzfs.github.io/openzfs-docs/man/master/8/zpool.8.html".to_string(),
                        title: "zpool.8 — OpenZFS man page".to_string(),
                        snippet: "zpool administration.".to_string(),
                        provider: Some("searxng".to_string()),
                        ..Default::default()
                    },
                    SearchCandidate {
                        canonical_url: "https://projecta.github.io/docs/overview.html".to_string(),
                        title: "Project A Overview".to_string(),
                        snippet: "Project A docs.".to_string(),
                        provider: Some("searxng".to_string()),
                        ..Default::default()
                    },
                    SearchCandidate {
                        canonical_url: "https://projectb.github.io/docs/overview.html".to_string(),
                        title: "Project B Overview".to_string(),
                        snippet: "Project B docs.".to_string(),
                        provider: Some("searxng".to_string()),
                        ..Default::default()
                    },
                    SearchCandidate {
                        canonical_url: "https://example.com/internals/arc-eviction.html".to_string(),
                        title: "Independent Blog on ARC Eviction".to_string(),
                        snippet: "Non-mirror independent blog.".to_string(),
                        provider: Some("searxng".to_string()),
                        ..Default::default()
                    },
                ],
            ),
        ];

        let (merged, raw_count, _) = dedup_and_merge_candidates(batches, &global_seen);
        assert_eq!(raw_count, 13);
        // 3 mirror groups (1+1+1) + 5 distinct pages = 8 unique candidates.
        assert_eq!(
            merged.len(),
            8,
            "expected 8 unique candidates after doc-mirror dedup, got: {:?}",
            merged
                .iter()
                .map(|(_, c)| c.canonical_url.as_str())
                .collect::<Vec<_>>()
        );

        let mod_params = merged
            .iter()
            .find(|(_, c)| c.canonical_url.contains("Module%20Parameters"))
            .expect("module parameters entry");
        assert_eq!(
            mod_params.1.canonical_url,
            "https://openzfs.github.io/openzfs-docs/Performance%20and%20Tuning/Module%20Parameters.html",
            "should prefer primary-tier openzfs.github.io over openzfs.readthedocs.io"
        );

        // Recording into global_seen must block cross-chapter mirrors on RTD and *.github.io.
        for (_, cand) in &merged {
            record_global_seen(&mut global_seen, cand);
        }
        let (chapter2, _, _) = dedup_and_merge_candidates(
            vec![(
                0,
                vec![
                    SearchCandidate {
                        canonical_url: "https://openzfs.readthedocs.io/en/zfs-2.2-release/Performance%20and%20Tuning/Module%20Parameters.html".to_string(),
                        title: "Dup RTD release mirror".to_string(),
                        snippet: "dup".to_string(),
                        ..Default::default()
                    },
                    SearchCandidate {
                        canonical_url: "https://another-fork.github.io/openzfs-docs/Performance%20and%20Tuning/Module%20Parameters.html".to_string(),
                        title: "Dup github.io mirror".to_string(),
                        snippet: "dup".to_string(),
                        ..Default::default()
                    },
                    SearchCandidate {
                        canonical_url: "https://openzfs.readthedocs.io/en/latest/Basic%20Concepts/RAIDZ.html".to_string(),
                        title: "Distinct Chapter 2 Page".to_string(),
                        snippet: "RAIDZ documentation.".to_string(),
                        ..Default::default()
                    },
                ],
            )],
            &global_seen,
        );
        assert_eq!(chapter2.len(), 1);
        assert_eq!(
            chapter2[0].1.canonical_url,
            "https://openzfs.readthedocs.io/en/latest/Basic%20Concepts/RAIDZ.html"
        );

        // Unrelated ReadTheDocs root pages (/en/latest/) must NOT collide across projects,
        // while same-project root mirrors (openzfs.github.io/openzfs-docs/ vs openzfs.readthedocs.io/en/latest/) MUST merge.
        let (roots, _, _) = dedup_and_merge_candidates(
            vec![(
                0,
                vec![
                    SearchCandidate {
                        canonical_url: "https://proj-a.readthedocs.io/en/latest/".to_string(),
                        title: "Project A Docs".to_string(),
                        snippet: "A".to_string(),
                        ..Default::default()
                    },
                    SearchCandidate {
                        canonical_url: "https://proj-b.readthedocs.io/en/latest/".to_string(),
                        title: "Project B Docs".to_string(),
                        snippet: "B".to_string(),
                        ..Default::default()
                    },
                    SearchCandidate {
                        canonical_url: "https://openzfs.readthedocs.io/en/latest/".to_string(),
                        title: "OpenZFS RTD Root".to_string(),
                        snippet: "RTD root".to_string(),
                        ..Default::default()
                    },
                    SearchCandidate {
                        canonical_url: "https://openzfs.github.io/openzfs-docs/".to_string(),
                        title: "OpenZFS GitHub Pages Root".to_string(),
                        snippet: "Primary root".to_string(),
                        ..Default::default()
                    },
                ],
            )],
            &HashSet::new(),
        );
        assert_eq!(
            roots.len(),
            3,
            "proj-a and proj-b roots must stay distinct while OpenZFS root mirrors merge"
        );
    }

    #[test]
    fn test_custom_domain_sphinx_mkdocs_mirror_dedup_strict_project_matching() {
        // Direct key invariants: custom docs.<project>.org / .io emit ONLY project-scoped keys
        // (never unscoped suffix: keys) and reject multi-label custom subdomains.
        let pytest_custom =
            extract_doc_mirror_keys("https://docs.pytest.org/en/8.0.x/how-to/fixtures.html");
        let pytest_rtd =
            extract_doc_mirror_keys("https://pytest.readthedocs.io/en/latest/how-to/fixtures.html");
        let pytest_gh =
            extract_doc_mirror_keys("https://pytest.github.io/pytest-docs/how-to/fixtures.html");
        assert_eq!(pytest_custom, vec!["proj:pytest/how-to/fixtures"]);
        assert!(pytest_rtd.contains(&"proj:pytest/how-to/fixtures".to_string()));
        assert!(pytest_gh.contains(&"proj:pytest/how-to/fixtures".to_string()));

        let pydantic_custom =
            extract_doc_mirror_keys("https://docs.pydantic.io/latest/concepts/models/");
        let pydantic_rtd = extract_doc_mirror_keys(
            "https://pydantic.readthedocs.io/en/stable/concepts/models.html",
        );
        let pydantic_gh =
            extract_doc_mirror_keys("https://pydantic.github.io/docs/concepts/models/index.html");
        assert_eq!(pydantic_custom, vec!["proj:pydantic/concepts/models"]);
        assert!(pydantic_rtd.contains(&"proj:pydantic/concepts/models".to_string()));
        assert!(pydantic_gh.contains(&"proj:pydantic/concepts/models".to_string()));

        // Strict project-name matching: unrelated projects, prefix-similar projects,
        // 2-letter non-lang paths (mm/ vs fs/), and multi-label subdomains never collide.
        let other_custom =
            extract_doc_mirror_keys("https://docs.otherproj.org/en/8.0.x/how-to/fixtures.html");
        assert_eq!(other_custom, vec!["proj:otherproj/how-to/fixtures"]);
        assert!(
            other_custom.iter().all(|k| !pytest_rtd.contains(k)),
            "docs.otherproj.org must never share a mirror key with pytest.readthedocs.io"
        );
        let kernel_mm = extract_doc_mirror_keys("https://docs.kernel.org/mm/page_cache.html");
        let kernel_fs = extract_doc_mirror_keys("https://docs.kernel.org/fs/page_cache.html");
        assert_eq!(kernel_mm, vec!["proj:kernel/mm/page-cache"]);
        assert_eq!(kernel_fs, vec!["proj:kernel/fs/page-cache"]);
        assert!(
            extract_doc_mirror_keys("https://docs.foo.bar.org/en/latest/how-to/fixtures.html")
                .is_empty(),
            "multi-label custom docs domain must not match loosely"
        );

        // End-to-end dedup across docs.<project>.org/.io, <project>.readthedocs.io, and <project>.github.io.
        let mut global_seen = HashSet::new();
        let batches = vec![(
            0,
            vec![
                // Group 1 (pytest): RTD arrives first, custom docs.pytest.org & github.io merge + prefer custom docs.
                SearchCandidate {
                    canonical_url: "https://pytest.readthedocs.io/en/latest/how-to/fixtures.html"
                        .to_string(),
                    title: "How to use fixtures — pytest".to_string(),
                    snippet: "RTD snippet.".to_string(),
                    provider: Some("searxng".to_string()),
                    ..Default::default()
                },
                SearchCandidate {
                    canonical_url: "https://docs.pytest.org/en/8.0.x/how-to/fixtures.html"
                        .to_string(),
                    title: "How to use fixtures — pytest documentation".to_string(),
                    snippet: "Authoritative Sphinx documentation for pytest fixtures.".to_string(),
                    provider: Some("searxng".to_string()),
                    ..Default::default()
                },
                SearchCandidate {
                    canonical_url: "https://pytest.github.io/pytest-docs/how-to/fixtures.html"
                        .to_string(),
                    title: "pytest fixtures github pages".to_string(),
                    snippet: "GH mirror.".to_string(),
                    provider: Some("searxng".to_string()),
                    ..Default::default()
                },
                // Group 2 (pydantic): MkDocs custom .io domain + RTD + github.io collapse to 1.
                SearchCandidate {
                    canonical_url: "https://pydantic.readthedocs.io/en/stable/concepts/models.html"
                        .to_string(),
                    title: "Models — Pydantic RTD".to_string(),
                    snippet: "RTD models.".to_string(),
                    provider: Some("searxng".to_string()),
                    ..Default::default()
                },
                SearchCandidate {
                    canonical_url: "https://docs.pydantic.io/latest/concepts/models/".to_string(),
                    title: "Models — Pydantic Documentation".to_string(),
                    snippet: "Detailed MkDocs custom-domain documentation for Pydantic models."
                        .to_string(),
                    provider: Some("searxng".to_string()),
                    ..Default::default()
                },
                SearchCandidate {
                    canonical_url: "https://pydantic.github.io/docs/concepts/models/index.html"
                        .to_string(),
                    title: "Models — Pydantic GH".to_string(),
                    snippet: "GH mirror.".to_string(),
                    provider: Some("searxng".to_string()),
                    ..Default::default()
                },
                // Distinct unrelated sites with identical paths MUST NOT collide.
                SearchCandidate {
                    canonical_url: "https://docs.otherproj.org/en/8.0.x/how-to/fixtures.html"
                        .to_string(),
                    title: "OtherProj Fixtures".to_string(),
                    snippet: "Unrelated project fixtures.".to_string(),
                    provider: Some("searxng".to_string()),
                    ..Default::default()
                },
                SearchCandidate {
                    canonical_url: "https://docs.kernel.org/en/latest/internals/arc-eviction.html"
                        .to_string(),
                    title: "Kernel Internals".to_string(),
                    snippet: "Unrelated kernel doc.".to_string(),
                    provider: Some("searxng".to_string()),
                    ..Default::default()
                },
                SearchCandidate {
                    canonical_url:
                        "https://alice.github.io/storage-docs/internals/arc-eviction.html"
                            .to_string(),
                    title: "Alice Storage Docs".to_string(),
                    snippet: "Unrelated github.io doc.".to_string(),
                    provider: Some("searxng".to_string()),
                    ..Default::default()
                },
            ],
        )];

        let (merged, raw_count, _) = dedup_and_merge_candidates(batches, &global_seen);
        assert_eq!(raw_count, 9);
        // 2 collapsed mirror groups (pytest, pydantic) + 3 distinct sites = 5 unique candidates.
        assert_eq!(
            merged.len(),
            5,
            "expected 5 unique candidates after custom-domain mirror dedup, got: {:?}",
            merged
                .iter()
                .map(|(_, c)| c.canonical_url.as_str())
                .collect::<Vec<_>>()
        );
        assert!(
            merged
                .iter()
                .any(|(_, c)| c.canonical_url
                    == "https://docs.pytest.org/en/8.0.x/how-to/fixtures.html"),
            "should prefer custom docs.pytest.org over pytest.readthedocs.io"
        );
        assert!(
            merged
                .iter()
                .any(|(_, c)| c.canonical_url == "https://docs.pydantic.io/latest/concepts/models/"),
            "should prefer custom docs.pydantic.io over pydantic.readthedocs.io"
        );

        // Cross-chapter global_seen blocks RTD/github.io mirrors of docs.pytest.org,
        // without blocking unrelated docs.alpha.org with the same path.
        for (_, cand) in &merged {
            record_global_seen(&mut global_seen, cand);
        }
        let (ch2, _, _) = dedup_and_merge_candidates(
            vec![(
                0,
                vec![
                    SearchCandidate {
                        canonical_url:
                            "https://pytest.readthedocs.io/en/stable/how-to/fixtures.html"
                                .to_string(),
                        title: "Dup pytest RTD".to_string(),
                        snippet: "dup".to_string(),
                        ..Default::default()
                    },
                    SearchCandidate {
                        canonical_url:
                            "https://pydantic.github.io/pydantic-docs/concepts/models.html"
                                .to_string(),
                        title: "Dup pydantic GH".to_string(),
                        snippet: "dup".to_string(),
                        ..Default::default()
                    },
                    SearchCandidate {
                        canonical_url: "https://docs.alpha.org/en/latest/how-to/fixtures.html"
                            .to_string(),
                        title: "Alpha Fixtures".to_string(),
                        snippet: "Distinct project.".to_string(),
                        ..Default::default()
                    },
                ],
            )],
            &global_seen,
        );
        assert_eq!(ch2.len(), 1);
        assert_eq!(
            ch2[0].1.canonical_url,
            "https://docs.alpha.org/en/latest/how-to/fixtures.html"
        );
    }

    #[test]
    fn test_custom_domain_dev_mirror_dedup_strict_project_matching() {
        // docs.<project>.dev emits ONLY strict project-scoped keys and matches RTD/GitHub Pages.
        let pydantic_dev =
            extract_doc_mirror_keys("https://docs.pydantic.dev/latest/concepts/models/");
        let pydantic_rtd = extract_doc_mirror_keys(
            "https://pydantic.readthedocs.io/en/stable/concepts/models.html",
        );
        let pydantic_gh =
            extract_doc_mirror_keys("https://pydantic.github.io/docs/concepts/models/index.html");
        assert_eq!(pydantic_dev, vec!["proj:pydantic/concepts/models"]);
        assert!(pydantic_rtd.contains(&"proj:pydantic/concepts/models".to_string()));
        assert!(pydantic_gh.contains(&"proj:pydantic/concepts/models".to_string()));

        let litestar_dev =
            extract_doc_mirror_keys("https://docs.litestar.dev/en/2.0/usage/routing.html");
        assert_eq!(litestar_dev, vec!["proj:litestar/usage/routing"]);

        // Strict single-label project matching: reject multi-label & empty labels, isolate projects.
        assert!(
            extract_doc_mirror_keys("https://docs.foo.bar.dev/latest/concepts/models/").is_empty(),
            "multi-label docs.foo.bar.dev must be rejected"
        );
        assert!(
            extract_doc_mirror_keys("https://docs..dev/latest/concepts/models/").is_empty(),
            "empty project label must be rejected"
        );
        let other_dev =
            extract_doc_mirror_keys("https://docs.otherproj.dev/latest/concepts/models/");
        assert_eq!(other_dev, vec!["proj:otherproj/concepts/models"]);
        assert!(
            other_dev.iter().all(|k| !pydantic_rtd.contains(k)),
            "docs.otherproj.dev must never collide with pydantic.readthedocs.io"
        );

        // End-to-end dedup collapses docs.<project>.dev + RTD + GitHub Pages and prefers .dev.
        let global_seen = HashSet::new();
        let batches = vec![(
            0,
            vec![
                SearchCandidate {
                    canonical_url: "https://pydantic.readthedocs.io/en/stable/concepts/models.html"
                        .to_string(),
                    title: "Models — Pydantic RTD".to_string(),
                    snippet: "RTD models.".to_string(),
                    provider: Some("searxng".to_string()),
                    ..Default::default()
                },
                SearchCandidate {
                    canonical_url: "https://docs.pydantic.dev/latest/concepts/models/".to_string(),
                    title: "Models — Pydantic Documentation".to_string(),
                    snippet: "Authoritative Pydantic docs on .dev.".to_string(),
                    provider: Some("searxng".to_string()),
                    ..Default::default()
                },
                SearchCandidate {
                    canonical_url: "https://pydantic.github.io/docs/concepts/models/index.html"
                        .to_string(),
                    title: "Models — Pydantic GH".to_string(),
                    snippet: "GH mirror.".to_string(),
                    provider: Some("searxng".to_string()),
                    ..Default::default()
                },
                SearchCandidate {
                    canonical_url: "https://docs.otherproj.dev/latest/concepts/models/".to_string(),
                    title: "OtherProj Models".to_string(),
                    snippet: "Distinct project on .dev.".to_string(),
                    provider: Some("searxng".to_string()),
                    ..Default::default()
                },
            ],
        )];
        let (merged, raw_count, _) = dedup_and_merge_candidates(batches, &global_seen);
        assert_eq!(raw_count, 4);
        assert_eq!(
            merged.len(),
            2,
            "pydantic mirrors collapse to 1 while otherproj stays distinct"
        );
        assert!(
            merged.iter().any(
                |(_, c)| c.canonical_url == "https://docs.pydantic.dev/latest/concepts/models/"
            ),
            "custom docs.pydantic.dev must win canonical tie-break over RTD/GitHub Pages"
        );
    }

    #[test]
    fn test_custom_domain_sh_mirror_dedup_strict_project_matching() {
        // docs.<project>.sh emits ONLY strict project-scoped keys and matches RTD/GitHub Pages.
        let astral_sh = extract_doc_mirror_keys("https://docs.astral.sh/uv/concepts/projects/");
        let astral_rtd = extract_doc_mirror_keys(
            "https://astral.readthedocs.io/en/latest/uv/concepts/projects.html",
        );
        let astral_gh = extract_doc_mirror_keys(
            "https://astral.github.io/docs/uv/concepts/projects/index.html",
        );
        assert_eq!(astral_sh, vec!["proj:astral/uv/concepts/projects"]);
        assert!(astral_rtd.contains(&"proj:astral/uv/concepts/projects".to_string()));
        assert!(astral_gh.contains(&"proj:astral/uv/concepts/projects".to_string()));

        let ruff_sh = extract_doc_mirror_keys("https://docs.ruff.sh/en/stable/configuration/");
        assert_eq!(ruff_sh, vec!["proj:ruff/configuration"]);

        // Strict single-label project matching: reject multi-label & empty labels, isolate projects.
        assert!(
            extract_doc_mirror_keys("https://docs.foo.bar.sh/uv/concepts/projects/").is_empty(),
            "multi-label docs.foo.bar.sh must be rejected"
        );
        assert!(
            extract_doc_mirror_keys("https://docs..sh/uv/concepts/projects/").is_empty(),
            "empty project label must be rejected"
        );
        let other_sh = extract_doc_mirror_keys("https://docs.otherproj.sh/uv/concepts/projects/");
        assert_eq!(other_sh, vec!["proj:otherproj/uv/concepts/projects"]);
        assert!(
            other_sh.iter().all(|k| !astral_rtd.contains(k)),
            "docs.otherproj.sh must never collide with astral.readthedocs.io"
        );

        // End-to-end dedup collapses docs.<project>.sh + RTD + GitHub Pages and prefers .sh.
        let global_seen = HashSet::new();
        let batches = vec![(
            0,
            vec![
                SearchCandidate {
                    canonical_url:
                        "https://astral.readthedocs.io/en/latest/uv/concepts/projects.html"
                            .to_string(),
                    title: "Projects — Astral RTD".to_string(),
                    snippet: "RTD uv projects.".to_string(),
                    provider: Some("searxng".to_string()),
                    ..Default::default()
                },
                SearchCandidate {
                    canonical_url: "https://docs.astral.sh/uv/concepts/projects/".to_string(),
                    title: "Projects — Astral uv Documentation".to_string(),
                    snippet: "Authoritative uv docs on .sh.".to_string(),
                    provider: Some("searxng".to_string()),
                    ..Default::default()
                },
                SearchCandidate {
                    canonical_url: "https://astral.github.io/docs/uv/concepts/projects/index.html"
                        .to_string(),
                    title: "Projects — Astral GH".to_string(),
                    snippet: "GH mirror.".to_string(),
                    provider: Some("searxng".to_string()),
                    ..Default::default()
                },
                SearchCandidate {
                    canonical_url: "https://docs.otherproj.sh/uv/concepts/projects/".to_string(),
                    title: "OtherProj Projects".to_string(),
                    snippet: "Distinct project on .sh.".to_string(),
                    provider: Some("searxng".to_string()),
                    ..Default::default()
                },
            ],
        )];
        let (merged, raw_count, _) = dedup_and_merge_candidates(batches, &global_seen);
        assert_eq!(raw_count, 4);
        assert_eq!(
            merged.len(),
            2,
            "astral mirrors collapse to 1 while otherproj stays distinct"
        );
        assert!(
            merged
                .iter()
                .any(|(_, c)| c.canonical_url == "https://docs.astral.sh/uv/concepts/projects/"),
            "custom docs.astral.sh must win canonical tie-break over RTD/GitHub Pages"
        );
    }

    #[tokio::test]
    async fn test_arxiv_html_upgrade_and_fallback_chain() {
        assert_eq!(
            arxiv_html_url_for("https://arxiv.org/abs/2609.26550v2").as_deref(),
            Some("https://arxiv.org/html/2609.26550")
        );
        assert_eq!(
            arxiv_html_url_for("https://arxiv.org/pdf/2609.26550.pdf").as_deref(),
            Some("https://arxiv.org/html/2609.26550")
        );
        assert_eq!(
            arxiv_html_url_for("https://arxiv.org/abs/cs/0112017v1").as_deref(),
            Some("https://arxiv.org/html/cs/0112017")
        );
        assert_eq!(
            arxiv_html_url_for("https://arxiv.org/html/2609.26550"),
            None
        );
        assert_eq!(
            arxiv_html_url_for("https://example.com/abs/2609.26550"),
            None
        );

        // Disallowed loopback target to confirm SSRF protection still blocks redirects from /html/.
        let secret_hits = Arc::new(AtomicUsize::new(0));
        let secret_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let secret_addr = secret_listener.local_addr().unwrap();
        let secret_hits_bg = secret_hits.clone();
        let secret_server = tokio::spawn(async move {
            while let Ok((mut sock, _)) = secret_listener.accept().await {
                secret_hits_bg.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 1024];
                let _ = sock.read(&mut buf).await;
                let resp = "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: 6\r\nConnection: close\r\n\r\nSECRET";
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = [0u8; 2048];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let path = req
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("/");
                if path == "/html/ssrf" {
                    let resp = format!(
                        "HTTP/1.1 302 Found\r\nLocation: http://{secret_addr}/leak\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                    continue;
                }
                let (status, body) = match path {
                    "/html/2609.26550" => (
                        "200 OK",
                        "<html><body><article><h1>Full Paper</h1><p>Full LaTeXML body text.</p></article></body></html>",
                    ),
                    "/abs/2609.26550" => (
                        "200 OK",
                        "<html><body><p>Abstract page fallback text.</p></body></html>",
                    ),
                    "/html/2001.00001" => ("404 Not Found", "not found"),
                    "/abs/2001.00001" => (
                        "200 OK",
                        "<html><body><p>Older paper abstract text.</p></body></html>",
                    ),
                    "/abs/ssrf" => (
                        "200 OK",
                        "<html><body><p>Safe abs fallback after SSRF block.</p></body></html>",
                    ),
                    _ => ("500 Internal Server Error", "err"),
                };
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: text/html\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        let cand_html_ok = SearchCandidate {
            canonical_url: format!("http://{addr}/abs/2609.26550"),
            title: "Paper".into(),
            snippet: "snippet fallback".into(),
            ..Default::default()
        };
        let out_ok = fetch_page_excerpt_with_policy(
            &cand_html_ok,
            Some(&format!("http://{addr}/html/2609.26550")),
            |a| a == addr,
        )
        .await;
        assert!(out_ok.contains("Full LaTeXML body text."));

        let cand_html_404 = SearchCandidate {
            canonical_url: format!("http://{addr}/abs/2001.00001"),
            title: "Old Paper".into(),
            snippet: "snippet fallback".into(),
            ..Default::default()
        };
        let out_fallback = fetch_page_excerpt_with_policy(
            &cand_html_404,
            Some(&format!("http://{addr}/html/2001.00001")),
            |a| a == addr,
        )
        .await;
        assert!(out_fallback.contains("Older paper abstract text."));

        let cand_ssrf = SearchCandidate {
            canonical_url: format!("http://{addr}/abs/ssrf"),
            title: "SSRF Test".into(),
            snippet: "snippet fallback".into(),
            ..Default::default()
        };
        let out_ssrf = fetch_page_excerpt_with_policy(
            &cand_ssrf,
            Some(&format!("http://{addr}/html/ssrf")),
            |a| a == addr,
        )
        .await;
        assert!(out_ssrf.contains("Safe abs fallback after SSRF block."));
        assert_eq!(secret_hits.load(Ordering::SeqCst), 0);

        let cand_both_fail = SearchCandidate {
            canonical_url: format!("http://{addr}/abs/9999.99999"),
            title: "Broken".into(),
            snippet: "snippet fallback".into(),
            ..Default::default()
        };
        let out_snip = fetch_page_excerpt_with_policy(
            &cand_both_fail,
            Some(&format!("http://{addr}/html/9999.99999")),
            |a| a == addr,
        )
        .await;
        assert_eq!(out_snip, "snippet fallback");

        server.abort();
        secret_server.abort();
    }

    #[tokio::test]
    async fn test_concurrent_search_and_dedup_with_federated_and_partial_failure() {
        let searx_body = json!({
            "results": [{
                "url": "https://example.com/speculative-guide",
                "title": "Speculative Decoding Practical Guide",
                "content": "Guide to speculative decoding in LLMs."
            }]
        })
        .to_string();
        let (sx_url, _, sx_h) = spawn_mock_http("200 OK", "application/json", searx_body).await;

        let oa_body = json!({
            "results": [{
                "id": "https://openalex.org/W1",
                "doi": "https://doi.org/10.48550/arxiv.2211.17192",
                "title": "Fast Inference via Speculative Decoding",
                "publication_year": 2023,
                "cited_by_count": 900,
                "open_access": { "oa_url": "https://arxiv.org/abs/2211.17192" },
                "abstract_inverted_index": { "Speculative": [0], "decoding": [1], "LLM": [2] }
            }]
        })
        .to_string();
        let (oa_url, _, oa_h) = spawn_mock_http("200 OK", "application/json", oa_body).await;

        let arxiv_body = r#"<feed xmlns="http://www.w3.org/2005/Atom">
<entry>
  <id>http://arxiv.org/abs/2211.17192v2</id>
  <published>2022-11-30T00:00:00Z</published>
  <title>Fast Inference via Speculative Decoding</title>
  <summary>Speculative decoding for transformers.</summary>
</entry>
</feed>"#
            .to_string();
        let (ax_url, _, ax_h) = spawn_mock_http("200 OK", "application/atom+xml", arxiv_body).await;

        // Crossref deliberately fails with 500 to test graceful fallback.
        let (cr_url, _, cr_h) = spawn_mock_http(
            "500 Internal Server Error",
            "text/plain",
            "boom".to_string(),
        )
        .await;

        let hn_body = json!({
            "hits": [{
                "objectID": "12345",
                "title": "Speculative decoding in llama.cpp",
                "url": "https://github.com/ggerganov/llama.cpp",
                "points": 250,
                "num_comments": 80,
                "created_at": "2024-05-01T00:00:00Z"
            }]
        })
        .to_string();
        let (hn_url, _, hn_h) = spawn_mock_http("200 OK", "application/json", hn_body).await;

        let fed_cfg = FederatedConfig {
            enabled: true,
            openalex_base_url: oa_url,
            openalex_mailto: None,
            arxiv_base_url: ax_url,
            crossref_base_url: cr_url,
            hn_base_url: hn_url,
            wikipedia_api_url: "http://127.0.0.1:1/w/api.php".to_string(),
            wikinews_api_url: "http://127.0.0.1:1/w/api.php".to_string(),
            europepmc_base_url: "http://127.0.0.1:1/search".to_string(),
            pulse_db_path: None,
            brave_base_url: "http://127.0.0.1:1".to_string(),
            brave_api_key: None,
            timeout: Duration::from_secs(3),
            early_barrier_raw: EARLY_BARRIER_RAW_CANDIDATES,
            early_barrier_providers: EARLY_BARRIER_PROVIDERS,
            early_barrier_grace: EARLY_BARRIER_GRACE,
        };

        let client = build_http_client();
        let mut global_seen = HashSet::new();
        let queries = vec!["speculative decoding LLM".to_string()];
        let (selected, stats) = concurrent_search_and_dedup_with_federated(
            &client,
            &sx_url,
            None,
            "speculative decoding LLM",
            "ai-and-ml",
            &queries,
            "yahoo,arxiv",
            5,
            &mut global_seen,
            &fed_cfg,
        )
        .await;

        assert!(stats.federated_enabled);
        assert_eq!(stats.raw_candidates, 4);
        assert_eq!(stats.unique_candidates, 3);
        assert_eq!(selected.len(), 3);
        assert_eq!(
            selected[0].canonical_url,
            "https://arxiv.org/abs/2211.17192"
        );
        assert_eq!(selected[0].corroboration_count, 2);

        sx_h.abort();
        oa_h.abort();
        ax_h.abort();
        cr_h.abort();
        hn_h.abort();
    }

    async fn spawn_delayed_mock_http(
        delay: Duration,
        status: &'static str,
        content_type: &'static str,
        body: String,
    ) -> (String, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = Arc::clone(&hits);
        let handle = tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                hits_clone.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).await;
                tokio::time::sleep(delay).await;
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });
        (format!("http://{addr}"), hits, handle)
    }

    #[test]
    fn test_federated_timeout_is_5s_and_barrier_defaults() {
        assert_eq!(FEDERATED_TIMEOUT, Duration::from_secs(5));
        assert_eq!(EARLY_BARRIER_RAW_CANDIDATES, 100);
        assert_eq!(EARLY_BARRIER_PROVIDERS, 3);
        assert!(EARLY_BARRIER_GRACE <= Duration::from_millis(750));
    }

    #[tokio::test]
    async fn test_early_completion_barrier_aborts_slow_provider_once_threshold_met() {
        let searx_body = json!({
            "results": [
                {
                    "url": "https://example.com/spec-1",
                    "title": "Speculative Decoding Overview 1",
                    "content": "Speculative decoding draft model verification."
                },
                {
                    "url": "https://example.com/spec-2",
                    "title": "Speculative Decoding Overview 2",
                    "content": "Speculative decoding speedup analysis."
                }
            ]
        })
        .to_string();
        let (sx_url, _, sx_h) = spawn_mock_http("200 OK", "application/json", searx_body).await;

        let oa_body = json!({
            "results": [{
                "id": "https://openalex.org/W10",
                "doi": "https://doi.org/10.48550/arxiv.2401.10774",
                "title": "Medusa: Simple LLM Inference Acceleration",
                "publication_year": 2024,
                "cited_by_count": 500,
                "open_access": { "oa_url": "https://arxiv.org/abs/2401.10774" },
                "abstract_inverted_index": { "Speculative": [0], "decoding": [1], "Medusa": [2] }
            }]
        })
        .to_string();
        let (oa_url, _, oa_h) = spawn_mock_http("200 OK", "application/json", oa_body).await;

        let hn_body = json!({
            "hits": [{
                "objectID": "999",
                "title": "Speculative decoding benchmarks in llama.cpp",
                "url": "https://example.org/llamacpp-specdec",
                "points": 180,
                "num_comments": 45,
                "created_at": "2024-06-01T00:00:00Z"
            }]
        })
        .to_string();
        let (hn_url, _, hn_h) = spawn_mock_http("200 OK", "application/json", hn_body).await;

        // Slow Crossref (3s) + slow arXiv (3s) must be aborted once 3 providers & >=4 raw arrive.
        let slow_cr_body = json!({ "message": { "items": [] } }).to_string();
        let (cr_url, _, cr_h) = spawn_delayed_mock_http(
            Duration::from_secs(3),
            "200 OK",
            "application/json",
            slow_cr_body,
        )
        .await;
        let (ax_url, _, ax_h) = spawn_delayed_mock_http(
            Duration::from_secs(3),
            "200 OK",
            "application/atom+xml",
            "<feed xmlns=\"http://www.w3.org/2005/Atom\"></feed>".to_string(),
        )
        .await;

        let fed_cfg = FederatedConfig {
            enabled: true,
            openalex_base_url: oa_url,
            openalex_mailto: None,
            arxiv_base_url: ax_url,
            crossref_base_url: cr_url,
            hn_base_url: hn_url,
            wikipedia_api_url: "http://127.0.0.1:1/w/api.php".to_string(),
            wikinews_api_url: "http://127.0.0.1:1/w/api.php".to_string(),
            europepmc_base_url: "http://127.0.0.1:1/search".to_string(),
            pulse_db_path: None,
            brave_base_url: "http://127.0.0.1:1".to_string(),
            brave_api_key: None,
            timeout: Duration::from_secs(5),
            early_barrier_raw: 4,
            early_barrier_providers: 3,
            early_barrier_grace: Duration::from_millis(60),
        };

        let client = build_http_client();
        let mut global_seen = HashSet::new();
        let queries = vec!["speculative decoding LLM".to_string()];
        let started = std::time::Instant::now();
        let (selected, stats) = concurrent_search_and_dedup_with_federated(
            &client,
            &sx_url,
            None,
            "speculative decoding LLM",
            "ai-and-ml",
            &queries,
            "yahoo,arxiv",
            5,
            &mut global_seen,
            &fed_cfg,
        )
        .await;
        let elapsed = started.elapsed();

        assert!(
            elapsed < Duration::from_millis(1200),
            "expected early barrier cutoff well below 3s slow provider, took {elapsed:?}"
        );
        assert!(stats.early_cutoff, "expected early_cutoff=true");
        assert!(stats.raw_candidates >= 4);
        assert!(selected.len() >= 3);

        sx_h.abort();
        oa_h.abort();
        hn_h.abort();
        cr_h.abort();
        ax_h.abort();
    }

    #[tokio::test]
    async fn test_trim_latexml_boilerplate_strips_arxiv_header_and_preserves_body() {
        let boilerplate = "Skip to main content Title: Content selection saved Report GitHub issue Back to arXiv Abstract Download PDF License: CC BY 4.0 Accessibility Navigation Menu Toggle Sidebar ";
        let article_html = format!(
            "<html><body><div class=\"desktop_header\">{boilerplate}</div><div class=\"ltx_page_main\"><div class=\"ltx_page_header\">Extra header noise</div><article class=\"ltx_document\"><h1>Medusa Speculative Decoding</h1><p>Methods and benchmark results achieving 2.2x speedup.</p></article></div></body></html>"
        );
        let trimmed = trim_latexml_boilerplate(&article_html);
        assert!(trimmed.starts_with("<article"));
        assert!(!trimmed.contains("Skip to main content"));

        let page_main_only = format!(
            "<html><body><div class=\"top_nav\">{boilerplate}</div><div class=\"ltx_page_main\"><h1>Fallback Main</h1><p>Benchmark body text.</p></div></body></html>"
        );
        let trimmed_main = trim_latexml_boilerplate(&page_main_only);
        assert!(trimmed_main.starts_with("<div class=\"ltx_page_main\""));
        assert!(!trimmed_main.contains("Skip to main content"));

        let plain = "<html><body><p>Ordinary page text.</p></body></html>";
        assert_eq!(trim_latexml_boilerplate(plain), plain);
        assert!(is_arxiv_html_url("https://arxiv.org/html/2401.10774"));
        assert!(!is_arxiv_html_url("https://arxiv.org/abs/2401.10774"));

        // Verify end-to-end through fetch_page_excerpt_with_policy
        let (html_url, _, h) = spawn_mock_http("200 OK", "text/html", article_html).await;
        let parsed = Url::parse(&html_url).unwrap();
        let addr = SocketAddr::new(
            std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
            parsed.port().unwrap(),
        );
        let cand = SearchCandidate {
            canonical_url: format!("{html_url}/abs/2401.10774"),
            title: "Medusa".into(),
            snippet: "fallback".into(),
            ..Default::default()
        };
        let excerpt = fetch_page_excerpt_with_policy(
            &cand,
            Some(&format!("{html_url}/html/2401.10774")),
            |a| a == addr,
        )
        .await;
        assert!(
            excerpt.starts_with("Medusa Speculative Decoding"),
            "expected boilerplate trimmed, got: {excerpt}"
        );
        assert!(!excerpt.contains("Skip to main content"));
        assert!(!excerpt.contains("License: CC BY 4.0"));
        h.abort();
    }

    #[tokio::test]
    async fn test_domain_aware_federated_routing_skips_academic_on_local_ops_queries() {
        for (topic, domain) in [
            (
                "Dell PowerEdge R740 iDRAC fan speed ipmitool",
                "systems-and-hardware",
            ),
            (
                "Arch Linux Hyprland screen sharing portal fix",
                "systems-and-hardware",
            ),
            (
                "OpenZFS zpool scrub tuning troubleshooting",
                "systems-and-hardware",
            ),
            (
                "nftables wireguard masquerade firewall config",
                "networking-and-protocols",
            ),
        ] {
            let r = route_federated_providers(topic, domain, true);
            assert!(!r.arxiv, "expected arxiv skipped for {topic}");
            assert!(!r.crossref, "expected crossref skipped for {topic}");
            assert!(!r.openalex, "expected openalex skipped for {topic}");
            assert!(r.hn_algolia, "expected hn_algolia kept for {topic}");
            assert!(r.brave, "expected brave kept when configured for {topic}");
        }

        for (topic, domain) in [
            ("speculative decoding LLM", "ai-and-ml"),
            (
                "OpenZFS ARC eviction heuristics benchmark paper",
                "systems-and-hardware",
            ),
            ("agentic eval harness pass@k", "agentic-engineering"),
        ] {
            let r = route_federated_providers(topic, domain, false);
            assert!(r.arxiv, "expected arxiv enabled for {topic}");
            assert!(r.crossref, "expected crossref enabled for {topic}");
            assert!(r.openalex, "expected openalex enabled for {topic}");
            assert!(r.hn_algolia);
            assert!(!r.brave);
        }

        // End-to-end mock-HTTP check: local hardware query must send 0 hits to OpenAlex/arXiv/Crossref
        let sx_body = json!({
            "results": [{
                "url": "https://wiki.archlinux.org/title/Hyprland",
                "title": "Hyprland - ArchWiki",
                "content": "Hyprland Wayland compositor configuration and xdg-desktop-portal setup."
            }]
        })
        .to_string();
        let (sx_url, sx_hits, sx_h) = spawn_mock_http("200 OK", "application/json", sx_body).await;
        let (oa_url, oa_hits, oa_h) = spawn_mock_http(
            "200 OK",
            "application/json",
            r#"{"results":[]}"#.to_string(),
        )
        .await;
        let (ax_url, ax_hits, ax_h) = spawn_mock_http(
            "200 OK",
            "application/atom+xml",
            "<feed xmlns=\"http://www.w3.org/2005/Atom\"></feed>".to_string(),
        )
        .await;
        let (cr_url, cr_hits, cr_h) = spawn_mock_http(
            "200 OK",
            "application/json",
            r#"{"message":{"items":[]}}"#.to_string(),
        )
        .await;
        let hn_body = json!({
            "hits": [{
                "objectID": "4242",
                "title": "Hyprland screen sharing troubleshooting notes",
                "url": "https://example.org/hyprland-portal",
                "points": 90,
                "num_comments": 30,
                "created_at": "2025-01-01T00:00:00Z"
            }]
        })
        .to_string();
        let (hn_url, hn_hits, hn_h) = spawn_mock_http("200 OK", "application/json", hn_body).await;

        let fed_cfg = FederatedConfig {
            enabled: true,
            openalex_base_url: oa_url,
            openalex_mailto: None,
            arxiv_base_url: ax_url,
            crossref_base_url: cr_url,
            hn_base_url: hn_url,
            wikipedia_api_url: "http://127.0.0.1:1/w/api.php".to_string(),
            wikinews_api_url: "http://127.0.0.1:1/w/api.php".to_string(),
            europepmc_base_url: "http://127.0.0.1:1/search".to_string(),
            pulse_db_path: None,
            brave_base_url: "http://127.0.0.1:1".to_string(),
            brave_api_key: None,
            timeout: Duration::from_secs(3),
            early_barrier_raw: EARLY_BARRIER_RAW_CANDIDATES,
            early_barrier_providers: EARLY_BARRIER_PROVIDERS,
            early_barrier_grace: EARLY_BARRIER_GRACE,
        };
        let client = build_http_client();
        let mut global_seen = HashSet::new();
        let queries = vec!["Arch Linux Hyprland screen sharing fix".to_string()];
        let (selected, stats) = concurrent_search_and_dedup_with_federated(
            &client,
            &sx_url,
            None,
            "Arch Linux Hyprland screen sharing fix",
            "systems-and-hardware",
            &queries,
            "yahoo,arch linux wiki,hackernews",
            5,
            &mut global_seen,
            &fed_cfg,
        )
        .await;

        assert_eq!(
            oa_hits.load(Ordering::SeqCst),
            0,
            "openalex should be skipped"
        );
        assert_eq!(ax_hits.load(Ordering::SeqCst), 0, "arxiv should be skipped");
        assert_eq!(
            cr_hits.load(Ordering::SeqCst),
            0,
            "crossref should be skipped"
        );
        assert!(sx_hits.load(Ordering::SeqCst) >= 1, "searxng should run");
        assert!(hn_hits.load(Ordering::SeqCst) >= 1, "hn_algolia should run");
        assert!(stats.raw_candidates >= 2);
        assert!(!selected.is_empty());

        sx_h.abort();
        oa_h.abort();
        ax_h.abort();
        cr_h.abort();
        hn_h.abort();
    }

    #[test]
    fn test_trim_latexml_boilerplate_prefers_ltx_title_inside_article_stripping_geometry_warnings()
    {
        let html = concat!(
            "<html><body>",
            "<div class=\"desktop_header\">Skip to main content License: CC BY 4.0</div>",
            "<h1 class=\"ltx_title\">Stray Header Outside Article</h1>",
            "<article class=\"ltx_document\">",
            "<div class=\"ltx_ERROR\">Warning: \\geometry{margin=1in} ignored by LaTeXML preamble parser</div>",
            "<p class=\"ltx_preamble_note\">\\geometry fallback warning</p>",
            "<h1 class=\"ltx_title ltx_title_document\">Revisiting WireGuard for Line-Rate Tunneling</h1>",
            "<p>We measure 9.4 Gbps throughput with io_uring batching.</p>",
            "</article>",
            "</body></html>"
        );
        let trimmed = trim_latexml_boilerplate(html);
        assert!(
            trimmed.starts_with("<h1 class=\"ltx_title"),
            "expected slice to start at <h1 class=\"ltx_title...>, got: {trimmed}"
        );
        assert!(
            !trimmed.contains("\\geometry"),
            "residual \\geometry preamble warning should be stripped: {trimmed}"
        );
        assert!(!trimmed.contains("Stray Header Outside Article"));
        assert!(trimmed.contains("Revisiting WireGuard for Line-Rate Tunneling"));
        assert!(trimmed.contains("9.4 Gbps"));
    }

    #[test]
    fn test_is_local_ops_boundary_cases_preserve_academic_systems_queries() {
        // Academic/survey/benchmark/formal-verification queries mentioning tailscale, wireguard,
        // openzfs, zfs, ebpf, or kernel MUST keep OpenAlex, arXiv, and Crossref enabled.
        for (topic, domain) in [
            (
                "Survey how Rust's async runtimes and io_uring optimize Tailscale/WireGuard tunnel throughput compared to Go implementations under high-latency RF mesh conditions.",
                "networking-and-protocols",
            ),
            (
                "Evaluate the effect of ARC heuristics on throughput and p99 latency across diverse local AI datasets stored in a single ZFS pool.",
                "systems-and-hardware",
            ),
            (
                "Model OpenZFS pool stripe geometry performance using stochastic queueing theory to predict write amplification under varying workload intensities.",
                "math-and-simulations",
            ),
            (
                "Analyze write amplification metrics and latency impact when SAS HBA330 operates in IT mode versus native mode within an OpenZFS pool on Dell PowerEdge R740 hardware.",
                "systems-and-hardware",
            ),
            (
                "Develop formal verification methods for Rust eBPF agents enforcing OWASP controls in kernel space.",
                "systems-and-hardware",
            ),
            (
                "Tailscale WireGuard kernel dataplane overhead",
                "networking-and-protocols",
            ),
            (
                "OpenZFS ARC cache eviction behavior",
                "systems-and-hardware",
            ),
            (
                "Linux kernel eBPF verifier soundness",
                "systems-and-hardware",
            ),
        ] {
            let r = route_federated_providers(topic, domain, false);
            assert!(
                r.openalex,
                "expected openalex enabled for academic/systems query: {topic}"
            );
            assert!(
                r.arxiv,
                "expected arxiv enabled for academic/systems query: {topic}"
            );
            assert!(
                r.crossref,
                "expected crossref enabled for academic/systems query: {topic}"
            );
            assert!(r.hn_algolia);
        }

        // Genuine local troubleshooting MUST still skip academic providers.
        for (topic, domain) in [
            ("iDRAC fan speed error", "systems-and-hardware"),
            ("pacman config fix", "systems-and-hardware"),
            (
                "Tailscale subnet router config error fix",
                "networking-and-protocols",
            ),
            (
                "WireGuard firewall not working troubleshoot",
                "networking-and-protocols",
            ),
            ("OpenZFS zpool import error fix", "systems-and-hardware"),
        ] {
            let r = route_federated_providers(topic, domain, false);
            assert!(
                !r.openalex,
                "expected openalex skipped for local ops: {topic}"
            );
            assert!(!r.arxiv, "expected arxiv skipped for local ops: {topic}");
            assert!(
                !r.crossref,
                "expected crossref skipped for local ops: {topic}"
            );
            assert!(r.hn_algolia);
        }
    }

    #[test]
    fn test_academic_query_distillation_long_prompts_and_edge_cases() {
        let long_wg = "Survey how Rust's async runtimes and io_uring optimize Tailscale/WireGuard tunnel throughput compared to Go implementations under high-latency RF mesh conditions.";
        let facets_wg = distill_academic_facets(long_wg, 3);
        assert_eq!(facets_wg.len(), 2, "expected 2 facets, got: {facets_wg:?}");
        assert!(facets_wg[0].contains("io_uring") && facets_wg[0].contains("Rust"));
        assert!(facets_wg[1].contains("WireGuard") && facets_wg[1].contains("throughput"));

        let ax_wg = build_arxiv_search_query(long_wg);
        assert!(
            ax_wg.contains(" AND ") && ax_wg.contains(" OR "),
            "expected Boolean facet query for arXiv, got: {ax_wg}"
        );
        assert!(!ax_wg.to_ascii_lowercase().contains("survey"));

        // OpenZFS normalization + stochastic queueing split
        let long_zfs = "Model OpenZFS pool stripe geometry performance using stochastic queueing theory to predict write amplification under varying workload intensities.";
        let facets_zfs = distill_academic_facets(long_zfs, 3);
        assert_eq!(facets_zfs.len(), 2, "expected 2 facets: {facets_zfs:?}");
        assert!(
            facets_zfs[0].contains("ZFS"),
            "OpenZFS should normalize to ZFS for academic indexes: {facets_zfs:?}"
        );
        assert!(
            facets_zfs[1].contains("queueing") && facets_zfs[1].contains("amplification"),
            "second facet should retain queueing + amplification: {facets_zfs:?}"
        );

        // Short queries stay compact and preserve core terms.
        assert_eq!(
            concise_academic_query("speculative decoding LLM", 4),
            "speculative decoding LLM"
        );
        assert_eq!(
            build_arxiv_search_query("speculative decoding LLM"),
            "all:speculative decoding LLM"
        );
        assert_eq!(
            concise_academic_query("PagedAttention", 5),
            "PagedAttention"
        );

        // All-stopword fallback and empty input never panic.
        assert_eq!(concise_academic_query("", 3), "");
        assert_eq!(concise_academic_query("   ", 3), "");
        assert!(distill_academic_facets("", 3).is_empty());
        assert_eq!(build_arxiv_search_query("   "), "");
        assert_eq!(concise_academic_query("the and for with", 3), "the and for");
    }

    #[test]
    fn test_strip_site_operators_removes_site_tokens_case_insensitively() {
        assert_eq!(
            strip_site_operators("site:mdn.io WireGuard MTU -SITE:reddit.com tuning"),
            "WireGuard MTU tuning"
        );
        assert_eq!(strip_site_operators("site:example.com"), "");
        assert_eq!(
            strip_site_operators("prefix site:example.com"),
            "prefix"
        );
        // site: stripping is applied before academic query distillation.
        assert_eq!(
            concise_academic_query("site:reddit.com WireGuard tunnel throughput", 4),
            "WireGuard tunnel throughput"
        );
        assert!(!build_arxiv_search_query("site:example.com WireGuard tunnel").contains("site"));
        assert_eq!(
            concise_hn_query("site:news.ycombinator.com WireGuard MTU tuning", ""),
            "WireGuard MTU tuning"
        );
    }

    #[test]
    fn test_route_includes_zero_quota_providers() {
        let academic = route_federated_providers("speculative decoding LLM", "ai-and-ml", false);
        assert!(academic.wikipedia);
        assert!(academic.wikinews);
        assert!(academic.europepmc);
        assert!(academic.pulse);
        let local = route_federated_providers("Arch Linux Hyprland screen sharing fix", "systems-and-hardware", false);
        assert!(!local.openalex);
        assert!(local.wikipedia);
        assert!(!local.wikinews);
        assert!(!local.europepmc);
        assert!(local.pulse);
    }

    #[tokio::test]
    async fn test_mediawiki_search_parses_wikipedia_and_wikinews() {
        let body = json!({
            "query": { "search": [{
                "title": "WireGuard",
                "pageid": 12345,
                "snippet": "<span class=\"searchmatch\">WireGuard</span> is a &lt;b&gt;VPN&lt;/b&gt; protocol.",
                "timestamp": "2025-02-03T04:05:06Z"
            }]}
        })
        .to_string();
        let (base, hits, handle) = spawn_mock_http("200 OK", "application/json", body).await;
        let mut cfg = test_federated_config(&base, &base, &base);
        cfg.wikipedia_api_url = format!("{base}/w/api.php");
        let client = build_http_client();
        let out = mediawiki_search(&client, &cfg, &cfg.wikipedia_api_url, "site:example.com WireGuardVPN", "wikipedia", "Wikipedia").await;
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].provider.as_deref(), Some("wikipedia"));
        assert_eq!(out[0].title, "WireGuard");
        assert!(out[0].canonical_url.contains("/wiki/WireGuard"), "url={}", out[0].canonical_url);
        assert!(out[0].snippet.contains("VPN") && !out[0].snippet.contains("<span"));
        assert_eq!(out[0].publication_year, Some(2025));
        handle.abort();
    }

    #[test]
    fn test_europepmc_search_url_uses_lite_result_type() {
        let url = europepmc_search_url("https://example.test/search", "malaria vaccine")
            .expect("valid base url");
        let params: std::collections::HashMap<_, _> = url.query_pairs().into_owned().collect();
        assert_eq!(params.get("query").map(String::as_str), Some("malaria vaccine"));
        assert_eq!(params.get("format").map(String::as_str), Some("json"));
        assert_eq!(params.get("pageSize").map(String::as_str), Some("20"));
        assert_eq!(params.get("resultType").map(String::as_str), Some("lite"));
    }

    #[tokio::test]
    async fn test_europepmc_search_parses_lite_results_and_strips_site_operator() {
        // Shape returned by EuropePMC resultType=lite: no abstractText, includes authorString.
        let body = json!({
            "resultList": { "result": [
                {
                    "id": "PPR123",
                    "source": "PPR",
                    "pmid": "12345678",
                    "pmcid": "PMC7654321",
                    "doi": "10.1000/xyz",
                    "title": "WireGuard VPN throughput study",
                    "authorString": "Doe J, Roe R.",
                    "journalTitle": "J Netw",
                    "pubYear": "2024",
                    "citedByCount": 17
                },
                {
                    "id": "MED999",
                    "source": "MED",
                    "pmcid": "PMC0000002",
                    "title": "WireGuard MTU measurement",
                    "authorString": "Smith A.",
                    "pubYear": "2023",
                    "citedByCount": 4
                }
            ]}
        })
        .to_string();
        let (base, hits, handle) = spawn_mock_http("200 OK", "application/json", body).await;
        let mut cfg = test_federated_config(&base, &base, &base);
        cfg.europepmc_base_url = format!("{base}/search");
        let client = build_http_client();
        let out = europepmc_search(&client, &cfg, "site:reddit.com WireGuard VPN throughput").await;
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].provider.as_deref(), Some("europepmc"));
        assert_eq!(out[0].title, "WireGuard VPN throughput study");
        assert_eq!(out[0].citation_count, Some(17));
        assert_eq!(out[0].publication_year, Some(2024));
        assert_eq!(out[0].canonical_url, "https://europepmc.org/articles/PMC7654321");
        assert_eq!(out[0].doi.as_deref(), Some("10.1000/xyz"));
        assert!(out[0].snippet.contains("Doe J, Roe R."), "snippet={}", out[0].snippet);
        assert!(out[0].snippet.contains("2024"));
        assert!(out[0].snippet.contains("WireGuard VPN throughput study"));
        assert_eq!(out[1].canonical_url, "https://europepmc.org/articles/PMC0000002");
        assert_eq!(out[1].publication_year, Some(2023));
        assert!(out[1].snippet.contains("Smith A."), "snippet={}", out[1].snippet);
        handle.abort();
    }

    #[tokio::test]
    async fn test_p2_4_europepmc_rejects_invalid_id_charset() {
        let body = json!({
            "resultList": { "result": [
                {
                    "pmcid": "../../evil?x=1",
                    "title": "Path traversal pmcid"
                },
                {
                    "pmcid": "PMC123/../../admin#frag",
                    "doi": "10.1000/valid-fallback",
                    "title": "Bad pmcid falls back to valid DOI"
                },
                {
                    "source": "../bad",
                    "id": "123",
                    "title": "Bad source traversal"
                },
                {
                    "source": "MED",
                    "id": "12345?inject=1",
                    "title": "Bad id query injection"
                },
                {
                    "source": "MED",
                    "id": "12345678",
                    "title": "Valid MED article"
                }
            ]}
        })
        .to_string();
        let (base, _hits, handle) = spawn_mock_http("200 OK", "application/json", body).await;
        let mut cfg = test_federated_config(&base, &base, &base);
        cfg.europepmc_base_url = format!("{base}/search");
        let client = build_http_client();
        let out = europepmc_search(&client, &cfg, "WireGuard").await;
        handle.abort();
        let urls: Vec<&str> = out.iter().map(|c| c.canonical_url.as_str()).collect();
        assert_eq!(
            urls,
            vec![
                "https://doi.org/10.1000/valid-fallback",
                "https://europepmc.org/article/MED/12345678",
            ],
            "invalid EuropePMC pmcid/source/id segments must be rejected: {urls:?}"
        );
    }

    #[test]
    fn test_pulse_local_search_missing_db_is_empty() {
        let missing = std::env::temp_dir().join(format!("pulse-missing-{}.db", std::process::id()));
        let _ = fs::remove_file(&missing);
        let out = crate::pulse::search_pulse(&missing, "WireGuard MTU", 5, 1_700_000_000);
        assert!(out.is_empty());
        assert!(!missing.exists(), "read path must not create the database");
    }

    fn test_federated_config(base: &str, _ax: &str, _cr: &str) -> FederatedConfig {
        FederatedConfig {
            enabled: true,
            openalex_base_url: base.to_string(),
            openalex_mailto: Some("research-rs@localhost".to_string()),
            arxiv_base_url: base.to_string(),
            crossref_base_url: base.to_string(),
            hn_base_url: base.to_string(),
            brave_base_url: format!("{base}/brave"),
            brave_api_key: None,
            wikipedia_api_url: format!("{base}/wikipedia"),
            wikinews_api_url: format!("{base}/wikinews"),
            europepmc_base_url: format!("{base}/europepmc"),
            pulse_db_path: None,
            timeout: Duration::from_secs(3),
            early_barrier_raw: EARLY_BARRIER_RAW_CANDIDATES,
            early_barrier_providers: EARLY_BARRIER_PROVIDERS,
            early_barrier_grace: EARLY_BARRIER_GRACE,
        }
    }

    mod extra;
}
