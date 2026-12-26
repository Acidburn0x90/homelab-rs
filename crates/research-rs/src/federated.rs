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
            provider_rank_norm: 0.0,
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
            provider_rank_norm: 0.0,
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
            provider_rank_norm: 0.0,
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
            provider_rank_norm: 0.0,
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
    let Some(items) = val.pointer("/resultList/result").and_then(Value::as_array) else {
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
        let Some(canonical_url) = raw_url.and_then(|u| normalize_candidate_url(&u, doi.as_deref()))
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
            provider_rank_norm: 0.0,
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
            provider_rank_norm: 0.0,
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
            provider_rank_norm: 0.0,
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

/// Per-provider reciprocal rank normalization in `(0.0, 1.0]`, independent of raw
/// backend score magnitude or batch size (ImperaBench-CART federated merging).
pub(crate) fn normalized_provider_rank(pos_in_batch: usize) -> f64 {
    1.0 / (1.0 + pos_in_batch as f64)
}

/// Detects clearly disjoint specialist papers (e.g., RL/actor-critic, diffusion image
/// synthesis, astrophysics/biomed hits) leaking into unrelated queries via shared generic words.
pub(crate) fn is_domain_mismatch_candidate(
    topic: &str,
    _domain: &str,
    cand: &SearchCandidate,
) -> bool {
    let topic_low = topic.to_ascii_lowercase();
    let title_low = cand.title.to_ascii_lowercase();
    const GROUPS: &[(&[&str], &[&str])] = &[
        (
            &[
                "reinforcement",
                "actor-critic",
                "offline rl",
                "policy gradient",
                "q-learning",
                "sac",
                "ppo",
                "mdp",
                "bandit",
            ],
            &[
                "actor-critic",
                "offline rl",
                "policy reuse",
                "soft actor",
                "reinforcement learning",
            ],
        ),
        (
            &[
                "diffusion",
                "image generation",
                "video generation",
                "text-to-image",
                "denois",
            ],
            &["diffusion latent", "diffusion sampling", "text-to-image"],
        ),
        (
            &[
                "supernova",
                "astrophys",
                "malaria",
                "traditional chinese medicine",
                "plasma",
            ],
            &[
                "supernova",
                "fallback disk",
                "malaria",
                "traditional chinese medicine",
                "plasma simulation",
            ],
        ),
    ];
    GROUPS.iter().any(|(topic_terms, title_markers)| {
        !topic_terms.iter().any(|t| topic_low.contains(t))
            && title_markers.iter().any(|m| title_low.contains(m))
    })
}

/// Source-aware federated merge score: weights topical overlap and title hits above raw
/// provenance magnitude, gates citation/HN boost by relevance, and incorporates normalized
/// per-provider reciprocal rank plus domain-fit adjustment.
#[allow(clippy::too_many_arguments)]
pub(crate) fn source_aware_merge_score(
    entity_hits: usize,
    total_score: usize,
    title_hits: usize,
    host_tier: i32,
    provider_rank_norm: f64,
    raw_pboost: i32,
    off_topic_mismatch: bool,
) -> f64 {
    let rel_gate = if entity_hits > 0 {
        1.0
    } else {
        (total_score as f64 / 3.0).clamp(0.0, 1.0)
    };
    let gated_pboost = raw_pboost as f64 * rel_gate;
    let gated_rank = provider_rank_norm * if total_score >= 2 { 2.0 } else { 0.5 };
    let mismatch_pen = if off_topic_mismatch { -8.0 } else { 0.0 };
    (total_score as f64) * 2.0
        + (title_hits as f64) * 1.5
        + (host_tier as f64) * 2.0
        + gated_pboost
        + gated_rank
        + mismatch_pen
}

fn strip_parenthetical_groups(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut depth = 0usize;
    for ch in input.chars() {
        match ch {
            '(' => {
                depth += 1;
                out.push(' ');
            }
            ')' => {
                depth = depth.saturating_sub(1);
                out.push(' ');
            }
            _ if depth == 0 => out.push(ch),
            _ => out.push(' '),
        }
    }
    out
}

/// Decomposes a compound or hyper-specific zero-source query into up to 2 simpler,
/// bounded sub-queries (2..=6 core tokens each) for one bounded retry round.
pub(crate) fn decompose_zero_source_subqueries(
    topic: &str,
    original_queries: &[String],
) -> Vec<String> {
    let seed = if !topic.trim().is_empty() {
        topic
    } else {
        original_queries
            .first()
            .map(String::as_str)
            .unwrap_or_default()
    };
    let stripped = strip_parenthetical_groups(&crate::arxiv::strip_arxiv_designators_from_query(
        &strip_site_operators(seed),
    ));
    let mut out: Vec<String> = Vec::new();
    let matches_orig = |cand: &str| {
        original_queries
            .iter()
            .any(|q| q.trim().eq_ignore_ascii_case(cand))
    };

    let normalized_clauses = stripped
        .replace(" alongside ", "|")
        .replace(" versus ", "|")
        .replace(" vs. ", "|")
        .replace(" vs ", "|")
        .replace([':', ';', ',', '\u{2014}', '\u{2013}'], "|");
    for clause in normalized_clauses.split('|') {
        let tokens = extract_academic_tokens(clause);
        let compact = select_top_tokens(&tokens, 5);
        if compact.split_whitespace().count() >= 2
            && !matches_orig(&compact)
            && !out.iter().any(|e| e.eq_ignore_ascii_case(&compact))
        {
            out.push(compact);
            if out.len() >= 2 {
                return out;
            }
        }
    }

    if out.len() < 2 {
        for facet in distill_academic_facets(&stripped, 4) {
            if facet.split_whitespace().count() >= 2
                && !matches_orig(&facet)
                && !out.iter().any(|e| e.eq_ignore_ascii_case(&facet))
            {
                out.push(facet);
                if out.len() >= 2 {
                    break;
                }
            }
        }
    }
    out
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
        let mut batch_prov_pos: HashMap<String, usize> = HashMap::new();
        for mut cand in list {
            if crate::arxiv::is_ephemeral_arxiv_listing_url(&cand.canonical_url) {
                continue;
            }
            raw_count += 1;
            let prov = cand
                .provider
                .clone()
                .unwrap_or_else(|| "searxng".to_string());
            let prov_pos = batch_prov_pos.entry(prov.clone()).or_insert(0);
            let prov_norm = normalized_provider_rank(*prov_pos);
            *prov_pos += 1;
            cand.provider_rank_norm = cand.provider_rank_norm.max(prov_norm);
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
                entry.cand.provider_rank_norm =
                    entry.cand.provider_rank_norm.max(cand.provider_rank_norm);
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
mod tests;
