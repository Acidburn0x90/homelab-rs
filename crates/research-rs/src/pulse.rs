#![deny(clippy::string_slice)]

use std::collections::{HashMap, HashSet};
use std::fs;
use std::future::Future;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::time::Duration;

use homelab_core::{html_to_clean_text, is_public_unicast_ip};
use quick_xml::events::{BytesStart, Event};
use quick_xml::Reader;
use reqwest::Client;
use rusqlite::{params, Connection, OpenFlags};
use serde::Deserialize;
use tokio::sync::Semaphore;

use crate::federated::strip_site_operators;
use crate::http_retry::{days_from_civil, read_response_capped};
use crate::SearchCandidate;

const PULSE_USER_AGENT: &str = "research-rs/0.1 (pulse-feed-indexer)";
const PULSE_TIMEOUT: Duration = Duration::from_secs(8);
const MAX_FEED_BYTES: usize = 4 * 1024 * 1024;
const MAX_REDIRECTS: usize = 3;
const MAX_POLL_CONCURRENCY: usize = 8;
const RECENCY_HALF_LIFE_DAYS: f64 = 30.0;
const MAX_PULSE_SNIPPET_CHARS: usize = 700;
const MAX_XML_DEPTH: usize = 64;
const MAX_ENTRIES_PER_FEED: usize = 200;
const MAX_CAPTURE_BYTES: usize = 16 * 1024;
const DB_BUSY_TIMEOUT: Duration = Duration::from_secs(5);
const EMBEDDED_FEEDS_TOML: &str = include_str!("../feeds.toml");

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct FeedConfig {
    #[serde(default)]
    pub name: Option<String>,
    pub url: String,
    #[serde(default)]
    pub category: Option<String>,
}

#[derive(Debug, Deserialize)]
struct FeedsFile {
    #[serde(default)]
    feeds: Vec<FeedConfig>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FeedEntry {
    pub entry_key: String,
    pub url: String,
    pub title: String,
    pub summary: String,
    pub published_at: Option<i64>,
}

#[derive(Debug, Default)]
pub(crate) struct PollSummary {
    pub fetched: usize,
    pub not_modified: usize,
    pub errors: usize,
    pub new_entries: usize,
}

struct FeedFetch {
    idx: usize,
    status: Option<u16>,
    not_modified: bool,
    etag: Option<String>,
    last_modified: Option<String>,
    body: Option<String>,
    error: Option<String>,
}

pub(crate) fn default_db_path() -> PathBuf {
    if let Ok(path) = std::env::var("RESEARCH_PULSE_DB") {
        let trimmed = path.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(home).join(".local/state/atlas/pulse.db")
}

fn load_feeds_toml_from(
    explicit_path: Option<&Path>,
    env_override: Option<&str>,
    home: Option<&Path>,
    cwd: &Path,
) -> Result<(String, String), String> {
    if let Some(p) = explicit_path {
        let content = fs::read_to_string(p)
            .map_err(|e| format!("cannot read feeds file {}: {e}", p.display()))?;
        return Ok((p.display().to_string(), content));
    }
    if let Some(raw) = env_override.map(str::trim).filter(|s| !s.is_empty()) {
        let p = PathBuf::from(raw);
        let content = fs::read_to_string(&p)
            .map_err(|e| format!("cannot read feeds file {}: {e}", p.display()))?;
        return Ok((p.display().to_string(), content));
    }
    if let Some(h) = home {
        let configured = h.join(".config/research-rs/feeds.toml");
        if configured.exists() {
            let content = fs::read_to_string(&configured)
                .map_err(|e| format!("cannot read feeds file {}: {e}", configured.display()))?;
            return Ok((configured.display().to_string(), content));
        }
    }
    for rel in ["crates/research-rs/feeds.toml", "feeds.toml"] {
        let candidate = cwd.join(rel);
        if candidate.exists() {
            let content = fs::read_to_string(&candidate)
                .map_err(|e| format!("cannot read feeds file {}: {e}", candidate.display()))?;
            return Ok((candidate.display().to_string(), content));
        }
    }
    Ok((
        "<embedded feeds.toml>".to_string(),
        EMBEDDED_FEEDS_TOML.to_string(),
    ))
}

fn load_feeds_toml(explicit_path: Option<&Path>) -> Result<(String, String), String> {
    let env_override = std::env::var("RESEARCH_PULSE_FEEDS").ok();
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    load_feeds_toml_from(
        explicit_path,
        env_override.as_deref(),
        home.as_deref(),
        &cwd,
    )
}

pub(crate) fn parse_feeds_toml(content: &str) -> Result<Vec<FeedConfig>, String> {
    let parsed: FeedsFile = toml::from_str(content).map_err(|e| e.to_string())?;
    let mut seen = HashSet::new();
    let mut feeds = Vec::with_capacity(parsed.feeds.len());
    for feed in parsed.feeds {
        let url = feed.url.trim().to_string();
        if url.is_empty() || !seen.insert(url.clone()) {
            continue;
        }
        feeds.push(FeedConfig {
            name: feed.name.map(|n| n.trim().to_string()).filter(|n| !n.is_empty()),
            url,
            category: feed.category,
        });
    }
    Ok(feeds)
}

async fn default_dns_resolve(host: String, port: u16) -> Result<Vec<SocketAddr>, String> {
    tokio::net::lookup_host((host.as_str(), port))
        .await
        .map(|iter| iter.collect())
        .map_err(|e| format!("DNS resolution failed for {host}: {e}"))
}

fn check_ip_allowed(ip: IpAddr, allow_loopback: bool, label: &str) -> Result<(), String> {
    if allow_loopback && ip.is_loopback() {
        return Ok(());
    }
    if !is_public_unicast_ip(ip) {
        return Err(format!("non-public feed address blocked for {label}: {ip}"));
    }
    Ok(())
}

async fn resolve_and_validate_feed_url<F, Fut>(
    url: &url::Url,
    allow_loopback: bool,
    resolver: &F,
) -> Result<(Option<String>, Vec<SocketAddr>), String>
where
    F: Fn(String, u16) -> Fut,
    Fut: Future<Output = Result<Vec<SocketAddr>, String>>,
{
    match url.scheme() {
        "http" | "https" => {}
        other => return Err(format!("unsupported scheme: {other}")),
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err("credentials in feed URL are not allowed".to_string());
    }
    let port = url.port_or_known_default().unwrap_or(80);
    let Some(host) = url.host() else {
        return Err("feed URL has no host".to_string());
    };
    match host {
        url::Host::Ipv4(v4) => {
            let ip = IpAddr::V4(v4);
            check_ip_allowed(ip, allow_loopback, &ip.to_string())?;
            Ok((None, vec![SocketAddr::new(ip, port)]))
        }
        url::Host::Ipv6(v6) => {
            let ip = IpAddr::V6(v6);
            check_ip_allowed(ip, allow_loopback, &ip.to_string())?;
            Ok((None, vec![SocketAddr::new(ip, port)]))
        }
        url::Host::Domain(domain) => {
            let lowered = domain.to_ascii_lowercase();
            let blocked_local = lowered == "localhost"
                || lowered.ends_with(".localhost")
                || lowered.ends_with(".local")
                || lowered.ends_with(".internal");
            if blocked_local && !(allow_loopback && lowered == "localhost") {
                return Err(format!("local hostname blocked: {domain}"));
            }
            let addrs = resolver(domain.to_string(), port).await?;
            if addrs.is_empty() {
                return Err(format!(
                    "DNS resolution returned no addresses for {domain}"
                ));
            }
            for addr in &addrs {
                check_ip_allowed(addr.ip(), allow_loopback, domain)?;
            }
            Ok((Some(domain.to_string()), addrs))
        }
    }
}

#[cfg(test)]
pub(crate) async fn is_safe_feed_url(url_str: &str) -> bool {
    match url::Url::parse(url_str.trim()) {
        Ok(url) => resolve_and_validate_feed_url(&url, false, &default_dns_resolve)
            .await
            .is_ok(),
        Err(_) => false,
    }
}

fn create_schema(conn: &Connection) -> Result<(), String> {
    conn.execute_batch(
        "PRAGMA journal_mode=WAL;
         PRAGMA synchronous=NORMAL;
         PRAGMA foreign_keys=ON;
         CREATE TABLE IF NOT EXISTS feeds (
             id INTEGER PRIMARY KEY,
             url TEXT NOT NULL UNIQUE,
             title TEXT NOT NULL DEFAULT '',
             etag TEXT,
             last_modified TEXT,
             last_polled INTEGER,
             last_status INTEGER,
             last_error TEXT
         );
         CREATE TABLE IF NOT EXISTS entries (
             id INTEGER PRIMARY KEY,
             feed_id INTEGER NOT NULL REFERENCES feeds(id) ON DELETE CASCADE,
             entry_key TEXT NOT NULL,
             url TEXT NOT NULL,
             title TEXT NOT NULL,
             summary TEXT NOT NULL DEFAULT '',
             feed_title TEXT NOT NULL DEFAULT '',
             published_at INTEGER,
             fetched_at INTEGER NOT NULL,
             UNIQUE(feed_id, entry_key)
         );
         CREATE VIRTUAL TABLE IF NOT EXISTS entries_fts USING fts5(
             title, summary, feed_title,
             content='entries', content_rowid='id',
             tokenize='porter unicode61'
         );
         CREATE TRIGGER IF NOT EXISTS entries_ai AFTER INSERT ON entries BEGIN
             INSERT INTO entries_fts(rowid, title, summary, feed_title)
             VALUES (new.id, new.title, new.summary, new.feed_title);
         END;
         CREATE TRIGGER IF NOT EXISTS entries_ad AFTER DELETE ON entries BEGIN
             INSERT INTO entries_fts(entries_fts, rowid, title, summary, feed_title)
             VALUES ('delete', old.id, old.title, old.summary, old.feed_title);
         END;
         CREATE TRIGGER IF NOT EXISTS entries_au AFTER UPDATE ON entries BEGIN
             INSERT INTO entries_fts(entries_fts, rowid, title, summary, feed_title)
             VALUES ('delete', old.id, old.title, old.summary, old.feed_title);
             INSERT INTO entries_fts(rowid, title, summary, feed_title)
             VALUES (new.id, new.title, new.summary, new.feed_title);
         END;",
    )
    .map_err(|e| e.to_string())
}

fn reject_symlink_path(path: &Path) -> Result<(), String> {
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(format!(
            "refusing to open symlinked pulse DB path: {}",
            path.display()
        ));
    }
    if let Some(name) = path.file_name().and_then(|n| n.to_str())
        && let Some(parent) = path.parent()
    {
        for suffix in ["-wal", "-shm"] {
            let sidecar = parent.join(format!("{name}{suffix}"));
            if let Ok(meta) = fs::symlink_metadata(&sidecar)
                && meta.file_type().is_symlink()
            {
                return Err(format!(
                    "refusing to open symlinked pulse DB sidecar: {}",
                    sidecar.display()
                ));
            }
        }
    }
    Ok(())
}

#[cfg(unix)]
fn set_db_permissions(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    if fs::symlink_metadata(path).is_ok_and(|m| !m.file_type().is_symlink()) {
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    if let Some(name) = path.file_name().and_then(|n| n.to_str())
        && let Some(parent) = path.parent()
    {
        for suffix in ["-wal", "-shm"] {
            let sidecar = parent.join(format!("{name}{suffix}"));
            if fs::symlink_metadata(&sidecar).is_ok_and(|m| !m.file_type().is_symlink()) {
                let _ = fs::set_permissions(sidecar, fs::Permissions::from_mode(0o600));
            }
        }
    }
}

#[cfg(not(unix))]
fn set_db_permissions(_path: &Path) {}

fn init_db(path: &Path) -> Result<Connection, String> {
    reject_symlink_path(path)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
        }
    }
    let flags = OpenFlags::SQLITE_OPEN_READ_WRITE
        | OpenFlags::SQLITE_OPEN_CREATE
        | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let conn = Connection::open_with_flags(path, flags).map_err(|e| e.to_string())?;
    conn.busy_timeout(DB_BUSY_TIMEOUT)
        .map_err(|e| e.to_string())?;
    create_schema(&conn)?;
    set_db_permissions(path);
    Ok(conn)
}

fn parse_date_to_epoch(raw: &str) -> Option<i64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if s.len() >= 10 && s.as_bytes().get(4) == Some(&b'-') {
        return parse_iso8601_date(s);
    }
    parse_rfc2822_date(s)
}

fn parse_ascii_digits_i64(bytes: &[u8]) -> Option<i64> {
    if bytes.is_empty() || !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    std::str::from_utf8(bytes).ok()?.parse().ok()
}

fn parse_tz_offset_secs(raw: &str) -> Option<i64> {
    let trimmed = raw.trim();
    let (sign, rest) = if let Some(r) = trimmed.strip_prefix('+') {
        (1i64, r)
    } else {
        (-1i64, trimmed.strip_prefix('-')?)
    };
    let mut digits = [0u8; 4];
    let mut count = 0usize;
    for b in rest.bytes() {
        if b.is_ascii_digit() {
            digits[count] = b;
            count += 1;
            if count == 4 {
                break;
            }
        } else if b != b':' {
            break;
        }
    }
    if count < 4 {
        return None;
    }
    let hh = parse_ascii_digits_i64(&digits[0..2])?;
    let mm = parse_ascii_digits_i64(&digits[2..4])?;
    if !(0..=23).contains(&hh) || !(0..=59).contains(&mm) {
        return None;
    }
    hh.checked_mul(3600)?
        .checked_add(mm.checked_mul(60)?)?
        .checked_mul(sign)
}

fn parse_iso8601_date(raw: &str) -> Option<i64> {
    let bytes = raw.as_bytes();
    if bytes.get(4) != Some(&b'-') || bytes.get(7) != Some(&b'-') {
        return None;
    }
    let year = parse_ascii_digits_i64(bytes.get(0..4)?)?;
    let month = parse_ascii_digits_i64(bytes.get(5..7)?)?;
    let day = parse_ascii_digits_i64(bytes.get(8..10)?)?;
    if !(1900..=9999).contains(&year)
        || !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
    {
        return None;
    }
    let mut secs = days_from_civil(year, month, day).checked_mul(86_400)?;
    if bytes.len() == 10 {
        return Some(secs);
    }
    if matches!(bytes.get(10), Some(&b'T' | &b't' | &b' ')) {
        if bytes.get(13) != Some(&b':') || bytes.get(16) != Some(&b':') {
            return None;
        }
        let hour = parse_ascii_digits_i64(bytes.get(11..13)?)?;
        let minute = parse_ascii_digits_i64(bytes.get(14..16)?)?;
        let second = parse_ascii_digits_i64(bytes.get(17..19)?)?;
        if !(0..=23).contains(&hour)
            || !(0..=59).contains(&minute)
            || !(0..=60).contains(&second)
        {
            return None;
        }
        let tod = hour
            .checked_mul(3600)?
            .checked_add(minute.checked_mul(60)?)?
            .checked_add(second)?;
        secs = secs.checked_add(tod)?;
        let rest = raw.get(19..)?;
        let rest = if let Some(after_dot) = rest.strip_prefix('.') {
            after_dot.trim_start_matches(|c: char| c.is_ascii_digit())
        } else {
            rest
        };
        let rest_trimmed = rest.trim();
        if !rest_trimmed.is_empty() && !rest_trimmed.eq_ignore_ascii_case("z") {
            let offset = parse_tz_offset_secs(rest_trimmed)?;
            secs = secs.saturating_sub(offset);
        }
        return Some(secs);
    }
    None
}

fn parse_rfc2822_date(raw: &str) -> Option<i64> {
    let tokens: Vec<&str> = raw
        .split_whitespace()
        .map(|t| t.trim_matches(','))
        .filter(|t| !t.is_empty())
        .collect();
    let month_names = [
        "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
    ];
    let month_idx = tokens.iter().position(|t| {
        let lower = t.to_ascii_lowercase();
        month_names.iter().any(|m| lower.starts_with(m))
    })?;
    let month_name = tokens.get(month_idx)?.to_ascii_lowercase();
    let month = month_names
        .iter()
        .position(|m| month_name.starts_with(m))? as i64
        + 1;
    let day = if month_idx > 0 {
        parse_ascii_digits_i64(tokens.get(month_idx - 1)?.as_bytes())?
    } else {
        return None;
    };
    if !(1..=31).contains(&day) {
        return None;
    }
    let year_raw = tokens.get(month_idx + 1)?;
    let mut year = parse_ascii_digits_i64(year_raw.as_bytes())?;
    if (0..100).contains(&year) {
        year += if year >= 70 { 1900 } else { 2000 };
    }
    if !(1900..=9999).contains(&year) {
        return None;
    }
    let mut secs = days_from_civil(year, month, day).checked_mul(86_400)?;
    if let Some(time_tok) = tokens.get(month_idx + 2)
        && time_tok.contains(':')
    {
        let parts: Vec<&str> = time_tok.split(':').collect();
        if !(2..=3).contains(&parts.len()) {
            return None;
        }
        let hh = parse_ascii_digits_i64(parts.first()?.as_bytes())?;
        let mm = parse_ascii_digits_i64(parts.get(1)?.as_bytes())?;
        let ss = match parts.get(2) {
            Some(s) => parse_ascii_digits_i64(s.as_bytes())?,
            None => 0,
        };
        if !(0..=23).contains(&hh) || !(0..=59).contains(&mm) || !(0..=60).contains(&ss) {
            return None;
        }
        let tod = hh
            .checked_mul(3600)?
            .checked_add(mm.checked_mul(60)?)?
            .checked_add(ss)?;
        secs = secs.checked_add(tod)?;
        if let Some(tz) = tokens.get(month_idx + 3) {
            let tz = tz.trim();
            if tz.starts_with('+') || tz.starts_with('-') {
                let offset = parse_tz_offset_secs(tz)?;
                secs = secs.saturating_sub(offset);
            }
        }
    }
    Some(secs)
}

fn year_from_epoch(ts: i64) -> u32 {
    let z = ts.div_euclid(86_400) + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    year.clamp(1970, 9999) as u32
}

fn clean_text(raw: &str, max_chars: usize) -> String {
    let cleaned = html_to_clean_text(raw, max_chars.saturating_mul(2));
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
        .chars()
        .take(max_chars)
        .collect()
}

fn field_for_tag(raw_tag: &str) -> Option<&'static str> {
    match raw_tag {
        "title" => Some("title"),
        "link" => Some("link"),
        "guid" | "id" => Some("id"),
        "description" | "summary" => Some("summary"),
        "content" | "content:encoded" => Some("content"),
        "pubdate" | "published" | "updated" | "dc:date" | "date" => Some("date"),
        _ => None,
    }
}

fn resolve_general_ref(e: &quick_xml::events::BytesRef) -> Option<String> {
    if let Ok(Some(ch)) = e.resolve_char_ref() {
        return Some(ch.to_string());
    }
    let raw = e.xml_content(quick_xml::XmlVersion::Explicit1_0).into_owned();
    let name = raw.trim_start_matches('&').trim_end_matches(';');
    match name {
        "amp" => Some("&".to_string()),
        "lt" => Some("<".to_string()),
        "gt" => Some(">".to_string()),
        "quot" => Some("\"".to_string()),
        "apos" => Some("'".to_string()),
        _ => None,
    }
}

fn push_capped(buf: &mut String, chunk: &str, max_bytes: usize) {
    let remaining = max_bytes.saturating_sub(buf.len());
    if remaining == 0 || chunk.is_empty() {
        return;
    }
    if chunk.len() <= remaining {
        buf.push_str(chunk);
        return;
    }
    let mut end = remaining;
    while end > 0 && !chunk.is_char_boundary(end) {
        end -= 1;
    }
    if let Some(prefix) = chunk.get(..end) {
        buf.push_str(prefix);
    }
}

fn extract_link_href(e: &BytesStart<'_>) -> Option<String> {
    let mut href: Option<String> = None;
    let mut rel: Option<String> = None;
    for attr in e.attributes().flatten() {
        let key = attr.key.local_name().as_ref().to_ascii_lowercase();
        let Ok(value) = attr.normalized_value(quick_xml::XmlVersion::Explicit1_0) else {
            continue;
        };
        if key == "href" {
            href = Some(value.trim().to_string());
        } else if key == "rel" {
            rel = Some(value.trim().to_ascii_lowercase());
        }
    }
    match href {
        Some(h) if !h.is_empty() && rel.as_deref().is_none_or(|r| r == "alternate") => Some(h),
        _ => None,
    }
}

fn sanitize_entry_url(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("http:///") || lower.starts_with("https:///") {
        return None;
    }
    let parsed = url::Url::parse(trimmed).ok()?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return None;
    }
    if parsed.host_str().is_none_or(str::is_empty) {
        return None;
    }
    Some(parsed.as_str().to_string())
}

pub(crate) fn parse_feed_xml_checked(
    xml: &str,
    fallback_title: &str,
) -> Result<Vec<FeedEntry>, String> {
    struct Draft {
        title: String,
        link: String,
        id: String,
        summary: String,
        content: String,
        date: String,
    }
    impl Draft {
        fn new() -> Self {
            Self {
                title: String::new(),
                link: String::new(),
                id: String::new(),
                summary: String::new(),
                content: String::new(),
                date: String::new(),
            }
        }
    }

    let mut reader = Reader::from_str(xml);
    let mut depth: usize = 0;
    let mut entry_depth: Option<usize> = None;
    let mut draft = Draft::new();
    let mut entries = Vec::new();
    let mut capture: Option<(&'static str, usize, String)> = None;

    loop {
        match reader.read_event() {
            Ok(Event::Start(e)) => {
                depth += 1;
                if depth > MAX_XML_DEPTH {
                    return Err("XML nesting depth limit exceeded".to_string());
                }
                let raw_tag = e.name().as_ref().to_ascii_lowercase();
                if entry_depth.is_none() && (raw_tag == "item" || raw_tag == "entry") {
                    entry_depth = Some(depth);
                    draft = Draft::new();
                    capture = None;
                } else if let Some(ed) = entry_depth
                    && depth == ed + 1
                {
                    if raw_tag == "link"
                        && draft.link.is_empty()
                        && let Some(href) = extract_link_href(&e)
                    {
                        draft.link = href;
                    }
                    if capture.is_none()
                        && let Some(field) = field_for_tag(&raw_tag)
                    {
                        capture = Some((field, depth, String::new()));
                    }
                }
            }
            Ok(Event::Empty(e)) => {
                if let Some(ed) = entry_depth
                    && depth == ed
                    && draft.link.is_empty()
                    && e.name().as_ref().eq_ignore_ascii_case("link")
                    && let Some(href) = extract_link_href(&e)
                {
                    draft.link = href;
                }
            }
            Ok(Event::End(e)) => {
                let raw_tag = e.name().as_ref().to_ascii_lowercase();
                if capture
                    .as_ref()
                    .is_some_and(|(_, cap_depth, _)| *cap_depth == depth)
                    && let Some((field, _, text)) = capture.take()
                {
                    let value = text.trim();
                    match field {
                        "title" => draft.title = value.to_string(),
                        "link" => {
                            if draft.link.is_empty() {
                                draft.link = value.to_string();
                            }
                        }
                        "id" => draft.id = value.to_string(),
                        "summary" => {
                            if !value.is_empty() {
                                if !draft.summary.is_empty() {
                                    push_capped(&mut draft.summary, " ", MAX_CAPTURE_BYTES);
                                }
                                push_capped(&mut draft.summary, value, MAX_CAPTURE_BYTES);
                            }
                        }
                        "content" => {
                            if !value.is_empty() && draft.content.is_empty() {
                                draft.content = value.to_string();
                            }
                        }
                        "date" if draft.date.is_empty() => draft.date = value.to_string(),
                        _ => {}
                    }
                }
                let closing_entry =
                    entry_depth == Some(depth) && (raw_tag == "item" || raw_tag == "entry");
                depth = depth.saturating_sub(1);
                if closing_entry {
                    entry_depth = None;
                    let url = if !draft.link.trim().is_empty() {
                        sanitize_entry_url(&draft.link)
                    } else {
                        sanitize_entry_url(&draft.id)
                    };
                    let Some(url) = url else {
                        continue;
                    };
                    let summary_source = if draft.summary.trim().is_empty() {
                        draft.content.as_str()
                    } else {
                        draft.summary.as_str()
                    };
                    let summary = clean_text(summary_source, MAX_PULSE_SNIPPET_CHARS);
                    let mut title = clean_text(&draft.title, 280);
                    if title.is_empty() {
                        title = summary.chars().take(120).collect();
                    }
                    if title.is_empty() {
                        title = fallback_title.to_string();
                    }
                    let entry_key = if !draft.id.trim().is_empty() {
                        draft.id.trim().to_string()
                    } else {
                        url.clone()
                    };
                    if !entry_key.is_empty() && !title.is_empty() {
                        entries.push(FeedEntry {
                            entry_key,
                            url,
                            title,
                            summary,
                            published_at: parse_date_to_epoch(&draft.date),
                        });
                        if entries.len() >= MAX_ENTRIES_PER_FEED {
                            return Ok(entries);
                        }
                    }
                }
            }
            Ok(Event::Text(e)) => {
                if let Some((_, _, text)) = capture.as_mut() {
                    let decoded = e.xml_content(quick_xml::XmlVersion::Explicit1_0);
                    push_capped(text, &decoded, MAX_CAPTURE_BYTES);
                }
            }
            Ok(Event::CData(e)) => {
                if let Some((_, _, text)) = capture.as_mut() {
                    let decoded = e.xml_content(quick_xml::XmlVersion::Explicit1_0);
                    push_capped(text, &decoded, MAX_CAPTURE_BYTES);
                }
            }
            Ok(Event::GeneralRef(e)) => {
                if let Some((_, _, text)) = capture.as_mut()
                    && let Some(resolved) = resolve_general_ref(&e)
                {
                    push_capped(text, &resolved, MAX_CAPTURE_BYTES);
                }
            }
            Ok(Event::Eof) => {
                if depth != 0 {
                    return Err("malformed XML: unclosed element at EOF".to_string());
                }
                break;
            }
            Err(e) => return Err(format!("malformed XML: {e}")),
            _ => {}
        }
    }
    Ok(entries)
}

#[cfg(test)]
pub(crate) fn parse_feed_xml(xml: &str, fallback_title: &str) -> Vec<FeedEntry> {
    parse_feed_xml_checked(xml, fallback_title).unwrap_or_default()
}

async fn fetch_feed_once_with_resolver<F, Fut>(
    feed: &FeedConfig,
    etag: Option<&str>,
    last_modified: Option<&str>,
    allow_loopback: bool,
    idx: usize,
    resolver: &F,
) -> FeedFetch
where
    F: Fn(String, u16) -> Fut,
    Fut: Future<Output = Result<Vec<SocketAddr>, String>>,
{
    let mut current = match url::Url::parse(feed.url.trim()) {
        Ok(u) => u,
        Err(e) => {
            return FeedFetch {
                idx,
                status: None,
                not_modified: false,
                etag: None,
                last_modified: None,
                body: None,
                error: Some(format!("invalid feed URL: {e}")),
            };
        }
    };
    for redirect_count in 0..=MAX_REDIRECTS {
        let (domain_pin, addrs) =
            match resolve_and_validate_feed_url(&current, allow_loopback, resolver).await {
                Ok(resolved) => resolved,
                Err(e) => {
                    return FeedFetch {
                        idx,
                        status: None,
                        not_modified: false,
                        etag: None,
                        last_modified: None,
                        body: None,
                        error: Some(e),
                    };
                }
            };
        let mut builder = Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(PULSE_TIMEOUT);
        if let Some(domain) = domain_pin {
            builder = builder.resolve_to_addrs(&domain, &addrs);
        }
        let hop_client = match builder.build() {
            Ok(c) => c,
            Err(e) => {
                return FeedFetch {
                    idx,
                    status: None,
                    not_modified: false,
                    etag: None,
                    last_modified: None,
                    body: None,
                    error: Some(e.to_string()),
                };
            }
        };
        let mut req = hop_client
            .get(current.clone())
            .header(reqwest::header::USER_AGENT, PULSE_USER_AGENT)
            .header(
                reqwest::header::ACCEPT,
                "application/rss+xml, application/atom+xml, application/xml, text/xml;q=0.9, */*;q=0.5",
            )
            .timeout(PULSE_TIMEOUT);
        if redirect_count == 0 {
            if let Some(etag) = etag {
                req = req.header(reqwest::header::IF_NONE_MATCH, etag);
            }
            if let Some(lm) = last_modified {
                req = req.header(reqwest::header::IF_MODIFIED_SINCE, lm);
            }
        }
        let resp = match req.send().await {
            Ok(r) => r,
            Err(e) => {
                return FeedFetch {
                    idx,
                    status: None,
                    not_modified: false,
                    etag: None,
                    last_modified: None,
                    body: None,
                    error: Some(e.to_string()),
                };
            }
        };
        let status = resp.status();
        if status.as_u16() == 304 {
            return FeedFetch {
                idx,
                status: Some(304),
                not_modified: true,
                etag: etag.map(str::to_string),
                last_modified: last_modified.map(str::to_string),
                body: None,
                error: None,
            };
        }
        if status.is_redirection() {
            if redirect_count == MAX_REDIRECTS {
                return FeedFetch {
                    idx,
                    status: Some(status.as_u16()),
                    not_modified: false,
                    etag: None,
                    last_modified: None,
                    body: None,
                    error: Some("too many redirects".to_string()),
                };
            }
            let Some(loc) = resp
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|v| v.to_str().ok())
            else {
                return FeedFetch {
                    idx,
                    status: Some(status.as_u16()),
                    not_modified: false,
                    etag: None,
                    last_modified: None,
                    body: None,
                    error: Some("redirect without Location".to_string()),
                };
            };
            match current.join(loc) {
                Ok(next) => {
                    current = next;
                    continue;
                }
                Err(e) => {
                    return FeedFetch {
                        idx,
                        status: Some(status.as_u16()),
                        not_modified: false,
                        etag: None,
                        last_modified: None,
                        body: None,
                        error: Some(format!("bad redirect URL: {e}")),
                    };
                }
            }
        }
        if !status.is_success() {
            return FeedFetch {
                idx,
                status: Some(status.as_u16()),
                not_modified: false,
                etag: None,
                last_modified: None,
                body: None,
                error: Some(format!("HTTP {}", status.as_u16())),
            };
        }
        let etag = resp
            .headers()
            .get(reqwest::header::ETAG)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        let last_modified = resp
            .headers()
            .get(reqwest::header::LAST_MODIFIED)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        match read_response_capped(resp, MAX_FEED_BYTES).await {
            Ok(bytes) => {
                let body = String::from_utf8_lossy(&bytes).into_owned();
                return FeedFetch {
                    idx,
                    status: Some(status.as_u16()),
                    not_modified: false,
                    etag,
                    last_modified,
                    body: Some(body),
                    error: None,
                };
            }
            Err(e) => {
                return FeedFetch {
                    idx,
                    status: Some(status.as_u16()),
                    not_modified: false,
                    etag: None,
                    last_modified: None,
                    body: None,
                    error: Some(e),
                };
            }
        }
    }
    FeedFetch {
        idx,
        status: None,
        not_modified: false,
        etag: None,
        last_modified: None,
        body: None,
        error: Some("redirect limit exhausted".to_string()),
    }
}

async fn fetch_feed_once(
    feed: &FeedConfig,
    etag: Option<&str>,
    last_modified: Option<&str>,
    allow_loopback: bool,
    idx: usize,
) -> FeedFetch {
    fetch_feed_once_with_resolver(
        feed,
        etag,
        last_modified,
        allow_loopback,
        idx,
        &default_dns_resolve,
    )
    .await
}

pub(crate) async fn poll_feeds_to_db(
    db_path: &Path,
    feeds: &[FeedConfig],
    now_secs: i64,
    allow_loopback: bool,
) -> Result<PollSummary, String> {
    let mut conn = init_db(db_path)?;
    let mut prior: HashMap<String, (Option<String>, Option<String>)> = HashMap::new();
    {
        let mut stmt = conn
            .prepare("SELECT url, etag, last_modified FROM feeds")
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, Option<String>>(1)?,
                    row.get::<_, Option<String>>(2)?,
                ))
            })
            .map_err(|e| e.to_string())?;
        for row in rows {
            let (url, etag, lm) = row.map_err(|e| e.to_string())?;
            prior.insert(url, (etag, lm));
        }
    }
    let semaphore = std::sync::Arc::new(Semaphore::new(MAX_POLL_CONCURRENCY));
    let mut join_set = tokio::task::JoinSet::new();
    for (idx, feed) in feeds.iter().enumerate() {
        let feed = feed.clone();
        let permit = std::sync::Arc::clone(&semaphore);
        let prior_entry = prior.get(&feed.url).cloned();
        join_set.spawn(async move {
            let _guard = permit.acquire_owned().await.ok();
            let (etag, lm) = prior_entry.unwrap_or((None, None));
            fetch_feed_once(
                &feed,
                etag.as_deref(),
                lm.as_deref(),
                allow_loopback,
                idx,
            )
            .await
        });
    }
    let mut results: Vec<Option<FeedFetch>> = (0..feeds.len()).map(|_| None).collect();
    while let Some(joined) = join_set.join_next().await {
        if let Ok(result) = joined {
            let idx = result.idx;
            if let Some(slot) = results.get_mut(idx) {
                *slot = Some(result);
            }
        }
    }
    let mut summary = PollSummary::default();
    for (idx, feed) in feeds.iter().enumerate() {
        let Some(result) = results.get_mut(idx).and_then(Option::take) else {
            summary.errors += 1;
            continue;
        };
        conn.execute(
            "INSERT INTO feeds(url, title) VALUES(?1, ?2) ON CONFLICT(url) DO NOTHING",
            params![feed.url, feed.name.clone().unwrap_or_default()],
        )
        .map_err(|e| e.to_string())?;
        let feed_id: i64 = conn
            .query_row(
                "SELECT id FROM feeds WHERE url = ?1",
                params![feed.url],
                |row| row.get(0),
            )
            .map_err(|e| e.to_string())?;
        let feed_title = feed
            .name
            .clone()
            .filter(|n| !n.is_empty())
            .unwrap_or_else(|| {
                url::Url::parse(&feed.url)
                    .ok()
                    .and_then(|u| u.host_str().map(str::to_string))
                    .unwrap_or_else(|| feed.url.clone())
            });
        if let Some(err) = result.error.as_deref() {
            conn.execute(
                "UPDATE feeds SET last_polled=?1, last_status=?2, last_error=?3 WHERE id=?4",
                params![now_secs, result.status, err, feed_id],
            )
            .map_err(|e| e.to_string())?;
            eprintln!("[research-rs] pulse feed error {}: {err}", feed.url);
            summary.errors += 1;
            continue;
        }
        if result.not_modified {
            conn.execute(
                "UPDATE feeds SET last_polled=?1, last_status=304, last_error=NULL WHERE id=?2",
                params![now_secs, feed_id],
            )
            .map_err(|e| e.to_string())?;
            summary.not_modified += 1;
            continue;
        }
        let Some(body) = result.body.as_deref() else {
            summary.errors += 1;
            continue;
        };
        let entries = match parse_feed_xml_checked(body, &feed_title) {
            Ok(e) => e,
            Err(err) => {
                conn.execute(
                    "UPDATE feeds SET last_polled=?1, last_status=?2, last_error=?3 WHERE id=?4",
                    params![now_secs, result.status, err, feed_id],
                )
                .map_err(|e| e.to_string())?;
                eprintln!("[research-rs] pulse feed parse error {}: {err}", feed.url);
                summary.errors += 1;
                continue;
            }
        };
        let tx = conn.transaction().map_err(|e| e.to_string())?;
        let mut inserted = 0usize;
        for entry in entries {
            let changed = tx
                .execute(
                    "INSERT OR IGNORE INTO entries(feed_id, entry_key, url, title, summary, feed_title, published_at, fetched_at)
                     VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                    params![
                        feed_id,
                        entry.entry_key,
                        entry.url,
                        entry.title,
                        entry.summary,
                        feed_title,
                        entry.published_at,
                        now_secs
                    ],
                )
                .map_err(|e| e.to_string())?;
            inserted += changed;
        }
        tx.execute(
            "UPDATE feeds SET title=?1, last_polled=?2, last_status=?3, last_error=NULL,
             etag=COALESCE(?4, etag), last_modified=COALESCE(?5, last_modified) WHERE id=?6",
            params![
                feed_title,
                now_secs,
                result.status,
                result.etag,
                result.last_modified,
                feed_id
            ],
        )
        .map_err(|e| e.to_string())?;
        tx.commit().map_err(|e| e.to_string())?;
        summary.fetched += 1;
        summary.new_entries += inserted;
    }
    set_db_permissions(db_path);
    Ok(summary)
}

fn build_fts_query(query: &str) -> String {
    let stripped = strip_site_operators(query);
    let mut seen = HashSet::new();
    let mut terms = Vec::new();
    for token in stripped.split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '-')) {
        let token = token.trim_matches('-');
        if token.len() < 2 || token.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let lower = token.to_ascii_lowercase();
        if seen.insert(lower) {
            terms.push(format!("\"{}\"", token.replace('"', "")));
            if terms.len() >= 12 {
                break;
            }
        }
    }
    terms.join(" OR ")
}

pub(crate) fn search_pulse(
    db_path: &Path,
    query: &str,
    limit: usize,
    now_secs: i64,
) -> Vec<SearchCandidate> {
    if reject_symlink_path(db_path).is_err() || !db_path.exists() {
        return Vec::new();
    }
    let fts_query = build_fts_query(query);
    if fts_query.is_empty() {
        return Vec::new();
    }
    let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let Ok(conn) = Connection::open_with_flags(db_path, flags) else {
        return Vec::new();
    };
    let _ = conn.busy_timeout(DB_BUSY_TIMEOUT);
    let fetch_limit = (limit.max(1) * 8).max(50) as i64;
    let mut stmt = match conn.prepare(
        "SELECT e.url, e.title, e.summary, e.feed_title, e.published_at, e.fetched_at,
                bm25(entries_fts, 5.0, 1.0, 1.0)
         FROM entries_fts JOIN entries e ON e.id = entries_fts.rowid
         WHERE entries_fts MATCH ?1
         ORDER BY bm25(entries_fts, 5.0, 1.0, 1.0)
         LIMIT ?2",
    ) {
        Ok(s) => s,
        Err(_) => return Vec::new(),
    };
    let rows = match stmt.query_map(params![fts_query, fetch_limit], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, String>(2)?,
            row.get::<_, String>(3)?,
            row.get::<_, Option<i64>>(4)?,
            row.get::<_, i64>(5)?,
            row.get::<_, f64>(6)?,
        ))
    }) {
        Ok(r) => r,
        Err(_) => return Vec::new(),
    };
    let mut scored: Vec<(f64, SearchCandidate, String)> = Vec::new();
    for row in rows.flatten() {
        let (url, title, summary, feed_title, published_at, fetched_at, rank) = row;
        let ts = published_at.unwrap_or(fetched_at);
        let age_days = ((now_secs - ts).max(0) as f64) / 86_400.0;
        let recency = 0.5_f64.powf(age_days / RECENCY_HALF_LIFE_DAYS);
        let relevance = (-rank).max(0.0001);
        let score = relevance * (0.25 + 0.75 * recency);
        let base_snippet = if summary.trim().is_empty() {
            if feed_title.trim().is_empty() {
                title.clone()
            } else {
                format!("{} — {}", feed_title.trim(), title)
            }
        } else if feed_title.trim().is_empty() {
            summary.clone()
        } else {
            format!("{} — {}", feed_title.trim(), summary)
        };
        let snippet: String = base_snippet.chars().take(MAX_PULSE_SNIPPET_CHARS).collect();
        scored.push((
            score,
            SearchCandidate {
                canonical_url: url,
                title,
                snippet,
                provider: Some("pulse".to_string()),
                citation_count: None,
                hn_points: None,
                corroboration_count: 1,
                doi: None,
                publication_year: Some(year_from_epoch(ts)),
            },
            feed_title,
        ));
    }
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    scored
        .into_iter()
        .take(limit.max(1))
        .map(|(_, candidate, _)| candidate)
        .collect()
}

fn poll_exit_code(feeds_total: usize, summary: &PollSummary) -> i32 {
    if feeds_total > 0 && summary.fetched == 0 && summary.not_modified == 0 && summary.errors > 0 {
        1
    } else {
        0
    }
}

async fn run_pulse_poll(args: &[String], allow_loopback: bool) -> i32 {
    let mut feeds_path: Option<PathBuf> = None;
    let mut db_path: Option<PathBuf> = None;
    let mut as_json = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--feeds" if i + 1 < args.len() => {
                feeds_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--db" if i + 1 < args.len() => {
                db_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            _ => i += 1,
        }
    }
    let db_path = db_path.unwrap_or_else(default_db_path);
    let (_feeds_source, content) = match load_feeds_toml(feeds_path.as_deref()) {
        Ok(loaded) => loaded,
        Err(e) => {
            eprintln!("research-rs pulse: {e}");
            return 1;
        }
    };
    let feeds = match parse_feeds_toml(&content) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("research-rs pulse: invalid feeds TOML: {e}");
            return 1;
        }
    };
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let summary = match poll_feeds_to_db(&db_path, &feeds, now, allow_loopback).await {
        Ok(s) => s,
        Err(e) => {
            eprintln!("research-rs pulse: poll failed: {e}");
            return 1;
        }
    };
    if as_json {
        let payload = serde_json::json!({
            "feeds_total": feeds.len(),
            "fetched": summary.fetched,
            "not_modified": summary.not_modified,
            "errors": summary.errors,
            "new_entries": summary.new_entries,
            "db": db_path.display().to_string(),
        });
        match serde_json::to_string_pretty(&payload) {
            Ok(s) => println!("{s}"),
            Err(e) => eprintln!("research-rs pulse: json error: {e}"),
        }
    } else {
        println!(
            "pulse poll: feeds={} fetched={} not_modified={} errors={} new_entries={}",
            feeds.len(),
            summary.fetched,
            summary.not_modified,
            summary.errors,
            summary.new_entries
        );
    }
    poll_exit_code(feeds.len(), &summary)
}

pub(crate) async fn cmd_pulse(args: &[String]) {
    let Some(sub) = args.first().map(String::as_str) else {
        eprintln!(
            "usage: research-rs pulse <poll|query|stats> [options]\n\
             \x20 poll  [--feeds <path>] [--db <path>] [--json]\n\
             \x20 query <query...> [--limit N] [--db <path>] [--json]\n\
             \x20 stats [--db <path>] [--json]"
        );
        std::process::exit(2);
    };
    match sub {
        "-h" | "--help" => {
            println!(
                "research-rs pulse — local RSS/Atom FTS5 index\n\
                 subcommands: poll, query <terms>, stats"
            );
        }
        "poll" => {
            let code = run_pulse_poll(args.get(1..).unwrap_or(&[]), false).await;
            if code != 0 {
                std::process::exit(code);
            }
        }
        "query" => {
            let mut parts: Vec<String> = Vec::new();
            let mut db_path: Option<PathBuf> = None;
            let mut limit = 10usize;
            let mut as_json = false;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--db" if i + 1 < args.len() => {
                        db_path = Some(PathBuf::from(&args[i + 1]));
                        i += 2;
                    }
                    "--limit" if i + 1 < args.len() => {
                        limit = args[i + 1]
                            .parse::<usize>()
                            .unwrap_or(10)
                            .clamp(1, 50);
                        i += 2;
                    }
                    "--json" => {
                        as_json = true;
                        i += 1;
                    }
                    "-h" | "--help" => {
                        println!("usage: research-rs pulse query <query...> [--limit N] [--db <path>] [--json]");
                        return;
                    }
                    other => {
                        parts.push(other.to_string());
                        i += 1;
                    }
                }
            }
            let query = parts.join(" ");
            if query.trim().is_empty() {
                eprintln!("research-rs pulse query: missing query");
                std::process::exit(2);
            }
            let db_path = db_path.unwrap_or_else(default_db_path);
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0);
            let start = std::time::Instant::now();
            let results = search_pulse(&db_path, &query, limit, now);
            let elapsed_us = start.elapsed().as_micros();
            if as_json {
                let items: Vec<_> = results
                    .iter()
                    .map(|r| {
                        serde_json::json!({
                            "url": r.canonical_url,
                            "title": r.title,
                            "snippet": r.snippet,
                            "provider": r.provider,
                            "published_year": r.publication_year,
                        })
                    })
                    .collect();
                let payload = serde_json::json!({
                    "query": query,
                    "count": items.len(),
                    "elapsed_us": elapsed_us,
                    "results": items,
                });
                match serde_json::to_string_pretty(&payload) {
                    Ok(s) => println!("{s}"),
                    Err(e) => eprintln!("research-rs pulse: json error: {e}"),
                }
            } else {
                println!("pulse query: {} results in {elapsed_us}us", results.len());
                for r in &results {
                    println!("- {} ({})", r.title, r.canonical_url);
                    if !r.snippet.is_empty() {
                        println!("  {}", r.snippet);
                    }
                }
            }
        }
        "stats" => {
            let mut db_path: Option<PathBuf> = None;
            let mut as_json = false;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--db" if i + 1 < args.len() => {
                        db_path = Some(PathBuf::from(&args[i + 1]));
                        i += 2;
                    }
                    "--json" => {
                        as_json = true;
                        i += 1;
                    }
                    _ => i += 1,
                }
            }
            let db_path = db_path.unwrap_or_else(default_db_path);
            if let Err(e) = reject_symlink_path(&db_path) {
                eprintln!("research-rs pulse stats: {e}");
                std::process::exit(1);
            }
            if !db_path.exists() {
                println!("pulse stats: no index yet at {}", db_path.display());
                return;
            }
            let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
            let Ok(conn) = Connection::open_with_flags(&db_path, flags) else {
                eprintln!("research-rs pulse stats: cannot open {}", db_path.display());
                std::process::exit(1);
            };
            let _ = conn.busy_timeout(DB_BUSY_TIMEOUT);
            let feeds: i64 = conn
                .query_row("SELECT COUNT(*) FROM feeds", [], |r| r.get(0))
                .unwrap_or(0);
            let entries: i64 = conn
                .query_row("SELECT COUNT(*) FROM entries", [], |r| r.get(0))
                .unwrap_or(0);
            let last_polled: Option<i64> = conn
                .query_row("SELECT MAX(last_polled) FROM feeds", [], |r| r.get(0))
                .unwrap_or(None);
            if as_json {
                let payload = serde_json::json!({
                    "db": db_path.display().to_string(),
                    "feeds": feeds,
                    "entries": entries,
                    "last_polled": last_polled,
                });
                match serde_json::to_string_pretty(&payload) {
                    Ok(s) => println!("{s}"),
                    Err(e) => eprintln!("research-rs pulse: json error: {e}"),
                }
            } else {
                println!(
                    "pulse stats: db={} feeds={feeds} entries={entries} last_polled={}",
                    db_path.display(),
                    last_polled
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "never".to_string())
                );
            }
        }
        other => {
            eprintln!("research-rs pulse: unknown subcommand '{other}'");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests;
