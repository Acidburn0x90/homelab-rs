use axum::{
    Json, Router,
    body::Body,
    extract::{DefaultBodyLimit, Request, State},
    http::{HeaderMap, HeaderValue, StatusCode, Uri, header},
    middleware::{self, Next},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{get, post},
};
use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeSet, HashMap, HashSet, VecDeque},
    convert::Infallible,
    env, fs,
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpStream},
    path::Path,
    pin::Pin,
    sync::{
        Arc, Mutex, MutexGuard, RwLock,
        atomic::{AtomicU64, Ordering},
    },
    task::{Context, Poll},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, broadcast};
use tokio_stream::wrappers::{BroadcastStream, errors::BroadcastStreamRecvError};
use url::form_urlencoded;

const DEFAULT_SEARXNG_CATEGORIES: &str = "general,it";
const SEARXNG_FALLBACK_ENGINES: &str = "yahoo,wikipedia,hackernews,arch linux wiki,arxiv";
const MAX_REQUEST_BODY_BYTES: usize = 20 * 1024 * 1024;
const MAX_ERROR_BODY_BYTES: usize = 65_536;
const MAX_LLM_RESPONSE_BYTES: usize = 4 * 1024 * 1024;
const MAX_SEARXNG_RESPONSE_BYTES: usize = 2 * 1024 * 1024;
const MAX_ACTIVITY_CONTENT_BYTES: usize = 32_768;
const MAX_ACTIVITY_REASONING_BYTES: usize = 16_384;
const MAX_SSE_LINE_BUF_BYTES: usize = 131_072;
const SEARXNG_CACHE_TTL_S: u64 = 1800;
const SEARXNG_CACHE_MAX: usize = 256;
const PROBE_OK_CACHE_TTL: Duration = Duration::from_secs(15);
const LLM_QUEUE_WAIT_TIMEOUT: Duration = Duration::from_secs(240);
const SEARXNG_QUEUE_WAIT_TIMEOUT: Duration = Duration::from_secs(15);

static CALL_SEQ: AtomicU64 = AtomicU64::new(1);
static SEARCH_SEQ: AtomicU64 = AtomicU64::new(1);

fn lock_unpoisoned<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn now_epoch() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn next_unique_id(prefix: &str, seq: &AtomicU64) -> String {
    let n = seq.fetch_add(1, Ordering::Relaxed);
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
        & 0xFFFF;
    format!("{prefix}{secs:04x}{n:04x}")
}

fn truncate_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let end = s.floor_char_boundary(max_bytes);
    s[..end].to_string()
}

fn push_capped(dst: &mut String, src: &str, max_bytes: usize) {
    if dst.len() >= max_bytes || src.is_empty() {
        return;
    }
    let rem = max_bytes - dst.len();
    if src.len() <= rem {
        dst.push_str(src);
    } else {
        let end = src.floor_char_boundary(rem);
        dst.push_str(&src[..end]);
    }
}

pub fn enrich_search_path(raw_path_and_query: &str, default_categories: &str) -> String {
    let (path, query) = match raw_path_and_query.split_once('?') {
        Some((p, q)) => (p, q),
        None => (raw_path_and_query, ""),
    };
    if !path.starts_with("/search") {
        return raw_path_and_query.to_string();
    }
    let pairs: Vec<(String, String)> = form_urlencoded::parse(query.as_bytes())
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect();
    if pairs
        .iter()
        .any(|(k, v)| k == "engines" && !v.trim().is_empty())
    {
        return raw_path_and_query.to_string();
    }
    let has_non_default_cat = pairs.iter().any(|(k, v)| {
        k == "categories" && {
            let t = v.trim();
            !t.is_empty() && !t.eq_ignore_ascii_case("general")
        }
    });
    if has_non_default_cat {
        return raw_path_and_query.to_string();
    }
    let mut ser = form_urlencoded::Serializer::new(String::new());
    for (k, v) in &pairs {
        if k != "categories" {
            ser.append_pair(k, v);
        }
    }
    ser.append_pair("categories", default_categories);
    format!("{path}?{}", ser.finish())
}

pub fn with_fallback_engines(raw_path_and_query: &str, engines: &str) -> String {
    let (path, query) = match raw_path_and_query.split_once('?') {
        Some((p, q)) => (p, q),
        None => (raw_path_and_query, ""),
    };
    let mut ser = form_urlencoded::Serializer::new(String::new());
    for (k, v) in form_urlencoded::parse(query.as_bytes()) {
        if k != "engines" {
            ser.append_pair(&k, &v);
        }
    }
    ser.append_pair("engines", engines);
    format!("{path}?{}", ser.finish())
}

const CONTEXT_TRIM_MARKER: &str =
    "\n\n[...middle search content trimmed by ldr-router to fit context window...]\n\n";

fn trim_middle_to_chars(s: &str, target_chars: usize) -> String {
    let total_chars = s.chars().count();
    if total_chars <= target_chars {
        return s.to_string();
    }
    let marker_chars = CONTEXT_TRIM_MARKER.chars().count();
    let avail = target_chars.saturating_sub(marker_chars);
    let (head_chars, tail_chars) = if target_chars >= marker_chars * 10 {
        let h = (target_chars * 35) / 100;
        let t = (target_chars * 55) / 100;
        (h.min(avail), t.min(avail.saturating_sub(h.min(avail))))
    } else {
        let h = (avail * 35) / 90;
        (h, avail.saturating_sub(h))
    };
    let head_end = if head_chars == 0 {
        0
    } else {
        let raw = s.char_indices().nth(head_chars).map_or(s.len(), |(i, _)| i);
        s.floor_char_boundary(raw)
    };
    let tail_start = if tail_chars == 0 {
        s.len()
    } else {
        let skip = total_chars.saturating_sub(tail_chars);
        let raw = s.char_indices().nth(skip).map_or(s.len(), |(i, _)| i);
        s.ceil_char_boundary(raw)
    };
    if head_end >= tail_start {
        return s.to_string();
    }
    let mut out =
        String::with_capacity(head_end + CONTEXT_TRIM_MARKER.len() + (s.len() - tail_start));
    out.push_str(&s[..head_end]);
    out.push_str(CONTEXT_TRIM_MARKER);
    out.push_str(&s[tail_start..]);
    out
}

pub fn fit_payload_to_context(payload: &mut Value, max_total_chars: usize) {
    let Some(msgs) = payload.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    // Collect (msg_idx, Option<part_idx>, char_len) for every text slot.
    let mut slots: Vec<(usize, Option<usize>, usize)> = Vec::new();
    for (mi, msg) in msgs.iter().enumerate() {
        match msg.get("content") {
            Some(Value::String(s)) => slots.push((mi, None, s.chars().count())),
            Some(Value::Array(arr)) => {
                for (pi, part) in arr.iter().enumerate() {
                    let is_text = part
                        .get("type")
                        .and_then(Value::as_str)
                        .is_none_or(|t| t == "text");
                    if is_text && let Some(t) = part.get("text").and_then(Value::as_str) {
                        slots.push((mi, Some(pi), t.chars().count()));
                    }
                }
            }
            _ => {}
        }
    }
    let total: usize = slots.iter().map(|s| s.2).sum();
    if total <= max_total_chars || slots.is_empty() {
        return;
    }

    // Water-fill cap: keep smaller messages intact, trim only the largest slot(s).
    let mut order: Vec<usize> = (0..slots.len()).collect();
    order.sort_by_key(|&i| slots[i].2);
    let mut rem_budget = max_total_chars;
    let mut rem_slots = slots.len();
    let mut cap = usize::MAX;
    for &idx in &order {
        let fair = rem_budget / rem_slots;
        if slots[idx].2 <= fair {
            rem_budget = rem_budget.saturating_sub(slots[idx].2);
            rem_slots -= 1;
        } else {
            cap = fair;
            break;
        }
    }

    for &(mi, pi, len) in &slots {
        if len <= cap {
            continue;
        }
        match pi {
            None => {
                if let Some(Value::String(s)) = msgs[mi].get_mut("content") {
                    *s = trim_middle_to_chars(s, cap);
                }
            }
            Some(part_idx) => {
                if let Some(Value::Array(arr)) = msgs[mi].get_mut("content")
                    && let Some(Value::String(t)) = arr[part_idx].get_mut("text")
                {
                    *t = trim_middle_to_chars(t, cap);
                }
            }
        }
    }
}

fn normalize_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate_word_boundary(s: &str, max_chars: usize) -> String {
    let total = s.chars().count();
    if total <= max_chars {
        return s.to_string();
    }
    let cutoff = s.char_indices().nth(max_chars).map_or(s.len(), |(i, _)| i);
    let slice = &s[..cutoff];
    if let Some(pos) = slice.rfind(char::is_whitespace)
        && pos > 0
    {
        return slice[..pos].trim_end().to_string();
    }
    slice.trim_end().to_string()
}

fn extract_single_quoted_after(text: &str, marker_lower: &str) -> Option<String> {
    let lower = text.to_ascii_lowercase();
    let start = lower.find(marker_lower)? + marker_lower.len();
    let rest = &text[start..];
    let end = rest.find('\'').unwrap_or(rest.len());
    let cleaned = normalize_ws(strip_query_boilerplate(&rest[..end]));
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned)
    }
}

fn strip_query_boilerplate(s: &str) -> &str {
    let lower = s.to_ascii_lowercase();
    let mut end = s.len();
    for marker in [
        "=== content already written",
        "output format rules",
        "final synthesis failed",
    ] {
        if let Some(idx) = lower.find(marker) {
            end = end.min(idx);
        }
    }
    let mut slice = &s[..end];
    let lower_slice = slice.to_ascii_lowercase();
    if lower_slice.starts_with("research task:") {
        slice = &slice["research task:".len()..];
    } else if lower_slice.starts_with("research practical ") {
        slice = &slice["research practical ".len()..];
    }
    slice.trim()
}

pub fn sanitize_searxng_query(raw_q: &str) -> Option<String> {
    let q = normalize_ws(raw_q);
    if q.is_empty() {
        return None;
    }
    let lower = q.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "none" | "n/a" | "na" | "null" | "true" | "false" | "unknown"
    ) {
        return None;
    }
    let is_meta = lower.starts_with("research task:")
        || lower.contains("create comprehensive content for")
        || lower.contains("create content for subsection")
        || (lower.starts_with("research ") && q.chars().count() > 110)
        || q.contains("=== CONTENT ALREADY WRITTEN")
        || q.contains("OUTPUT FORMAT RULES")
        || q.chars().count() > 220;

    let cleaned = if is_meta {
        let sub = extract_single_quoted_after(&q, "subsection '")
            .or_else(|| extract_single_quoted_after(&q, "for the '"))
            .or_else(|| extract_single_quoted_after(&q, "section '"));
        let topic = extract_single_quoted_after(&q, "report about '");
        let combined = match (topic, sub) {
            (Some(t), Some(s)) => {
                if s.to_ascii_lowercase().contains(&t.to_ascii_lowercase()) {
                    s
                } else {
                    format!("{t} {s}")
                }
            }
            (Some(t), None) => t,
            (None, Some(s)) => s,
            (None, None) => normalize_ws(strip_query_boilerplate(&q)),
        };
        truncate_word_boundary(&combined, 180)
    } else {
        q
    };

    let ascii_alnum = cleaned
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .count();
    if ascii_alnum < 2 { None } else { Some(cleaned) }
}

pub fn rewrite_query_param(raw_pq: &str, new_q: &str) -> String {
    let (path, query) = match raw_pq.split_once('?') {
        Some((p, q)) => (p, q),
        None => (raw_pq, ""),
    };
    let mut ser = form_urlencoded::Serializer::new(String::new());
    let mut replaced = false;
    for (k, v) in form_urlencoded::parse(query.as_bytes()) {
        if k == "q" {
            if !replaced {
                ser.append_pair("q", new_q);
                replaced = true;
            }
        } else {
            ser.append_pair(&k, &v);
        }
    }
    if !replaced {
        ser.append_pair("q", new_q);
    }
    format!("{path}?{}", ser.finish())
}

pub fn filter_and_dedup_searxng_results(query: &str, ctype: &str, body: Bytes) -> Bytes {
    if !ctype.to_ascii_lowercase().contains("json") {
        return body;
    }
    let Ok(mut data) = serde_json::from_slice::<Value>(&body) else {
        return body;
    };
    let Some(results) = data.get("results").and_then(Value::as_array) else {
        return body;
    };

    let ql = query.to_ascii_lowercase();
    const ASTRO_PHYSICS_KW: &[&str] = &[
        "astro",
        "ligo",
        "esa",
        "mars",
        "planet",
        "cosmos",
        "gravity",
        "gravitational",
        "telescope",
        "physics",
        "quantum",
        "neutrino",
        "collider",
        "soudan",
    ];
    let allow_astro = ASTRO_PHYSICS_KW.iter().any(|kw| ql.contains(kw));
    const REJECT_ARXIV_CATS: &[&str] = &[
        "/abs/gr-qc/",
        "/abs/astro-ph/",
        "/abs/hep-ex/",
        "/abs/hep-ph/",
        "/abs/nucl-th/",
        "/abs/nucl-ex/",
    ];

    let mut seen: HashSet<String> = HashSet::new();
    let mut filtered: Vec<Value> = Vec::with_capacity(results.len().min(60));
    for item in results {
        if filtered.len() >= 60 {
            break;
        }
        let raw_url = item.get("url").and_then(Value::as_str).unwrap_or("").trim();
        if !raw_url.is_empty() {
            let raw_lower = raw_url.to_ascii_lowercase();
            if raw_lower.starts_with("http:///") || raw_lower.starts_with("https:///") {
                continue;
            }
            let (canon, host, path_lower) = homelab_core::canonicalize_url(raw_url);
            if host.is_empty() {
                continue;
            }
            let is_off_domain = !allow_astro
                && (host == "archives.esac.esa.int"
                    || host.ends_with(".archives.esac.esa.int")
                    || REJECT_ARXIV_CATS.iter().any(|cat| path_lower.contains(cat)));
            if homelab_core::is_junk_host(&host, &path_lower) || is_off_domain {
                continue;
            }
            if !seen.insert(canon) {
                continue;
            }
        }
        filtered.push(item.clone());
    }

    let new_count = filtered.len();
    if let Some(obj) = data.as_object_mut() {
        obj.insert("results".to_string(), Value::Array(filtered));
        if obj.contains_key("number_of_results") {
            obj.insert("number_of_results".to_string(), json!(new_count));
        }
    }
    match serde_json::to_vec(&data) {
        Ok(v) => Bytes::from(v),
        Err(_) => body,
    }
}

fn extract_msg_text(msg: &Value) -> String {
    match msg.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => {
            let mut out = String::new();
            for item in arr {
                if let Some(t) = item.get("text").and_then(Value::as_str) {
                    out.push_str(t);
                    out.push(' ');
                }
            }
            out
        }
        _ => String::new(),
    }
}

/// Inspect head (1200B) + tail (1200B) of each non-tool message to route LDR filter/triage/extract/headline
/// prompts onto the fast RTX 2060 lane instead of stalling 20 tok/s Mistral 5 Nano.
pub fn is_fast_scout_request(req_body: &Value) -> bool {
    if let Some(tools) = req_body.get("tools")
        && tools.as_array().is_some_and(|a| !a.is_empty())
    {
        return false;
    }
    let Some(msgs) = req_body.get("messages").and_then(Value::as_array) else {
        return false;
    };
    if msgs.is_empty() {
        return false;
    }
    let mut combined = String::new();
    for m in msgs {
        let text = extract_msg_text(m);
        if text.is_empty() {
            continue;
        }
        if text.len() <= 2400 {
            combined.push_str(&text);
        } else {
            let head_end = text.floor_char_boundary(1200);
            let tail_start = text.ceil_char_boundary(text.len().saturating_sub(1200));
            combined.push_str(&text[..head_end]);
            combined.push(' ');
            combined.push_str(&text[tail_start..]);
        }
        combined.push(' ');
    }
    let lower = combined.to_ascii_lowercase();
    if [
        "write a comprehensive report",
        "final detailed report",
        "write a thorough section",
    ]
    .iter()
    .any(|guard| lower.contains(guard))
    {
        return false;
    }
    [
        "relevance-filtering step",
        "content-extraction step",
        "report the full abstract verbatim",
        "return only a json list",
        "return only a json array",
        "summary_focus_query",
        "extract relevant information",
        "extract relevant topics/tags",
        "rate the relevance",
        "filter search results",
        "you are a search result filter",
        "rank search results",
        "generate search queries",
        "generate a comprehensive news headline",
        "high-quality internet search questions",
        "extract all concrete, searchable entities",
        "searchable entities",
        "based on our search progress, generate targeted follow-up searches",
        "targeted follow-up searches",
        "new search queries for:",
        "you will have follow up questions",
        "break down this research topic into",
        "critically reflect current knowledge",
        "follow-up questions",
        "sub-questions",
        "generate follow-up",
        "search query",
        "select the most relevant",
        "which sources",
        "extract key",
        "summarize the following snippet",
        "brief summary",
        "classify",
        "keywords",
        "table of contents",
        "create a concise title",
        "extract entities",
        "list of queries",
    ]
    .iter()
    .any(|kw| lower.contains(kw))
}

fn messages_head_tail_lower(req_body: &Value) -> String {
    let Some(msgs) = req_body.get("messages").and_then(Value::as_array) else {
        return String::new();
    };
    let mut combined = String::new();
    for m in msgs {
        let text = extract_msg_text(m);
        if text.is_empty() {
            continue;
        }
        if text.len() <= 2400 {
            combined.push_str(&text);
        } else {
            let head_end = text.floor_char_boundary(1200);
            let tail_start = text.ceil_char_boundary(text.len().saturating_sub(1200));
            combined.push_str(&text[..head_end]);
            combined.push(' ');
            combined.push_str(&text[tail_start..]);
        }
        combined.push(' ');
    }
    combined.to_ascii_lowercase()
}

pub fn is_intermediate_synthesis_request(req_body: &Value) -> bool {
    if let Some(tools) = req_body.get("tools")
        && tools.as_array().is_some_and(|a| !a.is_empty())
    {
        return false;
    }
    let Some(msgs) = req_body.get("messages").and_then(Value::as_array) else {
        return false;
    };
    if msgs.is_empty() {
        return false;
    }
    let total_chars: usize = msgs
        .iter()
        .map(|m| extract_msg_text(m).chars().count())
        .sum();
    if total_chars > 26_000 {
        return false;
    }
    let lower = messages_head_tail_lower(req_body);
    if [
        "write a comprehensive report",
        "final detailed report",
        "write a thorough section",
        "research task: create content for subsection",
        "research task: create comprehensive content",
        "table of contents",
        "most appropriate detailed report structure",
    ]
    .iter()
    .any(|guard| lower.contains(guard))
    {
        return false;
    }
    lower.contains("using the previous knowledge and new sources")
}

pub fn apply_primary_reasoning_budget(payload: &mut Value) {
    if payload.get("reasoning_budget_tokens").is_some() {
        return;
    }
    let lower = messages_head_tail_lower(payload);
    let budget = if [
        "write a comprehensive report",
        "final detailed report",
        "most appropriate detailed report structure",
        "table of contents",
    ]
    .iter()
    .any(|kw| lower.contains(kw))
    {
        1024
    } else {
        512
    };
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("reasoning_budget_tokens".to_string(), json!(budget));
    }
}

fn strip_delimited_blocks(input: &str, open: &str, close: &str) -> (String, Vec<String>) {
    let mut out = String::with_capacity(input.len());
    let mut captured = Vec::new();
    let mut rest = input;
    while let Some(s) = rest.find(open) {
        out.push_str(&rest[..s]);
        let after_open = &rest[s + open.len()..];
        if let Some(e) = after_open.find(close) {
            let inner = after_open[..e].trim();
            if !inner.is_empty() {
                captured.push(inner.to_string());
            }
            rest = &after_open[e + close.len()..];
        } else {
            out.push_str(&rest[s..]);
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    (out, captured)
}

fn strip_tool_calls_lines(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for line in input.split_inclusive('\n') {
        let lower = line.to_ascii_lowercase();
        if let Some(idx) = lower.find("[tool_calls]") {
            out.push_str(&line[..idx]);
            if line.ends_with('\n') {
                out.push('\n');
            }
        } else {
            out.push_str(line);
        }
    }
    out
}

fn strip_reasoning_tags(text: &str) -> String {
    let (s1, _) = strip_delimited_blocks(text, "<think>", "</think>");
    let (s2, _) = strip_delimited_blocks(&s1, "[THINK]", "[/THINK]");
    strip_tool_calls_lines(&s2).trim().to_string()
}

fn is_valid_int_list(inner: &str) -> bool {
    let trimmed = inner.trim();
    if trimmed.is_empty() {
        return true;
    }
    let parts: Vec<&str> = trimmed.split(',').collect();
    parts.iter().all(|p| {
        let t = p.trim();
        !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit())
    })
}

pub fn rescue_content_from_reasoning(reasoning: &str) -> String {
    let text = reasoning.trim();
    if text.is_empty() {
        return String::new();
    }
    // Strict grammar: match "[0, 2]" or "[]"; reject "[,]" / "[0, ]"; advance by 1 byte on mismatch
    let mut last_list: Option<&str> = None;
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'['
            && let Some(rel_end) = text[i + 1..].find(']')
        {
            let inner = &text[i + 1..i + 1 + rel_end];
            if is_valid_int_list(inner) {
                last_list = Some(&text[i..=i + 1 + rel_end]);
                i += 1 + rel_end + 1;
                continue;
            }
        }
        i += 1;
    }
    if let Some(lst) = last_list {
        return lst.trim().to_string();
    }
    text.lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("")
        .to_string()
}

pub fn sanitize_completion_payload(body: &[u8], has_tools: bool) -> (Vec<u8>, bool) {
    let Ok(mut data) = serde_json::from_slice::<Value>(body) else {
        return (body.to_vec(), false);
    };
    let Some(choices) = data.get_mut("choices").and_then(Value::as_array_mut) else {
        return (body.to_vec(), false);
    };
    let mut changed = false;
    for ch in choices {
        let Some(msg) = ch.get_mut("message").and_then(Value::as_object_mut) else {
            continue;
        };
        let mut reasoning = msg
            .get("reasoning_content")
            .or_else(|| msg.get("reasoning"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();

        if let Some(c_raw) = msg
            .get("content")
            .and_then(Value::as_str)
            .map(ToString::to_string)
        {
            let mut content = c_raw;
            let (s1, t1) = strip_delimited_blocks(&content, "<think>", "</think>");
            let (s2, t2) = strip_delimited_blocks(&s1, "[THINK]", "[/THINK]");
            if !t1.is_empty() || !t2.is_empty() {
                content = s2.trim().to_string();
                let mut all_t = t1;
                all_t.extend(t2);
                if reasoning.is_empty() && !all_t.is_empty() {
                    reasoning = all_t.join("\n");
                    msg.insert(
                        "reasoning_content".to_string(),
                        Value::String(reasoning.clone()),
                    );
                }
                msg.insert("content".to_string(), Value::String(content.clone()));
                changed = true;
            }
            if !has_tools && content.to_ascii_lowercase().contains("[tool_calls]") {
                content = strip_tool_calls_lines(&content).trim().to_string();
                msg.insert("content".to_string(), Value::String(content));
                changed = true;
            }
        }
        let is_empty = msg
            .get("content")
            .and_then(Value::as_str)
            .map(|s| s.trim().is_empty())
            .unwrap_or(true);
        if !has_tools && is_empty && !reasoning.trim().is_empty() {
            let rescued = rescue_content_from_reasoning(&reasoning);
            if !rescued.is_empty() {
                msg.insert("content".to_string(), Value::String(rescued));
                changed = true;
            }
        }
    }
    if changed {
        (
            serde_json::to_vec(&data).unwrap_or_else(|_| body.to_vec()),
            true,
        )
    } else {
        (body.to_vec(), false)
    }
}

fn extract_top_results(ctype: &str, body: &[u8]) -> (usize, bool, Vec<Value>) {
    if ctype.to_ascii_lowercase().contains("json") {
        if let Ok(data) = serde_json::from_slice::<Value>(body)
            && let Some(results) = data.get("results").and_then(Value::as_array)
        {
            let top: Vec<Value> = results
                .iter()
                .take(5)
                .filter_map(|item| {
                    let obj = item.as_object()?;
                    let title = obj
                        .get("title")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .chars()
                        .take(160)
                        .collect::<String>();
                    let url = obj
                        .get("url")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .chars()
                        .take(300)
                        .collect::<String>();
                    let engine = obj
                        .get("engine")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .chars()
                        .take(40)
                        .collect::<String>();
                    Some(json!({ "title": title, "url": url, "engine": engine }))
                })
                .collect();
            return (results.len(), results.is_empty(), top);
        }
        return (0, false, Vec::new());
    }
    let text = String::from_utf8_lossy(body);
    let empty = !text.contains("class=\"result") && !text.contains("class='result");
    (if empty { 0 } else { 1 }, empty, Vec::new())
}

#[derive(Debug, Clone)]
struct BackendHealth {
    cooldown_until: Option<Instant>,
    consecutive_failures: u32,
    last_status: Option<u16>,
    ewma_ms: f64,
    last_error: String,
    calls: u64,
    tokens: u64,
    chunks: u64,
    last_probe_ok: Option<Instant>,
}

impl Default for BackendHealth {
    fn default() -> Self {
        Self {
            cooldown_until: None,
            consecutive_failures: 0,
            last_status: None,
            ewma_ms: 0.0,
            last_error: String::new(),
            calls: 0,
            tokens: 0,
            chunks: 0,
            last_probe_ok: None,
        }
    }
}

#[derive(Clone)]
struct Backend {
    name: String,
    base_url: String,
    model: String,
    api_key: String,
    timeout_s: u64,
    cooldown_s: f64,
    circuit_open_threshold: u32,
    max_retries: usize,
    semaphore: Option<Arc<Semaphore>>,
    health: Arc<Mutex<BackendHealth>>,
}

impl Backend {
    fn is_available(&self, now: Instant) -> bool {
        if self.base_url.is_empty() {
            return false;
        }
        let h = lock_unpoisoned(&self.health);
        h.cooldown_until.is_none_or(|t| now >= t)
    }

    fn is_hard_blocked(&self) -> bool {
        let h = lock_unpoisoned(&self.health);
        matches!(h.last_status, Some(401..=403))
    }

    fn cooldown_deadline(&self) -> Option<Instant> {
        lock_unpoisoned(&self.health).cooldown_until
    }

    fn tripped_since(&self, now: Instant, recovery: bool, pre_failures: u32) -> bool {
        !self.is_available(now)
            && (!recovery
                || self.is_hard_blocked()
                || lock_unpoisoned(&self.health).consecutive_failures != pre_failures)
    }

    fn mark_failure(&self, err: &str, status: Option<u16>, now: Instant) {
        let mut h = lock_unpoisoned(&self.health);
        h.last_error = err.to_string();
        h.last_status = status;
        h.consecutive_failures += 1;
        let cd = if status == Some(402) {
            3600.0
        } else if matches!(status, Some(401 | 403)) {
            300.0
        } else if h.consecutive_failures >= self.circuit_open_threshold {
            let exp = (h.consecutive_failures - self.circuit_open_threshold + 1).min(8);
            (self.cooldown_s * (1u32 << exp) as f64).min(600.0)
        } else {
            self.cooldown_s
        };
        h.cooldown_until = Some(now + Duration::from_secs_f64(cd));
        h.last_probe_ok = None;
    }

    fn mark_success(&self, elapsed_ms: f64) {
        let mut h = lock_unpoisoned(&self.health);
        h.cooldown_until = None;
        h.consecutive_failures = 0;
        h.last_status = Some(200);
        h.last_error.clear();
        h.ewma_ms = if h.ewma_ms == 0.0 {
            elapsed_ms
        } else {
            0.3 * elapsed_ms + 0.7 * h.ewma_ms
        };
    }

    fn record_completion(&self, tok_delta: u64) {
        let mut h = lock_unpoisoned(&self.health);
        h.calls += 1;
        h.tokens += tok_delta;
    }

    fn record_stream_completion(&self, chunk_delta: u64) {
        let mut h = lock_unpoisoned(&self.health);
        h.calls += 1;
        h.chunks += chunk_delta;
    }

    fn snapshot(&self) -> Value {
        self.snapshot_with_options(true)
    }

    fn public_snapshot(&self) -> Value {
        self.snapshot_with_options(false)
    }

    fn snapshot_with_options(&self, include_error: bool) -> Value {
        let now = Instant::now();
        let h = lock_unpoisoned(&self.health);
        let rem = h
            .cooldown_until
            .and_then(|t| t.checked_duration_since(now))
            .map(|d| (d.as_secs_f64() * 10.0).round() / 10.0)
            .unwrap_or(0.0);
        let available = !self.base_url.is_empty() && rem == 0.0;
        let circuit_open = !available
            && (h.consecutive_failures >= self.circuit_open_threshold
                || matches!(h.last_status, Some(401..=403)));
        let mut obj = json!({
            "name": self.name,
            "model": self.model,
            "available": available,
            "cooldown_remaining_s": rem,
            "consecutive_failures": h.consecutive_failures,
            "circuit_open": circuit_open,
            "ewma_ms": (h.ewma_ms * 10.0).round() / 10.0,
            "calls": h.calls,
            "tokens": h.tokens,
            "chunks": h.chunks,
        });
        if include_error && let Some(map) = obj.as_object_mut() {
            map.insert(
                "last_error".to_string(),
                Value::String(h.last_error.clone()),
            );
        }
        obj
    }
}

#[derive(Debug, Clone, Serialize)]
struct SseEventMsg {
    event: String,
    data: String,
}

#[derive(Debug, Clone)]
struct ActiveLlm {
    id: String,
    started_at: f64,
    started_mono: Instant,
    backend: String,
    model: String,
    stream: bool,
    private: bool,
    prompt_preview: String,
    message_count: usize,
    content: String,
    reasoning: String,
    chunks: usize,
}

impl ActiveLlm {
    fn to_json(&self) -> Value {
        let elapsed_ms = (self.started_mono.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
        let chars = self.content.len() + self.reasoning.len();
        let tok_per_s = if elapsed_ms > 50.0 {
            ((chars as f64) / (elapsed_ms / 1000.0) * 10.0).round() / 10.0
        } else {
            0.0
        };
        json!({
            "id": self.id,
            "started_at": self.started_at,
            "elapsed_ms": elapsed_ms,
            "tok_per_s": tok_per_s,
            "backend": self.backend,
            "model": self.model,
            "stream": self.stream,
            "prompt_preview": self.prompt_preview,
            "message_count": self.message_count,
            "content": self.content,
            "reasoning": self.reasoning,
            "chunks": self.chunks,
        })
    }
}

#[derive(Debug, Clone, Serialize)]
struct CompletedLlm {
    id: String,
    started_at: f64,
    finished_at: f64,
    duration_ms: f64,
    status: u16,
    backend: String,
    model: String,
    stream: bool,
    prompt_preview: String,
    message_count: usize,
    content: String,
    reasoning: String,
    chunks: usize,
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    tok_per_s: f64,
    error: String,
}

#[derive(Debug, Clone, Serialize)]
struct SearchRecord {
    id: String,
    ts: f64,
    query: String,
    engines: String,
    status: u16,
    duration_ms: f64,
    result_count: usize,
    retries: u64,
    fallback_used: bool,
    top_results: Vec<Value>,
}

#[derive(Default)]
struct ActivityInner {
    active_llm: HashMap<String, ActiveLlm>,
    sse_line_bufs: HashMap<String, Vec<u8>>,
    recent_llm: VecDeque<CompletedLlm>,
    recent_searches: VecDeque<SearchRecord>,
    total_llm_calls: u64,
    total_searches: u64,
}

#[derive(Clone)]
struct ActivityTracker {
    inner: Arc<Mutex<ActivityInner>>,
    tx: broadcast::Sender<SseEventMsg>,
}

impl ActivityTracker {
    fn new() -> Self {
        let (tx, _) = broadcast::channel(1024);
        Self {
            inner: Arc::new(Mutex::new(ActivityInner::default())),
            tx,
        }
    }

    fn emit(&self, event: &str, data: Value) {
        let _ = self.tx.send(SseEventMsg {
            event: event.to_string(),
            data: data.to_string(),
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn start_llm(
        &self,
        id: &str,
        backend: &str,
        model: &str,
        stream: bool,
        prompt_preview: &str,
        message_count: usize,
        private: bool,
    ) {
        let started_at = now_epoch();
        let rec = ActiveLlm {
            id: id.to_string(),
            started_at,
            started_mono: Instant::now(),
            backend: backend.to_string(),
            model: model.to_string(),
            stream,
            private,
            prompt_preview: truncate_utf8(prompt_preview, 1600),
            message_count,
            content: String::new(),
            reasoning: String::new(),
            chunks: 0,
        };
        {
            let mut g = lock_unpoisoned(&self.inner);
            g.active_llm.insert(id.to_string(), rec);
            g.total_llm_calls += 1;
        }
        self.emit(
            "llm_start",
            json!({
                "id": id,
                "started_at": started_at,
                "backend": backend,
                "model": model,
                "stream": stream,
                "prompt_preview": truncate_utf8(prompt_preview, 240),
            }),
        );
    }

    /// Per-call_id residual byte buffer preserves split UTF-8 characters and split `data:` lines across TCP reads.
    fn append_sse_chunk(&self, id: &str, chunk: &[u8]) {
        let mut complete_lines: Vec<String> = Vec::new();
        {
            let mut g = lock_unpoisoned(&self.inner);
            let buf = g.sse_line_bufs.entry(id.to_string()).or_default();
            if buf.len() + chunk.len() <= MAX_SSE_LINE_BUF_BYTES {
                buf.extend_from_slice(chunk);
            } else {
                buf.clear();
            }
            while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                let line_bytes: Vec<u8> = buf.drain(..=pos).collect();
                let trimmed = line_bytes.strip_suffix(b"\n").unwrap_or(&line_bytes);
                let trimmed = trimmed.strip_suffix(b"\r").unwrap_or(trimmed);
                complete_lines.push(String::from_utf8_lossy(trimmed).into_owned());
            }
        }

        let mut events_to_emit: Vec<(&str, String)> = Vec::new();
        if !complete_lines.is_empty() {
            let mut g = lock_unpoisoned(&self.inner);
            if let Some(a) = g.active_llm.get_mut(id) {
                for line in &complete_lines {
                    let Some(raw) = line.strip_prefix("data:").map(str::trim) else {
                        continue;
                    };
                    if raw.is_empty() || raw == "[DONE]" {
                        continue;
                    }
                    let Ok(obj) = serde_json::from_str::<Value>(raw) else {
                        continue;
                    };
                    let Some(delta) = obj.pointer("/choices/0/delta").and_then(Value::as_object)
                    else {
                        continue;
                    };
                    if let Some(r) = delta
                        .get("reasoning_content")
                        .or_else(|| delta.get("reasoning"))
                        .and_then(Value::as_str)
                        && !r.is_empty()
                    {
                        a.chunks += 1;
                        if !a.private {
                            push_capped(&mut a.reasoning, r, MAX_ACTIVITY_REASONING_BYTES);
                            events_to_emit.push(("r", r.to_string()));
                        }
                    }
                    if let Some(c) = delta.get("content").and_then(Value::as_str)
                        && !c.is_empty()
                    {
                        a.chunks += 1;
                        if !a.private {
                            push_capped(&mut a.content, c, MAX_ACTIVITY_CONTENT_BYTES);
                            events_to_emit.push(("c", c.to_string()));
                        }
                    }
                }
            }
        }

        for (field, delta) in events_to_emit {
            self.emit("token", json!({ "id": id, "f": field, "d": delta }));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_llm(
        &self,
        id: &str,
        status: u16,
        elapsed_ms: f64,
        content: Option<&str>,
        reasoning: Option<&str>,
        prompt_tokens: Option<u64>,
        completion_tokens: Option<u64>,
        error: &str,
    ) -> usize {
        let mut emit_payload = None;
        let mut chunks_out = 0usize;
        {
            let mut g = lock_unpoisoned(&self.inner);
            g.sse_line_bufs.remove(id);
            if let Some(a) = g.active_llm.remove(id) {
                chunks_out = a.chunks;
                let (final_content, final_reasoning) = if a.private {
                    (String::new(), String::new())
                } else {
                    let raw_content = content.unwrap_or(&a.content);
                    (
                        truncate_utf8(
                            &strip_reasoning_tags(raw_content),
                            MAX_ACTIVITY_CONTENT_BYTES,
                        ),
                        truncate_utf8(
                            reasoning.unwrap_or(&a.reasoning),
                            MAX_ACTIVITY_REASONING_BYTES,
                        ),
                    )
                };
                let tps = if elapsed_ms > 50.0 {
                    if let Some(ct) = completion_tokens {
                        ((ct as f64) / (elapsed_ms / 1000.0) * 10.0).round() / 10.0
                    } else {
                        ((a.chunks as f64) / (elapsed_ms / 1000.0) * 10.0).round() / 10.0
                    }
                } else {
                    0.0
                };
                emit_payload = Some(json!({
                    "id": a.id,
                    "backend": a.backend,
                    "model": a.model,
                    "status": status,
                    "duration_ms": (elapsed_ms * 10.0).round() / 10.0,
                    "tok_per_s": tps,
                }));
                let done = CompletedLlm {
                    id: a.id,
                    started_at: a.started_at,
                    finished_at: now_epoch(),
                    duration_ms: (elapsed_ms * 10.0).round() / 10.0,
                    status,
                    backend: a.backend,
                    model: a.model,
                    stream: a.stream,
                    prompt_preview: a.prompt_preview,
                    message_count: a.message_count,
                    content: final_content,
                    reasoning: final_reasoning,
                    chunks: a.chunks,
                    prompt_tokens,
                    completion_tokens,
                    tok_per_s: tps,
                    error: if a.private && !error.is_empty() {
                        sanitize_private_error(error)
                    } else {
                        error.to_string()
                    },
                };
                g.recent_llm.push_front(done);
                while g.recent_llm.len() > 30 {
                    g.recent_llm.pop_back();
                }
            }
        }
        if let Some(p) = emit_payload {
            self.emit("llm_end", p);
        }
        chunks_out
    }

    fn record_search(&self, rec: SearchRecord) {
        let ev_val = serde_json::to_value(&rec).unwrap_or(json!({}));
        {
            let mut g = lock_unpoisoned(&self.inner);
            g.total_searches += 1;
            g.recent_searches.push_front(rec);
            while g.recent_searches.len() > 60 {
                g.recent_searches.pop_back();
            }
        }
        self.emit("search", ev_val);
    }

    fn snapshot_with_searxng(&self, backends: &[Backend], sx_snapshot: Value) -> Value {
        let (active, recent_llm, recent_searches, total_llm, total_searches) = {
            let g = lock_unpoisoned(&self.inner);
            (
                g.active_llm
                    .values()
                    .map(ActiveLlm::to_json)
                    .collect::<Vec<_>>(),
                g.recent_llm.iter().cloned().collect::<Vec<_>>(),
                g.recent_searches.iter().cloned().collect::<Vec<_>>(),
                g.total_llm_calls,
                g.total_searches,
            )
        };
        json!({
            "status": "ok",
            "ts": now_epoch(),
            "backends": backends.iter().map(Backend::snapshot).collect::<Vec<_>>(),
            "searxng_proxy": sx_snapshot,
            "active_llm": active,
            "recent_llm": recent_llm,
            "recent_searches": recent_searches,
            "totals": {
                "llm_calls": total_llm,
                "searches": total_searches,
            }
        })
    }
}

/// Ensures semaphore permit is held for the entire streaming lifetime and `active_llm` always clears on Drop.
struct GuardedLlmStream<S> {
    inner: Pin<Box<S>>,
    tracker: ActivityTracker,
    backend: Backend,
    call_id: String,
    started: Instant,
    private: bool,
    finished: bool,
    saw_chunk: bool,
    had_error: bool,
    last_error: String,
    _permit: Option<OwnedSemaphorePermit>,
}

fn sanitize_private_error(err: &str) -> String {
    if err == "client disconnected" || err == "stream error" {
        return err.to_string();
    }
    if let Some(rest) = err.strip_prefix("HTTP ") {
        let code: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if !code.is_empty() {
            return format!("HTTP {code}");
        }
    }
    "upstream error".to_string()
}

impl<S> Stream for GuardedLlmStream<S>
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
{
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match self.inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(chunk))) => {
                if !chunk.is_empty() {
                    self.saw_chunk = true;
                }
                let cid = self.call_id.clone();
                self.tracker.append_sse_chunk(&cid, &chunk);
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Ready(Some(Err(e))) => {
                self.had_error = true;
                self.last_error = if self.private {
                    "stream error".to_string()
                } else {
                    e.to_string()
                };
                Poll::Ready(Some(Err(std::io::Error::other(self.last_error.clone()))))
            }
            Poll::Ready(None) => {
                if !self.finished {
                    self.finished = true;
                    let ms = self.started.elapsed().as_secs_f64() * 1000.0;
                    if self.had_error {
                        self.backend
                            .mark_failure(&self.last_error, Some(502), Instant::now());
                        self.tracker.finish_llm(
                            &self.call_id,
                            502,
                            ms,
                            None,
                            None,
                            None,
                            None,
                            &self.last_error,
                        );
                    } else if !self.saw_chunk {
                        self.backend
                            .mark_failure("empty stream", Some(502), Instant::now());
                        self.tracker.finish_llm(
                            &self.call_id,
                            502,
                            ms,
                            None,
                            None,
                            None,
                            None,
                            "empty stream",
                        );
                    } else {
                        self.backend.mark_success(ms);
                        let chunks = self.tracker.finish_llm(
                            &self.call_id,
                            200,
                            ms,
                            None,
                            None,
                            None,
                            None,
                            "",
                        );
                        self.backend.record_stream_completion(chunks as u64);
                    }
                }
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

impl<S> Drop for GuardedLlmStream<S> {
    fn drop(&mut self) {
        if !self.finished {
            self.finished = true;
            let ms = self.started.elapsed().as_secs_f64() * 1000.0;
            let (code, msg) = if self.had_error {
                self.backend
                    .mark_failure(&self.last_error, Some(502), Instant::now());
                (502, self.last_error.as_str())
            } else {
                (499, "client disconnected")
            };
            self.tracker
                .finish_llm(&self.call_id, code, ms, None, None, None, None, msg);
        }
    }
}

struct CachedSearch {
    stored_at: Instant,
    status: u16,
    ctype: String,
    body: Bytes,
    count: usize,
    top: Vec<Value>,
}

#[derive(Default)]
struct SearxngStats {
    requests: u64,
    cache_hits: u64,
    retries: u64,
    empty_retries: u64,
    fallback_uses: u64,
    consecutive_failures: u32,
    circuit_until: Option<Instant>,
    last_error: String,
}

#[derive(Clone)]
struct AppState {
    backends: Vec<Backend>,
    client: reqwest::Client,
    activity: ActivityTracker,
    cookies_dir: String,
    searxng_url: String,
    searxng_sem: Arc<Semaphore>,
    searxng_stats: Arc<Mutex<SearxngStats>>,
    searxng_cache: Arc<Mutex<HashMap<String, CachedSearch>>>,
    router_api_key: Arc<RwLock<String>>,
    allow_unauth: bool,
}

impl AppState {
    fn searxng_snapshot(&self) -> Value {
        self.searxng_snapshot_with_options(true)
    }

    fn searxng_public_snapshot(&self) -> Value {
        self.searxng_snapshot_with_options(false)
    }

    fn searxng_snapshot_with_options(&self, include_error: bool) -> Value {
        let st = lock_unpoisoned(&self.searxng_stats);
        let now = Instant::now();
        let rem = st
            .circuit_until
            .and_then(|t| t.checked_duration_since(now))
            .map(|d| (d.as_secs_f64() * 10.0).round() / 10.0)
            .unwrap_or(0.0);
        let mut obj = json!({
            "requests": st.requests,
            "cache_hits": st.cache_hits,
            "retries": st.retries,
            "empty_retries": st.empty_retries,
            "fallback_uses": st.fallback_uses,
            "consecutive_failures": st.consecutive_failures,
            "circuit_open": rem > 0.0 && st.consecutive_failures >= 5,
            "cooldown_remaining_s": rem,
        });
        if include_error && let Some(map) = obj.as_object_mut() {
            map.insert(
                "last_error".to_string(),
                Value::String(st.last_error.clone()),
            );
        }
        obj
    }
}

fn read_secret_file(path: &str) -> String {
    if path.is_empty() {
        return String::new();
    }
    fs::read_to_string(path)
        .map(|s| s.trim().to_string())
        .unwrap_or_default()
}

fn load_router_api_key() -> String {
    env::var("ROUTER_API_KEY")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            let key_file = env::var("ROUTER_API_KEY_FILE")
                .unwrap_or_else(|_| "/run/secrets/router_api_key".to_string());
            read_secret_file(&key_file)
        })
}

/// Reloads the API key into `lock` from `path` (falling back to `fallback_env`);
/// returns `true` if the stored key value changed.
fn reload_router_key_from_path(
    lock: &Arc<RwLock<String>>,
    path: &str,
    fallback_env: Option<&str>,
) -> bool {
    let from_file = read_secret_file(path);
    let next = if !from_file.is_empty() {
        from_file
    } else {
        fallback_env
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("")
            .to_string()
    };
    let mut g = lock.write().unwrap_or_else(|e| e.into_inner());
    let changed = *g != next;
    *g = next;
    changed
}

fn load_backends_from_env() -> Vec<Backend> {
    load_backends_with(|k| env::var(k).ok())
}

fn resolve_backend_api_key<F>(
    get_env: &F,
    key_env: &str,
    key_file_env: &str,
    allow_local_fallback: bool,
) -> String
where
    F: Fn(&str) -> Option<String>,
{
    let from_env = |name: &str| {
        get_env(name)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    };
    let from_file_env = |name: &str| {
        get_env(name)
            .map(|p| read_secret_file(p.trim()))
            .filter(|s| !s.is_empty())
    };
    from_env(key_env)
        .or_else(|| from_file_env(key_file_env))
        .or_else(|| {
            if allow_local_fallback {
                from_env("LOCAL_LLM_API_KEY").or_else(|| from_file_env("LOCAL_LLM_API_KEY_FILE"))
            } else {
                None
            }
        })
        .unwrap_or_default()
}

fn load_backends_with<F>(get_env: F) -> Vec<Backend>
where
    F: Fn(&str) -> Option<String>,
{
    let mut out = Vec::new();
    let p_url = get_env("PRIMARY_API_BASE")
        .unwrap_or_else(|| "http://127.0.0.1:11435/v1".to_string())
        .trim_end_matches('/')
        .to_string();
    if !p_url.is_empty() {
        let p_max: usize = get_env("PRIMARY_MAX_CONCURRENCY")
            .and_then(|s| s.parse().ok())
            .unwrap_or(1)
            .max(1);
        let p_key =
            resolve_backend_api_key(&get_env, "PRIMARY_API_KEY", "PRIMARY_API_KEY_FILE", true);
        out.push(Backend {
            name: "mainpc-mistral5".to_string(),
            base_url: p_url,
            model: get_env("PRIMARY_MODEL").unwrap_or_else(|| "mistral-5-nano".to_string()),
            api_key: p_key,
            timeout_s: get_env("PRIMARY_TIMEOUT_S")
                .and_then(|s| s.parse().ok())
                .unwrap_or(900),
            cooldown_s: get_env("PRIMARY_COOLDOWN_S")
                .and_then(|s| s.parse().ok())
                .unwrap_or(30.0),
            circuit_open_threshold: 3,
            max_retries: 2,
            semaphore: Some(Arc::new(Semaphore::new(p_max))),
            health: Arc::new(Mutex::new(BackendHealth::default())),
        });
    }

    let f_url = get_env("FAST_API_BASE")
        .unwrap_or_default()
        .trim_end_matches('/')
        .to_string();
    if !f_url.is_empty() {
        let f_max: usize = get_env("FAST_MAX_CONCURRENCY")
            .and_then(|s| s.parse().ok())
            .unwrap_or(2)
            .max(1);
        let f_key = resolve_backend_api_key(&get_env, "FAST_API_KEY", "FAST_API_KEY_FILE", true);
        out.push(Backend {
            name: "mainpc-2060-qwen35".to_string(),
            base_url: f_url,
            model: get_env("FAST_MODEL").unwrap_or_else(|| "qwen3.5-4b-drafter".to_string()),
            api_key: f_key,
            timeout_s: get_env("FAST_TIMEOUT_S")
                .and_then(|s| s.parse().ok())
                .unwrap_or(120),
            cooldown_s: get_env("FAST_COOLDOWN_S")
                .and_then(|s| s.parse().ok())
                .unwrap_or(20.0),
            circuit_open_threshold: 3,
            max_retries: 1,
            semaphore: Some(Arc::new(Semaphore::new(f_max))),
            health: Arc::new(Mutex::new(BackendHealth::default())),
        });
    }

    let lp_url = get_env("LOWPOWER_API_BASE")
        .unwrap_or_default()
        .trim_end_matches('/')
        .to_string();
    if !lp_url.is_empty() {
        let lp_max: usize = get_env("LOWPOWER_MAX_CONCURRENCY")
            .and_then(|s| s.parse().ok())
            .unwrap_or(1)
            .max(1);
        let lp_key =
            resolve_backend_api_key(&get_env, "LOWPOWER_API_KEY", "LOWPOWER_API_KEY_FILE", true);
        out.push(Backend {
            name: "homeserver-cpu-lowpower".to_string(),
            base_url: lp_url,
            model: get_env("LOWPOWER_MODEL").unwrap_or_else(|| "qwen3-1.7b-cpu".to_string()),
            api_key: lp_key,
            timeout_s: get_env("LOWPOWER_TIMEOUT_S")
                .and_then(|s| s.parse().ok())
                .unwrap_or(300),
            cooldown_s: get_env("LOWPOWER_COOLDOWN_S")
                .and_then(|s| s.parse().ok())
                .unwrap_or(30.0),
            circuit_open_threshold: 3,
            max_retries: 1,
            semaphore: Some(Arc::new(Semaphore::new(lp_max))),
            health: Arc::new(Mutex::new(BackendHealth::default())),
        });
    }

    let fb_url = get_env("FALLBACK_API_BASE")
        .unwrap_or_default()
        .trim_end_matches('/')
        .to_string();
    let fb_key_file = get_env("FALLBACK_API_KEY_FILE")
        .unwrap_or_else(|| "/run/secrets/fallback_api_key".to_string());
    let fb_key = get_env("FALLBACK_API_KEY")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| read_secret_file(fb_key_file.trim()));
    if !fb_url.is_empty() && !fb_key.is_empty() {
        out.push(Backend {
            name: "cloud-fallback".to_string(),
            base_url: fb_url,
            model: get_env("FALLBACK_MODEL").unwrap_or_else(|| "gemini-4-helium".to_string()),
            api_key: fb_key,
            timeout_s: get_env("FALLBACK_TIMEOUT_S")
                .and_then(|s| s.parse().ok())
                .unwrap_or(180),
            cooldown_s: get_env("FALLBACK_COOLDOWN_S")
                .and_then(|s| s.parse().ok())
                .unwrap_or(30.0),
            circuit_open_threshold: 3,
            max_retries: 1,
            semaphore: None,
            health: Arc::new(Mutex::new(BackendHealth::default())),
        });
    }
    out
}

fn prompt_preview(body: &Value) -> String {
    let msgs = match body.get("messages").and_then(Value::as_array) {
        Some(m) => m,
        None => return String::new(),
    };
    let target = msgs
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        .or_else(|| msgs.last());
    target
        .map(|m| truncate_utf8(&extract_msg_text(m), 1600))
        .unwrap_or_default()
}

fn ordered_backends<'a>(
    backends: &'a [Backend],
    requested_model: &str,
    fast_preferred: bool,
) -> Vec<&'a Backend> {
    let req = requested_model.trim();
    if !req.is_empty() && !req.eq_ignore_ascii_case("auto") {
        let exact: Vec<&Backend> = backends
            .iter()
            .filter(|b| b.name == req || b.model == req)
            .collect();
        if !exact.is_empty() {
            return exact;
        }
    }
    let mut list: Vec<&Backend> = backends.iter().collect();
    if fast_preferred {
        list.sort_by_key(|b| match b.name.as_str() {
            "mainpc-2060-qwen35" => 0,
            "mainpc-mistral5" => 1,
            "homeserver-cpu-lowpower" => 2,
            "cloud-fallback" => 3,
            _ => 4,
        });
    } else {
        list.sort_by_key(|b| match b.name.as_str() {
            "mainpc-mistral5" => 0,
            "mainpc-2060-qwen35" => 1,
            "homeserver-cpu-lowpower" => 2,
            "cloud-fallback" => 3,
            _ => 4,
        });
    }
    list
}

fn build_response(
    status: StatusCode,
    ctype: &str,
    body: Bytes,
    backend_hdr: Option<&str>,
) -> Response {
    let mut resp = Response::new(Body::from(body));
    *resp.status_mut() = status;
    if let Ok(v) = HeaderValue::from_str(ctype) {
        resp.headers_mut().insert(header::CONTENT_TYPE, v);
    }
    resp.headers_mut().insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    let mime = ctype
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let is_json = mime == "application/json" || mime.ends_with("+json");
    if !is_json {
        resp.headers_mut().insert(
            header::CONTENT_SECURITY_POLICY,
            HeaderValue::from_static("default-src 'none'; sandbox"),
        );
    }
    if let Some(bn) = backend_hdr
        && let Ok(v) = HeaderValue::from_str(bn)
    {
        resp.headers_mut().insert("X-Router-Backend", v);
    }
    resp
}

async fn probe_local_backend(client: &reqwest::Client, b: &Backend) -> bool {
    if b.name == "cloud-fallback" {
        return true; // Skip probe for remote API-key cloud endpoints
    }
    {
        let h = lock_unpoisoned(&b.health);
        if let Some(ts) = h.last_probe_ok
            && ts.elapsed() < PROBE_OK_CACHE_TTL
        {
            return true;
        }
    }
    let url = format!("{}/models", b.base_url);
    let mut rb = client.get(&url).timeout(Duration::from_secs(6));
    if !b.api_key.is_empty() {
        rb = rb.bearer_auth(&b.api_key);
    }
    let ok = match rb.send().await {
        Ok(r) => {
            let code = r.status().as_u16();
            code < 500 && !matches!(code, 401 | 403 | 429)
        }
        Err(_) => false,
    };
    let mut h = lock_unpoisoned(&b.health);
    h.last_probe_ok = if ok { Some(Instant::now()) } else { None };
    ok
}

async fn handle_health(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "runtime": "ldr-router-rs",
        "backends": state.backends.iter().map(Backend::public_snapshot).collect::<Vec<_>>(),
        "searxng_proxy": state.searxng_public_snapshot(),
    }))
}

async fn handle_models(State(state): State<AppState>) -> Json<Value> {
    let mut data: Vec<Value> =
        vec![json!({ "id": "auto", "object": "model", "owned_by": "ldr-router-rs" })];
    for b in &state.backends {
        data.push(json!({ "id": b.model, "object": "model", "owned_by": b.name }));
    }
    Json(json!({ "object": "list", "data": data }))
}

async fn handle_activity(State(state): State<AppState>) -> Response {
    let body = state
        .activity
        .snapshot_with_searxng(&state.backends, state.searxng_snapshot())
        .to_string();
    let mut resp = Response::new(Body::from(body));
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

async fn handle_activity_stream(State(state): State<AppState>) -> Response {
    // Subscribe BEFORE taking snapshot so no events emitted in between are lost.
    let rx = state.activity.tx.subscribe();
    let snap = Event::default()
        .retry(Duration::from_secs(3))
        .event("snapshot")
        .data(
            state
                .activity
                .snapshot_with_searxng(&state.backends, state.searxng_snapshot())
                .to_string(),
        );
    let state_lag = state.clone();
    let updates = BroadcastStream::new(rx).filter_map(move |res| {
        let st = state_lag.clone();
        async move {
            match res {
                Ok(msg) => Some(Ok::<Event, Infallible>(
                    Event::default().event(msg.event).data(msg.data),
                )),
                Err(BroadcastStreamRecvError::Lagged(_)) => Some(Ok::<Event, Infallible>(
                    Event::default().event("snapshot").data(
                        st.activity
                            .snapshot_with_searxng(&st.backends, st.searxng_snapshot())
                            .to_string(),
                    ),
                )),
            }
        }
    });
    let stream =
        futures_util::stream::once(async move { Ok::<Event, Infallible>(snap) }).chain(updates);
    let mut resp = Sse::new(stream)
        .keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(15))
                .text("ka"),
        )
        .into_response();
    resp.headers_mut()
        .insert("X-Accel-Buffering", HeaderValue::from_static("no"));
    resp
}

async fn handle_cookies(State(state): State<AppState>) -> Json<Value> {
    let dir = state.cookies_dir.clone();
    let domains = tokio::task::spawn_blocking(move || {
        let mut set = BTreeSet::new();
        if let Ok(rd) = fs::read_dir(Path::new(&dir)) {
            for e in rd.flatten() {
                let p = e.path();
                if p.extension().and_then(|s| s.to_str()) != Some("txt") {
                    continue;
                }
                if let Ok(txt) = fs::read_to_string(&p) {
                    for line in txt.lines() {
                        let s = line.trim();
                        if s.is_empty() || s.starts_with('#') {
                            continue;
                        }
                        if let Some(dom) = s.split('\t').next() {
                            let clean = dom.trim().trim_start_matches('.').to_ascii_lowercase();
                            if !clean.is_empty() {
                                set.insert(clean);
                            }
                        }
                    }
                }
            }
        }
        set.into_iter().collect::<Vec<_>>()
    })
    .await
    .unwrap_or_default();
    let count = domains.len();
    Json(json!({ "cookies_dir": state.cookies_dir, "domains": domains, "count": count }))
}

fn merge_disable_thinking(payload: &mut Value) {
    if let Some(obj) = payload.as_object_mut() {
        let entry = obj
            .entry("chat_template_kwargs".to_string())
            .or_insert_with(|| json!({}));
        if let Some(kw) = entry.as_object_mut() {
            kw.entry("enable_thinking".to_string())
                .or_insert(Value::Bool(false));
        }
    }
}

fn clamp_fast_scout_limits(payload: &mut Value, cap: u64) {
    if let Some(obj) = payload.as_object_mut() {
        let cur = obj
            .get("max_tokens")
            .or_else(|| obj.get("max_completion_tokens"))
            .and_then(Value::as_u64);
        let next = cur.map_or(cap, |v| v.min(cap));
        obj.insert("max_tokens".to_string(), json!(next));
        if obj.contains_key("max_completion_tokens") {
            obj.insert("max_completion_tokens".to_string(), json!(next));
        }
        obj.entry("repeat_penalty".to_string())
            .or_insert_with(|| json!(1.1));
    }
}

pub fn inject_role_system_prompt(payload: &mut Value, role_prompt: &str) {
    let Some(msgs) = payload.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    if msgs.is_empty() {
        return;
    }
    if msgs[0].get("role").and_then(Value::as_str) == Some("system") {
        return;
    }
    msgs.insert(
        0,
        json!({
            "role": "system",
            "content": role_prompt,
        }),
    );
}

fn format_upstream_error_json(err: &str) -> Bytes {
    Bytes::from(json!({ "error": err }).to_string())
}

async fn read_body_capped(
    mut resp: reqwest::Response,
    max_bytes: usize,
) -> Result<Bytes, reqwest::Error> {
    let mut buf = Vec::with_capacity(max_bytes.min(4096));
    while let Some(chunk) = resp.chunk().await? {
        let rem = max_bytes.saturating_sub(buf.len());
        if rem == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..chunk.len().min(rem)]);
        if buf.len() >= max_bytes {
            break;
        }
    }
    Ok(Bytes::from(buf))
}

async fn handle_chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    let is_private = headers
        .get("x-router-private")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
    let stream_req = payload
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let has_tools = payload
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty());
    let req_model = payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("auto")
        .to_string();
    let fast = !is_private && is_fast_scout_request(&payload);
    let inter_synth = !is_private && !fast && is_intermediate_synthesis_request(&payload);
    let mut candidates = ordered_backends(&state.backends, &req_model, fast || inter_synth);
    let now = Instant::now();

    // If all backends are cooling down, allow probing the earliest-expiring non-auth-blocked one once.
    if !candidates.iter().any(|b| b.is_available(now))
        && let Some(earliest) = candidates
            .iter()
            .copied()
            .filter(|b| !b.is_hard_blocked())
            .min_by_key(|b| b.cooldown_deadline())
    {
        candidates = vec![earliest];
    }

    let preview = if is_private {
        "Interactive Chat (private)".to_string()
    } else {
        prompt_preview(&payload)
    };
    let msg_count = payload
        .get("messages")
        .and_then(Value::as_array)
        .map(Vec::len)
        .unwrap_or(0);
    let payload_arc = Arc::new(payload);
    let mut errs = Vec::new();

    for &b in &candidates {
        let now_loop = Instant::now();
        let is_recovery_probe = !b.is_available(now_loop)
            && !b.is_hard_blocked()
            && candidates.iter().all(|x| !x.is_available(now_loop));
        if !b.is_available(now_loop) && !is_recovery_probe {
            let reason = if b.is_hard_blocked() {
                "circuit open (hard blocked)"
            } else {
                "circuit open"
            };
            errs.push(format!("{}: {reason}", b.name));
            continue;
        }
        if !probe_local_backend(&state.client, b).await {
            b.mark_failure("probe failed", None, Instant::now());
            errs.push(format!("{}: probe failed", b.name));
            continue;
        }
        let pre_failures = lock_unpoisoned(&b.health).consecutive_failures;
        let permit = if let Some(sem) = &b.semaphore {
            match tokio::time::timeout(LLM_QUEUE_WAIT_TIMEOUT, sem.clone().acquire_owned()).await {
                Ok(Ok(p)) => Some(p),
                Ok(Err(_)) => continue,
                Err(_) => {
                    errs.push(format!("{}: queue wait timed out", b.name));
                    continue;
                }
            }
        } else {
            None
        };
        // Re-check availability after acquiring semaphore so queued requests don't hit a tripped backend.
        if b.tripped_since(Instant::now(), is_recovery_probe, pre_failures) {
            errs.push(format!("{}: unavailable while queued", b.name));
            continue;
        }

        let mut out_payload = (*payload_arc).clone();
        if let Some(obj) = out_payload.as_object_mut() {
            obj.insert("model".to_string(), Value::String(b.model.clone()));
        }
        if b.name == "mainpc-2060-qwen35" || b.name == "homeserver-cpu-lowpower" || fast {
            merge_disable_thinking(&mut out_payload);
        }
        if !is_private {
            if fast {
                clamp_fast_scout_limits(&mut out_payload, 512);
                inject_role_system_prompt(
                    &mut out_payload,
                    homelab_core::SYSTEM_PROMPT_SCOUT_PLANNER,
                );
            } else if inter_synth {
                if b.name == "mainpc-2060-qwen35" {
                    clamp_fast_scout_limits(&mut out_payload, 2048);
                }
                inject_role_system_prompt(
                    &mut out_payload,
                    homelab_core::SYSTEM_PROMPT_EVIDENCE_EXTRACTOR,
                );
            } else if b.name == "mainpc-mistral5" {
                inject_role_system_prompt(
                    &mut out_payload,
                    homelab_core::SYSTEM_PROMPT_SYNTHESIS_ANALYST,
                );
            }
        }
        if b.name == "mainpc-mistral5" {
            apply_primary_reasoning_budget(&mut out_payload);
        }
        let ctx_budget = match b.name.as_str() {
            "mainpc-mistral5" => Some(76_000),
            "mainpc-2060-qwen35" => Some(34_000),
            "homeserver-cpu-lowpower" => Some(18_000),
            _ => None,
        };
        if let Some(max_chars) = ctx_budget {
            fit_payload_to_context(&mut out_payload, max_chars);
        }
        let url = format!("{}/chat/completions", b.base_url);
        let mut active_permit = permit;

        for attempt in 0..=b.max_retries {
            if active_permit.is_none()
                && let Some(sem) = &b.semaphore
            {
                match tokio::time::timeout(LLM_QUEUE_WAIT_TIMEOUT, sem.clone().acquire_owned())
                    .await
                {
                    Ok(Ok(p)) => active_permit = Some(p),
                    Ok(Err(_)) => break,
                    Err(_) => {
                        errs.push(format!("{}: queue wait timed out", b.name));
                        break;
                    }
                }
                if b.tripped_since(Instant::now(), is_recovery_probe, pre_failures) {
                    errs.push(format!("{}: unavailable while queued", b.name));
                    break;
                }
            }
            let call_id = next_unique_id("c", &CALL_SEQ);
            let t0 = Instant::now();
            let mut rb = state
                .client
                .post(&url)
                .timeout(Duration::from_secs(b.timeout_s))
                .json(&out_payload);
            if !b.api_key.is_empty() {
                rb = rb.bearer_auth(&b.api_key);
            }
            match rb.send().await {
                Ok(resp) => {
                    let status = resp.status().as_u16();
                    let ctype = resp
                        .headers()
                        .get(header::CONTENT_TYPE)
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("application/json")
                        .to_string();

                    // Pass through client 4xx (except auth/billing/timeout/429) without tripping breaker.
                    if (400..500).contains(&status)
                        && !matches!(status, 401 | 402 | 403 | 408 | 429)
                    {
                        let bytes = match read_body_capped(resp, MAX_ERROR_BODY_BYTES).await {
                            Ok(b) => b,
                            Err(_) => format_upstream_error_json("upstream error body read failed"),
                        };
                        return build_response(
                            StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST),
                            &ctype,
                            bytes,
                            Some(&b.name),
                        );
                    }
                    if matches!(status, 408 | 429 | 502 | 503 | 504) && attempt < b.max_retries {
                        active_permit = None;
                        tokio::time::sleep(Duration::from_millis(400 * (attempt as u64 + 1))).await;
                        continue;
                    }
                    if status >= 400 {
                        let fail_detail = if is_private {
                            format!("HTTP {status}")
                        } else {
                            let err_bytes = read_body_capped(resp, MAX_ERROR_BODY_BYTES)
                                .await
                                .unwrap_or_default();
                            let short = truncate_utf8(&String::from_utf8_lossy(&err_bytes), 180);
                            format!("HTTP {status}: {short}")
                        };
                        b.mark_failure(&fail_detail, Some(status), Instant::now());
                        errs.push(format!("{}: HTTP {status}", b.name));
                        break;
                    }

                    // Register active_llm only after upstream accepts with 2xx headers.
                    state.activity.start_llm(
                        &call_id, &b.name, &b.model, stream_req, &preview, msg_count, is_private,
                    );

                    if stream_req {
                        let guarded = GuardedLlmStream {
                            inner: Box::pin(resp.bytes_stream()),
                            tracker: state.activity.clone(),
                            backend: b.clone(),
                            call_id,
                            started: t0,
                            private: is_private,
                            finished: false,
                            saw_chunk: false,
                            had_error: false,
                            last_error: String::new(),
                            _permit: active_permit.take(),
                        };
                        let mut resp_out = Response::new(Body::from_stream(guarded));
                        *resp_out.status_mut() = StatusCode::OK;
                        resp_out.headers_mut().insert(
                            header::CONTENT_TYPE,
                            HeaderValue::from_static("text/event-stream; charset=utf-8"),
                        );
                        resp_out
                            .headers_mut()
                            .insert("X-Accel-Buffering", HeaderValue::from_static("no"));
                        if let Ok(v) = HeaderValue::from_str(&b.name) {
                            resp_out.headers_mut().insert("X-Router-Backend", v);
                        }
                        return resp_out;
                    }

                    if resp
                        .content_length()
                        .is_some_and(|n| n > MAX_LLM_RESPONSE_BYTES as u64)
                    {
                        let ms = t0.elapsed().as_secs_f64() * 1000.0;
                        let msg = "upstream response exceeded 4 MiB limit";
                        state
                            .activity
                            .finish_llm(&call_id, 502, ms, None, None, None, None, msg);
                        b.mark_failure(msg, Some(502), Instant::now());
                        return build_response(
                            StatusCode::BAD_GATEWAY,
                            "application/json",
                            format_upstream_error_json(msg),
                            Some(&b.name),
                        );
                    }
                    let raw = match read_body_capped(resp, MAX_LLM_RESPONSE_BYTES + 1).await {
                        Ok(bytes) if bytes.len() > MAX_LLM_RESPONSE_BYTES => {
                            let ms = t0.elapsed().as_secs_f64() * 1000.0;
                            let msg = "upstream response exceeded 4 MiB limit";
                            state
                                .activity
                                .finish_llm(&call_id, 502, ms, None, None, None, None, msg);
                            b.mark_failure(msg, Some(502), Instant::now());
                            return build_response(
                                StatusCode::BAD_GATEWAY,
                                "application/json",
                                format_upstream_error_json(msg),
                                Some(&b.name),
                            );
                        }
                        Ok(bytes) => bytes,
                        Err(_) => {
                            let ms = t0.elapsed().as_secs_f64() * 1000.0;
                            let es = "upstream body read error";
                            state
                                .activity
                                .finish_llm(&call_id, 502, ms, None, None, None, None, es);
                            if attempt < b.max_retries {
                                active_permit = None;
                                tokio::time::sleep(Duration::from_millis(
                                    300 * (attempt as u64 + 1),
                                ))
                                .await;
                                continue;
                            }
                            b.mark_failure(es, Some(502), Instant::now());
                            errs.push(format!("{}: body read error", b.name));
                            break;
                        }
                    };
                    let (cleaned, _changed) = sanitize_completion_payload(&raw, has_tools);
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    b.mark_success(ms);
                    let parsed = serde_json::from_slice::<Value>(&cleaned).ok();
                    let txt = parsed
                        .as_ref()
                        .and_then(|v| v.pointer("/choices/0/message/content"))
                        .and_then(Value::as_str)
                        .map(ToString::to_string);
                    let reasoning = parsed
                        .as_ref()
                        .and_then(|v| {
                            v.pointer("/choices/0/message/reasoning_content")
                                .or_else(|| v.pointer("/choices/0/message/reasoning"))
                        })
                        .and_then(Value::as_str)
                        .map(ToString::to_string);
                    let prompt_tokens = parsed
                        .as_ref()
                        .and_then(|v| v.pointer("/usage/prompt_tokens"))
                        .and_then(Value::as_u64);
                    let completion_tokens = parsed
                        .as_ref()
                        .and_then(|v| v.pointer("/usage/completion_tokens"))
                        .and_then(Value::as_u64);
                    b.record_completion(completion_tokens.unwrap_or(0));
                    state.activity.finish_llm(
                        &call_id,
                        200,
                        ms,
                        txt.as_deref(),
                        reasoning.as_deref(),
                        prompt_tokens,
                        completion_tokens,
                        "",
                    );
                    return build_response(
                        StatusCode::OK,
                        "application/json",
                        Bytes::from(cleaned),
                        Some(&b.name),
                    );
                }
                Err(_) => {
                    if attempt < b.max_retries {
                        active_permit = None;
                        tokio::time::sleep(Duration::from_millis(300 * (attempt as u64 + 1))).await;
                        continue;
                    }
                    b.mark_failure("connect/request failed", None, Instant::now());
                    errs.push(format!("{}: connect/request failed", b.name));
                    break;
                }
            }
        }
    }

    eprintln!("[ldr-router-rs] 503 all backends unavailable: {errs:?}");
    let mut resp = Json(json!({
        "error": {
            "message": "all backends unavailable",
            "type": "service_unavailable",
            "details": errs,
        }
    }))
    .into_response();
    *resp.status_mut() = StatusCode::SERVICE_UNAVAILABLE;
    resp.headers_mut()
        .insert(header::RETRY_AFTER, HeaderValue::from_static("60"));
    resp
}

fn searxng_cache_lookup(
    state: &AppState,
    cache_key: &str,
) -> Option<(u16, String, Bytes, usize, Vec<Value>)> {
    let mut cache = lock_unpoisoned(&state.searxng_cache);
    if let Some(entry) = cache.get(cache_key) {
        if entry.stored_at.elapsed().as_secs() < SEARXNG_CACHE_TTL_S {
            Some((
                entry.status,
                entry.ctype.clone(),
                entry.body.clone(),
                entry.count,
                entry.top.clone(),
            ))
        } else {
            cache.remove(cache_key);
            None
        }
    } else {
        None
    }
}

fn searxng_cache_hit_response(
    state: &AppState,
    t0: Instant,
    clean_q: &str,
    explicit_engines: &str,
    hit: (u16, String, Bytes, usize, Vec<Value>),
) -> Response {
    let (status, ctype, body, count, top) = hit;
    {
        let mut st = lock_unpoisoned(&state.searxng_stats);
        st.requests += 1;
        st.cache_hits += 1;
    }
    let eng = if !explicit_engines.is_empty() {
        explicit_engines
    } else {
        DEFAULT_SEARXNG_CATEGORIES
    };
    state.activity.record_search(SearchRecord {
        id: next_unique_id("s", &SEARCH_SEQ),
        ts: now_epoch(),
        query: truncate_utf8(clean_q, 400),
        engines: format!("{eng} (cache)"),
        status,
        duration_ms: (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0,
        result_count: count,
        retries: 0,
        fallback_used: false,
        top_results: top,
    });
    build_response(
        StatusCode::from_u16(status).unwrap_or(StatusCode::OK),
        &ctype,
        body,
        None,
    )
}

async fn handle_searxng_proxy(
    State(state): State<AppState>,
    uri: Uri,
    headers: HeaderMap,
) -> Response {
    let path = uri.path();
    if !matches!(path, "/search" | "/healthz" | "/") {
        return build_response(
            StatusCode::FORBIDDEN,
            "application/json",
            Bytes::from_static(br#"{"error":"path not allowed on proxy"}"#),
            None,
        );
    }
    let raw_pq = uri.path_and_query().map(|p| p.as_str()).unwrap_or("/");
    let is_search = path == "/search";
    let mut query_text = String::new();
    let mut explicit_engines = String::new();
    let mut categories = String::new();
    let mut language = String::new();
    let mut time_range = String::new();
    let mut pageno = String::new();
    let mut safesearch = String::new();
    let mut format = String::new();
    if let Some((_, qs)) = raw_pq.split_once('?') {
        for (k, v) in form_urlencoded::parse(qs.as_bytes()) {
            match k.as_ref() {
                "q" if query_text.is_empty() => query_text = v.into_owned(),
                "engines" if explicit_engines.is_empty() => explicit_engines = v.into_owned(),
                "categories" if categories.is_empty() => categories = v.into_owned(),
                "language" if language.is_empty() => language = v.into_owned(),
                "time_range" if time_range.is_empty() => time_range = v.into_owned(),
                "pageno" if pageno.is_empty() => pageno = v.into_owned(),
                "safesearch" if safesearch.is_empty() => safesearch = v.into_owned(),
                "format" if format.is_empty() => format = v.into_owned(),
                _ => {}
            }
        }
    }

    let clean_q = if is_search {
        match sanitize_searxng_query(&query_text) {
            Some(q) => q,
            None => {
                let empty_body = serde_json::to_vec(&json!({
                    "query": query_text,
                    "number_of_results": 0,
                    "results": [],
                }))
                .unwrap_or_else(|_| {
                    b"{\"query\":\"\",\"number_of_results\":0,\"results\":[]}".to_vec()
                });
                return build_response(
                    StatusCode::OK,
                    "application/json",
                    Bytes::from(empty_body),
                    None,
                );
            }
        }
    } else {
        String::new()
    };
    let sanitized_pq = if is_search {
        let mut ser = form_urlencoded::Serializer::new(String::new());
        ser.append_pair("q", &clean_q);
        for (k, v) in [
            ("engines", explicit_engines.as_str()),
            ("categories", categories.as_str()),
            ("language", language.as_str()),
            ("time_range", time_range.as_str()),
            ("pageno", pageno.as_str()),
            ("safesearch", safesearch.as_str()),
            ("format", format.as_str()),
        ] {
            if !v.is_empty() {
                ser.append_pair(k, v);
            }
        }
        format!("/search?{}", ser.finish())
    } else {
        path.to_string()
    };

    let t0 = Instant::now();
    let cache_key = if is_search {
        format!(
            "{}\0{}\0{}\0{}\0{}\0{}\0{}\0{}",
            clean_q.to_ascii_lowercase(),
            explicit_engines.to_ascii_lowercase(),
            categories.to_ascii_lowercase(),
            language.to_ascii_lowercase(),
            time_range.to_ascii_lowercase(),
            pageno,
            safesearch,
            format.to_ascii_lowercase(),
        )
    } else {
        String::new()
    };

    if is_search && let Some(hit) = searxng_cache_lookup(&state, &cache_key) {
        return searxng_cache_hit_response(&state, t0, &clean_q, &explicit_engines, hit);
    }

    {
        let mut st = lock_unpoisoned(&state.searxng_stats);
        st.requests += 1;
        if let Some(until) = st.circuit_until
            && Instant::now() < until
            && st.consecutive_failures >= 5
        {
            let mut resp = Json(json!({
                "error": "SearXNG proxy circuit breaker open",
            }))
            .into_response();
            *resp.status_mut() = StatusCode::SERVICE_UNAVAILABLE;
            resp.headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from_static("30"));
            return resp;
        }
    }

    let _permit = match tokio::time::timeout(
        SEARXNG_QUEUE_WAIT_TIMEOUT,
        state.searxng_sem.clone().acquire_owned(),
    )
    .await
    {
        Ok(Ok(p)) => p,
        _ => {
            return build_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "application/json",
                Bytes::from_static(br#"{"error":"SearXNG proxy queue timeout"}"#),
                None,
            );
        }
    };
    if is_search && let Some(hit) = searxng_cache_lookup(&state, &cache_key) {
        return searxng_cache_hit_response(&state, t0, &clean_q, &explicit_engines, hit);
    }
    let max_attempts = if is_search { 2 } else { 1 };
    let mut used_fallback = false;
    let mut req_retries = 0u64;
    let mut last_status = 502u16;
    let mut last_ctype = "application/json".to_string();
    let mut last_body = Bytes::from_static(br#"{"error":"SearXNG upstream failed"}"#);
    let mut last_count = 0usize;
    let mut last_top: Vec<Value> = Vec::new();
    let mut req_failed = true;
    let mut fail_msg = String::new();

    for attempt in 0..max_attempts {
        req_failed = true;
        let req_pq = if is_search && attempt == 1 {
            used_fallback = true;
            lock_unpoisoned(&state.searxng_stats).fallback_uses += 1;
            with_fallback_engines(&sanitized_pq, SEARXNG_FALLBACK_ENGINES)
        } else if is_search {
            enrich_search_path(&sanitized_pq, DEFAULT_SEARXNG_CATEGORIES)
        } else {
            sanitized_pq.clone()
        };
        let url = format!("{}{}", state.searxng_url, req_pq);
        let mut rb = state
            .client
            .get(&url)
            .timeout(Duration::from_secs(12))
            .header("X-Forwarded-For", "127.0.0.1")
            .header("X-Real-IP", "127.0.0.1");
        for hk in [header::USER_AGENT, header::ACCEPT, header::ACCEPT_LANGUAGE] {
            if let Some(v) = headers.get(&hk) {
                rb = rb.header(hk, v);
            }
        }
        match rb.send().await {
            Ok(resp) => {
                let status = resp.status().as_u16();
                let ctype = resp
                    .headers()
                    .get(header::CONTENT_TYPE)
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("application/json")
                    .to_string();
                if resp
                    .content_length()
                    .is_some_and(|n| n > MAX_SEARXNG_RESPONSE_BYTES as u64)
                {
                    last_status = 502;
                    last_ctype = "application/json".to_string();
                    last_body = Bytes::from_static(
                        br#"{"error":"SearXNG upstream response exceeded size limit"}"#,
                    );
                    fail_msg = "upstream response exceeded 2 MiB limit".to_string();
                    break;
                }
                let body = match read_body_capped(resp, MAX_SEARXNG_RESPONSE_BYTES + 1).await {
                    Ok(b) if b.len() > MAX_SEARXNG_RESPONSE_BYTES => {
                        last_status = 502;
                        last_ctype = "application/json".to_string();
                        last_body = Bytes::from_static(
                            br#"{"error":"SearXNG upstream response exceeded size limit"}"#,
                        );
                        fail_msg = "upstream response exceeded 2 MiB limit".to_string();
                        break;
                    }
                    Ok(b) => b,
                    Err(_) => {
                        fail_msg = "upstream read error".to_string();
                        if last_status < 400 {
                            last_status = 502;
                            last_ctype = "application/json".to_string();
                            last_body =
                                Bytes::from_static(br#"{"error":"SearXNG upstream failed"}"#);
                            last_count = 0;
                            last_top.clear();
                        }
                        if attempt + 1 < max_attempts {
                            req_retries += 1;
                            lock_unpoisoned(&state.searxng_stats).retries += 1;
                            tokio::time::sleep(Duration::from_millis(250)).await;
                        }
                        continue;
                    }
                };
                let body = if is_search {
                    filter_and_dedup_searxng_results(&clean_q, &ctype, body)
                } else {
                    body
                };
                let (count, empty, top) = if is_search {
                    extract_top_results(&ctype, &body)
                } else {
                    (0, false, Vec::new())
                };
                last_status = status;
                last_ctype = ctype;
                last_body = body;
                last_count = count;
                last_top = top;

                let retryable = matches!(status, 408 | 429 | 500..=599);
                if !retryable && !empty {
                    req_failed = false;
                    break;
                }
                if empty && status < 400 {
                    req_failed = false;
                    lock_unpoisoned(&state.searxng_stats).empty_retries += 1;
                } else {
                    fail_msg = format!("HTTP {status}");
                }
                if attempt + 1 < max_attempts {
                    req_retries += 1;
                    lock_unpoisoned(&state.searxng_stats).retries += 1;
                    tokio::time::sleep(Duration::from_millis(250)).await;
                }
            }
            Err(_) => {
                fail_msg = "upstream connect error".to_string();
                if last_status < 400 {
                    last_status = 502;
                    last_ctype = "application/json".to_string();
                    last_body = Bytes::from_static(br#"{"error":"SearXNG upstream failed"}"#);
                    last_count = 0;
                    last_top.clear();
                }
                if attempt + 1 < max_attempts {
                    req_retries += 1;
                    lock_unpoisoned(&state.searxng_stats).retries += 1;
                    tokio::time::sleep(Duration::from_millis(250)).await;
                }
            }
        }
    }

    {
        let mut st = lock_unpoisoned(&state.searxng_stats);
        if req_failed {
            st.consecutive_failures += 1;
            st.last_error = fail_msg;
            if st.consecutive_failures >= 5 {
                st.circuit_until = Some(Instant::now() + Duration::from_secs(30));
            }
        } else if last_status < 400 {
            st.consecutive_failures = 0;
            st.circuit_until = None;
            st.last_error.clear();
        }
    }

    if is_search {
        if last_status == 200 && last_count > 0 {
            let mut cache = lock_unpoisoned(&state.searxng_cache);
            cache.retain(|_, v| v.stored_at.elapsed().as_secs() < SEARXNG_CACHE_TTL_S);
            if cache.len() >= SEARXNG_CACHE_MAX
                && !cache.contains_key(&cache_key)
                && let Some(oldest_key) = cache
                    .iter()
                    .min_by_key(|(_, v)| v.stored_at)
                    .map(|(k, _)| k.clone())
            {
                cache.remove(&oldest_key);
            }
            cache.insert(
                cache_key,
                CachedSearch {
                    stored_at: Instant::now(),
                    status: last_status,
                    ctype: last_ctype.clone(),
                    body: last_body.clone(),
                    count: last_count,
                    top: last_top.clone(),
                },
            );
        }
        let eng_label = if used_fallback {
            SEARXNG_FALLBACK_ENGINES.to_string()
        } else if !explicit_engines.is_empty() {
            explicit_engines
        } else {
            DEFAULT_SEARXNG_CATEGORIES.to_string()
        };
        state.activity.record_search(SearchRecord {
            id: next_unique_id("s", &SEARCH_SEQ),
            ts: now_epoch(),
            query: truncate_utf8(&clean_q, 400),
            engines: eng_label,
            status: last_status,
            duration_ms: (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0,
            result_count: last_count,
            retries: req_retries,
            fallback_used: used_fallback,
            top_results: last_top,
        });
    }

    build_response(
        StatusCode::from_u16(last_status).unwrap_or(StatusCode::BAD_GATEWAY),
        &last_ctype,
        last_body,
        None,
    )
}

/// Constant-time byte-slice equality (no early exit on content mismatch).
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    let max_len = a.len().max(b.len());
    for i in 0..max_len {
        let ba = a.get(i).copied().unwrap_or(0);
        let bb = b.get(i).copied().unwrap_or(0);
        diff |= (ba ^ bb) as usize;
    }
    diff == 0
}

async fn auth_middleware(State(state): State<AppState>, req: Request, next: Next) -> Response {
    let current_key = state
        .router_api_key
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    if current_key.is_empty() {
        if state.allow_unauth {
            return next.run(req).await;
        }
        let mut resp = Json(json!({
            "error": {
                "message": "router authentication key not configured",
                "type": "authentication_error",
            }
        }))
        .into_response();
        *resp.status_mut() = StatusCode::SERVICE_UNAVAILABLE;
        return resp;
    }
    let provided = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer "))
        .map(str::as_bytes);
    if let Some(tok) = provided
        && ct_eq(tok, current_key.as_bytes())
    {
        return next.run(req).await;
    }
    let mut resp = Json(json!({
        "error": {
            "message": "unauthorized",
            "type": "authentication_error",
        }
    }))
    .into_response();
    *resp.status_mut() = StatusCode::UNAUTHORIZED;
    resp.headers_mut()
        .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
    resp
}

fn router_app(state: AppState) -> Router {
    let protected = Router::new()
        .route("/v1/models", get(handle_models))
        .route("/models", get(handle_models))
        .route("/cookies", get(handle_cookies))
        .route("/activity", get(handle_activity))
        .route("/activity/stream", get(handle_activity_stream))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .route("/chat/completions", post(handle_chat_completions))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            auth_middleware,
        ));
    Router::new()
        .route("/health", get(handle_health))
        .merge(protected)
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
        .with_state(state)
}

fn searxng_app(state: AppState) -> Router {
    Router::new()
        .fallback(get(handle_searxng_proxy))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            auth_middleware,
        ))
        .with_state(state)
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        match (
            signal(SignalKind::interrupt()),
            signal(SignalKind::terminate()),
        ) {
            (Ok(mut sigint), Ok(mut sigterm)) => {
                tokio::select! {
                    _ = sigint.recv() => {},
                    _ = sigterm.recv() => {},
                }
            }
            (Ok(mut sigint), Err(err)) => {
                eprintln!("[ldr-router-rs] SIGTERM handler unavailable: {err}");
                let _ = sigint.recv().await;
            }
            (Err(err), Ok(mut sigterm)) => {
                eprintln!("[ldr-router-rs] SIGINT handler unavailable: {err}");
                let _ = sigterm.recv().await;
            }
            (Err(err1), Err(err2)) => {
                eprintln!("[ldr-router-rs] signal handlers unavailable: {err1}; {err2}");
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

fn is_healthcheck_arg<I, S>(args: I) -> bool
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    args.into_iter()
        .skip(1)
        .any(|a| a.as_ref() == "--healthcheck")
}

fn router_port_from_env() -> u16 {
    env::var("ROUTER_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(11439)
}

fn run_healthcheck(port: u16, timeout: Duration) -> Result<(), String> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream =
        TcpStream::connect_timeout(&addr, timeout).map_err(|e| format!("connect error: {e}"))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let req =
        format!("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    stream
        .write_all(req.as_bytes())
        .and_then(|_| stream.flush())
        .map_err(|e| format!("write error: {e}"))?;
    let mut reader = BufReader::new(stream.take(1024));
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .map_err(|e| format!("read error: {e}"))?;
    let mut parts = status_line.split_whitespace();
    let proto_ok = parts.next().is_some_and(|p| p.starts_with("HTTP/1."));
    let code_ok = parts.next() == Some("200");
    if proto_ok && code_ok {
        Ok(())
    } else {
        Err(format!("non-200 health response: {:?}", status_line.trim()))
    }
}

fn main() {
    if is_healthcheck_arg(env::args()) {
        let port = router_port_from_env();
        match run_healthcheck(port, Duration::from_secs(3)) {
            Ok(()) => std::process::exit(0),
            Err(err) => {
                eprintln!("[ldr-router-rs] healthcheck failed on 127.0.0.1:{port}: {err}");
                std::process::exit(1);
            }
        }
    }
    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("[ldr-router-rs] failed to build tokio runtime: {err}");
            std::process::exit(1);
        }
    };
    rt.block_on(run_server());
}

async fn run_server() {
    let host = env::var("ROUTER_HOST").unwrap_or_else(|_| "0.0.0.0".to_string());
    let port = router_port_from_env();
    let sx_port: u16 = env::var("SEARXNG_PROXY_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8081);
    let sx_url = env::var("SEARXNG_UPSTREAM_URL")
        .unwrap_or_else(|_| "http://searxng:8080".to_string())
        .trim_end_matches('/')
        .to_string();
    let sx_max: usize = env::var("SEARXNG_MAX_CONCURRENCY")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4)
        .max(1);
    let cookies_dir = env::var("COOKIES_DIR").unwrap_or_else(|_| "/cookies".to_string());
    let router_key_env = env::var("ROUTER_API_KEY")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let router_key_file = env::var("ROUTER_API_KEY_FILE")
        .unwrap_or_else(|_| "/run/secrets/router_api_key".to_string());
    let router_api_key = Arc::new(RwLock::new(load_router_api_key()));
    let allow_unauth = env::var("ROUTER_ALLOW_UNAUTH")
        .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));

    let client = match reqwest::Client::builder()
        .no_proxy()
        .connect_timeout(Duration::from_secs(3))
        .tcp_keepalive(Duration::from_secs(30))
        .redirect(reqwest::redirect::Policy::none())
        .pool_max_idle_per_host(16)
        .build()
    {
        Ok(c) => c,
        Err(err) => {
            eprintln!("[ldr-router-rs] failed to build reqwest client: {err}");
            std::process::exit(1);
        }
    };
    let state = AppState {
        backends: load_backends_from_env(),
        client,
        activity: ActivityTracker::new(),
        cookies_dir,
        searxng_url: sx_url,
        searxng_sem: Arc::new(Semaphore::new(sx_max)),
        searxng_stats: Arc::new(Mutex::new(SearxngStats::default())),
        searxng_cache: Arc::new(Mutex::new(HashMap::new())),
        router_api_key,
        allow_unauth,
    };

    #[cfg(unix)]
    {
        let key_lock = state.router_api_key.clone();
        tokio::spawn(async move {
            use tokio::signal::unix::{SignalKind, signal};
            let Ok(mut hup) = signal(SignalKind::hangup()) else {
                return;
            };
            while hup.recv().await.is_some() {
                let _ = reload_router_key_from_path(
                    &key_lock,
                    &router_key_file,
                    router_key_env.as_deref(),
                );
                let mode = if key_lock
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .is_empty()
                {
                    "off"
                } else {
                    "bearer"
                };
                eprintln!("[ldr-router-rs] SIGHUP reloaded auth config (auth={mode})");
            }
        });
    }

    let addr_main: SocketAddr = match format!("{host}:{port}").parse() {
        Ok(a) => a,
        Err(err) => {
            eprintln!("[ldr-router-rs] invalid ROUTER_PORT addr '{host}:{port}': {err}");
            std::process::exit(1);
        }
    };
    let addr_sx: SocketAddr = match format!("{host}:{sx_port}").parse() {
        Ok(a) => a,
        Err(err) => {
            eprintln!("[ldr-router-rs] invalid SEARXNG_PROXY_PORT addr '{host}:{sx_port}': {err}");
            std::process::exit(1);
        }
    };
    let l_main = match tokio::net::TcpListener::bind(addr_main).await {
        Ok(l) => l,
        Err(err) => {
            eprintln!("[ldr-router-rs] failed to bind router on {addr_main}: {err}");
            std::process::exit(1);
        }
    };
    let l_sx = match tokio::net::TcpListener::bind(addr_sx).await {
        Ok(l) => l,
        Err(err) => {
            eprintln!("[ldr-router-rs] failed to bind searxng proxy on {addr_sx}: {err}");
            std::process::exit(1);
        }
    };

    let auth_mode = if state
        .router_api_key
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .is_empty()
    {
        if state.allow_unauth {
            "off"
        } else {
            "fail-closed"
        }
    } else {
        "bearer"
    };
    eprintln!(
        "[ldr-router-rs] listening on {addr_main} (LLM+SSE, auth={auth_mode}) and {addr_sx} (SearXNG proxy); {} backends",
        state.backends.len()
    );

    let r1 =
        axum::serve(l_main, router_app(state.clone())).with_graceful_shutdown(shutdown_signal());
    let r2 = axum::serve(l_sx, searxng_app(state)).with_graceful_shutdown(shutdown_signal());
    let _ = tokio::join!(r1, r2);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_enrich_search_path() {
        let e = enrich_search_path(
            "/search?q=marlin+cuda&format=json",
            DEFAULT_SEARXNG_CATEGORIES,
        );
        assert!(e.contains("categories=general%2Cit"));
        assert!(e.contains("q=marlin+cuda"));
        let g = enrich_search_path(
            "/search?q=foo&categories=general",
            DEFAULT_SEARXNG_CATEGORIES,
        );
        assert!(g.contains("categories=general%2Cit"));
        assert_eq!(g.matches("categories=").count(), 1);
        let sci = "/search?q=foo&categories=science";
        assert_eq!(enrich_search_path(sci, DEFAULT_SEARXNG_CATEGORIES), sci);
        let gs = "/search?q=foo&categories=general,science";
        assert_eq!(enrich_search_path(gs, DEFAULT_SEARXNG_CATEGORIES), gs);
        let ex = "/search?q=foo&engines=arxiv";
        assert_eq!(enrich_search_path(ex, DEFAULT_SEARXNG_CATEGORIES), ex);
        assert_eq!(
            enrich_search_path("/health", DEFAULT_SEARXNG_CATEGORIES),
            "/health"
        );
    }

    #[test]
    fn test_is_fast_scout_request_head_tail_and_new_templates() {
        // Real T0/T1 live templates that used to burn 63-128s on Mistral 5 Nano
        assert!(is_fast_scout_request(&json!({
            "messages": [{"role": "user", "content": "You are a search result filter. Your task is to rank search results."}]
        })));
        assert!(is_fast_scout_request(&json!({
            "messages": [{"role": "user", "content": "Extract relevant topics/tags from this news content."}]
        })));
        assert!(is_fast_scout_request(&json!({
            "messages": [{"role": "user", "content": "Generate a comprehensive news headline that captures the key events."}]
        })));
        assert!(is_fast_scout_request(&json!({
            "messages": [{"role": "user", "content": "Critically reflect current knowledge, what 3 high-quality internet search questions remain?"}]
        })));
        // Tail match beyond byte 1200
        let padded = format!("{} Return only a JSON list of indices.", "a".repeat(2500));
        assert!(is_fast_scout_request(&json!({
            "messages": [{"role": "user", "content": padded}]
        })));
        // Negative guards
        assert!(!is_fast_scout_request(&json!({
            "tools": [{"type": "function", "function": {"name": "search"}}],
            "messages": [{"role": "user", "content": "Generate search queries"}]
        })));
        assert!(!is_fast_scout_request(&json!({
            "messages": [{"role": "user", "content": "Write a comprehensive subsection on CUDA warp stalls."}]
        })));
        // New fast-scout patterns
        for prompt in [
            "Generate follow-up questions for this topic.",
            "Formulate a search query for latency benchmarks.",
            "Select the most relevant passages below.",
            "Which sources discuss PCIe Gen4 bandwidth?",
            "Extract key findings from the snippet.",
            "Summarize the following snippet concisely.",
            "Provide a brief summary of the notes.",
            "Classify these articles by domain.",
            "Extract keywords from this abstract.",
            "Build a table of contents for the doc.",
            "Create a concise title for this thread.",
            "Extract entities mentioned in the log.",
            "Return a list of queries to run next.",
            "Extract ALL concrete, searchable entities from this query:\n\nQuery: Compile late-2026 breakthroughs accelerating Mistral 5 Nano.",
            "Based on our search progress, generate targeted follow-up searches.\nOriginal Query: CUDA Marlin.",
            "Generate 3 new search queries for: OpenZFS ARC RAM tuning.",
            "You will have follow up questions. First, identify if your knowledge is outdated.",
            "Break down this research topic into 3 simpler sub-questions:",
            "What 5 high-quality internet search questions remain?",
        ] {
            assert!(
                is_fast_scout_request(&json!({
                    "messages": [{"role": "user", "content": prompt}]
                })),
                "expected fast-scout match for {prompt:?}"
            );
        }
        // Synthesis guards override fast-scout keywords
        for guard in [
            "Write a comprehensive report with a brief summary and keywords.",
            "Produce the final detailed report; classify each section.",
            "Write a thorough section using the keywords below.",
        ] {
            assert!(
                !is_fast_scout_request(&json!({
                    "messages": [{"role": "user", "content": guard}]
                })),
                "expected synthesis guard to reject {guard:?}"
            );
        }
    }

    #[test]
    fn test_rescue_strict_int_list_and_nested_brackets() {
        assert_eq!(rescue_content_from_reasoning("Pick [0, 2]"), "[0, 2]");
        assert_eq!(rescue_content_from_reasoning("Empty []"), "[]");
        assert_eq!(
            rescue_content_from_reasoning("Bad [,] and [0, ]"),
            "Bad [,] and [0, ]"
        );
        assert_eq!(
            rescue_content_from_reasoning("[note: see [1, 3]]"),
            "[1, 3]"
        );
    }

    #[test]
    fn test_tcp_split_sse_line_and_utf8_buffering() {
        let tracker = ActivityTracker::new();
        tracker.start_llm("t1", "b", "m", true, "q", 1, false);
        let full = "data: {\"choices\":[{\"delta\":{\"content\":\"hi—ok\"}}]}\n\n".as_bytes();
        // Split right inside the 3-byte UTF-8 em-dash '—' (0xE2 0x80 0x94)
        let split = full.iter().position(|&b| b == 0x80).unwrap();
        tracker.append_sse_chunk("t1", &full[..split]);
        tracker.append_sse_chunk("t1", &full[split..]);
        let snap = tracker.snapshot_with_searxng(&[], json!({}));
        assert_eq!(snap["active_llm"][0]["content"], "hi—ok");
        assert!(snap["active_llm"][0]["elapsed_ms"].is_number());
        assert!(snap["active_llm"][0]["tok_per_s"].is_number());
        tracker.finish_llm("t1", 200, 100.0, None, None, Some(10), Some(2), "");
        assert!(lock_unpoisoned(&tracker.inner).sse_line_bufs.is_empty());
    }

    #[test]
    fn test_stream_guard_holds_permit_and_clears_on_drop() {
        let tracker = ActivityTracker::new();
        tracker.start_llm("d1", "b", "m", true, "q", 1, false);
        let b = Backend {
            name: "b".to_string(),
            base_url: "http://127.0.0.1:1".to_string(),
            model: "m".to_string(),
            api_key: String::new(),
            timeout_s: 5,
            cooldown_s: 10.0,
            circuit_open_threshold: 3,
            max_retries: 0,
            semaphore: Some(Arc::new(Semaphore::new(1))),
            health: Arc::new(Mutex::new(BackendHealth::default())),
        };
        let rt = tokio::runtime::Runtime::new().unwrap();
        let sem = b.semaphore.clone().unwrap();
        let permit = rt.block_on(sem.clone().acquire_owned()).unwrap();
        let guard = GuardedLlmStream {
            inner: Box::pin(futures_util::stream::empty::<Result<Bytes, reqwest::Error>>()),
            tracker: tracker.clone(),
            backend: b,
            call_id: "d1".to_string(),
            started: Instant::now(),
            private: false,
            finished: false,
            saw_chunk: false,
            had_error: false,
            last_error: String::new(),
            _permit: Some(permit),
        };
        assert_eq!(sem.available_permits(), 0);
        drop(guard);
        assert_eq!(sem.available_permits(), 1);
        let snap = tracker.snapshot_with_searxng(&[], json!({}));
        assert_eq!(snap["active_llm"].as_array().unwrap().len(), 0);
        assert_eq!(snap["recent_llm"][0]["status"], 499);
    }

    #[test]
    fn test_backend_circuit_breaker_cooldowns() {
        let b = Backend {
            name: "t".to_string(),
            base_url: "http://127.0.0.1:1".to_string(),
            model: "m".to_string(),
            api_key: String::new(),
            timeout_s: 10,
            cooldown_s: 30.0,
            circuit_open_threshold: 3,
            max_retries: 1,
            semaphore: None,
            health: Arc::new(Mutex::new(BackendHealth::default())),
        };
        let t0 = Instant::now();
        assert!(b.is_available(t0));
        b.mark_failure("credits", Some(402), t0);
        assert!(!b.is_available(t0 + Duration::from_secs(60)));
        assert!(b.is_available(t0 + Duration::from_secs(3601)));
        b.mark_success(12.5);
        assert!(b.is_available(t0));
    }

    #[tokio::test]
    async fn test_private_chat_redacts_activity_and_sse_tokens() {
        let tracker = ActivityTracker::new();
        let mut rx = tracker.tx.subscribe();
        tracker.start_llm(
            "priv1",
            "mainpc-2060-qwen35",
            "m1",
            true,
            "Interactive Chat (private)",
            2,
            true,
        );
        tracker.append_sse_chunk(
            "priv1",
            b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"SECRET_THINK\",\"content\":\"SECRET_CANARY\"}}]}\n\n",
        );
        let chunks = tracker.finish_llm(
            "priv1",
            200,
            120.0,
            Some("SECRET_CANARY"),
            Some("SECRET_THINK"),
            Some(10),
            Some(5),
            "",
        );
        assert_eq!(chunks, 2);

        let snap = tracker.snapshot_with_searxng(&[], json!({})).to_string();
        assert!(snap.contains("Interactive Chat (private)"));
        assert!(!snap.contains("SECRET_CANARY"));
        assert!(!snap.contains("SECRET_THINK"));

        while let Ok(msg) = rx.try_recv() {
            assert_ne!(
                msg.event, "token",
                "private chat must not emit token SSE events"
            );
            assert!(!msg.data.contains("SECRET_CANARY"));
            assert!(!msg.data.contains("SECRET_THINK"));
        }
    }

    #[tokio::test]
    async fn test_activity_stream_emits_retry_directive() {
        let state = AppState {
            backends: Vec::new(),
            client: reqwest::Client::new(),
            activity: ActivityTracker::new(),
            cookies_dir: "/tmp".to_string(),
            searxng_url: "http://127.0.0.1:1".to_string(),
            searxng_sem: Arc::new(Semaphore::new(2)),
            searxng_stats: Arc::new(Mutex::new(SearxngStats::default())),
            searxng_cache: Arc::new(Mutex::new(HashMap::new())),
            router_api_key: Arc::new(RwLock::new(String::new())),
            allow_unauth: false,
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let app = Router::new()
                .route("/activity/stream", get(handle_activity_stream))
                .with_state(state);
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        let mut resp = client
            .get(format!("http://127.0.0.1:{port}/activity/stream"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let chunk = tokio::time::timeout(Duration::from_secs(2), resp.chunk())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let text = String::from_utf8_lossy(&chunk);
        assert!(
            text.contains("retry: 3000"),
            "missing retry: 3000 in {text}"
        );
        assert!(
            text.contains("event: snapshot"),
            "missing snapshot event in {text}"
        );
    }

    #[tokio::test]
    async fn test_mock_upstream_failover_and_sse_broadcast() {
        async fn mock_models() -> Json<Value> {
            Json(json!({ "object": "list", "data": [] }))
        }
        async fn mock_fail() -> (StatusCode, &'static str) {
            (StatusCode::INTERNAL_SERVER_ERROR, "down")
        }
        async fn mock_ok() -> Json<Value> {
            Json(json!({
                "id": "ok-1",
                "usage": { "prompt_tokens": 12, "completion_tokens": 5 },
                "choices": [{ "message": { "role": "assistant", "content": "<think>t</think>hello" } }]
            }))
        }
        let l_fail = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_fail = l_fail.local_addr().unwrap().port();
        tokio::spawn(async move {
            let app = Router::new()
                .route("/v1/models", get(mock_models))
                .route("/v1/chat/completions", post(mock_fail));
            let _ = axum::serve(l_fail, app).await;
        });
        let l_ok = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_ok = l_ok.local_addr().unwrap().port();
        tokio::spawn(async move {
            let app = Router::new()
                .route("/v1/models", get(mock_models))
                .route("/v1/chat/completions", post(mock_ok));
            let _ = axum::serve(l_ok, app).await;
        });

        let state = AppState {
            backends: vec![
                Backend {
                    name: "mainpc-mistral5".to_string(),
                    base_url: format!("http://127.0.0.1:{p_fail}/v1"),
                    model: "m1".to_string(),
                    api_key: String::new(),
                    timeout_s: 5,
                    cooldown_s: 10.0,
                    circuit_open_threshold: 3,
                    max_retries: 0,
                    semaphore: Some(Arc::new(Semaphore::new(1))),
                    health: Arc::new(Mutex::new(BackendHealth::default())),
                },
                Backend {
                    name: "cloud-fallback".to_string(),
                    base_url: format!("http://127.0.0.1:{p_ok}/v1"),
                    model: "m2".to_string(),
                    api_key: String::new(),
                    timeout_s: 5,
                    cooldown_s: 10.0,
                    circuit_open_threshold: 3,
                    max_retries: 0,
                    semaphore: None,
                    health: Arc::new(Mutex::new(BackendHealth::default())),
                },
            ],
            client: reqwest::Client::new(),
            activity: ActivityTracker::new(),
            cookies_dir: "/tmp".to_string(),
            searxng_url: "http://127.0.0.1:1".to_string(),
            searxng_sem: Arc::new(Semaphore::new(2)),
            searxng_stats: Arc::new(Mutex::new(SearxngStats::default())),
            searxng_cache: Arc::new(Mutex::new(HashMap::new())),
            router_api_key: Arc::new(RwLock::new(String::new())),
            allow_unauth: true,
        };
        let mut rx = state.activity.tx.subscribe();
        let l_rt = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_rt = l_rt.local_addr().unwrap().port();
        let app = router_app(state);
        tokio::spawn(async move {
            let _ = axum::serve(l_rt, app).await;
        });

        let resp = reqwest::Client::new()
            .post(format!("http://127.0.0.1:{p_rt}/v1/chat/completions"))
            .json(&json!({ "model": "auto", "messages": [{"role": "user", "content": "hi"}] }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        assert_eq!(
            resp.headers().get("X-Router-Backend").unwrap(),
            "cloud-fallback"
        );
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["choices"][0]["message"]["content"], "hello");

        let mut events = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            events.push(ev.event);
        }
        assert!(events.contains(&"llm_start".to_string()));
        assert!(events.contains(&"llm_end".to_string()));
    }

    #[tokio::test]
    async fn test_searxng_proxy_fallback_on_empty_and_429() {
        async fn mock_sx(uri: Uri) -> Response {
            let q = uri.query().unwrap_or("");
            if q.contains("engines=") {
                build_response(
                    StatusCode::OK,
                    "application/json",
                    Bytes::from_static(br#"{"results":[{"title":"OK","url":"https://arxiv.org/abs/1","engine":"arxiv"}]}"#),
                    None,
                )
            } else if q.contains("rate429") {
                build_response(
                    StatusCode::TOO_MANY_REQUESTS,
                    "application/json",
                    Bytes::from_static(br#"{}"#),
                    None,
                )
            } else {
                build_response(
                    StatusCode::OK,
                    "application/json",
                    Bytes::from_static(br#"{"results":[]}"#),
                    None,
                )
            }
        }
        let l_sx = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_sx = l_sx.local_addr().unwrap().port();
        tokio::spawn(async move {
            let app = Router::new().fallback(get(mock_sx));
            let _ = axum::serve(l_sx, app).await;
        });
        let state = AppState {
            backends: vec![],
            client: reqwest::Client::new(),
            activity: ActivityTracker::new(),
            cookies_dir: "/tmp".to_string(),
            searxng_url: format!("http://127.0.0.1:{p_sx}"),
            searxng_sem: Arc::new(Semaphore::new(2)),
            searxng_stats: Arc::new(Mutex::new(SearxngStats::default())),
            searxng_cache: Arc::new(Mutex::new(HashMap::new())),
            router_api_key: Arc::new(RwLock::new("fallback-test-key".to_string())),
            allow_unauth: false,
        };
        let l_px = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_px = l_px.local_addr().unwrap().port();
        let app = searxng_app(state.clone());
        tokio::spawn(async move {
            let _ = axum::serve(l_px, app).await;
        });

        let c = reqwest::Client::new();
        // Empty triggers immediate fallback on attempt 1
        let r1: Value = c
            .get(format!(
                "http://127.0.0.1:{p_px}/search?q=emptytest&format=json"
            ))
            .bearer_auth("fallback-test-key")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(r1["results"].as_array().unwrap().len(), 1);
        // 429 triggers immediate fallback on attempt 1
        let r2: Value = c
            .get(format!(
                "http://127.0.0.1:{p_px}/search?q=rate429&format=json"
            ))
            .bearer_auth("fallback-test-key")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(r2["results"].as_array().unwrap().len(), 1);
        let snap = state.searxng_snapshot();
        assert_eq!(snap["fallback_uses"], 2);
        assert_eq!(snap["empty_retries"], 1);
        // Root availability probe allowed (LDR SearXNGSearchEngine.__init__ hits GET /)
        let r_root = c
            .get(format!("http://127.0.0.1:{p_px}/"))
            .bearer_auth("fallback-test-key")
            .send()
            .await
            .unwrap();
        assert_eq!(r_root.status(), 200);
        // Path allowlist blocks /config
        let r3 = c
            .get(format!("http://127.0.0.1:{p_px}/config"))
            .bearer_auth("fallback-test-key")
            .send()
            .await
            .unwrap();
        assert_eq!(r3.status(), 403);
    }

    #[test]
    fn test_ct_eq() {
        assert!(ct_eq(b"secret-token-123", b"secret-token-123"));
        assert!(ct_eq(b"", b""));
        assert!(!ct_eq(b"secret-token-123", b"secret-token-124"));
        assert!(!ct_eq(b"secret-token", b"secret-token-123"));
        assert!(!ct_eq(b"secret-token-123", b""));
        assert!(!ct_eq(b"secret-token-123 ", b"secret-token-123"));
    }

    #[tokio::test]
    async fn test_bearer_auth_middleware() {
        let state = AppState {
            backends: vec![],
            client: reqwest::Client::new(),
            activity: ActivityTracker::new(),
            cookies_dir: "/tmp".to_string(),
            searxng_url: "http://127.0.0.1:1".to_string(),
            searxng_sem: Arc::new(Semaphore::new(2)),
            searxng_stats: Arc::new(Mutex::new(SearxngStats::default())),
            searxng_cache: Arc::new(Mutex::new(HashMap::new())),
            router_api_key: Arc::new(RwLock::new("test-key-abcdef".to_string())),
            allow_unauth: false,
        };
        let l_rt = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_rt = l_rt.local_addr().unwrap().port();
        let app = router_app(state);
        tokio::spawn(async move {
            let _ = axum::serve(l_rt, app).await;
        });

        let c = reqwest::Client::new();
        // Health probe stays unauthenticated
        let r_health = c
            .get(format!("http://127.0.0.1:{p_rt}/health"))
            .send()
            .await
            .unwrap();
        assert_eq!(r_health.status(), 200, "expected 200 for unauth /health");
        // Protected routes reject missing / wrong / malformed Authorization
        for path in [
            "/v1/models",
            "/models",
            "/cookies",
            "/activity",
            "/activity/stream",
        ] {
            let r_miss = c
                .get(format!("http://127.0.0.1:{p_rt}{path}"))
                .send()
                .await
                .unwrap();
            assert_eq!(
                r_miss.status(),
                401,
                "expected 401 for missing token on {path}"
            );
            let r_wrong = c
                .get(format!("http://127.0.0.1:{p_rt}{path}"))
                .bearer_auth("wrong-key")
                .send()
                .await
                .unwrap();
            assert_eq!(
                r_wrong.status(),
                401,
                "expected 401 for wrong token on {path}"
            );
            let r_ok = c
                .get(format!("http://127.0.0.1:{p_rt}{path}"))
                .bearer_auth("test-key-abcdef")
                .send()
                .await
                .unwrap();
            assert_eq!(r_ok.status(), 200, "expected 200 for exact token on {path}");
        }
        // POST /v1/chat/completions rejects missing token before hitting backend
        let r_chat = c
            .post(format!("http://127.0.0.1:{p_rt}/v1/chat/completions"))
            .json(&json!({ "model": "auto", "messages": [] }))
            .send()
            .await
            .unwrap();
        assert_eq!(r_chat.status(), 401);
        // Malformed scheme / extra suffix must be rejected
        for bad_hdr in [
            "Basic test-key-abcdef",
            "bearer test-key-abcdef",
            "Bearer test-key-abcdef extra",
        ] {
            let r_bad = c
                .get(format!("http://127.0.0.1:{p_rt}/v1/models"))
                .header(header::AUTHORIZATION, bad_hdr)
                .send()
                .await
                .unwrap();
            assert_eq!(r_bad.status(), 401, "expected 401 for {bad_hdr:?}");
        }
    }

    #[test]
    fn test_backend_snapshot_calls_and_tokens() {
        let b = Backend {
            name: "t".to_string(),
            base_url: "http://127.0.0.1:1".to_string(),
            model: "m".to_string(),
            api_key: String::new(),
            timeout_s: 10,
            cooldown_s: 30.0,
            circuit_open_threshold: 3,
            max_retries: 1,
            semaphore: None,
            health: Arc::new(Mutex::new(BackendHealth::default())),
        };
        let s0 = b.snapshot();
        assert_eq!(s0["calls"], 0);
        assert_eq!(s0["tokens"], 0);
        b.record_completion(42);
        b.record_completion(8);
        let s1 = b.snapshot();
        assert_eq!(s1["calls"], 2);
        assert_eq!(s1["tokens"], 50);
    }

    #[test]
    fn test_reload_router_key_from_path() {
        let lock = Arc::new(RwLock::new(String::new()));
        let unique = format!(
            "ldr_router_key_test_{}_{}.txt",
            std::process::id(),
            CALL_SEQ.fetch_add(1, Ordering::Relaxed)
        );
        let path = env::temp_dir().join(unique);
        let path_str = path.to_str().unwrap();

        fs::write(&path, "  rotated-secret-1\n").unwrap();
        assert!(reload_router_key_from_path(
            &lock,
            path_str,
            Some("env-fallback")
        ));
        assert_eq!(*lock.read().unwrap(), "rotated-secret-1");

        // Unchanged reload returns false
        assert!(!reload_router_key_from_path(
            &lock,
            path_str,
            Some("env-fallback")
        ));

        // Missing file falls back to fallback_env
        fs::remove_file(&path).unwrap();
        assert!(reload_router_key_from_path(
            &lock,
            path_str,
            Some("env-fallback")
        ));
        assert_eq!(*lock.read().unwrap(), "env-fallback");

        // Missing file with no fallback clears key
        assert!(reload_router_key_from_path(&lock, path_str, None));
        assert_eq!(*lock.read().unwrap(), "");
    }

    #[test]
    fn test_ordered_backends_includes_lowpower_tier_before_cloud() {
        let mk = |name: &str| Backend {
            name: name.to_string(),
            base_url: "http://127.0.0.1:1/v1".to_string(),
            model: format!("{name}-model"),
            api_key: String::new(),
            timeout_s: 30,
            cooldown_s: 10.0,
            circuit_open_threshold: 3,
            max_retries: 1,
            semaphore: Some(Arc::new(Semaphore::new(1))),
            health: Arc::new(Mutex::new(BackendHealth::default())),
        };
        let backends = vec![
            mk("other-backend"),
            mk("cloud-fallback"),
            mk("homeserver-cpu-lowpower"),
            mk("mainpc-2060-qwen35"),
            mk("mainpc-mistral5"),
        ];

        let fast_order: Vec<&str> = ordered_backends(&backends, "auto", true)
            .into_iter()
            .map(|b| b.name.as_str())
            .collect();
        assert_eq!(
            fast_order,
            vec![
                "mainpc-2060-qwen35",
                "mainpc-mistral5",
                "homeserver-cpu-lowpower",
                "cloud-fallback",
                "other-backend",
            ]
        );

        let default_order: Vec<&str> = ordered_backends(&backends, "auto", false)
            .into_iter()
            .map(|b| b.name.as_str())
            .collect();
        assert_eq!(
            default_order,
            vec![
                "mainpc-mistral5",
                "mainpc-2060-qwen35",
                "homeserver-cpu-lowpower",
                "cloud-fallback",
                "other-backend",
            ]
        );
    }

    #[test]
    fn test_clamp_fast_scout_limits() {
        let mut p1 = json!({ "messages": [] });
        clamp_fast_scout_limits(&mut p1, 512);
        assert_eq!(p1["max_tokens"], 512);
        assert_eq!(p1["repeat_penalty"], 1.1);

        let mut p2 = json!({ "max_tokens": 4096, "repeat_penalty": 1.25 });
        clamp_fast_scout_limits(&mut p2, 512);
        assert_eq!(p2["max_tokens"], 512);
        assert_eq!(p2["repeat_penalty"], 1.25);

        let mut p3 = json!({ "max_tokens": 128 });
        clamp_fast_scout_limits(&mut p3, 512);
        assert_eq!(p3["max_tokens"], 128);
        assert_eq!(p3["repeat_penalty"], 1.1);

        let mut p4 = json!({ "max_completion_tokens": 2048 });
        clamp_fast_scout_limits(&mut p4, 512);
        assert_eq!(p4["max_tokens"], 512);
        assert_eq!(p4["max_completion_tokens"], 512);
    }

    #[test]
    fn test_fit_payload_to_context_trims_middle_preserving_head_and_tail() {
        let head = "HEAD_SENTINEL_12345";
        let tail = "TAIL_SENTINEL_98765";
        let huge = format!("{head}{}{tail}", "x".repeat(4_000));
        let mut payload = json!({
            "messages": [
                {"role": "system", "content": "Short system instruction."},
                {"role": "user", "content": huge}
            ]
        });
        fit_payload_to_context(&mut payload, 1_000);
        assert_eq!(
            payload["messages"][0]["content"],
            "Short system instruction."
        );
        let trimmed = payload["messages"][1]["content"].as_str().unwrap();
        assert!(trimmed.starts_with(head));
        assert!(trimmed.ends_with(tail));
        assert!(trimmed.contains(CONTEXT_TRIM_MARKER));
        let total: usize = payload["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["content"].as_str().unwrap().chars().count())
            .sum();
        assert!(total <= 1_000, "expected total <= 1000, got {total}");

        // Under budget is a strict no-op.
        let mut small = json!({"messages": [{"role": "user", "content": "hello world"}]});
        fit_payload_to_context(&mut small, 500);
        assert_eq!(small["messages"][0]["content"], "hello world");

        // Multi-byte UTF-8 and array content parts must not panic and must fit budget.
        let utf8_huge = format!("START-{}END", "αβγδ".repeat(600));
        let mut arr_payload = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "keep"},
                    {"type": "text", "text": utf8_huge}
                ]
            }]
        });
        fit_payload_to_context(&mut arr_payload, 900);
        let p0 = arr_payload["messages"][0]["content"][0]["text"]
            .as_str()
            .unwrap();
        let p1 = arr_payload["messages"][0]["content"][1]["text"]
            .as_str()
            .unwrap();
        assert_eq!(p0, "keep");
        assert!(p1.starts_with("START-"));
        assert!(p1.ends_with("END"));
        assert!(p1.contains(CONTEXT_TRIM_MARKER));
        assert!(p0.chars().count() + p1.chars().count() <= 900);
    }

    #[test]
    fn test_sanitize_searxng_query_extracts_meta_prompt_and_drops_stubs() {
        for stub in [
            "", "   ", "None", "n/a", "NA", "null", "true", "false", "unknown", "1", "2", "a",
        ] {
            assert_eq!(
                sanitize_searxng_query(stub),
                None,
                "expected stub drop for {stub:?}"
            );
        }

        assert_eq!(
            sanitize_searxng_query("  CUDA   Marlin  kernels "),
            Some("CUDA Marlin kernels".to_string())
        );

        let meta = "Research task: Final synthesis failed. Write subsection 'Thermal Throttle Mitigation' \
                    for report about 'Dell PowerEdge R740 GPU Cooling'. === CONTENT ALREADY WRITTEN === blah blah \
                    OUTPUT FORMAT RULES: use markdown.";
        let cleaned = sanitize_searxng_query(meta).expect("expected extracted query");
        assert!(cleaned.contains("Dell PowerEdge R740 GPU Cooling"));
        assert!(cleaned.contains("Thermal Throttle Mitigation"));
        assert!(!cleaned.contains("CONTENT ALREADY WRITTEN"));
        assert!(!cleaned.contains("OUTPUT FORMAT RULES"));
        assert!(!cleaned.contains("Final synthesis failed"));
        assert!(cleaned.chars().count() <= 180);

        let long_raw = (0..60)
            .map(|i| format!("token{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let trunc = sanitize_searxng_query(&long_raw).expect("expected truncated query");
        assert!(trunc.chars().count() <= 180);

        let rewritten = rewrite_query_param("/search?q=old&format=json&q=dup", "new query");
        assert!(rewritten.contains("q=new+query"));
        assert!(rewritten.contains("format=json"));
        assert_eq!(rewritten.matches("q=").count(), 1);
    }

    #[test]
    fn test_filter_and_dedup_searxng_results_dedups_and_strips_junk() {
        let body = Bytes::from(
            serde_json::to_vec(&json!({
                "query": "cuda marlin kernel",
                "number_of_results": 9,
                "results": [
                    {"title": "Good ArXiv", "url": "http://arxiv.org/abs/2408.12345#top"},
                    {"title": "Dup ArXiv", "url": "https://arxiv.org/abs/2408.12345?utm_source=x&utm_medium=y"},
                    {"title": "Good Docs", "url": "https://docs.nvidia.com/cuda/"},
                    {"title": "Dup Docs", "url": "https://docs.nvidia.com/cuda?utm_campaign=z#sec"},
                    {"title": "Wiki None", "url": "https://en.wikipedia.org/wiki/None"},
                    {"title": "Wiki 1", "url": "https://en.wikipedia.org/wiki/1/2"},
                    {"title": "Survey", "url": "https://www.surveymonkey.com/r/abc"},
                    {"title": "Form", "url": "https://forms.cloud.microsoft/Pages/ResponsePage.aspx"},
                    {"title": "Off-domain ESA", "url": "https://archives.esac.esa.int/hsa/whsa/"},
                    {"title": "Off-domain astro", "url": "https://arxiv.org/abs/astro-ph/0102030"}
                ]
            }))
            .unwrap(),
        );

        let out = filter_and_dedup_searxng_results(
            "cuda marlin kernel",
            "application/json; charset=utf-8",
            body.clone(),
        );
        let parsed: Value = serde_json::from_slice(&out).unwrap();
        let results = parsed["results"].as_array().unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(parsed["number_of_results"], 2);
        assert_eq!(results[0]["title"], "Good ArXiv");
        assert_eq!(results[1]["title"], "Good Docs");

        // Astronomy query preserves ESA and astro-ph/gr-qc results.
        let astro_out = filter_and_dedup_searxng_results(
            "LIGO gravitational telescope",
            "application/json",
            body,
        );
        let astro_parsed: Value = serde_json::from_slice(&astro_out).unwrap();
        assert_eq!(astro_parsed["results"].as_array().unwrap().len(), 4);

        // Non-JSON passes through untouched.
        let html = Bytes::from_static(b"<html><body>ok</body></html>");
        assert_eq!(
            filter_and_dedup_searxng_results("test", "text/html", html.clone()),
            html
        );
    }

    #[test]
    fn test_is_intermediate_synthesis_request() {
        let valid = json!({
            "messages": [{"role": "user", "content": "Using the previous knowledge and new sources, synthesize the findings."}]
        });
        assert!(is_intermediate_synthesis_request(&valid));

        let with_tools = json!({
            "tools": [{"type": "function", "function": {"name": "search"}}],
            "messages": [{"role": "user", "content": "Using the previous knowledge and new sources, synthesize."}]
        });
        assert!(!is_intermediate_synthesis_request(&with_tools));

        let empty_msgs = json!({ "messages": [] });
        assert!(!is_intermediate_synthesis_request(&empty_msgs));

        let too_long = json!({
            "messages": [{"role": "user", "content": format!("Using the previous knowledge and new sources {}", "a".repeat(26_001))}]
        });
        assert!(!is_intermediate_synthesis_request(&too_long));

        let subsection_guard = json!({
            "messages": [{"role": "user", "content": "Research task: Create content for subsection 'Perf'. Using the previous knowledge and new sources."}]
        });
        assert!(!is_intermediate_synthesis_request(&subsection_guard));

        let final_guard = json!({
            "messages": [{"role": "user", "content": "Using the previous knowledge and new sources, write the final detailed report."}]
        });
        assert!(!is_intermediate_synthesis_request(&final_guard));
    }

    #[test]
    fn test_apply_primary_reasoning_budget() {
        let mut sub = json!({
            "messages": [{"role": "user", "content": "Research task: Create content for subsection 'Power Budget'."}]
        });
        apply_primary_reasoning_budget(&mut sub);
        assert_eq!(sub["reasoning_budget_tokens"], 512);

        let mut final_rep = json!({
            "messages": [{"role": "user", "content": "Produce the final detailed report with citations."}]
        });
        apply_primary_reasoning_budget(&mut final_rep);
        assert_eq!(final_rep["reasoning_budget_tokens"], 1024);

        let mut toc = json!({
            "messages": [{"role": "user", "content": "Determine the most appropriate detailed report structure."}]
        });
        apply_primary_reasoning_budget(&mut toc);
        assert_eq!(toc["reasoning_budget_tokens"], 1024);

        let mut preset = json!({
            "reasoning_budget_tokens": 2048,
            "messages": [{"role": "user", "content": "Final detailed report"}]
        });
        apply_primary_reasoning_budget(&mut preset);
        assert_eq!(preset["reasoning_budget_tokens"], 2048);
    }

    #[test]
    fn test_sanitize_searxng_query_tightened_meta_prompts() {
        let q1 = "Research task: Create comprehensive content for the 'Core Benchmarks' section of report about 'R740 LLM Routing'.";
        let c1 = sanitize_searxng_query(q1).expect("expected cleaned query");
        assert!(c1.contains("R740 LLM Routing"), "got: {c1}");
        assert!(c1.contains("Core Benchmarks"), "got: {c1}");
        assert!(
            !c1.to_ascii_lowercase()
                .contains("create comprehensive content")
        );

        let q2 = "Research practical power delivery limits and continuous 80 percent NEC derating rules for dual GPU basement homelab racks with UPS backup";
        assert!(q2.chars().count() > 110);
        let c2 = sanitize_searxng_query(q2).expect("expected cleaned query");
        assert!(!c2.to_ascii_lowercase().starts_with("research practical"));
        assert!(c2.to_ascii_lowercase().starts_with("power delivery"));
        assert!(c2.chars().count() <= 180);
    }

    #[test]
    fn test_filter_and_dedup_searxng_results_new_junk_and_cap_60() {
        let mut arr = vec![
            json!({"title": "GDoc", "url": "https://docs.google.com/document/d/abc"}),
            json!({"title": "GForm", "url": "https://forms.gle/xyz123"}),
            json!({"title": "OADOI", "url": "https://oadoi.org/10.1000/xyz"}),
            json!({"title": "OADOI Sub", "url": "https://api.oadoi.org/v2/10.1000/xyz"}),
        ];
        for i in 0..75 {
            arr.push(
                json!({"title": format!("Item {i}"), "url": format!("https://example.org/p/{i}")}),
            );
        }
        let body = Bytes::from(
            serde_json::to_vec(&json!({
                "query": "rust systems",
                "number_of_results": arr.len(),
                "results": arr,
            }))
            .unwrap(),
        );
        let out = filter_and_dedup_searxng_results("rust systems", "application/json", body);
        let parsed: Value = serde_json::from_slice(&out).unwrap();
        let results = parsed["results"].as_array().unwrap();
        assert_eq!(results.len(), 60);
        assert_eq!(parsed["number_of_results"], 60);
        assert_eq!(results[0]["title"], "Item 0");
    }

    #[test]
    fn test_filter_and_dedup_searxng_results_drops_empty_host_urls() {
        let body = Bytes::from(
            serde_json::to_vec(&json!({
                "query": "sched_ext",
                "number_of_results": 3,
                "results": [
                    {"title": "Broken Redirect", "url": "http:///go/v1/abc"},
                    {"title": "Broken HTTPS", "url": "https:///go/v1/def"},
                    {"title": "Valid Docs", "url": "https://sched-ext.com/docs"}
                ]
            }))
            .unwrap(),
        );
        let out = filter_and_dedup_searxng_results("sched_ext", "application/json", body);
        let parsed: Value = serde_json::from_slice(&out).unwrap();
        let results = parsed["results"].as_array().unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(parsed["number_of_results"], 1);
        assert_eq!(results[0]["url"], "https://sched-ext.com/docs");
    }

    #[tokio::test]
    async fn test_searxng_proxy_cache_hit() {
        let hits = Arc::new(AtomicU64::new(0));
        let hits_srv = hits.clone();
        let l_sx = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_sx = l_sx.local_addr().unwrap().port();
        tokio::spawn(async move {
            let app = Router::new().fallback(get(move || {
                let h = hits_srv.clone();
                async move {
                    h.fetch_add(1, Ordering::SeqCst);
                    build_response(
                        StatusCode::OK,
                        "application/json",
                        Bytes::from_static(br#"{"results":[{"title":"Cached","url":"https://example.com/a","engine":"bing"}]}"#),
                        None,
                    )
                }
            }));
            let _ = axum::serve(l_sx, app).await;
        });
        let state = AppState {
            backends: vec![],
            client: reqwest::Client::new(),
            activity: ActivityTracker::new(),
            cookies_dir: "/tmp".to_string(),
            searxng_url: format!("http://127.0.0.1:{p_sx}"),
            searxng_sem: Arc::new(Semaphore::new(2)),
            searxng_stats: Arc::new(Mutex::new(SearxngStats::default())),
            searxng_cache: Arc::new(Mutex::new(HashMap::new())),
            router_api_key: Arc::new(RwLock::new("cache-test-key".to_string())),
            allow_unauth: false,
        };
        let l_px = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_px = l_px.local_addr().unwrap().port();
        let app = searxng_app(state.clone());
        tokio::spawn(async move {
            let _ = axum::serve(l_px, app).await;
        });

        let c = reqwest::Client::new();
        let url = format!("http://127.0.0.1:{p_px}/search?q=cache+test+query&format=json");
        let r1: Value = c
            .get(&url)
            .bearer_auth("cache-test-key")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let r2: Value = c
            .get(&url)
            .bearer_auth("cache-test-key")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(r1["results"].as_array().unwrap().len(), 1);
        assert_eq!(r2["results"].as_array().unwrap().len(), 1);
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        let snap = state.searxng_snapshot();
        assert_eq!(snap["requests"], 2);
        assert_eq!(snap["cache_hits"], 1);

        let activity_inner = lock_unpoisoned(&state.activity.inner);
        let latest = activity_inner
            .recent_searches
            .front()
            .expect("search record");
        assert!(
            latest.engines.ends_with("(cache)"),
            "got engines={}",
            latest.engines
        );
        assert_eq!(latest.query, "cache test query");
    }

    #[test]
    fn test_inject_role_system_prompt() {
        let mut no_sys = json!({
            "messages": [{"role": "user", "content": "plan queries"}]
        });
        inject_role_system_prompt(&mut no_sys, homelab_core::SYSTEM_PROMPT_SCOUT_PLANNER);
        let msgs = no_sys["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(
            msgs[0]["content"],
            homelab_core::SYSTEM_PROMPT_SCOUT_PLANNER
        );
        assert_eq!(msgs[1]["role"], "user");

        let mut has_sys = json!({
            "messages": [
                {"role": "system", "content": "caller-supplied system prompt"},
                {"role": "user", "content": "hello"}
            ]
        });
        inject_role_system_prompt(&mut has_sys, homelab_core::SYSTEM_PROMPT_SYNTHESIS_ANALYST);
        let msgs = has_sys["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0]["content"], "caller-supplied system prompt");

        let mut empty = json!({ "messages": [] });
        inject_role_system_prompt(&mut empty, homelab_core::SYSTEM_PROMPT_EVIDENCE_EXTRACTOR);
        assert_eq!(empty["messages"].as_array().unwrap().len(), 0);

        let mut missing = json!({ "model": "auto" });
        inject_role_system_prompt(&mut missing, homelab_core::SYSTEM_PROMPT_EVIDENCE_EXTRACTOR);
        assert!(missing.get("messages").is_none());
    }

    #[tokio::test]
    async fn test_private_chat_preserves_messages_without_role_prompt_injection() {
        let captured = Arc::new(Mutex::new(None::<Value>));
        let cap_srv = captured.clone();
        let l_up = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_up = l_up.local_addr().unwrap().port();
        tokio::spawn(async move {
            let app = Router::new()
                .route(
                    "/v1/models",
                    get(|| async { Json(json!({ "object": "list", "data": [] })) }),
                )
                .route(
                    "/v1/chat/completions",
                    post(move |Json(body): Json<Value>| {
                        let c = cap_srv.clone();
                        async move {
                            *lock_unpoisoned(&c) = Some(body);
                            Json(json!({
                                "id": "priv-ok",
                                "usage": { "prompt_tokens": 5, "completion_tokens": 3 },
                                "choices": [{ "message": { "role": "assistant", "content": "ok" } }]
                            }))
                        }
                    }),
                );
            let _ = axum::serve(l_up, app).await;
        });

        let state = AppState {
            backends: vec![Backend {
                name: "mainpc-mistral5".to_string(),
                base_url: format!("http://127.0.0.1:{p_up}/v1"),
                model: "m1".to_string(),
                api_key: String::new(),
                timeout_s: 5,
                cooldown_s: 10.0,
                circuit_open_threshold: 3,
                max_retries: 0,
                semaphore: Some(Arc::new(Semaphore::new(1))),
                health: Arc::new(Mutex::new(BackendHealth::default())),
            }],
            client: reqwest::Client::new(),
            activity: ActivityTracker::new(),
            cookies_dir: "/tmp".to_string(),
            searxng_url: "http://127.0.0.1:1".to_string(),
            searxng_sem: Arc::new(Semaphore::new(2)),
            searxng_stats: Arc::new(Mutex::new(SearxngStats::default())),
            searxng_cache: Arc::new(Mutex::new(HashMap::new())),
            router_api_key: Arc::new(RwLock::new("k".to_string())),
            allow_unauth: false,
        };
        let l_rt = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_rt = l_rt.local_addr().unwrap().port();
        let app = router_app(state);
        tokio::spawn(async move {
            let _ = axum::serve(l_rt, app).await;
        });

        let resp = reqwest::Client::new()
            .post(format!("http://127.0.0.1:{p_rt}/v1/chat/completions"))
            .bearer_auth("k")
            .header("x-router-private", "true")
            .json(&json!({
                "model": "auto",
                "max_tokens": 4096,
                "messages": [{"role": "user", "content": "Generate 3 search queries to research rust kernels."}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let sent = lock_unpoisoned(&captured).clone().expect("upstream body");
        assert_eq!(
            sent["messages"].as_array().unwrap().len(),
            1,
            "system prompt must not be injected on private chat"
        );
        assert_eq!(
            sent["max_tokens"], 4096,
            "private chat max_tokens must not be clamped"
        );
    }

    #[tokio::test]
    async fn test_activity_endpoints_require_bearer_auth() {
        let state = AppState {
            backends: vec![],
            client: reqwest::Client::new(),
            activity: ActivityTracker::new(),
            cookies_dir: "/tmp".to_string(),
            searxng_url: "http://127.0.0.1:1".to_string(),
            searxng_sem: Arc::new(Semaphore::new(2)),
            searxng_stats: Arc::new(Mutex::new(SearxngStats::default())),
            searxng_cache: Arc::new(Mutex::new(HashMap::new())),
            router_api_key: Arc::new(RwLock::new("test-key-abcdef".to_string())),
            allow_unauth: false,
        };
        let l_rt = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_rt = l_rt.local_addr().unwrap().port();
        let app = router_app(state);
        tokio::spawn(async move {
            let _ = axum::serve(l_rt, app).await;
        });

        let c = reqwest::Client::new();
        for path in ["/activity", "/activity/stream"] {
            let r_unauth = c
                .get(format!("http://127.0.0.1:{p_rt}{path}"))
                .send()
                .await
                .unwrap();
            assert_eq!(
                r_unauth.status(),
                401,
                "expected 401 without token on {path}"
            );
            let r_ok = c
                .get(format!("http://127.0.0.1:{p_rt}{path}"))
                .bearer_auth("test-key-abcdef")
                .send()
                .await
                .unwrap();
            assert_eq!(r_ok.status(), 200, "expected 200 with token on {path}");
        }
    }

    #[tokio::test]
    async fn test_empty_api_key_fails_closed_unless_explicitly_allowed() {
        let state = AppState {
            backends: vec![],
            client: reqwest::Client::new(),
            activity: ActivityTracker::new(),
            cookies_dir: "/tmp".to_string(),
            searxng_url: "http://127.0.0.1:1".to_string(),
            searxng_sem: Arc::new(Semaphore::new(2)),
            searxng_stats: Arc::new(Mutex::new(SearxngStats::default())),
            searxng_cache: Arc::new(Mutex::new(HashMap::new())),
            router_api_key: Arc::new(RwLock::new(String::new())),
            allow_unauth: false,
        };
        let l_rt = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_rt = l_rt.local_addr().unwrap().port();
        let app = router_app(state.clone());
        tokio::spawn(async move {
            let _ = axum::serve(l_rt, app).await;
        });

        let r = reqwest::Client::new()
            .get(format!("http://127.0.0.1:{p_rt}/v1/models"))
            .send()
            .await
            .unwrap();
        assert!(
            matches!(
                r.status(),
                StatusCode::SERVICE_UNAVAILABLE | StatusCode::UNAUTHORIZED
            ),
            "expected 503 or 401 on empty key, got {}",
            r.status()
        );

        let mut allowed_state = state;
        allowed_state.allow_unauth = true;
        let l_rt2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_rt2 = l_rt2.local_addr().unwrap().port();
        let app2 = router_app(allowed_state);
        tokio::spawn(async move {
            let _ = axum::serve(l_rt2, app2).await;
        });
        let r2 = reqwest::Client::new()
            .get(format!("http://127.0.0.1:{p_rt2}/v1/models"))
            .send()
            .await
            .unwrap();
        assert_eq!(r2.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_searxng_cache_key_distinguishes_pageno_timerange_and_format() {
        let hits = Arc::new(AtomicU64::new(0));
        let hits_srv = hits.clone();
        let l_sx = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_sx = l_sx.local_addr().unwrap().port();
        tokio::spawn(async move {
            let app = Router::new().fallback(get(move |uri: Uri| {
                let h = hits_srv.clone();
                async move {
                    let n = h.fetch_add(1, Ordering::SeqCst) + 1;
                    let q = uri.query().unwrap_or("");
                    if q.contains("format=html") {
                        build_response(
                            StatusCode::OK,
                            "text/html",
                            Bytes::from(format!("<div class=\"result\">hit {n}</div>")),
                            None,
                        )
                    } else {
                        build_response(
                            StatusCode::OK,
                            "application/json",
                            Bytes::from(
                                json!({
                                    "results": [{"title": format!("Hit {n}"), "url": format!("https://example.com/{n}"), "engine": "bing"}]
                                })
                                .to_string(),
                            ),
                            None,
                        )
                    }
                }
            }));
            let _ = axum::serve(l_sx, app).await;
        });
        let state = AppState {
            backends: vec![],
            client: reqwest::Client::new(),
            activity: ActivityTracker::new(),
            cookies_dir: "/tmp".to_string(),
            searxng_url: format!("http://127.0.0.1:{p_sx}"),
            searxng_sem: Arc::new(Semaphore::new(2)),
            searxng_stats: Arc::new(Mutex::new(SearxngStats::default())),
            searxng_cache: Arc::new(Mutex::new(HashMap::new())),
            router_api_key: Arc::new(RwLock::new("key-test-token".to_string())),
            allow_unauth: false,
        };
        let l_px = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_px = l_px.local_addr().unwrap().port();
        let app = searxng_app(state);
        tokio::spawn(async move {
            let _ = axum::serve(l_px, app).await;
        });

        let c = reqwest::Client::new();
        for qs in [
            "q=keytest&pageno=1&format=json",
            "q=keytest&pageno=2&format=json",
            "q=keytest&pageno=1&time_range=day&format=json",
            "q=keytest&pageno=1&format=html",
        ] {
            let r = c
                .get(format!("http://127.0.0.1:{p_px}/search?{qs}"))
                .bearer_auth("key-test-token")
                .send()
                .await
                .unwrap();
            assert_eq!(r.status(), 200);
        }
        assert_eq!(
            hits.load(Ordering::SeqCst),
            4,
            "distinct pageno/time_range/format must not collide in cache"
        );
    }

    #[tokio::test]
    async fn test_concurrent_429_trips_cooldown_for_queued_waiters() {
        let hits = Arc::new(AtomicU64::new(0));
        let hits_srv = hits.clone();
        let l_up = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_up = l_up.local_addr().unwrap().port();
        tokio::spawn(async move {
            let app = Router::new()
                .route(
                    "/v1/models",
                    get(|| async { Json(json!({ "object": "list", "data": [] })) }),
                )
                .route(
                    "/v1/chat/completions",
                    post(move || {
                        let h = hits_srv.clone();
                        async move {
                            h.fetch_add(1, Ordering::SeqCst);
                            tokio::time::sleep(Duration::from_millis(80)).await;
                            (StatusCode::TOO_MANY_REQUESTS, "rate limited")
                        }
                    }),
                );
            let _ = axum::serve(l_up, app).await;
        });

        let state = AppState {
            backends: vec![Backend {
                name: "mainpc-mistral5".to_string(),
                base_url: format!("http://127.0.0.1:{p_up}/v1"),
                model: "m1".to_string(),
                api_key: String::new(),
                timeout_s: 5,
                cooldown_s: 30.0,
                circuit_open_threshold: 3,
                max_retries: 0,
                semaphore: Some(Arc::new(Semaphore::new(1))),
                health: Arc::new(Mutex::new(BackendHealth::default())),
            }],
            client: reqwest::Client::new(),
            activity: ActivityTracker::new(),
            cookies_dir: "/tmp".to_string(),
            searxng_url: "http://127.0.0.1:1".to_string(),
            searxng_sem: Arc::new(Semaphore::new(2)),
            searxng_stats: Arc::new(Mutex::new(SearxngStats::default())),
            searxng_cache: Arc::new(Mutex::new(HashMap::new())),
            router_api_key: Arc::new(RwLock::new("k".to_string())),
            allow_unauth: false,
        };
        let l_rt = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_rt = l_rt.local_addr().unwrap().port();
        let app = router_app(state);
        tokio::spawn(async move {
            let _ = axum::serve(l_rt, app).await;
        });

        let c = reqwest::Client::new();
        let url = format!("http://127.0.0.1:{p_rt}/v1/chat/completions");
        let payload = json!({ "model": "auto", "messages": [{"role": "user", "content": "hi"}] });
        let (r1, r2) = tokio::join!(
            c.post(&url).bearer_auth("k").json(&payload).send(),
            c.post(&url).bearer_auth("k").json(&payload).send(),
        );
        assert_eq!(r1.unwrap().status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(r2.unwrap().status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            hits.load(Ordering::SeqCst),
            1,
            "queued waiter must skip backend after 429 tripped cooldown"
        );
    }

    #[test]
    fn test_upstream_error_with_quotes_emits_valid_json() {
        let raw = format_upstream_error_json("bad \"quoted\" \\ err\nline2");
        let parsed: Value = serde_json::from_slice(&raw).expect("error body must be valid JSON");
        assert_eq!(parsed["error"], "bad \"quoted\" \\ err\nline2");
    }

    #[tokio::test]
    async fn test_searxng_proxy_requires_auth_rejects_traversal_and_sets_headers() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let last_upstream_pq = Arc::new(Mutex::new(String::new()));
        let pq_srv = last_upstream_pq.clone();
        let l_sx = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_sx = l_sx.local_addr().unwrap().port();
        tokio::spawn(async move {
            let app = Router::new().fallback(get(move |uri: Uri| {
                let pq_cap = pq_srv.clone();
                async move {
                    let pq = uri.path_and_query().map(|p| p.as_str()).unwrap_or("/").to_string();
                    *lock_unpoisoned(&pq_cap) = pq.clone();
                    if pq.contains("oversized") {
                        let big = vec![b'x'; 2 * 1024 * 1024 + 128];
                        build_response(StatusCode::OK, "text/plain", Bytes::from(big), None)
                    } else if pq.contains("format=html") {
                        build_response(
                            StatusCode::OK,
                            "text/html; charset=utf-8",
                            Bytes::from_static(b"<html><body>ok</body></html>"),
                            None,
                        )
                    } else {
                        build_response(
                            StatusCode::OK,
                            "application/json",
                            Bytes::from_static(br#"{"results":[{"title":"Ok","url":"https://example.com/1","engine":"bing"}]}"#),
                            None,
                        )
                    }
                }
            }));
            let _ = axum::serve(l_sx, app).await;
        });

        let state = AppState {
            backends: vec![],
            client: reqwest::Client::new(),
            activity: ActivityTracker::new(),
            cookies_dir: "/tmp".to_string(),
            searxng_url: format!("http://127.0.0.1:{p_sx}"),
            searxng_sem: Arc::new(Semaphore::new(2)),
            searxng_stats: Arc::new(Mutex::new(SearxngStats::default())),
            searxng_cache: Arc::new(Mutex::new(HashMap::new())),
            router_api_key: Arc::new(RwLock::new("secret-sx-key".to_string())),
            allow_unauth: false,
        };
        let l_px = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_px = l_px.local_addr().unwrap().port();
        let app = searxng_app(state);
        tokio::spawn(async move {
            let _ = axum::serve(l_px, app).await;
        });

        let c = reqwest::Client::new();
        // 1. Unauthenticated requests must return 401.
        let r_unauth_search = c
            .get(format!(
                "http://127.0.0.1:{p_px}/search?q=authcheck&format=json"
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(r_unauth_search.status(), StatusCode::UNAUTHORIZED);
        let r_unauth_root = c
            .get(format!("http://127.0.0.1:{p_px}/"))
            .send()
            .await
            .unwrap();
        assert_eq!(r_unauth_root.status(), StatusCode::UNAUTHORIZED);

        // 2. Traversal dot-segment path (raw HTTP so client does not normalize) and suffix path must return 403.
        let mut sock = tokio::net::TcpStream::connect(("127.0.0.1", p_px))
            .await
            .unwrap();
        sock.write_all(
            b"GET /search/../admin HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret-sx-key\r\nConnection: close\r\n\r\n",
        )
        .await
        .unwrap();
        let mut raw_resp = String::new();
        sock.read_to_string(&mut raw_resp).await.unwrap();
        let status_line = raw_resp.lines().next().unwrap_or("");
        assert!(
            status_line.contains(" 403 "),
            "expected 403 on /search/../admin, got: {status_line}"
        );

        let r_suffix = c
            .get(format!("http://127.0.0.1:{p_px}/searchfoo?q=test"))
            .bearer_auth("secret-sx-key")
            .send()
            .await
            .unwrap();
        assert_eq!(r_suffix.status(), StatusCode::FORBIDDEN);

        // 3. Unhashed extra query params must NOT be forwarded upstream; JSON gets nosniff.
        let r_json = c
            .get(format!(
                "http://127.0.0.1:{p_px}/search?q=allowlist+test&format=json&evil=skew"
            ))
            .bearer_auth("secret-sx-key")
            .send()
            .await
            .unwrap();
        assert_eq!(r_json.status(), StatusCode::OK);
        assert_eq!(
            r_json
                .headers()
                .get(header::X_CONTENT_TYPE_OPTIONS)
                .and_then(|v| v.to_str().ok()),
            Some("nosniff")
        );
        let seen_pq = lock_unpoisoned(&last_upstream_pq).clone();
        assert!(
            !seen_pq.contains("evil="),
            "unhashed param leaked upstream: {seen_pq}"
        );

        // 4. Non-JSON response must carry nosniff + sandbox CSP.
        let r_html = c
            .get(format!(
                "http://127.0.0.1:{p_px}/search?q=htmltest&format=html"
            ))
            .bearer_auth("secret-sx-key")
            .send()
            .await
            .unwrap();
        assert_eq!(r_html.status(), StatusCode::OK);
        assert_eq!(
            r_html
                .headers()
                .get(header::X_CONTENT_TYPE_OPTIONS)
                .and_then(|v| v.to_str().ok()),
            Some("nosniff")
        );
        assert_eq!(
            r_html
                .headers()
                .get(header::CONTENT_SECURITY_POLICY)
                .and_then(|v| v.to_str().ok()),
            Some("default-src 'none'; sandbox")
        );

        // 5. Oversized upstream response (> 2 MiB) must be rejected/capped.
        let r_big = c
            .get(format!(
                "http://127.0.0.1:{p_px}/search?q=oversized&format=json"
            ))
            .bearer_auth("secret-sx-key")
            .send()
            .await
            .unwrap();
        let big_status = r_big.status();
        let big_body = r_big.bytes().await.unwrap();
        assert!(
            big_status == StatusCode::BAD_GATEWAY || big_body.len() <= 2 * 1024 * 1024,
            "oversized body was neither rejected nor capped: status={big_status} len={}",
            big_body.len()
        );
    }

    #[tokio::test]
    async fn test_health_and_private_failures_omit_upstream_error_bodies() {
        let llm_stub = Router::new().route(
            "/v1/chat/completions",
            post(|| async { (StatusCode::INTERNAL_SERVER_ERROR, "sentinel-private-detail") }),
        );
        let sx_stub = Router::new().fallback(get(|| async {
            (StatusCode::INTERNAL_SERVER_ERROR, "sx-sentinel-detail")
        }));
        let l_llm = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_llm = l_llm.local_addr().unwrap().port();
        tokio::spawn(async move {
            axum::serve(l_llm, llm_stub).await.unwrap();
        });
        let l_sx = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_sx = l_sx.local_addr().unwrap().port();
        tokio::spawn(async move {
            axum::serve(l_sx, sx_stub).await.unwrap();
        });

        let llm_url = format!("http://127.0.0.1:{p_llm}");
        let sx_url = format!("http://127.0.0.1:{p_sx}");
        let state = AppState {
            backends: vec![Backend {
                name: "priv-stub".to_string(),
                base_url: format!("{llm_url}/v1"),
                model: "m-priv".to_string(),
                api_key: String::new(),
                timeout_s: 5,
                cooldown_s: 10.0,
                circuit_open_threshold: 3,
                max_retries: 0,
                semaphore: Some(Arc::new(Semaphore::new(2))),
                health: Arc::new(Mutex::new(BackendHealth::default())),
            }],
            client: reqwest::Client::new(),
            activity: ActivityTracker::new(),
            cookies_dir: String::new(),
            searxng_url: sx_url.clone(),
            searxng_sem: Arc::new(Semaphore::new(4)),
            searxng_stats: Arc::new(Mutex::new(SearxngStats::default())),
            searxng_cache: Arc::new(Mutex::new(HashMap::new())),
            router_api_key: Arc::new(RwLock::new("secret-rt23".to_string())),
            allow_unauth: false,
        };
        let l_rt = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_rt = l_rt.local_addr().unwrap().port();
        let rt_app = router_app(state.clone());
        tokio::spawn(async move {
            axum::serve(l_rt, rt_app).await.unwrap();
        });
        let l_px = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_px = l_px.local_addr().unwrap().port();
        let px_app = searxng_app(state);
        tokio::spawn(async move {
            axum::serve(l_px, px_app).await.unwrap();
        });

        let c = reqwest::Client::new();
        // Trigger private LLM failure returning 500 "sentinel-private-detail".
        let r_priv = c
            .post(format!("http://127.0.0.1:{p_rt}/v1/chat/completions"))
            .bearer_auth("secret-rt23")
            .header("X-Router-Private", "1")
            .json(&json!({
                "model": "auto",
                "messages": [{"role": "user", "content": "private ping"}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(r_priv.status(), StatusCode::SERVICE_UNAVAILABLE);

        // Trip SearXNG circuit breaker with 5 failing requests, then hit circuit-open response.
        for _ in 0..5 {
            let _ = c
                .get(format!(
                    "http://127.0.0.1:{p_px}/search?q=failtest&format=json"
                ))
                .bearer_auth("secret-rt23")
                .send()
                .await
                .unwrap();
        }
        let r_open = c
            .get(format!(
                "http://127.0.0.1:{p_px}/search?q=failopen&format=json"
            ))
            .bearer_auth("secret-rt23")
            .send()
            .await
            .unwrap();
        assert_eq!(r_open.status(), StatusCode::SERVICE_UNAVAILABLE);
        let open_body = r_open.text().await.unwrap();
        assert!(
            !open_body.contains("sx-sentinel-detail"),
            "circuit-open leaked detail: {open_body}"
        );
        assert!(
            !open_body.contains("last_error"),
            "circuit-open leaked last_error: {open_body}"
        );
        assert!(
            !open_body.contains(&sx_url),
            "circuit-open leaked upstream url: {open_body}"
        );

        // Unauthenticated /health must omit last_error, upstream_url, and raw upstream details.
        let health_body = c
            .get(format!("http://127.0.0.1:{p_rt}/health"))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(
            !health_body.contains("sentinel-private-detail"),
            "/health leaked private detail: {health_body}"
        );
        assert!(
            !health_body.contains("sx-sentinel-detail"),
            "/health leaked sx detail: {health_body}"
        );
        assert!(
            !health_body.contains("last_error"),
            "/health exposed last_error: {health_body}"
        );
        assert!(
            !health_body.contains("upstream_url"),
            "/health exposed upstream_url: {health_body}"
        );
        assert!(
            !health_body.contains(&sx_url),
            "/health leaked searxng url: {health_body}"
        );
        assert!(
            !health_body.contains(&llm_url),
            "/health leaked llm url: {health_body}"
        );

        // Authenticated /activity must also omit sentinel-private-detail and internal upstream_url.
        let activity_body = c
            .get(format!("http://127.0.0.1:{p_rt}/activity"))
            .bearer_auth("secret-rt23")
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(
            !activity_body.contains("sentinel-private-detail"),
            "/activity leaked private detail: {activity_body}"
        );
        assert!(
            !activity_body.contains("sx-sentinel-detail"),
            "/activity leaked sx detail: {activity_body}"
        );
        assert!(
            !activity_body.contains("upstream_url"),
            "/activity exposed upstream_url: {activity_body}"
        );
        assert!(
            !activity_body.contains(&sx_url),
            "/activity leaked searxng url: {activity_body}"
        );
        assert!(
            !activity_body.contains(&llm_url),
            "/activity leaked llm url: {activity_body}"
        );
    }

    #[tokio::test]
    async fn test_non_stream_llm_caps_response_bytes() {
        let llm_stub = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                let pad = "a".repeat(4 * 1024 * 1024 + 65_536);
                (
                    StatusCode::OK,
                    [(header::CONTENT_TYPE, "application/json")],
                    format!(r#"{{"choices":[{{"message":{{"content":"{pad}"}}}}]}}"#),
                )
            }),
        );
        let l_llm = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_llm = l_llm.local_addr().unwrap().port();
        tokio::spawn(async move {
            axum::serve(l_llm, llm_stub).await.unwrap();
        });

        let state = AppState {
            backends: vec![Backend {
                name: "big-stub".to_string(),
                base_url: format!("http://127.0.0.1:{p_llm}/v1"),
                model: "m-big".to_string(),
                api_key: String::new(),
                timeout_s: 10,
                cooldown_s: 10.0,
                circuit_open_threshold: 3,
                max_retries: 0,
                semaphore: Some(Arc::new(Semaphore::new(2))),
                health: Arc::new(Mutex::new(BackendHealth::default())),
            }],
            client: reqwest::Client::new(),
            activity: ActivityTracker::new(),
            cookies_dir: String::new(),
            searxng_url: "http://127.0.0.1:1".to_string(),
            searxng_sem: Arc::new(Semaphore::new(4)),
            searxng_stats: Arc::new(Mutex::new(SearxngStats::default())),
            searxng_cache: Arc::new(Mutex::new(HashMap::new())),
            router_api_key: Arc::new(RwLock::new("secret-rt35".to_string())),
            allow_unauth: false,
        };
        let l_rt = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_rt = l_rt.local_addr().unwrap().port();
        let rt_app = router_app(state);
        tokio::spawn(async move {
            axum::serve(l_rt, rt_app).await.unwrap();
        });

        let resp = reqwest::Client::new()
            .post(format!("http://127.0.0.1:{p_rt}/v1/chat/completions"))
            .bearer_auth("secret-rt35")
            .json(&json!({
                "model": "auto",
                "stream": false,
                "messages": [{"role": "user", "content": "huge reply"}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    }

    #[test]
    fn test_load_backends_default_primary_is_loopback_and_env_overrides() {
        let defaults = load_backends_with(|_| None);
        assert_eq!(defaults.len(), 1);
        assert_eq!(defaults[0].base_url, "http://127.0.0.1:11435/v1");

        let custom = load_backends_with(|k| {
            (k == "PRIMARY_API_BASE").then(|| "http://198.51.100.55:11435/v1/".to_string())
        });
        assert_eq!(custom.len(), 1);
        assert_eq!(custom[0].base_url, "http://198.51.100.55:11435/v1");
    }

    #[test]
    fn test_load_backends_fast_and_local_llm_api_key_file_precedence() {
        let tmp = env::temp_dir().join(format!("ldr_router_rt34_keys_{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp);
        let fast_file = tmp.join("fast_api_key");
        let lowpower_file = tmp.join("lowpower_api_key");
        let local_file = tmp.join("local_llm_api_key");
        fs::write(&fast_file, "  fast-file-secret \n").unwrap();
        fs::write(&lowpower_file, "lp-file-secret\n").unwrap();
        fs::write(&local_file, "shared-local-secret\n").unwrap();

        // 1. Unset keys stay empty (backward-compatible).
        let unconfigured = load_backends_with(|k| match k {
            "FAST_API_BASE" => Some("http://127.0.0.1:11437/v1".to_string()),
            _ => None,
        });
        assert_eq!(unconfigured.len(), 2);
        assert!(unconfigured[0].api_key.is_empty());
        assert!(unconfigured[1].api_key.is_empty());

        // 2. FAST_API_KEY_FILE and LOWPOWER_API_KEY_FILE populate trimmed keys.
        let from_files = load_backends_with(|k| match k {
            "FAST_API_BASE" => Some("http://127.0.0.1:11437/v1".to_string()),
            "FAST_API_KEY_FILE" => Some(fast_file.to_string_lossy().to_string()),
            "LOWPOWER_API_BASE" => Some("http://127.0.0.1:11436/v1".to_string()),
            "LOWPOWER_API_KEY_FILE" => Some(lowpower_file.to_string_lossy().to_string()),
            _ => None,
        });
        assert_eq!(from_files.len(), 3);
        assert_eq!(from_files[1].name, "mainpc-2060-qwen35");
        assert_eq!(from_files[1].api_key, "fast-file-secret");
        assert_eq!(from_files[2].name, "homeserver-cpu-lowpower");
        assert_eq!(from_files[2].api_key, "lp-file-secret");

        // 3. Explicit FAST_API_KEY overrides FAST_API_KEY_FILE and LOCAL_LLM_API_KEY_FILE.
        let env_override = load_backends_with(|k| match k {
            "FAST_API_BASE" => Some("http://127.0.0.1:11437/v1".to_string()),
            "FAST_API_KEY" => Some("  fast-env-override  ".to_string()),
            "FAST_API_KEY_FILE" => Some(fast_file.to_string_lossy().to_string()),
            "LOCAL_LLM_API_KEY_FILE" => Some(local_file.to_string_lossy().to_string()),
            "FALLBACK_API_BASE" => Some("https://api.example.org/v1".to_string()),
            "FALLBACK_API_KEY_FILE" => {
                Some(tmp.join("nonexistent_fb_key").to_string_lossy().to_string())
            }
            _ => None,
        });
        // PRIMARY gets shared local fallback, FAST gets explicit override, cloud-fallback stays disabled.
        assert_eq!(env_override.len(), 2);
        assert_eq!(env_override[0].name, "mainpc-mistral5");
        assert_eq!(env_override[0].api_key, "shared-local-secret");
        assert_eq!(env_override[1].name, "mainpc-2060-qwen35");
        assert_eq!(env_override[1].api_key, "fast-env-override");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn test_outbound_llm_bearer_auth_sent_when_configured_and_omitted_when_unset() {
        let tmp = env::temp_dir().join(format!("ldr_router_rt34_outbound_{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp);
        let fast_file = tmp.join("fast_api_key");
        fs::write(&fast_file, "llama-rt34-token-xyz\n").unwrap();

        let probe_auths: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));
        let chat_auths: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));

        let pa = probe_auths.clone();
        let ca = chat_auths.clone();
        let upstream = Router::new()
            .route(
                "/v1/models",
                get(move |headers: HeaderMap| {
                    let pa = pa.clone();
                    async move {
                        let auth = headers
                            .get(header::AUTHORIZATION)
                            .and_then(|v| v.to_str().ok())
                            .map(String::from);
                        pa.lock().unwrap().push(auth);
                        (StatusCode::OK, Json(json!({"data": []})))
                    }
                }),
            )
            .route(
                "/v1/chat/completions",
                post(move |headers: HeaderMap| {
                    let ca = ca.clone();
                    async move {
                        let auth = headers
                            .get(header::AUTHORIZATION)
                            .and_then(|v| v.to_str().ok())
                            .map(String::from);
                        ca.lock().unwrap().push(auth);
                        (
                            StatusCode::OK,
                            [(header::CONTENT_TYPE, "application/json")],
                            r#"{"choices":[{"message":{"content":"ok"}}]}"#,
                        )
                    }
                }),
            );
        let l_up = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_up = l_up.local_addr().unwrap().port();
        tokio::spawn(async move {
            axum::serve(l_up, upstream).await.unwrap();
        });

        let up_base = format!("http://127.0.0.1:{p_up}/v1");

        // Case A: Configured via FAST_API_KEY_FILE -> Authorization: Bearer sent on probe & chat.
        let backends_auth = load_backends_with(|k| match k {
            "PRIMARY_API_BASE" => Some(String::new()),
            "FAST_API_BASE" => Some(up_base.clone()),
            "FAST_API_KEY_FILE" => Some(fast_file.to_string_lossy().to_string()),
            _ => None,
        });
        assert_eq!(backends_auth.len(), 1);
        let state_auth = AppState {
            backends: backends_auth,
            client: reqwest::Client::new(),
            activity: ActivityTracker::new(),
            cookies_dir: String::new(),
            searxng_url: "http://127.0.0.1:1".to_string(),
            searxng_sem: Arc::new(Semaphore::new(4)),
            searxng_stats: Arc::new(Mutex::new(SearxngStats::default())),
            searxng_cache: Arc::new(Mutex::new(HashMap::new())),
            router_api_key: Arc::new(RwLock::new("rt-client-key".to_string())),
            allow_unauth: false,
        };
        let l_rt1 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_rt1 = l_rt1.local_addr().unwrap().port();
        tokio::spawn(async move {
            axum::serve(l_rt1, router_app(state_auth)).await.unwrap();
        });

        let resp1 = reqwest::Client::new()
            .post(format!("http://127.0.0.1:{p_rt1}/v1/chat/completions"))
            .bearer_auth("rt-client-key")
            .json(&json!({
                "model": "qwen3.5-4b-drafter",
                "stream": false,
                "messages": [{"role": "user", "content": "ping"}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp1.status(), StatusCode::OK);
        assert_eq!(
            probe_auths.lock().unwrap().as_slice(),
            &[Some("Bearer llama-rt34-token-xyz".to_string())],
            "local probe must send Authorization: Bearer when FAST_API_KEY_FILE is configured"
        );
        assert_eq!(
            chat_auths.lock().unwrap().as_slice(),
            &[Some("Bearer llama-rt34-token-xyz".to_string())],
            "outbound chat request must send Authorization: Bearer when configured"
        );

        // Case B: Unconfigured -> Authorization header omitted cleanly on probe & chat.
        probe_auths.lock().unwrap().clear();
        chat_auths.lock().unwrap().clear();
        let backends_noauth = load_backends_with(|k| match k {
            "PRIMARY_API_BASE" => Some(String::new()),
            "FAST_API_BASE" => Some(up_base.clone()),
            _ => None,
        });
        assert_eq!(backends_noauth.len(), 1);
        let state_noauth = AppState {
            backends: backends_noauth,
            client: reqwest::Client::new(),
            activity: ActivityTracker::new(),
            cookies_dir: String::new(),
            searxng_url: "http://127.0.0.1:1".to_string(),
            searxng_sem: Arc::new(Semaphore::new(4)),
            searxng_stats: Arc::new(Mutex::new(SearxngStats::default())),
            searxng_cache: Arc::new(Mutex::new(HashMap::new())),
            router_api_key: Arc::new(RwLock::new("rt-client-key".to_string())),
            allow_unauth: false,
        };
        let l_rt2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_rt2 = l_rt2.local_addr().unwrap().port();
        tokio::spawn(async move {
            axum::serve(l_rt2, router_app(state_noauth)).await.unwrap();
        });

        let resp2 = reqwest::Client::new()
            .post(format!("http://127.0.0.1:{p_rt2}/v1/chat/completions"))
            .bearer_auth("rt-client-key")
            .json(&json!({
                "model": "qwen3.5-4b-drafter",
                "stream": false,
                "messages": [{"role": "user", "content": "ping"}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp2.status(), StatusCode::OK);
        assert_eq!(
            probe_auths.lock().unwrap().as_slice(),
            &[None],
            "local probe must omit Authorization header when unconfigured"
        );
        assert_eq!(
            chat_auths.lock().unwrap().as_slice(),
            &[None],
            "outbound chat request must omit Authorization header when unconfigured"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    mod remediation;
}
