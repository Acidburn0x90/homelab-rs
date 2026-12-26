use std::collections::HashSet;
use std::path::Path;

use rusqlite::{Connection, OpenFlags, params};

use super::date::year_from_epoch;
use super::db::reject_symlink_path;
use super::{DB_BUSY_TIMEOUT, MAX_PULSE_SNIPPET_CHARS, RECENCY_HALF_LIFE_DAYS};
use crate::SearchCandidate;
use crate::federated::strip_site_operators;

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
                provider_rank_norm: 0.0,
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
