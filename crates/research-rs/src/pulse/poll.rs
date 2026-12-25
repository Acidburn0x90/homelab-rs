use std::collections::HashMap;
use std::future::Future;
use std::net::SocketAddr;
use std::path::Path;

use reqwest::Client;
use rusqlite::params;
use tokio::sync::Semaphore;

use super::config::{default_dns_resolve, resolve_and_validate_feed_url};
use super::db::{init_db, set_db_permissions};
use super::feed::parse_feed_xml_checked;
use super::{
    FeedConfig, FeedFetch, MAX_FEED_BYTES, MAX_POLL_CONCURRENCY, MAX_REDIRECTS, PULSE_TIMEOUT,
    PULSE_USER_AGENT, PollSummary,
};
use crate::http_retry::read_response_capped;

pub(super) async fn fetch_feed_once_with_resolver<F, Fut>(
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
            fetch_feed_once(&feed, etag.as_deref(), lm.as_deref(), allow_loopback, idx).await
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
