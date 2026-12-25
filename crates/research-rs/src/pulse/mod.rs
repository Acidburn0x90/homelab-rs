#![deny(clippy::string_slice)]

mod cmd;
mod config;
mod date;
mod db;
mod feed;
mod poll;
mod search;

use std::time::Duration;

use serde::Deserialize;

pub(crate) use cmd::cmd_pulse;
pub(crate) use search::search_pulse;

#[cfg(test)]
use self::cmd::{poll_exit_code, run_pulse_poll};
#[cfg(test)]
use self::config::{is_safe_feed_url, load_feeds_toml_from, parse_feeds_toml};
#[cfg(test)]
use self::date::parse_date_to_epoch;
#[cfg(test)]
use self::db::init_db;
#[cfg(test)]
use self::feed::parse_feed_xml;
#[cfg(test)]
use self::poll::{fetch_feed_once_with_resolver, poll_feeds_to_db};
#[cfg(test)]
use homelab_core::is_public_unicast_ip;
#[cfg(test)]
use rusqlite::params;
#[cfg(test)]
use std::collections::HashSet;
#[cfg(test)]
use std::net::SocketAddr;
#[cfg(test)]
use std::path::Path;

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
const EMBEDDED_FEEDS_TOML: &str = include_str!("../../feeds.toml");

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

#[cfg(test)]
mod tests;
