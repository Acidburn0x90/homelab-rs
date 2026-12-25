use std::path::PathBuf;

use rusqlite::{Connection, OpenFlags};

use super::config::{load_feeds_toml, parse_feeds_toml};
use super::db::{default_db_path, reject_symlink_path};
use super::poll::poll_feeds_to_db;
use super::search::search_pulse;
use super::{DB_BUSY_TIMEOUT, PollSummary};

pub(super) fn poll_exit_code(feeds_total: usize, summary: &PollSummary) -> i32 {
    if feeds_total > 0 && summary.fetched == 0 && summary.not_modified == 0 && summary.errors > 0 {
        1
    } else {
        0
    }
}

pub(super) async fn run_pulse_poll(args: &[String], allow_loopback: bool) -> i32 {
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
                        limit = args[i + 1].parse::<usize>().unwrap_or(10).clamp(1, 50);
                        i += 2;
                    }
                    "--json" => {
                        as_json = true;
                        i += 1;
                    }
                    "-h" | "--help" => {
                        println!(
                            "usage: research-rs pulse query <query...> [--limit N] [--db <path>] [--json]"
                        );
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
