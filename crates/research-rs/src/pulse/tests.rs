use super::*;
use std::sync::{Arc, Mutex};
use std::time::Instant;

fn temp_path(tag: &str) -> std::path::PathBuf {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "research-rs-pulse-{tag}-{}-{nonce}",
        std::process::id()
    ))
}

struct MockServer {
    url: String,
    requests: Arc<Mutex<Vec<String>>>,
    handle: std::thread::JoinHandle<()>,
}

impl MockServer {
    fn spawn(responses: Vec<(u16, String)>) -> Self {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let req_clone = Arc::clone(&requests);
        let handle = std::thread::spawn(move || {
            for (status, body) in responses {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut buf = [0u8; 4096];
                let n = std::io::Read::read(&mut stream, &mut buf).unwrap_or(0);
                req_clone
                    .lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&buf[..n]).to_string());
                let reason = match status {
                    200 => "OK",
                    304 => "Not Modified",
                    302 => "Found",
                    _ => "Error",
                };
                let response = if status == 304 || status == 302 {
                    format!(
                        "HTTP/1.1 {status} {reason}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    )
                } else {
                    format!(
                        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/xml\r\nETag: \"test-etag\"\r\nLast-Modified: Mon, 22 Dec 2025 12:00:00 GMT\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    )
                };
                let _ = std::io::Write::write_all(&mut stream, response.as_bytes());
            }
        });
        Self {
            url: format!("http://{addr}/feed.xml"),
            requests,
            handle,
        }
    }
}

#[test]
fn test_repo_feeds_toml_has_many_unique_public_https_feeds() {
    let cfg = parse_feeds_toml(include_str!("../../feeds.toml")).unwrap();
    assert!(
        cfg.len() >= 50,
        "expected at least 50 curated feeds, got {}",
        cfg.len()
    );
    let mut seen = HashSet::new();
    for feed in &cfg {
        assert!(seen.insert(feed.url.clone()), "duplicate feed {}", feed.url);
        let url = url::Url::parse(&feed.url).unwrap();
        assert_eq!(url.scheme(), "https");
        let host = url.host_str().unwrap_or_default().to_ascii_lowercase();
        assert!(!host.is_empty());
        assert!(!host.ends_with(".local") && host != "localhost");
        if let Ok(ip) = host.parse::<std::net::IpAddr>() {
            assert!(is_public_unicast_ip(ip));
        }
    }
}

#[tokio::test]
async fn test_ssrf_validator_rejects_private_and_non_http() {
    assert!(!is_safe_feed_url("http://127.0.0.1/feed.xml").await);
    assert!(!is_safe_feed_url("http://10.0.0.5/feed.xml").await);
    assert!(!is_safe_feed_url("http://192.168.1.10/feed.xml").await);
    assert!(!is_safe_feed_url("http://169.254.169.254/latest/meta-data").await);
    assert!(!is_safe_feed_url("http://[::1]/feed.xml").await);
    assert!(!is_safe_feed_url("http://localhost/feed.xml").await);
    assert!(!is_safe_feed_url("file:///etc/passwd").await);
    assert!(!is_safe_feed_url("ftp://example.com/feed.xml").await);
    assert!(is_safe_feed_url("https://93.184.216.34/feed.xml").await);
    assert!(is_safe_feed_url("https://example.com/feed.xml").await);
}

#[test]
fn test_parse_feed_entries_rss_and_atom() {
    let rss = r#"<?xml version="1.0"?>
<rss version="2.0"><channel><title>Rust Blog</title>
<item><title>Rust 1.90 &amp; Beyond</title><link>https://blog.rust-lang.org/1.90</link>
<guid>rust-190</guid><pubDate>Mon, 01 Dec 2025 12:00:00 GMT</pubDate>
<description><![CDATA[<p>First <b>release</b> notes.</p>]]></description></item>
</channel></rss>"#;
    let entries = parse_feed_xml(rss, "Fallback Feed");
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].title, "Rust 1.90 & Beyond");
    assert_eq!(entries[0].url, "https://blog.rust-lang.org/1.90");
    assert!(entries[0].summary.contains("First release notes."));

    let atom = r#"<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"><title>LWN</title>
<entry><title type="html">Kernel 6.18</title>
<link rel="alternate" href="https://lwn.net/Articles/1000000/"/>
<id>tag:lwn.net,2025:1000000</id>
<published>2025-12-20T08:00:00Z</published>
<summary>Kernel development summary</summary></entry>
</feed>"#;
    let entries = parse_feed_xml(atom, "Fallback");
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].title, "Kernel 6.18");
    assert_eq!(entries[0].url, "https://lwn.net/Articles/1000000/");
    assert!(entries[0].summary.contains("Kernel development summary"));
}

#[test]
fn test_parse_feeds_toml() {
    let cfg = parse_feeds_toml(
        r#"
[[feeds]]
name = "Rust Blog"
url = "https://blog.rust-lang.org/feed.xml"
category = "systems"

[[feeds]]
url = "https://lwn.net/headlines/rss"
"#,
    )
    .unwrap();
    assert_eq!(cfg.len(), 2);
    assert_eq!(cfg[0].name.as_deref(), Some("Rust Blog"));
    assert_eq!(cfg[1].url, "https://lwn.net/headlines/rss");
}

#[tokio::test]
async fn test_poll_conditional_http_and_search_fts5_with_recency() {
    let db_path = temp_path("db");
    let _ = std::fs::remove_file(&db_path);
    let rss = r#"<?xml version="1.0"?>
<rss version="2.0"><channel><title>Kernel Planet</title>
<item><title>WireGuard MTU cleanups</title><link>https://example.org/wireguard-mtu</link>
<guid>wg-1</guid><pubDate>Mon, 22 Dec 2025 12:00:00 GMT</pubDate>
<description>Recent WireGuard MTU notes</description></item>
<item><title>WireGuard legacy report</title><link>https://example.org/legacy</link>
<guid>wg-old</guid><pubDate>Mon, 01 Jan 2024 12:00:00 GMT</pubDate>
<description>Old WireGuard notes</description></item>
</channel></rss>"#;
    let server = MockServer::spawn(vec![
        (200, rss.to_string()),
        (
            200,
            r#"<rss version="2.0"><channel><title>Kernel Planet</title>
<item><title>WireGuard newer item</title><link>https://example.org/wg-new</link>
<guid>wg-2</guid><pubDate>Mon, 23 Dec 2025 12:00:00 GMT</pubDate>
<description>Newest WireGuard notes</description></item>
</channel></rss>"#
                .to_string(),
        ),
        (304, String::new()),
    ]);
    let feeds = vec![FeedConfig {
        name: Some("Kernel Planet".to_string()),
        url: server.url.clone(),
        category: None,
    }];
    let now = 1_766_500_000;
    let first = poll_feeds_to_db(&db_path, &feeds, now, true).await.unwrap();
    assert_eq!(first.fetched, 1);
    assert_eq!(first.new_entries, 2);
    let second = poll_feeds_to_db(&db_path, &feeds, now + 3600, true)
        .await
        .unwrap();
    assert_eq!(second.new_entries, 1);
    let third = poll_feeds_to_db(&db_path, &feeds, now + 7200, true)
        .await
        .unwrap();
    assert_eq!(third.not_modified, 1);
    assert_eq!(third.new_entries, 0);
    let reqs = server.requests.lock().unwrap().clone();
    assert_eq!(reqs.len(), 3);
    assert!(reqs[0].contains("GET /feed.xml"));
    assert!(
        reqs[1]
            .to_ascii_lowercase()
            .contains("if-none-match: \"test-etag\"")
    );

    let results = search_pulse(&db_path, "WireGuard MTU", 5, 1_766_500_100);
    assert!(!results.is_empty());
    assert_eq!(results[0].provider.as_deref(), Some("pulse"));
    assert!(results[0].title.contains("WireGuard"));
    let wg_index = results
        .iter()
        .position(|r| r.canonical_url == "https://example.org/wireguard-mtu");
    let old_index = results
        .iter()
        .position(|r| r.canonical_url == "https://example.org/legacy");
    let (Some(new_i), Some(old_i)) = (wg_index, old_index) else {
        panic!(
            "expected both recent and legacy WireGuard entries in results: {:?}",
            results.iter().map(|r| &r.canonical_url).collect::<Vec<_>>()
        );
    };
    assert!(new_i < old_i, "recent entry should outrank 2024 entry");

    let hot = search_pulse(&db_path, "WireGuard", 5, 1_766_500_100);
    assert!(!hot.is_empty());

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&db_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }
    let _ = server.handle.join();
    let _ = std::fs::remove_file(&db_path);
    let _ = std::fs::remove_file(db_path.with_extension("db-wal"));
    let _ = std::fs::remove_file(db_path.with_extension("db-shm"));
}

#[tokio::test]
async fn test_poll_rejects_redirect_to_metadata_endpoint() {
    let db_path = temp_path("redirect-db");
    let _ = std::fs::remove_file(&db_path);
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = std::thread::spawn(move || {
        let Ok((mut stream, _)) = listener.accept() else {
            return;
        };
        let mut buf = [0u8; 4096];
        let _ = std::io::Read::read(&mut stream, &mut buf);
        let response = "HTTP/1.1 302 Found\r\nLocation: http://169.254.169.254/latest/meta-data\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        let _ = std::io::Write::write_all(&mut stream, response.as_bytes());
    });
    let feeds = vec![FeedConfig {
        name: None,
        url: format!("http://{addr}/redirect"),
        category: None,
    }];
    let summary = poll_feeds_to_db(&db_path, &feeds, 1_766_500_000, true)
        .await
        .unwrap();
    assert_eq!(summary.fetched, 0);
    assert_eq!(summary.errors, 1);
    let _ = handle.join();
    let _ = std::fs::remove_file(&db_path);
}

#[test]
#[ignore = "wall-clock latency microbenchmark"]
fn bench_pulse_hot_query_under_5ms() {
    let db_path = temp_path("bench-db");
    let _ = std::fs::remove_file(&db_path);
    let conn = init_db(&db_path).unwrap();
    conn.execute(
        "INSERT INTO feeds(url, title) VALUES('https://example.org/rss', 'Bench Feed')",
        [],
    )
    .unwrap();
    let feed_id: i64 = conn
        .query_row("SELECT id FROM feeds LIMIT 1", [], |r| r.get(0))
        .unwrap();
    conn.execute(
        "INSERT INTO entries(feed_id, entry_key, url, title, summary, feed_title, published_at, fetched_at)
         VALUES(?1, 'k1', 'https://example.org/wg', 'WireGuard MTU bench', 'WireGuard benchmark note', 'Bench Feed', 1766500000, 1766500000)",
        params![feed_id],
    )
    .unwrap();
    drop(conn);
    let _warm = search_pulse(&db_path, "WireGuard", 5, 1_766_500_100);
    let start = Instant::now();
    let hot = search_pulse(&db_path, "WireGuard", 5, 1_766_500_100);
    let elapsed = start.elapsed();
    assert!(!hot.is_empty());
    assert!(elapsed.as_millis() < 5, "pulse query took {elapsed:?}");
    let _ = std::fs::remove_file(&db_path);
    let _ = std::fs::remove_file(db_path.with_extension("db-wal"));
    let _ = std::fs::remove_file(db_path.with_extension("db-shm"));
}

#[test]
fn test_p0_1_parse_date_utf8_multibyte_and_overflow_no_panic() {
    // Regression: mid-character UTF-8 slice panic at byte index 19.
    assert_eq!(parse_date_to_epoch("2025-01-02T03:04:0é"), None);
    // Regression: unbounded year overflow in days_from_civil * 86_400.
    assert_eq!(
        parse_date_to_epoch("Mon, 01 Jan 9999999999999 00:00:00 GMT"),
        None
    );

    // Multi-byte UTF-8 fuzz corpus across ISO-8601 & RFC-2822 positions + boundary years/times.
    let adversarial = [
        "2025-01-02T03:04:é0Z",
        "2025-01-02T03:04:0é+02:00",
        "2025-01-02T03:04:00é02:00",
        "2025-01-02T03:04:中Z",
        "2025-01-02T03:04:🚀",
        "2025-01-02T03:é:00Z",
        "2025-01-02Té:04:00Z",
        "2025-01-éT03:04:00Z",
        "2025-é-02T03:04:00Z",
        "202é-01-02T03:04:00Z",
        "9999999999999-01-01T00:00:00Z",
        "0000-01-01T00:00:00Z",
        "1899-12-31T23:59:59Z",
        "2025-01-02T25:00:00Z",
        "2025-01-02T03:60:00Z",
        "2025-01-02T03:04:61Z",
        "2025-01-02T+1:+2:+3Z",
        "Mon, 01 Jan -9999999999 00:00:00 GMT",
        "Mon, 01 Jan 10000 00:00:00 GMT",
        "Mon, 01 Jan 1899 00:00:00 GMT",
        "Mon, 32 Jan 2025 00:00:00 GMT",
        "Mon, 01 Jan 2025 25:00:00 GMT",
        "Mon, 01 Jan 2025 00:60:00 GMT",
        "Mon, 01 Jan 2025 00:00:61 GMT",
        "Mon, 01 Jan 2025 00:00:00 +éééé",
        "éééé-éé-ééTéé:éé:ééZ",
    ];
    for sample in adversarial {
        assert_eq!(
            parse_date_to_epoch(sample),
            None,
            "expected None for adversarial date {sample:?}"
        );
    }

    // Valid dates still parse accurately.
    let utc = parse_date_to_epoch("2025-12-20T08:00:00Z").unwrap();
    let offset = parse_date_to_epoch("2025-12-20T10:00:00+02:00").unwrap();
    assert_eq!(utc, offset);
    assert!(parse_date_to_epoch("Mon, 01 Dec 2025 12:00:00 GMT").is_some());
}

#[tokio::test]
async fn test_p1_4_chunked_body_exceeding_cap_aborts_early() {
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let db_path = temp_path("chunked-cap-db");
    let _ = std::fs::remove_file(&db_path);
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let bytes_sent = Arc::new(AtomicUsize::new(0));
    let bytes_sent_srv = Arc::clone(&bytes_sent);

    let handle = std::thread::spawn(move || {
        let Ok((mut stream, _)) = listener.accept() else {
            return;
        };
        let mut buf = [0u8; 4096];
        let _ = std::io::Read::read(&mut stream, &mut buf);
        let headers = "HTTP/1.1 200 OK\r\nContent-Type: application/xml\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
        if stream.write_all(headers.as_bytes()).is_err() {
            return;
        }
        // Attempt to stream 24 MiB in 64 KiB chunks; streaming cap (4 MiB) must abort early.
        let chunk_payload = vec![b'a'; 64 * 1024];
        let chunk_hdr = format!("{:x}\r\n", chunk_payload.len());
        for _ in 0..384 {
            if stream.write_all(chunk_hdr.as_bytes()).is_err()
                || stream.write_all(&chunk_payload).is_err()
                || stream.write_all(b"\r\n").is_err()
            {
                break;
            }
            bytes_sent_srv.fetch_add(chunk_payload.len(), Ordering::SeqCst);
        }
        let _ = stream.write_all(b"0\r\n\r\n");
    });

    let feeds = vec![FeedConfig {
        name: Some("Oversized Chunked".to_string()),
        url: format!("http://{addr}/huge.xml"),
        category: None,
    }];
    let summary = poll_feeds_to_db(&db_path, &feeds, 1_766_500_000, true)
        .await
        .unwrap();
    let _ = handle.join();
    assert_eq!(summary.fetched, 0);
    assert_eq!(summary.errors, 1);
    let sent = bytes_sent.load(Ordering::SeqCst);
    assert!(
        sent < 16 * 1024 * 1024,
        "expected streaming reader to abort well before full 24 MiB stream, server sent {sent} bytes"
    );
    let _ = std::fs::remove_file(&db_path);
    let _ = std::fs::remove_file(db_path.with_extension("db-wal"));
    let _ = std::fs::remove_file(db_path.with_extension("db-shm"));
}

#[test]
fn test_p1_4_xml_depth_entries_and_capture_caps() {
    // 1. 10k nested tags inside <description> must be rejected cleanly by MAX_XML_DEPTH.
    let mut deep = String::from(
        r#"<?xml version="1.0"?><rss version="2.0"><channel><item><title>Deep</title><link>https://example.org/deep</link><description>"#,
    );
    for _ in 0..10_000 {
        deep.push_str("<a>");
    }
    deep.push_str("payload");
    for _ in 0..10_000 {
        deep.push_str("</a>");
    }
    deep.push_str("</description></item></channel></rss>");
    let start = Instant::now();
    let deep_entries = parse_feed_xml(&deep, "Fallback");
    assert!(
        deep_entries.is_empty(),
        "10k nested tags must be rejected by MAX_XML_DEPTH, got {} entries",
        deep_entries.len()
    );
    assert!(
        start.elapsed() < Duration::from_secs(1),
        "depth-capped XML parse should abort immediately"
    );

    // 2. Entry count capped at MAX_ENTRIES_PER_FEED (200).
    let mut many = String::from(r#"<?xml version="1.0"?><rss version="2.0"><channel>"#);
    for i in 0..250 {
        many.push_str(&format!(
            "<item><title>Item {i}</title><link>https://example.org/item/{i}</link><guid>g-{i}</guid></item>"
        ));
    }
    many.push_str("</channel></rss>");
    let many_entries = parse_feed_xml(&many, "Fallback");
    assert_eq!(many_entries.len(), 200);

    // 3. Large capture with many sibling tags stays O(N) and respects MAX_CAPTURE_BYTES.
    let mut wide = String::from(
        r#"<?xml version="1.0"?><rss version="2.0"><channel><item><title>Wide</title><link>https://example.org/wide</link><description>"#,
    );
    for _ in 0..1000 {
        wide.push_str("<b>0123456789abcdef0123456789abcdef</b>");
    }
    wide.push_str("TAIL_MARKER_BEYOND_16K</description></item></channel></rss>");
    let wide_entries = parse_feed_xml(&wide, "Fallback");
    assert_eq!(wide_entries.len(), 1);
    assert!(
        !wide_entries[0].summary.contains("TAIL_MARKER_BEYOND_16K"),
        "capture buffer must stop accumulating past MAX_CAPTURE_BYTES"
    );
}

#[test]
fn test_p1_4_rejects_non_http_link_schemes() {
    let xml = r#"<?xml version="1.0"?>
<rss version="2.0"><channel>
<item><title>JS</title><link>javascript:alert(1)</link><guid>js-1</guid></item>
<item><title>Data</title><link>data:text/html,hi</link><guid>data-1</guid></item>
<item><title>File</title><link>file:///etc/passwd</link><guid>file-1</guid></item>
<item><title>NoHost</title><link>http:///only-path</link><guid>nohost-1</guid></item>
<item><title>EmptyHost</title><link>https://</link><guid>emptyhost-1</guid></item>
<item><title>Valid</title><link>https://example.org/safe</link><guid>ok-1</guid></item>
</channel></rss>"#;
    let entries = parse_feed_xml(xml, "Fallback");
    assert_eq!(
        entries.len(),
        1,
        "only valid https link must pass: {entries:?}"
    );
    assert_eq!(entries[0].url, "https://example.org/safe");

    let atom = r#"<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom">
<entry><title>Bad Atom</title><link rel="alternate" href="javascript:alert(2)"/><id>bad-atom</id></entry>
<entry><title>Good Atom</title><link rel="alternate" href="http://example.org/atom-ok"/><id>good-atom</id></entry>
</feed>"#;
    let atom_entries = parse_feed_xml(atom, "Fallback");
    assert_eq!(
        atom_entries.len(),
        1,
        "only valid http Atom link must pass: {atom_entries:?}"
    );
    assert_eq!(atom_entries[0].url, "http://example.org/atom-ok");
}

#[tokio::test]
async fn test_p2_4_malformed_xml_preserves_old_etag_and_counts_error() {
    use std::io::Write;

    let db_path = temp_path("malformed-etag-db");
    let _ = std::fs::remove_file(&db_path);
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let requests = Arc::new(Mutex::new(Vec::new()));
    let req_clone = Arc::clone(&requests);

    let handle = std::thread::spawn(move || {
        let responses = [
            (
                200,
                "\"good-etag-v1\"",
                r#"<rss version="2.0"><channel><item><title>Valid One</title><link>https://example.org/v1</link><guid>v1</guid></item></channel></rss>"#,
            ),
            (
                200,
                "\"bad-etag-v2\"",
                "<rss><channel><item><title>Malformed</wrong></rss>",
            ),
            (304, "\"good-etag-v1\"", ""),
        ];
        for (status, etag, body) in responses {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let mut buf = [0u8; 4096];
            let n = std::io::Read::read(&mut stream, &mut buf).unwrap_or(0);
            req_clone
                .lock()
                .unwrap()
                .push(String::from_utf8_lossy(&buf[..n]).to_string());
            let resp = if status == 304 {
                "HTTP/1.1 304 Not Modified\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    .to_string()
            } else {
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/xml\r\nETag: {etag}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
            };
            let _ = stream.write_all(resp.as_bytes());
        }
    });

    let feeds = vec![FeedConfig {
        name: Some("Malformed Test".to_string()),
        url: format!("http://{addr}/feed.xml"),
        category: None,
    }];
    let first = poll_feeds_to_db(&db_path, &feeds, 1_766_500_000, true)
        .await
        .unwrap();
    assert_eq!(first.fetched, 1);
    assert_eq!(first.errors, 0);

    let second = poll_feeds_to_db(&db_path, &feeds, 1_766_500_100, true)
        .await
        .unwrap();
    assert_eq!(second.fetched, 0, "malformed XML must not count as fetched");
    assert_eq!(second.errors, 1, "malformed XML must count as error");

    let third = poll_feeds_to_db(&db_path, &feeds, 1_766_500_200, true)
        .await
        .unwrap();
    assert_eq!(third.not_modified, 1);

    let _ = handle.join();
    let reqs = requests.lock().unwrap().clone();
    assert_eq!(reqs.len(), 3);
    assert!(
        reqs[2]
            .to_ascii_lowercase()
            .contains("if-none-match: \"good-etag-v1\""),
        "third poll must send preserved old etag, got: {}",
        reqs[2]
    );
    let _ = std::fs::remove_file(&db_path);
    let _ = std::fs::remove_file(db_path.with_extension("db-wal"));
    let _ = std::fs::remove_file(db_path.with_extension("db-shm"));
}

#[test]
fn test_p2_4_nested_entry_does_not_close_outer_entry() {
    let atom = r#"<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
<entry>
  <title>Outer Entry</title>
  <id>outer-1</id>
  <content><entry><title>Inner</title></entry></content>
  <link rel="alternate" href="https://example.org/outer"/>
  <summary>Outer summary text</summary>
</entry>
</feed>"#;
    let entries = parse_feed_xml(atom, "Fallback");
    assert_eq!(
        entries.len(),
        1,
        "outer entry must survive nested <entry>: {entries:?}"
    );
    assert_eq!(entries[0].title, "Outer Entry");
    assert_eq!(entries[0].url, "https://example.org/outer");
    assert!(entries[0].summary.contains("Outer summary text"));
}

#[cfg(unix)]
#[tokio::test]
async fn test_p2_4_symlink_db_path_rejected() {
    let target = temp_path("symlink-real-db");
    let link = temp_path("symlink-db");
    let dangling_target = temp_path("symlink-dangling-target");
    let dangling_link = temp_path("symlink-dangling");
    for p in [&target, &link, &dangling_target, &dangling_link] {
        let _ = std::fs::remove_file(p);
    }
    // Create a genuine populated pulse SQLite DB at `target` so SQLite would happily open it if not guarded.
    let conn = init_db(&target).unwrap();
    conn.execute(
        "INSERT INTO feeds(url, title) VALUES('https://example.org/rss', 'Seed')",
        [],
    )
    .unwrap();
    let feed_id: i64 = conn
        .query_row("SELECT id FROM feeds LIMIT 1", [], |r| r.get(0))
        .unwrap();
    conn.execute(
        "INSERT INTO entries(feed_id, entry_key, url, title, summary, feed_title, published_at, fetched_at)
         VALUES(?1, 'k1', 'https://example.org/wg', 'WireGuard secret', 'WireGuard summary', 'Seed', 1766500000, 1766500000)",
        params![feed_id],
    )
    .unwrap();
    drop(conn);

    std::os::unix::fs::symlink(&target, &link).unwrap();
    std::os::unix::fs::symlink(&dangling_target, &dangling_link).unwrap();

    let res = poll_feeds_to_db(&link, &[], 1_766_500_000, true).await;
    assert!(res.is_err(), "symlinked pulse DB must be rejected on write");
    assert!(
        search_pulse(&link, "WireGuard", 5, 1_766_500_000).is_empty(),
        "symlinked pulse DB must be rejected on read"
    );

    let res_dangling = poll_feeds_to_db(&dangling_link, &[], 1_766_500_000, true).await;
    assert!(
        res_dangling.is_err(),
        "dangling symlink pulse DB must be rejected"
    );
    assert!(
        !dangling_target.exists(),
        "must not create target file through dangling symlink"
    );

    for p in [&link, &target, &dangling_link, &dangling_target] {
        let _ = std::fs::remove_file(p);
        let _ = std::fs::remove_file(p.with_extension("db-wal"));
        let _ = std::fs::remove_file(p.with_extension("db-shm"));
    }
}

#[tokio::test]
async fn test_p1_4_dns_rebinding_pinning_and_rejection() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // 1. Mock resolver resolves unresolvable `.invalid` host to local MockServer on call 1,
    // and would rebind to link-local metadata IP on call 2+. Per-hop `resolve_to_addrs` pinning
    // must connect to the validated call-1 address without a second DNS lookup.
    let rss = r#"<rss version="2.0"><channel><item><title>Pinned OK</title><link>https://example.org/pin</link></item></channel></rss>"#;
    let server = MockServer::spawn(vec![(200, rss.to_string())]);
    let parsed_srv = url::Url::parse(&server.url).unwrap();
    let srv_port = parsed_srv.port().unwrap();
    let srv_addr: SocketAddr = format!("127.0.0.1:{srv_port}").parse().unwrap();

    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cb = Arc::clone(&calls);
    let resolver = move |_host: String, _port: u16| {
        let n = calls_cb.fetch_add(1, Ordering::SeqCst);
        let addr = if n == 0 {
            srv_addr
        } else {
            "169.254.169.254:80".parse().unwrap()
        };
        async move { Ok(vec![addr]) }
    };
    let feed = FeedConfig {
        name: Some("Rebind Pin".to_string()),
        url: format!("http://rebind-pin.invalid:{srv_port}/feed.xml"),
        category: None,
    };
    let fetched = fetch_feed_once_with_resolver(&feed, None, None, true, 0, &resolver).await;
    let _ = server.handle.join();
    assert!(
        fetched.error.is_none(),
        "unexpected fetch error: {:?}",
        fetched.error
    );
    assert_eq!(fetched.status, Some(200));
    assert!(fetched.body.as_deref().unwrap_or("").contains("Pinned OK"));
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "must resolve exactly once per hop"
    );

    // 2. DNS rebinding to RFC1918 / metadata address on second poll or redirect hop must be rejected.
    let evil_resolver = |_host: String, _port: u16| async {
        Ok(vec!["169.254.169.254:80".parse::<SocketAddr>().unwrap()])
    };
    let blocked = fetch_feed_once_with_resolver(&feed, None, None, true, 0, &evil_resolver).await;
    assert!(
        blocked.error.is_some(),
        "rebound metadata IP must be blocked"
    );
    assert!(blocked.body.is_none());
}

#[test]
fn test_p1_4_embedded_feeds_toml_fallback_from_tmp() {
    let empty_home = temp_path("empty-home");
    let _ = std::fs::create_dir_all(&empty_home);
    let (src, content) =
        load_feeds_toml_from(None, None, Some(&empty_home), Path::new("/tmp")).unwrap();
    assert_eq!(src, "<embedded feeds.toml>");
    let feeds = parse_feeds_toml(&content).unwrap();
    assert!(
        feeds.len() >= 50,
        "embedded feeds.toml fallback must provide curated feeds from /tmp, got {}",
        feeds.len()
    );
    let _ = std::fs::remove_dir_all(&empty_home);
}

#[tokio::test]
async fn test_p2_4_pulse_poll_exits_nonzero_on_total_failure() {
    let db_path = temp_path("total-fail-db");
    let feeds_path = temp_path("total-fail-feeds");
    let _ = std::fs::remove_file(&db_path);
    // Feed targeting blocked RFC1918 IP guarantees 100% failure (0 fetched, 0 not_modified, 1 error).
    std::fs::write(
        &feeds_path,
        "[[feeds]]\nname = \"Blocked\"\nurl = \"http://10.0.0.5/feed.xml\"\n",
    )
    .unwrap();
    let args = vec![
        "--feeds".to_string(),
        feeds_path.display().to_string(),
        "--db".to_string(),
        db_path.display().to_string(),
        "--json".to_string(),
    ];
    let code = run_pulse_poll(&args, false).await;
    assert_eq!(
        code, 1,
        "pulse poll must exit non-zero when 100% of feeds fail"
    );
    assert_eq!(
        poll_exit_code(
            2,
            &PollSummary {
                fetched: 1,
                not_modified: 0,
                errors: 1,
                new_entries: 1,
            }
        ),
        0,
        "partial success must still exit 0"
    );
    let _ = std::fs::remove_file(&feeds_path);
    let _ = std::fs::remove_file(&db_path);
    let _ = std::fs::remove_file(db_path.with_extension("db-wal"));
    let _ = std::fs::remove_file(db_path.with_extension("db-shm"));
}
