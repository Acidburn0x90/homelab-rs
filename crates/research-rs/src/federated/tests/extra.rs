use super::*;

#[tokio::test]
async fn test_adversarial_partial_provider_failure_timeout_malformed_and_empty() {
    assert!(parse_arxiv_atom("").is_empty());
    assert!(parse_arxiv_atom("<feed><entry><id>unclosed").is_empty());
    assert!(parse_arxiv_atom("<feed><entry><title>No ID</title></entry></feed>").is_empty());
    assert!(parse_arxiv_atom("not xml at all <>&amp;&#999999999;").is_empty());

    let (sx_url, _, sx_h) = spawn_mock_http(
        "200 OK",
        "application/json",
        json!({
            "results": [{
                "url": "https://kernel.org/doc/html/latest/io_uring.html",
                "title": "Linux io_uring WireGuard throughput notes",
                "content": "Kernel io_uring batching and WireGuard performance."
            }]
        })
        .to_string(),
    )
    .await;
    let (oa_url, _, oa_h) =
        spawn_mock_http("200 OK", "application/json", "{truncated-json".to_string()).await;
    let (ax_url, _, ax_h) = spawn_mock_http(
        "500 Internal Server Error",
        "text/plain",
        "upstream unavailable".to_string(),
    )
    .await;
    let (cr_url, _, cr_h) = spawn_delayed_mock_http(
        Duration::from_millis(600),
        "200 OK",
        "application/json",
        r#"{"message":{"items":[]}}"#.to_string(),
    )
    .await;
    let (hn_url, _, hn_h) =
        spawn_mock_http("200 OK", "application/json", r#"{"hits":[]}"#.to_string()).await;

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
        timeout: Duration::from_millis(200),
        early_barrier_raw: EARLY_BARRIER_RAW_CANDIDATES,
        early_barrier_providers: EARLY_BARRIER_PROVIDERS,
        early_barrier_grace: EARLY_BARRIER_GRACE,
    };
    let client = build_http_client();
    let mut global_seen = HashSet::new();
    let queries = vec![
        "Survey how Rust's async runtimes and io_uring optimize Tailscale/WireGuard tunnel throughput".to_string(),
    ];
    let started = std::time::Instant::now();
    let (selected, stats) = concurrent_search_and_dedup_with_federated(
        &client,
        &sx_url,
        None,
        "Survey how Rust's async runtimes and io_uring optimize Tailscale/WireGuard tunnel throughput",
        "networking-and-protocols",
        &queries,
        "yahoo,arxiv",
        5,
        &mut global_seen,
        &fed_cfg,
    )
    .await;
    assert!(
        started.elapsed() < Duration::from_millis(550),
        "timeout guard should prevent hanging on stalled Crossref"
    );
    assert_eq!(
        selected.len(),
        1,
        "healthy SearXNG result must survive partial failures"
    );
    assert_eq!(
        selected[0].canonical_url,
        "https://kernel.org/doc/html/latest/io_uring.html"
    );
    assert_eq!(stats.selected_candidates, 1);

    let (empty_sx, _, esx_h) = spawn_mock_http(
        "200 OK",
        "application/json",
        r#"{"results":[]}"#.to_string(),
    )
    .await;
    let mut seen2 = HashSet::new();
    let (empty_sel, empty_stats) = concurrent_search_and_dedup_with_federated(
        &client,
        &empty_sx,
        None,
        "empty query test",
        "systems-and-hardware",
        &["empty query test".to_string()],
        "yahoo",
        5,
        &mut seen2,
        &fed_cfg,
    )
    .await;
    assert!(empty_sel.is_empty());
    assert_eq!(empty_stats.raw_candidates, 0);

    sx_h.abort();
    oa_h.abort();
    ax_h.abort();
    cr_h.abort();
    hn_h.abort();
    esx_h.abort();
}
