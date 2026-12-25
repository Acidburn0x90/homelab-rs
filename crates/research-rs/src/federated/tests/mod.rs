use super::*;
use crate::{
    build_http_client, concurrent_search_and_dedup_with_federated, fetch_page_excerpt_with_policy,
    rank_and_filter_candidates,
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

    let tmp = std::env::temp_dir().join(format!("research_rs_fed_key_test_{}", std::process::id()));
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
    let pydantic_rtd =
        extract_doc_mirror_keys("https://pydantic.readthedocs.io/en/stable/concepts/models.html");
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
                canonical_url: "https://docs.pytest.org/en/8.0.x/how-to/fixtures.html".to_string(),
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
                canonical_url: "https://alice.github.io/storage-docs/internals/arc-eviction.html"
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
        merged.iter().any(
            |(_, c)| c.canonical_url == "https://docs.pytest.org/en/8.0.x/how-to/fixtures.html"
        ),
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
                    canonical_url: "https://pytest.readthedocs.io/en/stable/how-to/fixtures.html"
                        .to_string(),
                    title: "Dup pytest RTD".to_string(),
                    snippet: "dup".to_string(),
                    ..Default::default()
                },
                SearchCandidate {
                    canonical_url: "https://pydantic.github.io/pydantic-docs/concepts/models.html"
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
    let pydantic_dev = extract_doc_mirror_keys("https://docs.pydantic.dev/latest/concepts/models/");
    let pydantic_rtd =
        extract_doc_mirror_keys("https://pydantic.readthedocs.io/en/stable/concepts/models.html");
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
    let other_dev = extract_doc_mirror_keys("https://docs.otherproj.dev/latest/concepts/models/");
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
        merged
            .iter()
            .any(|(_, c)| c.canonical_url == "https://docs.pydantic.dev/latest/concepts/models/"),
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
    let astral_gh =
        extract_doc_mirror_keys("https://astral.github.io/docs/uv/concepts/projects/index.html");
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
                canonical_url: "https://astral.readthedocs.io/en/latest/uv/concepts/projects.html"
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
    let excerpt =
        fetch_page_excerpt_with_policy(&cand, Some(&format!("{html_url}/html/2401.10774")), |a| {
            a == addr
        })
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
fn test_trim_latexml_boilerplate_prefers_ltx_title_inside_article_stripping_geometry_warnings() {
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
    assert_eq!(strip_site_operators("prefix site:example.com"), "prefix");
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
    let local = route_federated_providers(
        "Arch Linux Hyprland screen sharing fix",
        "systems-and-hardware",
        false,
    );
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
    let out = mediawiki_search(
        &client,
        &cfg,
        &cfg.wikipedia_api_url,
        "site:example.com WireGuardVPN",
        "wikipedia",
        "Wikipedia",
    )
    .await;
    assert_eq!(hits.load(Ordering::SeqCst), 1);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].provider.as_deref(), Some("wikipedia"));
    assert_eq!(out[0].title, "WireGuard");
    assert!(
        out[0].canonical_url.contains("/wiki/WireGuard"),
        "url={}",
        out[0].canonical_url
    );
    assert!(out[0].snippet.contains("VPN") && !out[0].snippet.contains("<span"));
    assert_eq!(out[0].publication_year, Some(2025));
    handle.abort();
}

#[test]
fn test_europepmc_search_url_uses_lite_result_type() {
    let url = europepmc_search_url("https://example.test/search", "malaria vaccine")
        .expect("valid base url");
    let params: std::collections::HashMap<_, _> = url.query_pairs().into_owned().collect();
    assert_eq!(
        params.get("query").map(String::as_str),
        Some("malaria vaccine")
    );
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
    assert_eq!(
        out[0].canonical_url,
        "https://europepmc.org/articles/PMC7654321"
    );
    assert_eq!(out[0].doi.as_deref(), Some("10.1000/xyz"));
    assert!(
        out[0].snippet.contains("Doe J, Roe R."),
        "snippet={}",
        out[0].snippet
    );
    assert!(out[0].snippet.contains("2024"));
    assert!(out[0].snippet.contains("WireGuard VPN throughput study"));
    assert_eq!(
        out[1].canonical_url,
        "https://europepmc.org/articles/PMC0000002"
    );
    assert_eq!(out[1].publication_year, Some(2023));
    assert!(
        out[1].snippet.contains("Smith A."),
        "snippet={}",
        out[1].snippet
    );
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
