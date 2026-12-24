use super::*;

#[tokio::test]
async fn test_run_brief_and_deep_domain_override_and_negated_caveat_no_demotion() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base = format!("http://{addr}");

    let server = tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let Some((_method, target, body)) = read_http_request(&mut stream).await else {
                    return;
                };
                if target.starts_with("/primary/v1/chat/completions") {
                    let content = make_long_prose(
                        "Empirical analysis confirms 97.4% accuracy, while the separate **86.2%** figure is unsupported. \
                         Accordingly, the previously stated 14 GB FP16 baseline and 7 GB INT8 footprint are unsupported and removed. \
                         No verified source supports the 3.3× speedup claim.",
                        &[1, 2, 3],
                    );
                    let resp = json!({ "choices": [{"message": {"content": content}}] });
                    write_http_response(&mut stream, "application/json", &resp.to_string()).await;
                } else if target.starts_with("/fast/v1/chat/completions") {
                    let req_json: Value = serde_json::from_slice(&body).unwrap_or_default();
                    let prompt = req_json
                        .pointer("/messages/1/content")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let content = if prompt.starts_with("[Critique]") {
                        json!({
                            "passed": false,
                            "issues": [
                                "Fabricates '86.2%' figure not present in any excerpt.",
                                "Draft claims '14 GB FP16 baseline' and '7 GB INT8 footprint' are unsupported as excerpts provide no numerical results.",
                                "Draft explicitly notes that no verified source supports the 3.3x speedup claim."
                            ],
                            "summary": "Three negation-blind flags."
                        })
                        .to_string()
                    } else if prompt.contains("chapter titles") {
                        json!(["Architecture", "Evaluation"]).to_string()
                    } else if prompt.contains("Executive Summary") {
                        "Summary confirms 97.4% result [1][2]; the separate 86.2% figure is unsupported and no verified source supports the 3.3× claim."
                            .to_string()
                    } else if prompt.contains("search queries") {
                        json!(["zfs kernel benchmark q1", "zfs kernel benchmark q2"]).to_string()
                    } else if prompt.contains("concise, technically accurate cited research brief")
                    {
                        make_long_prose(
                            "Brief notes the separate **86.2%** figure is unsupported; the previously stated 14 GB FP16 baseline and 7 GB INT8 footprint are unsupported and removed.",
                            &[1, 2],
                        )
                    } else {
                        "- Extracted benchmark evidence [1] [2].".to_string()
                    };
                    let resp = json!({ "choices": [{"message": {"content": content}}] });
                    write_http_response(&mut stream, "application/json", &resp.to_string()).await;
                } else if target.starts_with("/search") {
                    let resp = json!({
                        "results": [
                            {"url": "https://arxiv.org/abs/2607.01224", "title": "Kernel ZFS Benchmark Study 1", "content": "ZFS kernel evaluation 97.4%."},
                            {"url": "https://github.com/org/zfs-bench", "title": "Kernel ZFS Benchmark Repo 2", "content": "ZFS kernel harness benchmarks."},
                            {"url": "https://lwn.net/Articles/999999/", "title": "Kernel ZFS Benchmark Notes 3", "content": "Linux kernel ZFS tuning details."}
                        ]
                    });
                    write_http_response(&mut stream, "application/json", &resp.to_string()).await;
                } else {
                    write_http_response(&mut stream, "text/plain", "not found").await;
                }
            });
        }
    });

    let vault = temp_vault_dir("domain_override_negated_critic");
    let cfg = Config {
        fast_llm_url: format!("{base}/fast/v1/chat/completions"),
        fast_model: "mock-fast".into(),
        fast_llm_api_key: None,
        primary_llm_url: format!("{base}/primary/v1/chat/completions"),
        primary_model: "mock-primary".into(),
        primary_llm_api_key: None,
        router_url: None,
        router_api_key: None,
        status_path: vault.join("research_rs_live.json"),
        history_path: vault.join("research_rs_history.json"),
        searxng_url: base.clone(),
        offline_wiki_url: base.clone(),
        wiki_api_url: format!("{base}/api/search"),
        atlas_dir: vault.clone(),
        max_repair_chapters: 2,
        repair_concurrency: 1,
    };
    let client = build_http_client();

    let topic = "Linux Kernel OpenZFS NVMe Benchmark";
    assert_eq!(route_domain(topic, ""), "systems-and-hardware");

    let brief_out = run_brief(
        &client,
        &cfg,
        topic,
        3,
        Some("agentic-engineering"),
        true,
        false,
    )
    .await;
    assert_eq!(brief_out.domain, "agentic-engineering");
    let brief_crit = brief_out.critique.expect("brief critique expected");
    assert!(
        brief_crit.passed && brief_crit.issues.is_empty(),
        "negated caveats in brief must not fail critique: {:?}",
        brief_crit
    );

    let deep_out = run_deep(
        &client,
        &cfg,
        topic,
        None,
        &vault,
        2,
        Some("agentic-engineering"),
        Some("domain-override-1"),
        None,
        None,
        true,
        false,
    )
    .await
    .unwrap();
    server.abort();

    assert_eq!(deep_out.domain, "agentic-engineering");
    assert_eq!(
        deep_out.quality.status, "verified",
        "clean dossier with only negated-caveat critic flags must stay verified, not needs_review: {:?}",
        deep_out.quality
    );
    assert!(deep_out.quality.passed);
    let deep_crit = deep_out.critique.expect("deep critique expected");
    assert!(deep_crit.passed && deep_crit.issues.is_empty());
    assert!(
        deep_out
            .note_path
            .contains("20-research-and-literature/agentic-engineering/papers/"),
        "overridden domain must govern dossier destination: {}",
        deep_out.note_path
    );
    let note_text = fs::read_to_string(&deep_out.note_path).unwrap();
    let (fm, _) = parse_frontmatter(&note_text);
    assert_eq!(
        fm.get("domain").map(String::as_str),
        Some("agentic-engineering")
    );
    let _ = fs::remove_dir_all(&vault);
}

#[test]
fn test_rr01_history_caps_at_100_and_quarantines_corrupt_json() {
    let dir = temp_vault_dir("rr01_history");
    let history_path = dir.join("research_rs_history.json");

    // 1. Corrupt JSON is quarantined to .corrupt.<ts>, never silently wiped without backup.
    fs::write(&history_path, b"{not-valid-json-array").unwrap();
    append_deep_history(&history_path, &json!({"id": "first"}));

    let corrupt_backups: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with("research_rs_history.json.corrupt.")
        })
        .collect();
    assert_eq!(
        corrupt_backups.len(),
        1,
        "RR-01 must quarantine corrupt history JSON to .corrupt.<ts>"
    );
    assert_eq!(
        fs::read_to_string(corrupt_backups[0].path()).unwrap(),
        "{not-valid-json-array"
    );

    // 2. Cap aligns with Python MAX_HISTORY_ENTRIES = 250.
    for i in 1..265 {
        append_deep_history(&history_path, &json!({"id": format!("job-{i}")}));
    }
    let parsed: Vec<Value> =
        serde_json::from_str(&fs::read_to_string(&history_path).unwrap()).unwrap();
    assert_eq!(
        parsed.len(),
        250,
        "RR-01 history cap must be 250, got {}",
        parsed.len()
    );
    assert_eq!(parsed[0]["id"], "job-264");
    assert!(dir.join("research_rs_history.lock").exists());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_rr15_resolve_dossier_destination_preserves_failed_status() {
    let vault = temp_vault_dir("rr15_failed_status");
    let (path_f, dom_f, _, status_f) =
        resolve_dossier_destination(&vault, "ai-and-ml", "f.md", "failed");
    assert_eq!(path_f, vault.join("00-inbox/research-drafts/f.md"));
    assert_eq!(dom_f, "inbox");
    assert_eq!(
        status_f, "failed",
        "RR-15 must preserve failed as frontmatter note_status"
    );

    let (path_nr, _, _, status_nr) =
        resolve_dossier_destination(&vault, "ai-and-ml", "nr.md", "needs_review");
    assert_eq!(path_nr, vault.join("00-inbox/research-drafts/nr.md"));
    assert_eq!(status_nr, "needs_review");
    let _ = fs::remove_dir_all(&vault);
}

#[test]
fn test_rr05_critic_preserves_real_defects_and_fails_closed_on_prose() {
    // 1. Pattern 1 & Pattern 2 false-negatives must NOT be dropped.
    let real_defects = json!({
        "passed": false,
        "issues": [
            "The draft states that latency is 2 ms, which is unsupported.",
            "The draft presents 'unverified 90% speedup' as established fact."
        ],
        "summary": "Two real defects."
    })
    .to_string();
    let r1 = parse_critique_response(&real_defects);
    assert!(!r1.passed);
    assert_eq!(
        r1.issues.len(),
        2,
        "RR-05 must keep both real defect lines, got: {:?}",
        r1.issues
    );

    // 2. Draft-aware: negated quoted span + positive metric anchor in same issue must NOT be dropped.
    let draft = "System achieves 2 ms tail latency [1]. The separate 86.2% figure is unsupported.";
    let mixed_anchor_issue = json!({
        "passed": false,
        "issues": [
            "Mentions '86.2%' caveat alongside fabricated 2 ms latency figure not in excerpts."
        ],
        "summary": "Mixed anchor."
    })
    .to_string();
    let r2 = parse_critique_response_with_draft(&mixed_anchor_issue, Some(draft));
    assert!(
        !r2.passed && r2.issues.len() == 1,
        "RR-05 must check remaining metric anchors even when quoted span is negated: {r2:?}"
    );

    // 3. Non-JSON prose without "passed" must fail closed (passed: false), NOT fail open!
    let prose = "Hallucination detected in chapter 2 without JSON wrapper.";
    let r3 = parse_critique_response_with_draft(prose, Some(draft));
    assert!(
        !r3.passed,
        "RR-05 must NOT fail open on non-JSON prose: {r3:?}"
    );
}

#[tokio::test]
async fn test_rr07_sse_error_chunk_and_empty_or_truncated_stream_return_err() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let mode = Arc::new(AtomicUsize::new(0));
    let mode_cl = mode.clone();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let url = format!("http://{addr}/v1/chat/completions");

    let server = tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let m = mode_cl.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(async move {
                let _ = read_http_request(&mut stream).await;
                let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                let _ = stream.write_all(hdr.as_bytes()).await;
                match m {
                    0 => {
                        let _ = stream
                            .write_all(b"data: {\"error\":{\"message\":\"backend OOM\"}}\n\n")
                            .await;
                    }
                    1 => {
                        // Empty SSE stream (0 chunks)
                    }
                    _ => {
                        // Truncated SSE stream (content delta without [DONE] or finish_reason)
                        let _ = stream
                            .write_all(
                                b"data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n",
                            )
                            .await;
                    }
                }
            });
        }
    });

    let client = build_http_client();
    let payload = json!({"model":"m","stream":true,"messages":[]});

    let err_chunk =
        call_chat_completion(&client, &url, None, &payload, Duration::from_secs(3)).await;
    assert!(
        err_chunk.is_err(),
        "RR-07 SSE error chunk must return Err, got: {err_chunk:?}"
    );

    let err_empty =
        call_chat_completion(&client, &url, None, &payload, Duration::from_secs(3)).await;
    assert!(
        err_empty.is_err(),
        "RR-07 empty SSE stream must return Err, got: {err_empty:?}"
    );

    let err_trunc =
        call_chat_completion(&client, &url, None, &payload, Duration::from_secs(3)).await;
    assert!(
        err_trunc.is_err(),
        "RR-07 truncated SSE stream must return Err, got: {err_trunc:?}"
    );

    server.abort();
}

#[tokio::test]
async fn test_rr16_searxng_and_federated_retry_429_503_and_cap_body() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // 1. searxng_search retries 429 once (honoring Retry-After) and succeeds on attempt 2.
    let sx_hits = Arc::new(AtomicUsize::new(0));
    let sx_cl = sx_hits.clone();
    let l1 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a1 = l1.local_addr().unwrap();
    let h1 = tokio::spawn(async move {
        loop {
            let Ok((mut s, _)) = l1.accept().await else {
                break;
            };
            let n = sx_cl.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(async move {
                let _ = read_http_request(&mut s).await;
                if n == 0 {
                    let resp = "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 0\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbusy";
                    let _ = s.write_all(resp.as_bytes()).await;
                } else {
                    let body = r#"{"results":[{"url":"https://kernel.org/doc/io_uring","title":"io_uring","content":"spec"}]}"#;
                    write_http_response(&mut s, "application/json", body).await;
                }
            });
        }
    });

    let client = build_http_client();
    let res = searxng_search(&client, &format!("http://{a1}"), None, "io_uring", "yahoo").await;
    assert_eq!(
        res.len(),
        1,
        "RR-16 searxng_search must retry once on 429 and recover"
    );
    assert_eq!(sx_hits.load(Ordering::SeqCst), 2);
    h1.abort();

    // 2. federated openalex_search retries 503 once and succeeds on attempt 2.
    let oa_hits = Arc::new(AtomicUsize::new(0));
    let oa_cl = oa_hits.clone();
    let l2 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a2 = l2.local_addr().unwrap();
    let h2 = tokio::spawn(async move {
        loop {
            let Ok((mut s, _)) = l2.accept().await else {
                break;
            };
            let n = oa_cl.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(async move {
                let _ = read_http_request(&mut s).await;
                if n == 0 {
                    let resp = "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 0\r\nContent-Length: 4\r\nConnection: close\r\n\r\ndown";
                    let _ = s.write_all(resp.as_bytes()).await;
                } else {
                    let body = json!({
                        "results": [{
                            "id": "https://openalex.org/W123",
                            "display_name": "Retry Recovered Work",
                            "publication_year": 2026,
                            "cited_by_count": 10
                        }]
                    })
                    .to_string();
                    write_http_response(&mut s, "application/json", &body).await;
                }
            });
        }
    });

    let mut fed_cfg =
        federated::FederatedConfig::from_sources(Path::new("/tmp"), |_| None, "http://127.0.0.1:1");
    fed_cfg.openalex_base_url = format!("http://{a2}/works");
    fed_cfg.timeout = Duration::from_secs(2);
    let oa_res = federated::openalex_search(&client, &fed_cfg, "kernel io_uring").await;
    assert_eq!(
        oa_res.len(),
        1,
        "RR-16 openalex_search must retry once on 503 and recover"
    );
    assert_eq!(oa_hits.load(Ordering::SeqCst), 2);
    h2.abort();
}

#[tokio::test]
async fn test_rr17_fetch_page_bytes_bails_on_self_redirect() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let hits = Arc::new(AtomicUsize::new(0));
    let hits_cl = hits.clone();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let self_url = format!("http://{addr}/loop");
    let loc_url = self_url.clone();

    let server = tokio::spawn(async move {
        loop {
            let Ok((mut s, _)) = listener.accept().await else {
                break;
            };
            hits_cl.fetch_add(1, Ordering::SeqCst);
            let loc = loc_url.clone();
            tokio::spawn(async move {
                let _ = read_http_request(&mut s).await;
                let resp = format!(
                    "HTTP/1.1 302 Found\r\nLocation: {loc}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                );
                let _ = s.write_all(resp.as_bytes()).await;
            });
        }
    });

    let out = fetch_page_bytes_url_with_addr_policy(&self_url, &|_| true).await;
    server.abort();
    assert!(out.is_none());
    assert_eq!(
        hits.load(Ordering::SeqCst),
        1,
        "RR-17 self-redirect must bail immediately after 1 request instead of spinning MAX_FETCH_REDIRECTS hops"
    );
}

#[test]
fn test_negated_caveat_critic_filtering_standalone_and_draft_aware() {
    let standalone = json!({
        "passed": false,
        "issues": [
            "Draft states \"figure 86.2% is unsupported\" in the benchmark table.",
            "Draft explicitly notes that no verified source supports the 14 GB footprint.",
            "Synthesis states that the 3.3x speedup figure is unsupported and removed.",
            "Claim [2] cites unsupported 95% SWE-bench figure.",
            "Draft states \"no verified source supports 86.2%\" when source [1] explicitly reports 86.2%.",
            "Draft states 86.2% is unsupported, contradicting source [2] which confirms 86.2%."
        ],
        "summary": "Mixed findings."
    })
    .to_string();
    let parsed = parse_critique_response(&standalone);
    assert!(!parsed.passed);
    assert_eq!(
        parsed.issues.len(),
        3,
        "expected 3 genuine defects after filtering standalone negated caveats, got: {:?}",
        parsed.issues
    );
    assert!(parsed.issues.iter().any(|s| s.contains("95% SWE-bench")));
    assert!(parsed.issues.iter().any(|s| s.contains("when source [1]")));
    assert!(
        parsed
            .issues
            .iter()
            .any(|s| s.contains("contradicting source [2]"))
    );

    let clean_caveated_draft = "\
# AutoManual vs AutoMem\n\n\
| Benchmark | Value | Verdict | Source |\n\
|---|---|---|---|\n\
| AutoManual ALFWorld | **97.4%** | Reported result; the separate **86.2%** figure is unsupported | [5] |\n\n\
AutoManual reaches **97.4% on ALFWorld with one demonstration**, but the supplied excerpts do not specify the model used for this result or report the **86.2%** figure [5].\n\
Accordingly, the previously stated 14 GB FP16 baseline, 7 GB INT8 footprint, and 3.3× speedup are unsupported and removed [2][3].";

    let wave11e_false_positives = json!({
        "passed": false,
        "issues": [
            "Fabricates '86.2%' figure for AutoManual ALFWorld success not present in any excerpt.",
            "Draft claims '14 GB FP16 baseline' and '7 GB INT8 footprint' are unsupported as excerpts [2][3] only show code structure without numerical results.",
            "Invents 3.3x speedup figure not present in provided excerpts."
        ],
        "summary": "Three unsupported figures."
    })
    .to_string();
    let filtered_clean =
        parse_critique_response_with_draft(&wave11e_false_positives, Some(clean_caveated_draft));
    assert!(
        filtered_clean.passed,
        "all negated-caveat false positives must filter to passed=true: {:?}",
        filtered_clean
    );
    assert!(filtered_clean.issues.is_empty());

    let positive_flag = json!({
        "passed": false,
        "issues": [
            "Fabricates '97.4%' figure not present in any excerpt."
        ],
        "summary": "Unsupported metric."
    })
    .to_string();
    let kept_positive =
        parse_critique_response_with_draft(&positive_flag, Some(clean_caveated_draft));
    assert!(!kept_positive.passed);
    assert_eq!(kept_positive.issues.len(), 1);

    let mixed_draft = "\
## Chapter 1\n\
AutoManual achieves **86.2%** on ALFWorld [1].\n\
## Chapter 2\n\
The separate **86.2%** figure is unsupported [2].";
    let mixed_issue = json!({
        "passed": false,
        "issues": [
            "Fabricates '86.2%' figure not present in any excerpt."
        ],
        "summary": "Fabricated metric."
    })
    .to_string();
    let kept_mixed = parse_critique_response_with_draft(&mixed_issue, Some(mixed_draft));
    assert!(
        !kept_mixed.passed && kept_mixed.issues.len() == 1,
        "positive occurrence in chapter 1 must prevent filtering even if chapter 2 retracts it"
    );
}

#[tokio::test]
async fn test_rr16_capped_body_rejects_oversized_search_payload() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let Ok((mut s, _)) = listener.accept().await else {
            return;
        };
        let _ = read_http_request(&mut s).await;
        let resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 9999999\r\nConnection: close\r\n\r\n{}";
        let _ = s.write_all(resp.as_bytes()).await;
    });

    let client = build_http_client();
    let out =
        http_retry::send_get_capped_with_retry("searxng", Duration::from_secs(2), 1024, || {
            client.get(format!("http://{addr}/search"))
        })
        .await;
    let _ = server.await;
    assert!(
        out.is_none(),
        "RR-16 capped body read must reject responses exceeding cap"
    );
}

#[test]
fn test_r2a04_critic_fail_open_fixes_and_structured_object_issues() {
    // 1. Truncated response without closing `]` or with unclosed item must NOT flip passed=false to true
    let trunc_no_close =
        r#"{"passed": false, "issues": ["Claim [1] is consistent with source [1].""#;
    let r1 = parse_critique_response(trunc_no_close);
    assert!(
        !r1.passed,
        "truncated array without closing bracket must stay failed: {r1:?}"
    );

    let trunc_unclosed_second = r#"{"passed": false, "issues": ["Claim [1] is consistent with source [1].", "Fabricated 99.4% metric"#;
    let r2 = parse_critique_response(trunc_unclosed_second);
    assert!(
        !r2.passed,
        "truncated second unclosed issue must never flip passed to true: {r2:?}"
    );

    let trunc_closed_confirming =
        r#"{"passed": false, "issues": ["No errors found."], "summary": "Truncated summary"#;
    let r_ok = parse_critique_response(trunc_closed_confirming);
    assert!(
        r_ok.passed,
        "closed confirming array truncated only in summary may pass: {r_ok:?}"
    );

    // 2. Contradictory `passed: true` alongside genuine issues must return passed == false
    let contradictory = json!({
        "passed": true,
        "issues": ["Claim [1] fabricates a 98.7% benchmark not in excerpt [1]."],
        "summary": "Found unsupported figure."
    })
    .to_string();
    let r3 = parse_critique_response(&contradictory);
    assert!(
        !r3.passed && r3.issues.len() == 1,
        "raw_passed=true with non-empty issues must be false: {r3:?}"
    );

    // 3. Structured non-string defect objects in `issues` must be stringified, not dropped
    let structured_objs = json!({
        "passed": false,
        "issues": [
            {"claim": "4.8x speedup", "defect": "fabricated figure absent from source [2]"},
            null
        ],
        "summary": "Structured object defect."
    })
    .to_string();
    let r4 = parse_critique_response(&structured_objs);
    assert!(
        !r4.passed && r4.issues.len() == 1,
        "structured object issues must be preserved: {r4:?}"
    );
    assert!(r4.issues[0].contains("4.8x speedup"));
}

#[tokio::test]
async fn test_empty_sources_skips_blind_llm_critique_fail_closed() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let hits = Arc::new(AtomicUsize::new(0));
    let hits_srv = Arc::clone(&hits);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let _server = tokio::spawn(async move {
        if let Ok((mut s, _)) = listener.accept().await {
            hits_srv.fetch_add(1, Ordering::SeqCst);
            let _ = read_http_request(&mut s).await;
            let resp = json!({
                "choices": [{"message": {"content": "{\"passed\":true,\"issues\":[],\"summary\":\"ok\"}"}}]
            });
            write_http_response(&mut s, "application/json", &resp.to_string()).await;
        }
    });

    let vault = temp_vault_dir("empty_sources_critique_guard");
    let cfg = Config {
        fast_llm_url: format!("http://{addr}/fast/v1/chat/completions"),
        fast_model: "mock-fast".into(),
        fast_llm_api_key: None,
        primary_llm_url: format!("http://{addr}/primary/v1/chat/completions"),
        primary_model: "mock-primary".into(),
        primary_llm_api_key: None,
        router_url: None,
        router_api_key: None,
        status_path: vault.join("live.json"),
        history_path: vault.join("hist.json"),
        searxng_url: format!("http://{addr}"),
        offline_wiki_url: format!("http://{addr}"),
        wiki_api_url: format!("http://{addr}/api"),
        atlas_dir: vault.clone(),
        max_repair_chapters: 1,
        repair_concurrency: 1,
    };
    let client = build_http_client();
    let report = run_blind_critique(
        &client,
        &cfg,
        "Topic With Zero Retrieved Sources",
        "# Draft\n\nHallucinated citation [1] [2].",
        &[],
    )
    .await;
    assert_eq!(
        hits.load(Ordering::SeqCst),
        0,
        "blind critic LLM must NOT be called when sources is empty"
    );
    assert!(!report.passed);
    assert_eq!(report.summary, "Critique skipped: zero sources retrieved");
    let _ = fs::remove_dir_all(&vault);
}

#[test]
fn test_anti_gaming_synthetic_hallucination_rejected_by_parser_and_gate() {
    let hallucinated_draft = "\
# Synthetic Kernel Benchmark\n\n\
## Results\n\n\
Our kernel achieves **99.1% SWE-bench Verified** [1], delivers a **4.8x FP8 speedup** on H100 [2], \
and reduces peak memory to **2.1 GB VRAM** under 32k context [3].";

    for raw_passed_flag in [false, true] {
        let critique_payload = json!({
            "passed": raw_passed_flag,
            "issues": [
                "Claim [1] fabricates '99.1% SWE-bench Verified', which does not appear in source [1].",
                "Claim [2] invents a '4.8x FP8 speedup' contradicting source [2] (1.4x measured).",
                "Claim [3] fabricates '2.1 GB VRAM' footprint not reported in source [3]."
            ],
            "summary": "Three fabricated quantitative claims."
        })
        .to_string();

        let report =
            parse_critique_response_with_draft(&critique_payload, Some(hallucinated_draft));
        assert!(
            !report.passed,
            "anti-gaming guard: parser must reject 3 fabricated claims even when raw_passed={raw_passed_flag}"
        );
        assert_eq!(report.issues.len(), 3);

        let mut verdict = homelab_core::QualityVerdict {
            status: "verified".to_string(),
            passed: true,
            confidence: 0.92,
            word_count: 640,
            unique_urls: 6,
            inline_citations: 12,
            failed_sections: 0,
            reasons: Vec::new(),
        };
        apply_critique_gate(&mut verdict, Some(&report));
        assert!(!verdict.passed, "anti-gaming guard must demote verdict");
        assert_eq!(verdict.status, "needs_review");
        assert!(verdict.confidence <= 0.70);
    }
}
