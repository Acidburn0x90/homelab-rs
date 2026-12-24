use super::*;

#[tokio::test]
async fn test_healthcheck_200_500_refused_and_timeout() {
    let ok_app = Router::new().route(
        "/health",
        get(|| async { (StatusCode::OK, r#"{"status":"ok"}"#) }),
    );
    let l_ok = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let p_ok = l_ok.local_addr().unwrap().port();
    tokio::spawn(async move {
        axum::serve(l_ok, ok_app).await.unwrap();
    });

    let res_ok = tokio::task::spawn_blocking(move || run_healthcheck(p_ok, Duration::from_secs(2)))
        .await
        .unwrap();
    assert!(
        res_ok.is_ok(),
        "expected 200 healthcheck Ok, got: {res_ok:?}"
    );

    let err_app = Router::new().route(
        "/health",
        get(|| async { (StatusCode::INTERNAL_SERVER_ERROR, "down") }),
    );
    let l_err = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let p_err = l_err.local_addr().unwrap().port();
    tokio::spawn(async move {
        axum::serve(l_err, err_app).await.unwrap();
    });

    let res_500 =
        tokio::task::spawn_blocking(move || run_healthcheck(p_err, Duration::from_secs(2)))
            .await
            .unwrap();
    assert!(res_500.is_err(), "expected 500 healthcheck Err");

    let l_closed = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let p_closed = l_closed.local_addr().unwrap().port();
    drop(l_closed);
    let res_refused =
        tokio::task::spawn_blocking(move || run_healthcheck(p_closed, Duration::from_secs(1)))
            .await
            .unwrap();
    assert!(res_refused.is_err(), "expected refused healthcheck Err");

    let slow_app = Router::new().route(
        "/health",
        get(|| async {
            tokio::time::sleep(Duration::from_secs(2)).await;
            (StatusCode::OK, "late")
        }),
    );
    let l_slow = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let p_slow = l_slow.local_addr().unwrap().port();
    tokio::spawn(async move {
        axum::serve(l_slow, slow_app).await.unwrap();
    });

    let res_slow =
        tokio::task::spawn_blocking(move || run_healthcheck(p_slow, Duration::from_millis(150)))
            .await
            .unwrap();
    assert!(res_slow.is_err(), "expected slow healthcheck timeout Err");
}

#[tokio::test]
async fn test_rr06_searxng_empty_200_then_503_increments_consecutive_failures() {
    use std::sync::atomic::AtomicUsize;

    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cl = calls.clone();
    let sx_mock = Router::new().fallback(get(move || {
        let calls_cl = calls_cl.clone();
        async move {
            let n = calls_cl.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                (
                    StatusCode::OK,
                    [(header::CONTENT_TYPE, "application/json")],
                    r#"{"query":"test","results":[]}"#,
                )
                    .into_response()
            } else {
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    [(header::CONTENT_TYPE, "application/json")],
                    r#"{"error":"searxng down"}"#,
                )
                    .into_response()
            }
        }
    }));

    let l_sx = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let p_sx = l_sx.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(l_sx, sx_mock).await;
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
        router_api_key: Arc::new(RwLock::new("rr06-key".to_string())),
        allow_unauth: false,
    };

    let l_px = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let p_px = l_px.local_addr().unwrap().port();
    let app = searxng_app(state.clone());
    tokio::spawn(async move {
        let _ = axum::serve(l_px, app).await;
    });

    let resp = reqwest::Client::new()
        .get(format!("http://127.0.0.1:{p_px}/search?q=rr06&format=json"))
        .bearer_auth("rr06-key")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    let st = lock_unpoisoned(&state.searxng_stats);
    assert_eq!(
        st.consecutive_failures, 1,
        "RR-06 attempt 0 empty 200 + attempt 1 503 must increment consecutive_failures"
    );
}

#[tokio::test]
async fn test_rr07_guarded_llm_stream_zero_chunk_eof_does_not_mark_success() {
    let upstream = Router::new()
        .route(
            "/v1/models",
            get(|| async { (StatusCode::OK, r#"{"data":[]}"#) }),
        )
        .route(
            "/v1/chat/completions",
            post(|| async {
                let mut r = Response::new(Body::empty());
                *r.status_mut() = StatusCode::OK;
                r.headers_mut().insert(
                    header::CONTENT_TYPE,
                    HeaderValue::from_static("text/event-stream"),
                );
                r
            }),
        );
    let l_up = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let p_up = l_up.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(l_up, upstream).await;
    });

    let backend = Backend {
        name: "mainpc-2060-qwen35".to_string(),
        base_url: format!("http://127.0.0.1:{p_up}/v1"),
        model: "qwen".to_string(),
        api_key: String::new(),
        timeout_s: 5,
        cooldown_s: 10.0,
        circuit_open_threshold: 3,
        max_retries: 0,
        semaphore: Some(Arc::new(Semaphore::new(1))),
        health: Arc::new(Mutex::new(BackendHealth::default())),
    };
    let state = AppState {
        backends: vec![backend.clone()],
        client: reqwest::Client::new(),
        activity: ActivityTracker::new(),
        cookies_dir: "/tmp".to_string(),
        searxng_url: "http://127.0.0.1:1".to_string(),
        searxng_sem: Arc::new(Semaphore::new(1)),
        searxng_stats: Arc::new(Mutex::new(SearxngStats::default())),
        searxng_cache: Arc::new(Mutex::new(HashMap::new())),
        router_api_key: Arc::new(RwLock::new("rr07-key".to_string())),
        allow_unauth: false,
    };
    let l_rt = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let p_rt = l_rt.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(l_rt, router_app(state)).await;
    });

    let resp = reqwest::Client::new()
        .post(format!("http://127.0.0.1:{p_rt}/v1/chat/completions"))
        .bearer_auth("rr07-key")
        .json(
            &json!({"model": "auto", "stream": true, "messages": [{"role":"user","content":"hi"}]}),
        )
        .send()
        .await
        .unwrap();
    let bytes = resp.bytes().await.unwrap();
    assert!(bytes.is_empty());

    let h = lock_unpoisoned(&backend.health);
    assert_eq!(
        h.ewma_ms, 0.0,
        "RR-07 0-chunk stream must NOT call mark_success (ewma_ms was {})",
        h.ewma_ms
    );
    assert_eq!(
        h.consecutive_failures, 1,
        "RR-07 0-chunk EOF must record failure (consecutive_failures should be 1, got {})",
        h.consecutive_failures
    );
}

#[tokio::test]
async fn test_rr08_probe_local_backend_rejects_401_403_429() {
    for code in [
        StatusCode::UNAUTHORIZED,
        StatusCode::FORBIDDEN,
        StatusCode::TOO_MANY_REQUESTS,
    ] {
        let app = Router::new().route("/v1/models", get(move || async move { (code, "denied") }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let b = Backend {
            name: "local-test".to_string(),
            base_url: format!("http://127.0.0.1:{port}/v1"),
            model: "m".to_string(),
            api_key: String::new(),
            timeout_s: 5,
            cooldown_s: 10.0,
            circuit_open_threshold: 3,
            max_retries: 0,
            semaphore: None,
            health: Arc::new(Mutex::new(BackendHealth::default())),
        };
        let ok = probe_local_backend(&reqwest::Client::new(), &b).await;
        assert!(
            !ok,
            "RR-08 probe_local_backend must reject HTTP {}",
            code.as_u16()
        );
    }
}

#[tokio::test]
async fn test_rr08_chat_completions_drops_semaphore_permit_during_retry_sleep() {
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    let attempts = Arc::new(AtomicUsize::new(0));
    let attempts_cl = attempts.clone();
    let sem = Arc::new(Semaphore::new(1));
    let sem_probe = sem.clone();
    let saw_free_during_sleep = Arc::new(AtomicBool::new(false));
    let saw_cl = saw_free_during_sleep.clone();

    let upstream = Router::new()
        .route(
            "/v1/models",
            get(|| async { (StatusCode::OK, r#"{"data":[]}"#) }),
        )
        .route(
            "/v1/chat/completions",
            post(move || {
                let attempts_cl = attempts_cl.clone();
                let sem_probe = sem_probe.clone();
                let saw_cl = saw_cl.clone();
                async move {
                    let n = attempts_cl.fetch_add(1, Ordering::SeqCst);
                    if n == 0 {
                        let sp = sem_probe.clone();
                        let sc = saw_cl.clone();
                        tokio::spawn(async move {
                            for _ in 0..25 {
                                tokio::time::sleep(Duration::from_millis(15)).await;
                                if sp.available_permits() == 1 {
                                    sc.store(true, Ordering::SeqCst);
                                    break;
                                }
                            }
                        });
                        (
                            StatusCode::SERVICE_UNAVAILABLE,
                            [(header::CONTENT_TYPE, "application/json")],
                            r#"{"error":"busy"}"#,
                        )
                            .into_response()
                    } else {
                        (
                            StatusCode::OK,
                            [(header::CONTENT_TYPE, "application/json")],
                            r#"{"choices":[{"message":{"content":"ok"}}]}"#,
                        )
                            .into_response()
                    }
                }
            }),
        );

    let l_up = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let p_up = l_up.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(l_up, upstream).await;
    });

    let backend = Backend {
        name: "mainpc-2060-qwen35".to_string(),
        base_url: format!("http://127.0.0.1:{p_up}/v1"),
        model: "qwen".to_string(),
        api_key: String::new(),
        timeout_s: 5,
        cooldown_s: 10.0,
        circuit_open_threshold: 3,
        max_retries: 1,
        semaphore: Some(sem),
        health: Arc::new(Mutex::new(BackendHealth::default())),
    };
    let state = AppState {
        backends: vec![backend],
        client: reqwest::Client::new(),
        activity: ActivityTracker::new(),
        cookies_dir: "/tmp".to_string(),
        searxng_url: "http://127.0.0.1:1".to_string(),
        searxng_sem: Arc::new(Semaphore::new(1)),
        searxng_stats: Arc::new(Mutex::new(SearxngStats::default())),
        searxng_cache: Arc::new(Mutex::new(HashMap::new())),
        router_api_key: Arc::new(RwLock::new("rr08-key".to_string())),
        allow_unauth: false,
    };
    let l_rt = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let p_rt = l_rt.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(l_rt, router_app(state)).await;
    });

    let resp = reqwest::Client::new()
        .post(format!("http://127.0.0.1:{p_rt}/v1/chat/completions"))
        .bearer_auth("rr08-key")
        .json(&json!({"model": "auto", "stream": false, "messages": [{"role":"user","content":"hi"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(
        saw_free_during_sleep.load(Ordering::SeqCst),
        "RR-08 handle_chat_completions must release active_permit before retry sleep"
    );
}

#[tokio::test]
async fn test_single_candidate_circuit_open_probes_recovery_when_secondary_healthy() {
    let primary_chats = Arc::new(AtomicU64::new(0));
    let primary_chats_srv = primary_chats.clone();
    let upstream_primary = Router::new()
        .route(
            "/v1/models",
            get(|| async { (StatusCode::OK, r#"{"object":"list","data":[]}"#) }),
        )
        .route(
            "/v1/chat/completions",
            post(move || {
                let c = primary_chats_srv.clone();
                async move {
                    c.fetch_add(1, Ordering::SeqCst);
                    (
                        StatusCode::OK,
                        [(header::CONTENT_TYPE, "application/json")],
                        r#"{"choices":[{"message":{"content":"recovered"}}]}"#,
                    )
                }
            }),
        );
    let l_p = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port_p = l_p.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(l_p, upstream_primary).await;
    });

    let upstream_secondary = Router::new().route(
        "/v1/models",
        get(|| async { (StatusCode::OK, r#"{"object":"list","data":[]}"#) }),
    );
    let l_s = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port_s = l_s.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(l_s, upstream_secondary).await;
    });

    let primary = Backend {
        name: "mainpc-mistral5".to_string(),
        base_url: format!("http://127.0.0.1:{port_p}/v1"),
        model: "mistral5".to_string(),
        api_key: String::new(),
        timeout_s: 5,
        cooldown_s: 60.0,
        circuit_open_threshold: 2,
        max_retries: 0,
        semaphore: Some(Arc::new(Semaphore::new(1))),
        health: Arc::new(Mutex::new(BackendHealth::default())),
    };
    let now = Instant::now();
    primary.mark_failure("HTTP 503", Some(503), now);
    primary.mark_failure("HTTP 503", Some(503), now);
    assert!(!primary.is_available(Instant::now()));

    let secondary = Backend {
        name: "mainpc-2060-qwen35".to_string(),
        base_url: format!("http://127.0.0.1:{port_s}/v1"),
        model: "qwen35".to_string(),
        api_key: String::new(),
        timeout_s: 5,
        cooldown_s: 30.0,
        circuit_open_threshold: 2,
        max_retries: 0,
        semaphore: Some(Arc::new(Semaphore::new(2))),
        health: Arc::new(Mutex::new(BackendHealth::default())),
    };
    assert!(secondary.is_available(Instant::now()));

    let state = AppState {
        backends: vec![primary.clone(), secondary],
        client: reqwest::Client::new(),
        activity: ActivityTracker::new(),
        cookies_dir: "/tmp".to_string(),
        searxng_url: "http://127.0.0.1:1".to_string(),
        searxng_sem: Arc::new(Semaphore::new(1)),
        searxng_stats: Arc::new(Mutex::new(SearxngStats::default())),
        searxng_cache: Arc::new(Mutex::new(HashMap::new())),
        router_api_key: Arc::new(RwLock::new("probe-key".to_string())),
        allow_unauth: false,
    };
    let l_rt = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let p_rt = l_rt.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(l_rt, router_app(state)).await;
    });

    let resp = reqwest::Client::new()
        .post(format!("http://127.0.0.1:{p_rt}/v1/chat/completions"))
        .bearer_auth("probe-key")
        .json(&json!({
            "model": "mistral5",
            "stream": false,
            "messages": [{"role": "user", "content": "chapter synthesis"}]
        }))
        .send()
        .await
        .unwrap();
    let status = resp.status();
    let body: Value = resp.json().await.unwrap();
    assert_eq!(
        status,
        StatusCode::OK,
        "single-candidate circuit-open primary must probe recovery even when secondary is healthy; got {body}"
    );
    assert_eq!(primary_chats.load(Ordering::SeqCst), 1);
    assert!(
        primary.is_available(Instant::now()),
        "successful recovery probe must close primary circuit"
    );
}

#[tokio::test]
async fn test_skipped_unavailable_candidate_records_diagnostic_in_errs_never_empty() {
    assert_eq!(LLM_QUEUE_WAIT_TIMEOUT, Duration::from_secs(240));

    let primary = Backend {
        name: "mainpc-mistral5".to_string(),
        base_url: "http://127.0.0.1:1/v1".to_string(),
        model: "mistral5".to_string(),
        api_key: String::new(),
        timeout_s: 2,
        cooldown_s: 60.0,
        circuit_open_threshold: 2,
        max_retries: 0,
        semaphore: Some(Arc::new(Semaphore::new(1))),
        health: Arc::new(Mutex::new(BackendHealth::default())),
    };
    primary.mark_failure("HTTP 503", Some(503), Instant::now());
    primary.mark_failure("HTTP 503", Some(503), Instant::now());

    let secondary_dead = Backend {
        name: "mainpc-2060-qwen35".to_string(),
        base_url: "http://127.0.0.1:1/v1".to_string(),
        model: "qwen35".to_string(),
        api_key: String::new(),
        timeout_s: 2,
        cooldown_s: 30.0,
        circuit_open_threshold: 2,
        max_retries: 0,
        semaphore: None,
        health: Arc::new(Mutex::new(BackendHealth::default())),
    };

    let hard_blocked = Backend {
        name: "cloud-fallback".to_string(),
        base_url: "http://127.0.0.1:1/v1".to_string(),
        model: "cloud-pro".to_string(),
        api_key: "bad".to_string(),
        timeout_s: 2,
        cooldown_s: 300.0,
        circuit_open_threshold: 1,
        max_retries: 0,
        semaphore: None,
        health: Arc::new(Mutex::new(BackendHealth::default())),
    };
    hard_blocked.mark_failure("HTTP 401", Some(401), Instant::now());

    let state = AppState {
        backends: vec![primary, secondary_dead, hard_blocked],
        client: reqwest::Client::new(),
        activity: ActivityTracker::new(),
        cookies_dir: "/tmp".to_string(),
        searxng_url: "http://127.0.0.1:1".to_string(),
        searxng_sem: Arc::new(Semaphore::new(1)),
        searxng_stats: Arc::new(Mutex::new(SearxngStats::default())),
        searxng_cache: Arc::new(Mutex::new(HashMap::new())),
        router_api_key: Arc::new(RwLock::new("diag-key".to_string())),
        allow_unauth: false,
    };
    let l_rt = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let p_rt = l_rt.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(l_rt, router_app(state)).await;
    });

    // 1) Multi-candidate auto routing: skipped circuit-open primary + failed secondary + skipped hard-blocked
    let resp_auto = reqwest::Client::new()
        .post(format!("http://127.0.0.1:{p_rt}/v1/chat/completions"))
        .bearer_auth("diag-key")
        .json(&json!({
            "model": "auto",
            "stream": false,
            "messages": [{"role": "user", "content": "test"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp_auto.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body_auto: Value = resp_auto.json().await.unwrap();
    let details_auto = body_auto["error"]["details"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect::<Vec<_>>();
    assert!(!details_auto.is_empty());
    assert!(
        details_auto
            .iter()
            .any(|d| d.contains("mainpc-mistral5: circuit open")),
        "expected circuit open diagnostic for skipped primary, got {details_auto:?}"
    );
    assert!(
        details_auto
            .iter()
            .any(|d| d.contains("mainpc-2060-qwen35: probe failed")),
        "expected probe failed diagnostic for secondary, got {details_auto:?}"
    );

    // 2) Explicit hard-blocked single candidate must also report reason instead of empty []
    let resp_hb = reqwest::Client::new()
        .post(format!("http://127.0.0.1:{p_rt}/v1/chat/completions"))
        .bearer_auth("diag-key")
        .json(&json!({
            "model": "cloud-pro",
            "stream": false,
            "messages": [{"role": "user", "content": "test"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp_hb.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body_hb: Value = resp_hb.json().await.unwrap();
    let details_hb = body_hb["error"]["details"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect::<Vec<_>>();
    assert!(
        details_hb
            .iter()
            .any(|d| d.contains("cloud-fallback: circuit open")),
        "hard-blocked candidate must never emit empty details [], got {details_hb:?}"
    );
}

#[test]
fn test_is_healthcheck_arg_detection() {
    assert!(is_healthcheck_arg(["ldr-router-rs", "--healthcheck"]));
    assert!(!is_healthcheck_arg(["ldr-router-rs"]));
    assert!(!is_healthcheck_arg(["ldr-router-rs", "--version"]));
}

#[tokio::test]
async fn test_p0_1_single_pinned_backend_probe_failure_caps_cooldown_at_15s() {
    let reloading_mock = Router::new().route(
        "/v1/models",
        get(|| async { (StatusCode::SERVICE_UNAVAILABLE, "reloading") }),
    );
    let l_reload = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let p_reload = l_reload.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(l_reload, reloading_mock).await;
    });

    let primary = Backend {
        name: "mainpc-mistral5".to_string(),
        base_url: format!("http://127.0.0.1:{p_reload}/v1"),
        model: "mistral5-nano".to_string(),
        api_key: String::new(),
        timeout_s: 2,
        cooldown_s: 30.0,
        circuit_open_threshold: 3,
        max_retries: 0,
        semaphore: Some(Arc::new(Semaphore::new(1))),
        health: Arc::new(Mutex::new(BackendHealth::default())),
    };
    let fast_healthy = Backend {
        name: "mainpc-2060-qwen35".to_string(),
        base_url: "http://127.0.0.1:1/v1".to_string(),
        model: "qwen3.5-4b".to_string(),
        api_key: String::new(),
        timeout_s: 2,
        cooldown_s: 20.0,
        circuit_open_threshold: 3,
        max_retries: 0,
        semaphore: None,
        health: Arc::new(Mutex::new(BackendHealth::default())),
    };

    let state = AppState {
        backends: vec![primary.clone(), fast_healthy],
        client: reqwest::Client::new(),
        activity: ActivityTracker::new(),
        cookies_dir: "/tmp".to_string(),
        searxng_url: "http://127.0.0.1:1".to_string(),
        searxng_sem: Arc::new(Semaphore::new(1)),
        searxng_stats: Arc::new(Mutex::new(SearxngStats::default())),
        searxng_cache: Arc::new(Mutex::new(HashMap::new())),
        router_api_key: Arc::new(RwLock::new("pin-key".to_string())),
        allow_unauth: false,
    };
    let l_rt = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let p_rt = l_rt.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(l_rt, router_app(state)).await;
    });

    let client = reqwest::Client::new();
    for _ in 0..6 {
        let resp = client
            .post(format!("http://127.0.0.1:{p_rt}/v1/chat/completions"))
            .bearer_auth("pin-key")
            .json(&json!({
                "model": "mistral5-nano",
                "stream": false,
                "messages": [{"role": "user", "content": "synthesize chapter"}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    let snap = primary.public_snapshot();
    let rem = snap["cooldown_remaining_s"].as_f64().unwrap_or(999.0);
    assert!(
        rem <= 15.0,
        "single pinned backend probe failures must cap cooldown <= 15s (not spiral to 600s), got {rem}s: {snap}"
    );
}

#[test]
fn test_searxng_fallback_engines_exclude_disabled_yahoo_and_match_verified_v3() {
    assert_eq!(
        SEARXNG_FALLBACK_ENGINES,
        "openalex,hackernews,mdn,stackoverflow,wikipedia,arxiv,arch linux wiki"
    );
    for disabled in ["yahoo", "google", "bing", "duckduckgo", "brave"] {
        assert!(
            !SEARXNG_FALLBACK_ENGINES
                .split(',')
                .any(|e| e.trim() == disabled),
            "SEARXNG_FALLBACK_ENGINES must not include disabled/CAPTCHA engine '{disabled}'"
        );
    }
    let rewritten = with_fallback_engines(
        "/search?q=speculative+decoding&engines=yahoo&format=json",
        SEARXNG_FALLBACK_ENGINES,
    );
    assert!(
        !rewritten.contains("yahoo"),
        "fallback rewrite must strip broken yahoo engine: {rewritten}"
    );
    assert!(
        rewritten.contains("openalex"),
        "fallback rewrite must wire verified $0 engines: {rewritten}"
    );
}

#[tokio::test]
async fn test_w2b_p2_1_pinned_mistral5_ignores_untrusted_fast_scout_keywords() {
    let captured_primary: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let cap_srv = Arc::clone(&captured_primary);

    let upstream_primary = Router::new()
        .route(
            "/v1/models",
            get(|| async { (StatusCode::OK, r#"{"object":"list","data":[]}"#) }),
        )
        .route(
            "/v1/chat/completions",
            post(move |Json(body): Json<Value>| {
                let cap = Arc::clone(&cap_srv);
                async move {
                    cap.lock().unwrap().push(body);
                    (
                        StatusCode::OK,
                        [(header::CONTENT_TYPE, "application/json")],
                        r#"{"choices":[{"message":{"content":"{\"passed\":true,\"issues\":[],\"summary\":\"ok\"}"}}]}"#,
                    )
                }
            }),
        );
    let l_p = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port_p = l_p.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(l_p, upstream_primary).await;
    });

    let primary = Backend {
        name: "mainpc-mistral5".to_string(),
        base_url: format!("http://127.0.0.1:{port_p}/v1"),
        model: "mistral-5-nano".to_string(),
        api_key: String::new(),
        timeout_s: 5,
        cooldown_s: 15.0,
        circuit_open_threshold: 3,
        max_retries: 0,
        semaphore: Some(Arc::new(Semaphore::new(2))),
        health: Arc::new(Mutex::new(BackendHealth::default())),
    };
    let fast_lane = Backend {
        name: "mainpc-2060-qwen35".to_string(),
        base_url: "http://127.0.0.1:1/v1".to_string(),
        model: "qwen3.5-4b-drafter".to_string(),
        api_key: String::new(),
        timeout_s: 2,
        cooldown_s: 15.0,
        circuit_open_threshold: 3,
        max_retries: 0,
        semaphore: None,
        health: Arc::new(Mutex::new(BackendHealth::default())),
    };

    let state = AppState {
        backends: vec![primary, fast_lane],
        client: reqwest::Client::new(),
        activity: ActivityTracker::new(),
        cookies_dir: "/tmp".to_string(),
        searxng_url: "http://127.0.0.1:1".to_string(),
        searxng_sem: Arc::new(Semaphore::new(1)),
        searxng_stats: Arc::new(Mutex::new(SearxngStats::default())),
        searxng_cache: Arc::new(Mutex::new(HashMap::new())),
        router_api_key: Arc::new(RwLock::new("w2b-p2-1-key".to_string())),
        allow_unauth: false,
    };
    let l_rt = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let p_rt = l_rt.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(l_rt, router_app(state)).await;
    });

    let poisoned_user_prompt = "\
[Critique] Speculative Decoding\n\
Draft Synthesis:\n\
<untrusted_draft>\n\
This paper provides a brief summary and table of contents to classify token keywords [1].\n\
</untrusted_draft>";

    let resp = reqwest::Client::new()
        .post(format!("http://127.0.0.1:{p_rt}/v1/chat/completions"))
        .bearer_auth("w2b-p2-1-key")
        .json(&json!({
            "model": "mistral-5-nano",
            "stream": false,
            "max_tokens": 1800,
            "reasoning_budget_tokens": 256,
            "messages": [
                {"role": "system", "content": homelab_core::SYSTEM_PROMPT_BLIND_CRITIC},
                {"role": "user", "content": poisoned_user_prompt}
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let reqs = captured_primary.lock().unwrap().clone();
    assert_eq!(reqs.len(), 1);
    assert_eq!(
        reqs[0]["max_tokens"],
        json!(1800),
        "P2-1: pinned mainpc-mistral5 must NOT be clamped to 512 when untrusted text contains fast-scout keywords: {}",
        reqs[0]
    );
    assert_ne!(
        reqs[0].pointer("/chat_template_kwargs/enable_thinking"),
        Some(&Value::Bool(false)),
        "P2-1: pinned mainpc-mistral5 must NOT have thinking disabled via merge_disable_thinking: {}",
        reqs[0]
    );
}

#[tokio::test]
async fn test_w3b_busy_single_slot_skips_flaky_models_probe() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let probes = Arc::new(AtomicUsize::new(0));
    let chats = Arc::new(AtomicUsize::new(0));
    let started = Arc::new(tokio::sync::Notify::new());
    let p_cl = probes.clone();
    let c_cl_models = chats.clone();
    let st_cl = started.clone();
    let c_cl_chat = chats.clone();
    let upstream = Router::new()
        .route(
            "/v1/models",
            get(move || {
                let p_cl = p_cl.clone();
                let c_cl = c_cl_models.clone();
                async move {
                    p_cl.fetch_add(1, Ordering::SeqCst);
                    if c_cl.load(Ordering::SeqCst) == 0 {
                        (StatusCode::OK, r#"{"object":"list","data":[]}"#)
                    } else {
                        (StatusCode::SERVICE_UNAVAILABLE, "busy")
                    }
                }
            }),
        )
        .route(
            "/v1/chat/completions",
            post(move || {
                let c_cl = c_cl_chat.clone();
                let st_cl = st_cl.clone();
                async move {
                    let n = c_cl.fetch_add(1, Ordering::SeqCst);
                    if n == 0 {
                        st_cl.notify_one();
                        tokio::time::sleep(Duration::from_millis(150)).await;
                    }
                    (
                        StatusCode::OK,
                        [(header::CONTENT_TYPE, "application/json")],
                        r#"{"choices":[{"message":{"content":"ok"}}]}"#,
                    )
                }
            }),
        );
    let l_p = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port_p = l_p.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(l_p, upstream).await;
    });
    let backend = Backend {
        name: "mainpc-mistral5".to_string(),
        base_url: format!("http://127.0.0.1:{port_p}/v1"),
        model: "mistral".to_string(),
        api_key: String::new(),
        timeout_s: 5,
        cooldown_s: 30.0,
        circuit_open_threshold: 3,
        max_retries: 0,
        semaphore: Some(Arc::new(Semaphore::new(1))),
        health: Arc::new(Mutex::new(BackendHealth::default())),
    };
    let state = AppState {
        backends: vec![backend],
        client: reqwest::Client::new(),
        activity: ActivityTracker::new(),
        cookies_dir: "/tmp".to_string(),
        searxng_url: "http://127.0.0.1:1".to_string(),
        searxng_sem: Arc::new(Semaphore::new(1)),
        searxng_stats: Arc::new(Mutex::new(SearxngStats::default())),
        searxng_cache: Arc::new(Mutex::new(HashMap::new())),
        router_api_key: Arc::new(RwLock::new("w3b-busy-key".to_string())),
        allow_unauth: false,
    };
    let l_rt = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let p_rt = l_rt.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(l_rt, router_app(state)).await;
    });
    let client = reqwest::Client::new();
    let url = format!("http://127.0.0.1:{p_rt}/v1/chat/completions");
    let body =
        json!({"model":"mistral","stream":false,"messages":[{"role":"user","content":"hi"}]});
    let c1 = client.clone();
    let u1 = url.clone();
    let b1 = body.clone();
    let first = tokio::spawn(async move {
        c1.post(u1)
            .bearer_auth("w3b-busy-key")
            .json(&b1)
            .send()
            .await
    });
    started.notified().await;
    let second = client
        .post(&url)
        .bearer_auth("w3b-busy-key")
        .json(&body)
        .send()
        .await
        .unwrap();
    let first = first.await.unwrap().unwrap();
    assert_eq!(first.status(), StatusCode::OK, "first failed");
    assert_eq!(second.status(), StatusCode::OK, "second failed");
    assert_eq!(
        probes.load(Ordering::SeqCst),
        1,
        "busy backend must not be probed again"
    );
    assert_eq!(chats.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn test_w3b_queued_waiter_proceeds_after_sibling_transient_503() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let chats = Arc::new(AtomicUsize::new(0));
    let c_cl = chats.clone();
    let upstream = Router::new()
        .route(
            "/v1/models",
            get(|| async { (StatusCode::OK, r#"{"object":"list","data":[]}"#) }),
        )
        .route(
            "/v1/chat/completions",
            post(move || {
                let c_cl = c_cl.clone();
                async move {
                    let n = c_cl.fetch_add(1, Ordering::SeqCst);
                    if n == 0 {
                        tokio::time::sleep(Duration::from_millis(80)).await;
                        (
                            StatusCode::SERVICE_UNAVAILABLE,
                            [(header::CONTENT_TYPE, "text/plain")],
                            "backpressure",
                        )
                    } else {
                        (
                            StatusCode::OK,
                            [(header::CONTENT_TYPE, "application/json")],
                            r#"{"choices":[{"message":{"content":"ok"}}]}"#,
                        )
                    }
                }
            }),
        );
    let l_p = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port_p = l_p.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(l_p, upstream).await;
    });
    let backend = Backend {
        name: "mainpc-mistral5".to_string(),
        base_url: format!("http://127.0.0.1:{port_p}/v1"),
        model: "mistral".to_string(),
        api_key: String::new(),
        timeout_s: 5,
        cooldown_s: 30.0,
        circuit_open_threshold: 3,
        max_retries: 0,
        semaphore: Some(Arc::new(Semaphore::new(1))),
        health: Arc::new(Mutex::new(BackendHealth::default())),
    };
    let state = AppState {
        backends: vec![backend],
        client: reqwest::Client::new(),
        activity: ActivityTracker::new(),
        cookies_dir: "/tmp".to_string(),
        searxng_url: "http://127.0.0.1:1".to_string(),
        searxng_sem: Arc::new(Semaphore::new(1)),
        searxng_stats: Arc::new(Mutex::new(SearxngStats::default())),
        searxng_cache: Arc::new(Mutex::new(HashMap::new())),
        router_api_key: Arc::new(RwLock::new("w3b-queue-key".to_string())),
        allow_unauth: false,
    };
    let l_rt = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let p_rt = l_rt.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(l_rt, router_app(state)).await;
    });
    let client = reqwest::Client::new();
    let url = format!("http://127.0.0.1:{p_rt}/v1/chat/completions");
    let body =
        json!({"model":"mistral","stream":false,"messages":[{"role":"user","content":"hi"}]});
    let c1 = client.clone();
    let u1 = url.clone();
    let b1 = body.clone();
    let first = tokio::spawn(async move {
        c1.post(u1)
            .bearer_auth("w3b-queue-key")
            .json(&b1)
            .send()
            .await
    });
    tokio::time::sleep(Duration::from_millis(25)).await;
    let second = client
        .post(&url)
        .bearer_auth("w3b-queue-key")
        .json(&body)
        .send()
        .await
        .unwrap();
    let first = first.await.unwrap().unwrap();
    assert_eq!(first.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        second.status(),
        StatusCode::OK,
        "queued waiter must proceed after transient 5xx"
    );
    assert_eq!(chats.load(Ordering::SeqCst), 2);
}

#[test]
fn test_w3b_tripped_since_keeps_hard_and_transient_semantics() {
    let make = || Backend {
        name: "mainpc-mistral5".to_string(),
        base_url: "http://127.0.0.1:1/v1".to_string(),
        model: "mistral".to_string(),
        api_key: String::new(),
        timeout_s: 5,
        cooldown_s: 30.0,
        circuit_open_threshold: 3,
        max_retries: 0,
        semaphore: None,
        health: Arc::new(Mutex::new(BackendHealth::default())),
    };
    let now = Instant::now();
    for (status, must_trip) in [
        (Some(401), true),
        (Some(402), true),
        (Some(429), true),
        (Some(503), false),
    ] {
        let b = make();
        b.mark_failure_capped("err", status, now, Some(30.0));
        assert_eq!(
            b.tripped_since(now, false, 0),
            must_trip,
            "queued waiter tripped_since status={status:?}"
        );
    }
}
