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
