use reqwest::RequestBuilder;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub(crate) const MAX_SEARCH_BODY_BYTES: usize = 2 * 1024 * 1024;
const MAX_RETRY_AFTER_MS: u64 = 2_000;

fn compute_retry_delay(
    retry_after: Option<&str>,
    req_timeout: Duration,
    provider: &str,
) -> Duration {
    let base_ms = retry_after
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|secs| ((secs * 1000.0).round() as u64).min(MAX_RETRY_AFTER_MS))
        .unwrap_or(150);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .subsec_nanos() as u64;
    let salt = provider.bytes().fold(0u64, |acc, b| {
        acc.wrapping_mul(31).wrapping_add(u64::from(b))
    });
    let jitter_ms = 25 + ((nanos ^ salt) % 85);
    let cap_ms = (req_timeout.as_millis() as u64 / 2).max(25);
    Duration::from_millis(base_ms.saturating_add(jitter_ms).min(cap_ms))
}

pub(crate) async fn send_get_capped_with_retry(
    provider: &str,
    req_timeout: Duration,
    max_bytes: usize,
    build_req: impl Fn() -> RequestBuilder,
) -> Option<Vec<u8>> {
    for attempt in 0..2 {
        let mut resp = match build_req().send().await {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[research-rs] {provider} request failed: {e}");
                return None;
            }
        };
        let status = resp.status();
        let code = status.as_u16();
        if matches!(code, 429 | 503) && attempt == 0 {
            let retry_hdr = resp
                .headers()
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok());
            let delay = compute_retry_delay(retry_hdr, req_timeout, provider);
            eprintln!(
                "[research-rs] {provider} HTTP {code}, retrying once after {}ms",
                delay.as_millis()
            );
            tokio::time::sleep(delay).await;
            continue;
        }
        if !status.is_success() {
            eprintln!("[research-rs] {provider} HTTP {code}");
            return None;
        }
        if let Some(len) = resp.content_length()
            && len > max_bytes as u64
        {
            eprintln!("[research-rs] {provider} content-length {len} exceeds {max_bytes}B cap");
            return None;
        }
        let mut buf = Vec::new();
        loop {
            match resp.chunk().await {
                Ok(Some(chunk)) => {
                    if buf.len().saturating_add(chunk.len()) > max_bytes {
                        eprintln!("[research-rs] {provider} body exceeded {max_bytes}B cap");
                        return None;
                    }
                    buf.extend_from_slice(&chunk);
                }
                Ok(None) => return Some(buf),
                Err(e) => {
                    eprintln!("[research-rs] {provider} stream read error: {e}");
                    return None;
                }
            }
        }
    }
    None
}
