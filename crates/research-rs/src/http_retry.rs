use reqwest::RequestBuilder;
use std::error::Error as StdError;
use std::io::ErrorKind;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub(crate) const MAX_SEARCH_BODY_BYTES: usize = 2 * 1024 * 1024;
const MAX_RETRY_AFTER_MS: u64 = 2_000;

#[derive(Debug, Clone, Copy)]
pub(crate) struct ChatRetryPolicy {
    pub(crate) max_retries: usize,
    pub(crate) base_delays_ms: [u64; 4],
    pub(crate) max_jitter_ms: u64,
    pub(crate) max_retry_after_ms: u64,
}

impl ChatRetryPolicy {
    pub(crate) const fn production() -> Self {
        // 4 retries totaling ~55-58s (3s + 7s + 15s + 30s + jitter) so a ~38s
        // mistral5-nano reload is absorbed cleanly without failing synthesis.
        Self {
            max_retries: 4,
            base_delays_ms: [3_000, 7_000, 15_000, 30_000],
            max_jitter_ms: 900,
            max_retry_after_ms: 30_000,
        }
    }

    #[cfg(test)]
    pub(crate) const fn fast_test() -> Self {
        Self {
            max_retries: 4,
            base_delays_ms: [4, 8, 16, 32],
            max_jitter_ms: 4,
            max_retry_after_ms: 40,
        }
    }

    pub(crate) const fn current() -> Self {
        #[cfg(test)]
        {
            Self::fast_test()
        }
        #[cfg(not(test))]
        {
            Self::production()
        }
    }

    pub(crate) fn compute_delay(
        self,
        attempt: usize,
        retry_after: Option<&str>,
        url_salt: &str,
    ) -> Duration {
        let idx = attempt.min(self.base_delays_ms.len().saturating_sub(1));
        let base_ms = self.base_delays_ms.get(idx).copied().unwrap_or(1_000);
        let parsed_ra_ms = retry_after
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .map(|secs| ((secs * 1000.0).round() as u64).min(self.max_retry_after_ms));
        let effective_base_ms = match parsed_ra_ms {
            Some(0) => 0,
            Some(ms) => ms.max(base_ms).min(self.max_retry_after_ms),
            None => base_ms,
        };
        let jitter_ms = if self.max_jitter_ms == 0 {
            0
        } else {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .subsec_nanos() as u64;
            let salt = url_salt
                .bytes()
                .fold(0u64, |acc, b| {
                    acc.wrapping_mul(31).wrapping_add(u64::from(b))
                })
                .wrapping_add((attempt as u64).wrapping_mul(131));
            (nanos ^ salt) % (self.max_jitter_ms + 1)
        };
        Duration::from_millis(effective_base_ms.saturating_add(jitter_ms))
    }
}

pub(crate) const fn is_transient_chat_status(code: u16) -> bool {
    matches!(code, 429 | 502 | 503 | 504)
}

pub(crate) fn is_transient_chat_send_error(err: &reqwest::Error) -> bool {
    if err.is_timeout() || err.is_builder() || err.is_redirect() || err.is_status() {
        return false;
    }
    if err.is_connect() {
        return true;
    }
    let has_transient_msg = |s: &str| {
        let m = s.to_ascii_lowercase();
        m.contains("connection reset")
            || m.contains("connection refused")
            || m.contains("broken pipe")
            || m.contains("connection closed")
            || m.contains("incomplete message")
            || m.contains("canceled")
    };
    if has_transient_msg(&err.to_string()) {
        return true;
    }
    let mut cur: Option<&(dyn StdError + 'static)> = err.source();
    while let Some(src) = cur {
        if let Some(io_err) = src.downcast_ref::<std::io::Error>()
            && matches!(
                io_err.kind(),
                ErrorKind::ConnectionReset
                    | ErrorKind::ConnectionRefused
                    | ErrorKind::ConnectionAborted
                    | ErrorKind::BrokenPipe
                    | ErrorKind::UnexpectedEof
                    | ErrorKind::NotConnected
            )
        {
            return true;
        }
        if has_transient_msg(&src.to_string()) {
            return true;
        }
        cur = src.source();
    }
    false
}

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
