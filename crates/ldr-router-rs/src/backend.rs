use crate::lock_unpoisoned;
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;

pub(crate) const SINGLE_PINNED_PROBE_MAX_COOLDOWN_S: f64 = 12.0;

#[derive(Debug, Clone)]
pub(crate) struct BackendHealth {
    pub(crate) cooldown_until: Option<Instant>,
    pub(crate) consecutive_failures: u32,
    pub(crate) last_status: Option<u16>,
    pub(crate) ewma_ms: f64,
    pub(crate) last_error: String,
    pub(crate) calls: u64,
    pub(crate) tokens: u64,
    pub(crate) chunks: u64,
    pub(crate) last_probe_ok: Option<Instant>,
}

impl Default for BackendHealth {
    fn default() -> Self {
        Self {
            cooldown_until: None,
            consecutive_failures: 0,
            last_status: None,
            ewma_ms: 0.0,
            last_error: String::new(),
            calls: 0,
            tokens: 0,
            chunks: 0,
            last_probe_ok: None,
        }
    }
}

#[derive(Clone)]
pub(crate) struct Backend {
    pub(crate) name: String,
    pub(crate) base_url: String,
    pub(crate) model: String,
    pub(crate) api_key: String,
    pub(crate) timeout_s: u64,
    pub(crate) cooldown_s: f64,
    pub(crate) circuit_open_threshold: u32,
    pub(crate) max_retries: usize,
    pub(crate) semaphore: Option<Arc<Semaphore>>,
    pub(crate) health: Arc<Mutex<BackendHealth>>,
}

impl Backend {
    pub(crate) fn is_available(&self, now: Instant) -> bool {
        if self.base_url.is_empty() {
            return false;
        }
        let h = lock_unpoisoned(&self.health);
        h.cooldown_until.is_none_or(|t| now >= t)
    }

    pub(crate) fn is_hard_blocked(&self) -> bool {
        let h = lock_unpoisoned(&self.health);
        matches!(h.last_status, Some(401..=403))
    }

    pub(crate) fn cooldown_deadline(&self) -> Option<Instant> {
        lock_unpoisoned(&self.health).cooldown_until
    }

    pub(crate) fn tripped_since(&self, now: Instant, recovery: bool, pre_failures: u32) -> bool {
        if self.is_available(now) {
            return false;
        }
        let hard_blocked = self.is_hard_blocked();
        let h = lock_unpoisoned(&self.health);
        if recovery {
            hard_blocked || h.consecutive_failures != pre_failures
        } else {
            // Queued waiters skip only on hard auth/billing/429 trips; transient
            // 5xx/stream/probe failures must not reject already-queued requests.
            hard_blocked || matches!(h.last_status, Some(402 | 429))
        }
    }

    pub(crate) fn mark_failure(&self, err: &str, status: Option<u16>, now: Instant) {
        self.mark_failure_capped(err, status, now, None);
    }

    pub(crate) fn mark_failure_capped(
        &self,
        err: &str,
        status: Option<u16>,
        now: Instant,
        max_cooldown_s: Option<f64>,
    ) {
        let mut h = lock_unpoisoned(&self.health);
        h.last_error = err.to_string();
        h.last_status = status;
        h.consecutive_failures += 1;
        let cd = if status == Some(402) {
            3600.0
        } else if matches!(status, Some(401 | 403)) {
            300.0
        } else {
            let raw = if h.consecutive_failures >= self.circuit_open_threshold {
                let exp = (h.consecutive_failures - self.circuit_open_threshold + 1).min(8);
                (self.cooldown_s * (1u32 << exp) as f64).min(600.0)
            } else {
                self.cooldown_s
            };
            match max_cooldown_s {
                Some(cap) => raw.min(cap),
                None => raw,
            }
        };
        h.cooldown_until = Some(now + Duration::from_secs_f64(cd));
        h.last_probe_ok = None;
    }

    pub(crate) fn mark_success(&self, elapsed_ms: f64) {
        let mut h = lock_unpoisoned(&self.health);
        h.cooldown_until = None;
        h.consecutive_failures = 0;
        h.last_status = Some(200);
        h.last_error.clear();
        h.ewma_ms = if h.ewma_ms == 0.0 {
            elapsed_ms
        } else {
            0.3 * elapsed_ms + 0.7 * h.ewma_ms
        };
    }

    pub(crate) fn record_completion(&self, tok_delta: u64) {
        let mut h = lock_unpoisoned(&self.health);
        h.calls += 1;
        h.tokens += tok_delta;
    }

    pub(crate) fn record_stream_completion(&self, chunk_delta: u64) {
        let mut h = lock_unpoisoned(&self.health);
        h.calls += 1;
        h.chunks += chunk_delta;
    }

    pub(crate) fn snapshot(&self) -> Value {
        self.snapshot_with_options(true)
    }

    pub(crate) fn public_snapshot(&self) -> Value {
        self.snapshot_with_options(false)
    }

    fn snapshot_with_options(&self, include_error: bool) -> Value {
        let now = Instant::now();
        let h = lock_unpoisoned(&self.health);
        let rem = h
            .cooldown_until
            .and_then(|t| t.checked_duration_since(now))
            .map(|d| (d.as_secs_f64() * 10.0).round() / 10.0)
            .unwrap_or(0.0);
        let available = !self.base_url.is_empty() && rem == 0.0;
        let circuit_open = !available
            && (h.consecutive_failures >= self.circuit_open_threshold
                || matches!(h.last_status, Some(401..=403)));
        let mut obj = json!({
            "name": self.name,
            "model": self.model,
            "available": available,
            "cooldown_remaining_s": rem,
            "consecutive_failures": h.consecutive_failures,
            "circuit_open": circuit_open,
            "ewma_ms": (h.ewma_ms * 10.0).round() / 10.0,
            "calls": h.calls,
            "tokens": h.tokens,
            "chunks": h.chunks,
        });
        if include_error && let Some(map) = obj.as_object_mut() {
            map.insert(
                "last_error".to_string(),
                Value::String(h.last_error.clone()),
            );
        }
        obj
    }
}
