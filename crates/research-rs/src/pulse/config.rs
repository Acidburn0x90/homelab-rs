use std::collections::HashSet;
use std::fs;
use std::future::Future;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};

use homelab_core::is_public_unicast_ip;

use super::{EMBEDDED_FEEDS_TOML, FeedConfig, FeedsFile};

pub(super) fn load_feeds_toml_from(
    explicit_path: Option<&Path>,
    env_override: Option<&str>,
    home: Option<&Path>,
    cwd: &Path,
) -> Result<(String, String), String> {
    if let Some(p) = explicit_path {
        let content = fs::read_to_string(p)
            .map_err(|e| format!("cannot read feeds file {}: {e}", p.display()))?;
        return Ok((p.display().to_string(), content));
    }
    if let Some(raw) = env_override.map(str::trim).filter(|s| !s.is_empty()) {
        let p = PathBuf::from(raw);
        let content = fs::read_to_string(&p)
            .map_err(|e| format!("cannot read feeds file {}: {e}", p.display()))?;
        return Ok((p.display().to_string(), content));
    }
    if let Some(h) = home {
        let configured = h.join(".config/research-rs/feeds.toml");
        if configured.exists() {
            let content = fs::read_to_string(&configured)
                .map_err(|e| format!("cannot read feeds file {}: {e}", configured.display()))?;
            return Ok((configured.display().to_string(), content));
        }
    }
    for rel in ["crates/research-rs/feeds.toml", "feeds.toml"] {
        let candidate = cwd.join(rel);
        if candidate.exists() {
            let content = fs::read_to_string(&candidate)
                .map_err(|e| format!("cannot read feeds file {}: {e}", candidate.display()))?;
            return Ok((candidate.display().to_string(), content));
        }
    }
    Ok((
        "<embedded feeds.toml>".to_string(),
        EMBEDDED_FEEDS_TOML.to_string(),
    ))
}

pub(super) fn load_feeds_toml(explicit_path: Option<&Path>) -> Result<(String, String), String> {
    let env_override = std::env::var("RESEARCH_PULSE_FEEDS").ok();
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    load_feeds_toml_from(
        explicit_path,
        env_override.as_deref(),
        home.as_deref(),
        &cwd,
    )
}

pub(crate) fn parse_feeds_toml(content: &str) -> Result<Vec<FeedConfig>, String> {
    let parsed: FeedsFile = toml::from_str(content).map_err(|e| e.to_string())?;
    let mut seen = HashSet::new();
    let mut feeds = Vec::with_capacity(parsed.feeds.len());
    for feed in parsed.feeds {
        let url = feed.url.trim().to_string();
        if url.is_empty() || !seen.insert(url.clone()) {
            continue;
        }
        feeds.push(FeedConfig {
            name: feed
                .name
                .map(|n| n.trim().to_string())
                .filter(|n| !n.is_empty()),
            url,
            category: feed.category,
        });
    }
    Ok(feeds)
}

pub(super) async fn default_dns_resolve(
    host: String,
    port: u16,
) -> Result<Vec<SocketAddr>, String> {
    tokio::net::lookup_host((host.as_str(), port))
        .await
        .map(|iter| iter.collect())
        .map_err(|e| format!("DNS resolution failed for {host}: {e}"))
}

fn check_ip_allowed(ip: IpAddr, allow_loopback: bool, label: &str) -> Result<(), String> {
    if allow_loopback && ip.is_loopback() {
        return Ok(());
    }
    if !is_public_unicast_ip(ip) {
        return Err(format!("non-public feed address blocked for {label}: {ip}"));
    }
    Ok(())
}

pub(super) async fn resolve_and_validate_feed_url<F, Fut>(
    url: &url::Url,
    allow_loopback: bool,
    resolver: &F,
) -> Result<(Option<String>, Vec<SocketAddr>), String>
where
    F: Fn(String, u16) -> Fut,
    Fut: Future<Output = Result<Vec<SocketAddr>, String>>,
{
    match url.scheme() {
        "http" | "https" => {}
        other => return Err(format!("unsupported scheme: {other}")),
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err("credentials in feed URL are not allowed".to_string());
    }
    let port = url.port_or_known_default().unwrap_or(80);
    let Some(host) = url.host() else {
        return Err("feed URL has no host".to_string());
    };
    match host {
        url::Host::Ipv4(v4) => {
            let ip = IpAddr::V4(v4);
            check_ip_allowed(ip, allow_loopback, &ip.to_string())?;
            Ok((None, vec![SocketAddr::new(ip, port)]))
        }
        url::Host::Ipv6(v6) => {
            let ip = IpAddr::V6(v6);
            check_ip_allowed(ip, allow_loopback, &ip.to_string())?;
            Ok((None, vec![SocketAddr::new(ip, port)]))
        }
        url::Host::Domain(domain) => {
            let lowered = domain.to_ascii_lowercase();
            let blocked_local = lowered == "localhost"
                || lowered.ends_with(".localhost")
                || lowered.ends_with(".local")
                || lowered.ends_with(".internal");
            if blocked_local && !(allow_loopback && lowered == "localhost") {
                return Err(format!("local hostname blocked: {domain}"));
            }
            let addrs = resolver(domain.to_string(), port).await?;
            if addrs.is_empty() {
                return Err(format!("DNS resolution returned no addresses for {domain}"));
            }
            for addr in &addrs {
                check_ip_allowed(addr.ip(), allow_loopback, domain)?;
            }
            Ok((Some(domain.to_string()), addrs))
        }
    }
}

#[cfg(test)]
pub(crate) async fn is_safe_feed_url(url_str: &str) -> bool {
    match url::Url::parse(url_str.trim()) {
        Ok(url) => resolve_and_validate_feed_url(&url, false, &default_dns_resolve)
            .await
            .is_ok(),
        Err(_) => false,
    }
}
