use crate::arxiv::{clean_candidate_id_segment, extract_canonical_arxiv_id_from_url};
use crate::truncate_chars;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use url::Url;

pub(crate) const MAX_PDF_FETCH_BYTES: usize = 8 * 1024 * 1024;
const MAX_PDFTOTEXT_STDOUT_BYTES: u64 = 256 * 1024;
const PDFTOTEXT_TIMEOUT: Duration = Duration::from_secs(4);
static PDF_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub(crate) fn section_aware_arxiv_excerpt(clean_full: &str, max_chars: usize) -> String {
    let clean_full = clean_full.trim();
    if clean_full.chars().count() <= max_chars {
        return clean_full.to_string();
    }
    let lower = clean_full.to_ascii_lowercase();
    let intro_pos = ["1 introduction", "i. introduction", "1. introduction"]
        .iter()
        .filter_map(|m| lower.find(m))
        .filter(|&p| p >= 120)
        .min();
    let head_cap = (max_chars * 2 / 5).clamp(700, 1150);
    let head_slice = match intro_pos {
        Some(bpos) => truncate_chars(&clean_full[..bpos], head_cap),
        None => truncate_chars(clean_full, head_cap),
    }
    .trim();

    let search_start = clean_full.ceil_char_boundary(head_slice.len().min(clean_full.len()));
    let tail_text = &clean_full[search_start..];
    let tail_lower = &lower[search_start..];
    const EMPIRICAL_HEADERS: &[&str] = &[
        "experiments and results",
        "experimental evaluation",
        "experimental results",
        "empirical evaluation",
        "experiments",
        "evaluation",
        "main results",
        "benchmark results",
        "ablation",
        "results",
    ];

    let mut best_off: Option<usize> = None;
    for kw in EMPIRICAL_HEADERS {
        if let Some(rel) = tail_lower.find(kw) {
            best_off = Some(rel);
            break;
        }
    }
    let Some(rel_off) = best_off else {
        return truncate_chars(clean_full, max_chars).to_string();
    };
    let mut start_byte = rel_off;
    while start_byte > 0 && !tail_text.is_char_boundary(start_byte) {
        start_byte -= 1;
    }
    let sep = "\n\n[Results & Evaluation]\n";
    let used = head_slice.chars().count() + sep.chars().count();
    let rem_budget = max_chars.saturating_sub(used);
    if rem_budget < 200 {
        return truncate_chars(clean_full, max_chars).to_string();
    }
    let emp_slice = truncate_chars(tail_text[start_byte..].trim(), rem_budget);
    format!("{head_slice}{sep}{emp_slice}")
}

pub(crate) fn arxiv_pdf_url_for(
    canonical_url: &str,
    preferred_html_url: Option<&str>,
) -> Option<String> {
    if let Some(pref) = preferred_html_url
        && let Ok(mut parsed) = Url::parse(pref.trim())
        && let Some(rest) = parsed.path().trim_end_matches('/').strip_prefix("/html/")
        && let Some(id) = clean_candidate_id_segment(rest)
    {
        parsed.set_path(&format!("/pdf/{id}"));
        return Some(parsed.to_string());
    }
    let id = extract_canonical_arxiv_id_from_url(canonical_url)?;
    Some(format!("https://arxiv.org/pdf/{id}"))
}

struct TempPdfGuard(PathBuf);
impl Drop for TempPdfGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

pub(crate) async fn extract_pdf_text_bounded(pdf_bytes: &[u8], max_chars: usize) -> Option<String> {
    extract_pdf_text_with_program(pdf_bytes, max_chars, std::ffi::OsStr::new("pdftotext")).await
}

pub(crate) async fn extract_pdf_text_with_program(
    pdf_bytes: &[u8],
    max_chars: usize,
    program: &std::ffi::OsStr,
) -> Option<String> {
    if pdf_bytes.len() < 8
        || pdf_bytes.len() > MAX_PDF_FETCH_BYTES
        || !pdf_bytes.starts_with(b"%PDF-")
    {
        return None;
    }
    let seq = PDF_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let tmp_path = std::env::temp_dir().join(format!(
        "research_rs_pdf_{}_{}_{}.pdf",
        std::process::id(),
        seq,
        nanos
    ));
    {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp_path).ok()?;
        f.write_all(pdf_bytes).ok()?;
    }
    let _guard = TempPdfGuard(tmp_path.clone());

    let mut child = Command::new(program)
        .args(["-enc", "UTF-8", "-nopgbrk", "-q", "-l", "20"])
        .arg(&tmp_path)
        .arg("-")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .ok()?;

    let stdout = child.stdout.take()?;
    let read_fut = async move {
        let mut buf = Vec::new();
        {
            let mut limited = stdout.take(MAX_PDFTOTEXT_STDOUT_BYTES);
            limited.read_to_end(&mut buf).await.ok()?;
        }
        if buf.len() == MAX_PDFTOTEXT_STDOUT_BYTES as usize {
            let _ = child.kill().await;
            let _ = child.wait().await;
            return Some(buf);
        }
        let status = child.wait().await.ok()?;
        status.success().then_some(buf)
    };
    let raw_bytes = tokio::time::timeout(PDFTOTEXT_TIMEOUT, read_fut)
        .await
        .ok()??;
    let raw_text = String::from_utf8_lossy(&raw_bytes);
    let collapsed = raw_text.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() < 24 {
        return None;
    }
    Some(section_aware_arxiv_excerpt(&collapsed, max_chars))
}
