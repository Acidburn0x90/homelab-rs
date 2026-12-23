use homelab_core::{ToolEntry, atomic_write, parse_registry_toml};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::io::{self, Read};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{self, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

const VERIFY_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_CMD_OUTPUT_BYTES: u64 = 65_536;
const ATLAS_MAX_LINES: usize = 100;
const ATLAS_MAX_BYTES: usize = 6144;

#[derive(Debug, Clone, Serialize)]
struct ScoredTool {
    #[serde(flatten)]
    entry: ToolEntry,
    score: f64,
}

#[derive(Debug, Clone, Serialize)]
struct VerifyCheck {
    name: String,
    path: String,
    resolved_path: Option<String>,
    path_ok: bool,
    test_ran: bool,
    test_ok: Option<bool>,
    exit_code: Option<i32>,
    timed_out: bool,
    passed: bool,
    message: String,
}

#[derive(Debug, Clone, Serialize)]
struct VerifyReport {
    total: usize,
    passed: usize,
    failed: usize,
    checks: Vec<VerifyCheck>,
}

fn default_registry_path() -> PathBuf {
    if let Ok(val) = env::var("TOOL_VAULT_REGISTRY")
        && !val.trim().is_empty()
    {
        return PathBuf::from(val.trim());
    }
    let home = env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join("Sync").join("antigravity").join("registry.toml")
}

fn load_registry(path: &Path) -> Result<Vec<ToolEntry>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read registry {}: {e}", path.display()))?;
    parse_registry_toml(&raw)
        .map_err(|e| format!("failed to parse registry {}: {e}", path.display()))
}

fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let lower = text.to_ascii_lowercase();
    for part in lower.split(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_') {
        if part.is_empty() {
            continue;
        }
        tokens.push(part.to_string());
        if part.contains('-') || part.contains('_') {
            for sub in part.split(['-', '_']) {
                if sub.len() >= 2 {
                    tokens.push(sub.to_string());
                }
            }
        }
    }
    tokens
}

fn find_tools(entries: &[ToolEntry], query: &str, limit: usize) -> Vec<ScoredTool> {
    let q_lower = query.trim().to_ascii_lowercase();
    let q_tokens: Vec<String> = {
        let mut seen = HashSet::new();
        tokenize(query)
            .into_iter()
            .filter(|t| seen.insert(t.clone()))
            .collect()
    };
    if q_tokens.is_empty() || entries.is_empty() {
        return Vec::new();
    }

    type DocFields = (
        Vec<String>,
        Vec<String>,
        Vec<String>,
        Vec<String>,
        Vec<String>,
    );
    let n_docs = entries.len() as f64;
    let doc_fields: Vec<DocFields> = entries
        .iter()
        .map(|e| {
            (
                tokenize(&e.name),
                tokenize(&e.domain),
                tokenize(&e.tags.join(" ")),
                tokenize(&e.summary),
                tokenize(&e.contract),
            )
        })
        .collect();

    let mut df: HashMap<String, usize> = HashMap::new();
    for (name_t, domain_t, tags_t, sum_t, con_t) in &doc_fields {
        let mut doc_set: HashSet<&str> = HashSet::new();
        for tok in name_t
            .iter()
            .chain(domain_t.iter())
            .chain(tags_t.iter())
            .chain(sum_t.iter())
            .chain(con_t.iter())
        {
            doc_set.insert(tok.as_str());
        }
        for tok in &q_tokens {
            if doc_set.contains(tok.as_str()) {
                *df.entry(tok.clone()).or_insert(0) += 1;
            }
        }
    }

    let avg_dl = {
        let total: usize = doc_fields
            .iter()
            .map(|(a, b, c, d, e)| a.len() + b.len() + c.len() + d.len() + e.len())
            .sum();
        (total as f64 / n_docs).max(1.0)
    };

    let k1 = 1.2_f64;
    let b = 0.4_f64;

    let mut scored = Vec::new();
    for (entry, (name_t, domain_t, tags_t, sum_t, con_t)) in entries.iter().zip(doc_fields.iter()) {
        let dl = (name_t.len() + domain_t.len() + tags_t.len() + sum_t.len() + con_t.len()) as f64;
        let len_norm = k1 * (1.0 - b + b * (dl / avg_dl));
        let mut score = 0.0_f64;

        let name_lower = entry.name.to_ascii_lowercase();
        if name_lower == q_lower {
            score += 6.0;
        } else if name_lower.contains(&q_lower) && q_lower.len() >= 2 {
            score += 2.5;
        }

        for tok in &q_tokens {
            let doc_freq = *df.get(tok).unwrap_or(&0) as f64;
            let idf = ((n_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0).ln();

            let tf_name = name_t.iter().filter(|t| *t == tok).count() as f64;
            let tf_domain = domain_t.iter().filter(|t| *t == tok).count() as f64;
            let tf_tags = tags_t.iter().filter(|t| *t == tok).count() as f64;
            let tf_sum = sum_t.iter().filter(|t| *t == tok).count() as f64;
            let tf_con = con_t.iter().filter(|t| *t == tok).count() as f64;

            let weighted_tf =
                6.0 * tf_name + 4.0 * tf_tags + 3.0 * tf_domain + 2.0 * tf_sum + 1.5 * tf_con;

            if weighted_tf > 0.0 {
                score += idf * (weighted_tf * (k1 + 1.0)) / (weighted_tf + len_norm);
            }
        }

        if score > 0.0 {
            let rounded = (score * 10000.0).round() / 10000.0;
            scored.push(ScoredTool {
                entry: entry.clone(),
                score: rounded,
            });
        }
    }

    scored.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.entry.name.cmp(&b.entry.name))
    });
    scored.truncate(limit.max(1));
    scored
}

fn expand_tilde(path_str: &str) -> PathBuf {
    if let Some(rest) = path_str.strip_prefix("~/") {
        let home = env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        home.join(rest)
    } else if path_str == "~" {
        env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
    } else {
        PathBuf::from(path_str)
    }
}

fn resolve_tool_path(raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let expanded = expand_tilde(trimmed);
    if trimmed.contains('/') {
        return if expanded.exists() {
            Some(expanded)
        } else {
            None
        };
    }

    // Bare command name: fall back to `$PATH` lookup.
    if let Ok(path_env) = env::var("PATH") {
        for dir in env::split_paths(&path_env) {
            let candidate = dir.join(trimmed);
            if let Ok(meta) = fs::metadata(&candidate)
                && meta.is_file()
                && (meta.permissions().mode() & 0o111 != 0)
            {
                return Some(candidate);
            }
        }
    }
    if expanded.exists() {
        Some(expanded)
    } else {
        None
    }
}

#[cfg(unix)]
fn kill_process_group(pgid: u32) {
    unsafe extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    const SIGKILL: i32 = 9;
    if pgid > 1
        && let Ok(pid) = i32::try_from(pgid)
    {
        // SAFETY: Negative pid targets the dedicated process group created via process_group(0).
        unsafe {
            let _ = kill(-pid, SIGKILL);
        }
    }
}

fn run_shell_with_timeout(cmd: &str, timeout: Duration) -> (bool, Option<i32>, bool, String) {
    let mut child = match Command::new("sh")
        .arg("-c")
        .arg(cmd)
        .process_group(0)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return (false, None, false, format!("spawn failed: {e}")),
    };

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdout_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut r) = stdout_pipe {
            let _ = r.by_ref().take(MAX_CMD_OUTPUT_BYTES).read_to_end(&mut buf);
            let _ = io::copy(&mut r, &mut io::sink());
        }
        buf
    });
    let stderr_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut r) = stderr_pipe {
            let _ = r.by_ref().take(MAX_CMD_OUTPUT_BYTES).read_to_end(&mut buf);
            let _ = io::copy(&mut r, &mut io::sink());
        }
        buf
    });

    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let _ = stdout_handle.join();
                let stderr_bytes = stderr_handle.join().unwrap_or_default();
                let code = status.code();
                if status.success() {
                    return (true, code, false, "ok".to_string());
                }
                let err_tail = String::from_utf8_lossy(&stderr_bytes)
                    .trim()
                    .chars()
                    .take(200)
                    .collect::<String>();
                let msg = if err_tail.is_empty() {
                    format!("test_cmd exited with code {}", code.unwrap_or(-1))
                } else {
                    format!("test_cmd exited {}: {err_tail}", code.unwrap_or(-1))
                };
                return (false, code, false, msg);
            }
            Ok(None) => {
                if start.elapsed() >= timeout {
                    kill_process_group(child.id());
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = stdout_handle.join();
                    let _ = stderr_handle.join();
                    return (
                        false,
                        None,
                        true,
                        format!("test_cmd timed out after {}s", timeout.as_secs()),
                    );
                }
                thread::sleep(Duration::from_millis(25));
            }
            Err(e) => {
                kill_process_group(child.id());
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_handle.join();
                let _ = stderr_handle.join();
                return (false, None, false, format!("wait failed: {e}"));
            }
        }
    }
}

fn is_r2_or_higher(proof_rung: &str) -> bool {
    let trimmed = proof_rung.trim();
    let num = trimmed
        .strip_prefix('R')
        .or_else(|| trimmed.strip_prefix('r'))
        .unwrap_or(trimmed);
    num.parse::<u32>().is_ok_and(|r| r >= 2)
}

fn is_smoke_only_test_cmd(cmd: &str) -> bool {
    let lower = cmd.to_ascii_lowercase();
    let has_token = |pat: &str| lower.contains(pat);
    has_token("--help")
        || has_token("--version")
        || has_token("py_compile")
        || has_token("bash -n")
        || has_token("sh -n")
        || has_token("test -x")
}

fn verify_tools(
    entries: &[ToolEntry],
    name_filter: Option<&str>,
    run_tests: bool,
    timeout: Duration,
) -> Result<VerifyReport, String> {
    let selected: Vec<&ToolEntry> = if let Some(target) = name_filter {
        let matches: Vec<&ToolEntry> = entries
            .iter()
            .filter(|e| e.name.eq_ignore_ascii_case(target))
            .collect();
        if matches.is_empty() {
            return Err(format!("tool '{target}' not found in registry"));
        }
        matches
    } else {
        entries.iter().collect()
    };

    let mut checks = Vec::with_capacity(selected.len());
    let mut passed_count = 0usize;
    let mut failed_count = 0usize;

    for entry in selected {
        let resolved = resolve_tool_path(&entry.path);
        let path_ok = resolved.is_some();

        let smoke_rejected = run_tests
            && is_r2_or_higher(&entry.proof_rung)
            && is_smoke_only_test_cmd(&entry.test_cmd);

        let (test_ran, test_ok, exit_code, timed_out, test_msg) = if smoke_rejected {
            (
                false,
                Some(false),
                None,
                false,
                format!(
                    "proof_rung {} forbids smoke-only test_cmd: '{}'",
                    entry.proof_rung,
                    entry.test_cmd.trim()
                ),
            )
        } else if run_tests && !entry.test_cmd.trim().is_empty() {
            let (ok, code, to, msg) = run_shell_with_timeout(&entry.test_cmd, timeout);
            (true, Some(ok), code, to, msg)
        } else {
            (false, None, None, false, String::new())
        };

        let overall_ok = path_ok && test_ok.unwrap_or(true);
        let message = if smoke_rejected {
            test_msg
        } else if !path_ok && test_ran && test_ok == Some(false) {
            format!("missing path '{}'; {test_msg}", entry.path)
        } else if !path_ok {
            format!("missing path '{}'", entry.path)
        } else if test_ran && test_ok == Some(false) {
            test_msg
        } else if test_ran {
            "path and test_cmd ok".to_string()
        } else {
            "path ok".to_string()
        };

        if overall_ok {
            passed_count += 1;
        } else {
            failed_count += 1;
        }

        checks.push(VerifyCheck {
            name: entry.name.clone(),
            path: entry.path.clone(),
            resolved_path: resolved.map(|p| p.display().to_string()),
            path_ok,
            test_ran,
            test_ok,
            exit_code,
            timed_out,
            passed: overall_ok,
            message,
        });
    }

    Ok(VerifyReport {
        total: checks.len(),
        passed: passed_count,
        failed: failed_count,
        checks,
    })
}

fn sanitize_cell(s: &str, max_chars: usize) -> String {
    let cleaned = s.replace('|', "/").replace(['\n', '\r'], " ");
    let trimmed = cleaned.trim();
    if trimmed.chars().count() <= max_chars {
        trimmed.to_string()
    } else {
        let mut out: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn render_atlas_markdown(entries: &[ToolEntry]) -> String {
    let header = [
        "---",
        "id: tool-vault",
        "title: \"Vetted Function & Program Vault\"",
        "layer: L2",
        "domain: identity-and-agents",
        "summary: \"Compact router to vetted CLI tools and homelab programs registered in registry.toml.\"",
        "status: verified",
        "private: false",
        "updated: \"2026-12-22\"",
        "parents: [\"[[10-identity-and-agents/_index|Identity & Agents]]\"]",
        "cites: []",
        "supports: []",
        "contradicts: []",
        "applies_to: []",
        "confidence: 1.0",
        "---",
        "# Vetted Function & Program Vault",
        "",
        "Source of truth: `~/Sync/antigravity/registry.toml` (`vault-ctl list`, `vault-ctl find <q>`).",
        "",
        "| Tool | Domain | Rung | Summary |",
        "| --- | --- | --- | --- |",
    ]
    .join("\n");

    let mut out = String::from(&header);
    out.push('\n');

    let reserve_lines = 4usize; // optional overflow note + blank + trailing line
    let reserve_bytes = 128usize;
    let mut rendered = 0usize;

    let mut sorted: Vec<&ToolEntry> = entries.iter().collect();
    sorted.sort_by(|a, b| a.domain.cmp(&b.domain).then_with(|| a.name.cmp(&b.name)));

    for (line_count, entry) in (header.lines().count()..).zip(sorted.iter()) {
        let row = format!(
            "| `{}` | {} | {} | {} |\n",
            sanitize_cell(&entry.name, 28),
            sanitize_cell(&entry.domain, 20),
            sanitize_cell(&entry.proof_rung, 6),
            sanitize_cell(&entry.summary, 68),
        );
        if line_count + 1 + reserve_lines > ATLAS_MAX_LINES
            || out.len() + row.len() + reserve_bytes > ATLAS_MAX_BYTES
        {
            break;
        }
        out.push_str(&row);
        rendered += 1;
    }

    if rendered < sorted.len() {
        let remaining = sorted.len() - rendered;
        out.push_str(&format!(
            "\n*Showing {rendered}/{} entries ({remaining} more via `vault-ctl list --json`).*\n",
            sorted.len()
        ));
    }

    out
}

fn print_help() {
    eprintln!(
        "vault-ctl — Deterministic tool vault registry CLI\n\
         Usage:\n\
           vault-ctl list [--domain <d>] [--registry <path>] [--json]\n\
           vault-ctl find <query> [--limit N] [--registry <path>] [--json]\n\
           vault-ctl verify [--name <tool>] [--paths-only] [--all] [--registry <path>] [--json]\n\
           vault-ctl render-atlas <out_md_path> [--registry <path>]"
    );
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(sub) = args.first().map(String::as_str) else {
        print_help();
        process::exit(2);
    };

    match sub {
        "-h" | "--help" => print_help(),
        "list" => cmd_list(&args[1..]),
        "find" => cmd_find(&args[1..]),
        "verify" => cmd_verify(&args[1..]),
        "render-atlas" => cmd_render_atlas(&args[1..]),
        other => {
            eprintln!("vault-ctl: unknown subcommand '{other}'");
            print_help();
            process::exit(2);
        }
    }
}

fn cmd_list(args: &[String]) {
    let mut domain: Option<String> = None;
    let mut registry = default_registry_path();
    let mut as_json = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--domain" if i + 1 < args.len() => {
                domain = Some(args[i + 1].clone());
                i += 2;
            }
            "--registry" if i + 1 < args.len() => {
                registry = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            "-h" | "--help" => {
                print_help();
                return;
            }
            other => {
                eprintln!("vault-ctl list: unknown arg '{other}'");
                process::exit(2);
            }
        }
    }

    let entries = match load_registry(&registry) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("vault-ctl: {err}");
            process::exit(1);
        }
    };

    let filtered: Vec<&ToolEntry> = entries
        .iter()
        .filter(|e| match &domain {
            Some(d) => e.domain.eq_ignore_ascii_case(d),
            None => true,
        })
        .collect();

    if as_json {
        match serde_json::to_string_pretty(&filtered) {
            Ok(s) => println!("{s}"),
            Err(err) => {
                eprintln!("vault-ctl: failed to serialize json: {err}");
                process::exit(1);
            }
        }
    } else {
        for e in filtered {
            println!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}",
                e.name, e.kind, e.domain, e.host, e.proof_rung, e.path, e.summary
            );
        }
    }
}

fn cmd_find(args: &[String]) {
    let mut query_parts: Vec<String> = Vec::new();
    let mut limit = 8usize;
    let mut registry = default_registry_path();
    let mut as_json = false;
    let mut after_dd = false;
    let mut i = 0usize;
    while i < args.len() {
        if after_dd {
            query_parts.push(args[i].clone());
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--" => {
                after_dd = true;
                i += 1;
            }
            "--limit" if i + 1 < args.len() => {
                limit = args[i + 1].parse::<usize>().unwrap_or(8).clamp(1, 200);
                i += 2;
            }
            "--registry" if i + 1 < args.len() => {
                registry = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            "-h" | "--help" => {
                print_help();
                return;
            }
            s if !s.starts_with('-') => {
                query_parts.push(s.to_string());
                i += 1;
            }
            other => {
                eprintln!("vault-ctl find: unknown arg '{other}'");
                process::exit(2);
            }
        }
    }

    let query = query_parts.join(" ");
    if query.trim().is_empty() {
        eprintln!("vault-ctl find: missing <query>");
        process::exit(2);
    }

    let entries = match load_registry(&registry) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("vault-ctl: {err}");
            process::exit(1);
        }
    };

    let hits = find_tools(&entries, &query, limit);
    if as_json {
        match serde_json::to_string_pretty(&hits) {
            Ok(s) => println!("{s}"),
            Err(err) => {
                eprintln!("vault-ctl: failed to serialize json: {err}");
                process::exit(1);
            }
        }
    } else {
        for h in hits {
            println!(
                "{:.4}\t{}\t{}\t{}\t{}",
                h.score, h.entry.name, h.entry.domain, h.entry.path, h.entry.summary
            );
        }
    }
}

struct VerifyOptions {
    name: Option<String>,
    run_tests: bool,
    registry: PathBuf,
    as_json: bool,
    show_help: bool,
}

fn parse_verify_args(args: &[String]) -> Result<VerifyOptions, String> {
    let mut opts = VerifyOptions {
        name: None,
        run_tests: true,
        registry: default_registry_path(),
        as_json: false,
        show_help: false,
    };
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--name" if i + 1 < args.len() => {
                opts.name = Some(args[i + 1].clone());
                i += 2;
            }
            "--all" => {
                // Backward-compatible no-op: tests now run by default.
                opts.run_tests = true;
                i += 1;
            }
            "--paths-only" => {
                opts.run_tests = false;
                i += 1;
            }
            "--registry" if i + 1 < args.len() => {
                opts.registry = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--json" => {
                opts.as_json = true;
                i += 1;
            }
            "-h" | "--help" => {
                opts.show_help = true;
                return Ok(opts);
            }
            other => {
                return Err(format!("vault-ctl verify: unknown arg '{other}'"));
            }
        }
    }
    Ok(opts)
}

fn cmd_verify(args: &[String]) {
    let opts = match parse_verify_args(args) {
        Ok(o) => o,
        Err(err) => {
            eprintln!("{err}");
            process::exit(2);
        }
    };
    if opts.show_help {
        print_help();
        return;
    }

    let entries = match load_registry(&opts.registry) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("vault-ctl: {err}");
            process::exit(1);
        }
    };

    let report = match verify_tools(
        &entries,
        opts.name.as_deref(),
        opts.run_tests,
        VERIFY_TIMEOUT,
    ) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("vault-ctl verify: {err}");
            process::exit(1);
        }
    };

    if opts.as_json {
        match serde_json::to_string_pretty(&report) {
            Ok(s) => println!("{s}"),
            Err(err) => {
                eprintln!("vault-ctl: failed to serialize json: {err}");
                process::exit(1);
            }
        }
    } else {
        for c in &report.checks {
            let status = if c.passed { "PASS" } else { "FAIL" };
            println!("{status}\t{}\t{}", c.name, c.message);
        }
        println!(
            "Summary: {}/{} passed, {} failed",
            report.passed, report.total, report.failed
        );
    }

    if report.failed > 0 {
        process::exit(1);
    }
}

fn cmd_render_atlas(args: &[String]) {
    let mut out_path: Option<PathBuf> = None;
    let mut registry = default_registry_path();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--registry" if i + 1 < args.len() => {
                registry = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "-h" | "--help" => {
                print_help();
                return;
            }
            s if !s.starts_with('-') && out_path.is_none() => {
                out_path = Some(PathBuf::from(s));
                i += 1;
            }
            other => {
                eprintln!("vault-ctl render-atlas: unknown arg '{other}'");
                process::exit(2);
            }
        }
    }

    let Some(target) = out_path else {
        eprintln!("vault-ctl render-atlas: missing <out_md_path>");
        process::exit(2);
    };

    let entries = match load_registry(&registry) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("vault-ctl: {err}");
            process::exit(1);
        }
    };

    let md = render_atlas_markdown(&entries);
    if let Err(err) = atomic_write(&target, md.as_bytes()) {
        eprintln!(
            "vault-ctl render-atlas: failed to write {}: {err}",
            target.display()
        );
        process::exit(1);
    }
    eprintln!(
        "rendered {} ({} entries, {} lines, {} bytes)",
        target.display(),
        entries.len(),
        md.lines().count(),
        md.len()
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use homelab_core::parse_frontmatter;

    fn sample_entries() -> Vec<ToolEntry> {
        vec![
            ToolEntry {
                name: "rg".into(),
                kind: "cli".into(),
                domain: "search".into(),
                path: "rg".into(),
                host: "local".into(),
                proof_rung: "R4".into(),
                summary: "Ultra-fast regex code search".into(),
                contract: "rg -n <pattern> <path>".into(),
                test_cmd: "rg --version".into(),
                tags: vec!["search".into(), "regex".into(), "grep".into()],
            },
            ToolEntry {
                name: "hyperfine".into(),
                kind: "cli".into(),
                domain: "profiling".into(),
                path: "hyperfine".into(),
                host: "local".into(),
                proof_rung: "R4".into(),
                summary: "Command-line benchmarking tool".into(),
                contract: "hyperfine '<cmd>'".into(),
                test_cmd: "hyperfine --version".into(),
                tags: vec!["benchmark".into(), "perf".into()],
            },
            ToolEntry {
                name: "atlas-rs".into(),
                kind: "binary".into(),
                domain: "knowledge".into(),
                path: "/nonexistent/atlas-rs-missing-binary".into(),
                host: "local".into(),
                proof_rung: "R3".into(),
                summary: "Atlas vault linter and PPR graph search".into(),
                contract: "atlas-rs search <query> --json".into(),
                test_cmd: "".into(),
                tags: vec!["atlas".into(), "search".into(), "obsidian".into()],
            },
        ]
    }

    #[test]
    fn test_find_ranking_prioritizes_name_and_tags() {
        let entries = sample_entries();
        let hits = find_tools(&entries, "regex search", 8);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].entry.name, "rg");
        assert!(hits[0].score > hits[1].score);

        let hits2 = find_tools(&entries, "benchmark", 8);
        assert_eq!(hits2.len(), 1);
        assert_eq!(hits2[0].entry.name, "hyperfine");

        let exact = find_tools(&entries, "atlas-rs", 8);
        assert_eq!(exact[0].entry.name, "atlas-rs");

        let none = find_tools(&entries, "zzznomatch", 8);
        assert!(none.is_empty());
    }

    #[test]
    fn test_verify_missing_path_fails_and_existing_passes() {
        let entries = vec![
            ToolEntry {
                name: "sh".into(),
                kind: "cli".into(),
                domain: "core".into(),
                path: "sh".into(),
                host: "local".into(),
                proof_rung: "R4".into(),
                summary: "POSIX shell".into(),
                contract: "sh -c <cmd>".into(),
                test_cmd: "exit 0".into(),
                tags: vec![],
            },
            ToolEntry {
                name: "ghost".into(),
                kind: "binary".into(),
                domain: "core".into(),
                path: "/definitely/does/not/exist/ghost-tool".into(),
                host: "local".into(),
                proof_rung: "R1".into(),
                summary: "Missing tool".into(),
                contract: "".into(),
                test_cmd: "exit 1".into(),
                tags: vec![],
            },
        ];

        // Without run_tests, test_cmd is NOT executed; only path checked.
        let report = verify_tools(&entries, None, false, Duration::from_secs(5)).unwrap();
        assert_eq!(report.total, 2);
        assert_eq!(report.passed, 1);
        assert_eq!(report.failed, 1);
        assert!(!report.checks[0].test_ran);
        assert!(!report.checks[1].test_ran);
        assert!(!report.checks[1].path_ok);

        // With --name on sh, test_cmd runs and passes.
        let sh_report = verify_tools(&entries, Some("sh"), true, Duration::from_secs(5)).unwrap();
        assert_eq!(sh_report.passed, 1);
        assert_eq!(sh_report.failed, 0);
        assert!(sh_report.checks[0].test_ran);
        assert_eq!(sh_report.checks[0].test_ok, Some(true));

        // Unknown tool name errors.
        assert!(verify_tools(&entries, Some("nope"), true, Duration::from_secs(5)).is_err());
    }

    #[test]
    fn test_render_atlas_frontmatter_and_line_budget() {
        let mut entries = sample_entries();
        // Add 120 entries to verify hard <= 100 line & <= 6144 byte cap.
        for i in 0..120 {
            entries.push(ToolEntry {
                name: format!("tool-{i:03}"),
                kind: "cli".into(),
                domain: "systems".into(),
                path: format!("tool-{i:03}"),
                host: "local".into(),
                proof_rung: "R2".into(),
                summary: "A deterministic vetted utility program for homelab automation".into(),
                contract: "".into(),
                test_cmd: "".into(),
                tags: vec!["util".into()],
            });
        }

        let md = render_atlas_markdown(&entries);
        let line_count = md.lines().count();
        assert!(
            line_count <= ATLAS_MAX_LINES,
            "line count {line_count} > 100"
        );
        assert!(
            md.len() <= ATLAS_MAX_BYTES,
            "byte count {} > 6144",
            md.len()
        );

        let (fm, body) = parse_frontmatter(&md);
        let missing = homelab_core::missing_atlas_frontmatter_keys(&fm);
        assert!(missing.is_empty(), "missing frontmatter keys: {missing:?}");
        assert_eq!(fm.get("id").map(String::as_str), Some("tool-vault"));
        assert_eq!(fm.get("layer").map(String::as_str), Some("L2"));
        assert_eq!(
            fm.get("domain").map(String::as_str),
            Some("identity-and-agents")
        );
        assert_eq!(fm.get("status").map(String::as_str), Some("verified"));
        assert_eq!(fm.get("private").map(String::as_str), Some("false"));
        assert!(body.contains("Vetted Function & Program Vault"));
    }

    #[test]
    fn test_verify_runs_tests_by_default_and_rejects_smoke_only_r2_entries() {
        // Default verify CLI args must run tests unless --paths-only is explicitly passed.
        let empty_args: Vec<String> = vec![];
        let opts_default = parse_verify_args(&empty_args).unwrap();
        assert!(opts_default.run_tests);

        let all_args = vec!["--all".to_string()];
        let opts_all = parse_verify_args(&all_args).unwrap();
        assert!(opts_all.run_tests);

        let paths_only_args = vec!["--paths-only".to_string()];
        let opts_paths = parse_verify_args(&paths_only_args).unwrap();
        assert!(!opts_paths.run_tests);

        // Smoke-only command detector catches trivial checks.
        for cmd in [
            "atlas-rs --help >/dev/null",
            "rg --version >/dev/null",
            "python3 -m py_compile foo.py",
            "bash -n foo.sh",
            "sh -n foo.sh",
            "test -x /usr/bin/env",
        ] {
            assert!(is_smoke_only_test_cmd(cmd), "expected smoke-only: {cmd}");
        }
        assert!(!is_smoke_only_test_cmd(
            "python3 -m unittest discover -s /tmp -p 'test_*.py'"
        ));
        assert!(!is_smoke_only_test_cmd(
            "hyperfine --runs 1 true >/dev/null"
        ));
        assert!(!is_smoke_only_test_cmd("printf 'ok\\n' | rg -q '^ok$'"));

        // proof_rung R2+ must fail verify when test_cmd is smoke-only; R1 is exempt.
        let entries = vec![
            ToolEntry {
                name: "r2-smoke".into(),
                kind: "cli".into(),
                domain: "core".into(),
                path: "sh".into(),
                host: "local".into(),
                proof_rung: "R2".into(),
                summary: "Bad R2 smoke tool".into(),
                contract: "".into(),
                test_cmd: "sh --help >/dev/null".into(),
                tags: vec![],
            },
            ToolEntry {
                name: "r1-smoke".into(),
                kind: "cli".into(),
                domain: "core".into(),
                path: "sh".into(),
                host: "local".into(),
                proof_rung: "R1".into(),
                summary: "R1 allowed smoke tool".into(),
                contract: "".into(),
                test_cmd: "true".into(),
                tags: vec![],
            },
        ];
        let report = verify_tools(&entries, None, true, Duration::from_secs(5)).unwrap();
        assert_eq!(report.total, 2);
        assert_eq!(report.passed, 1);
        assert_eq!(report.failed, 1);
        assert!(!report.checks[0].passed);
        assert!(report.checks[0].message.contains("smoke-only"));
        assert!(report.checks[1].passed);
    }

    #[test]
    fn test_run_shell_with_timeout_kills_background_grandchild_within_budget() {
        let t0 = Instant::now();
        let (_ok, _code, timed_out, _msg) =
            run_shell_with_timeout("sleep 10 & sleep 10", Duration::from_millis(250));
        let elapsed = t0.elapsed();
        assert!(timed_out, "expected command to time out");
        assert!(
            elapsed < Duration::from_secs(2),
            "grandchild held pipe open: elapsed={elapsed:?}"
        );
    }
}
