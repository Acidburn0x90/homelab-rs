use homelab_core::{
    atomic_write, current_date_ymd, missing_atlas_frontmatter_keys, parse_frontmatter,
    validate_l3_frontmatter,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::env;
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process;

const SKIP_DIRS: &[&str] = &[
    ".obsidian",
    ".graphify",
    ".git",
    "90-raw-archive",
    "00-inbox",
    "_templates",
];

const SECRET_SKIP_DIRS: &[&str] = &[".obsidian", ".graphify", ".git", "90-raw-archive"];
const CONFLICT_SKIP_DIRS: &[&str] = &[".obsidian", ".graphify", ".git", ".stversions"];

#[derive(Debug, Clone, PartialEq, Eq)]
struct LintReport {
    errors: Vec<String>,
    warnings: Vec<String>,
    checked: usize,
    private_files: Vec<String>,
    l1_count: usize,
}

#[derive(Debug, Clone)]
struct SearchDoc {
    rel_path: String,
    stem: String,
    title: String,
    layer: String,
    domain: String,
    updated: String,
    summary: String,
    plain: String,
    links: Vec<String>,
}

#[derive(Debug, Clone)]
struct SearchHit {
    rel_path: String,
    title: String,
    layer: String,
    domain: String,
    updated: String,
    summary: String,
    snippet: String,
    graph_hop: bool,
    score: f64,
}

fn home_dir() -> PathBuf {
    env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn default_atlas_root() -> PathBuf {
    home_dir().join("Sync").join("atlas")
}

const MAX_SEARCH_FILE_BYTES: u64 = 2 * 1024 * 1024;

fn read_text_lossy(path: &Path) -> String {
    match fs::read(path) {
        Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
        Err(_) => String::new(),
    }
}

fn read_text_capped(path: &Path, max_bytes: u64) -> String {
    let Ok(f) = fs::File::open(path) else {
        return String::new();
    };
    let mut buf = Vec::new();
    let _ = f.take(max_bytes).read_to_end(&mut buf);
    String::from_utf8_lossy(&buf).into_owned()
}

fn has_skip_part(rel: &Path, skip: &[&str]) -> bool {
    rel.components().any(|c| match c {
        Component::Normal(os) => os.to_str().is_some_and(|s| skip.contains(&s)),
        _ => false,
    })
}

fn collect_all_paths(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_dir() {
            collect_all_paths(&path, out);
        } else {
            out.push(path);
        }
    }
}

fn collect_md_files(root: &Path, skip_dirs: &[&str]) -> Vec<PathBuf> {
    let mut files = Vec::new();
    fn walk(dir: &Path, skip_dirs: &[&str], out: &mut Vec<PathBuf>) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                if let Some(name) = entry.file_name().to_str()
                    && skip_dirs.contains(&name)
                {
                    continue;
                }
                walk(&path, skip_dirs, out);
            } else if path.extension().and_then(|e| e.to_str()) == Some("md") {
                out.push(path);
            }
        }
    }
    walk(root, skip_dirs, &mut files);
    files.sort();
    files
}

/// Extract targets from `[[target#sec|label]]` matching Python WIKILINK_RE.
fn extract_wikilinks(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    while i + 1 < n {
        if bytes[i] == b'[' && bytes[i + 1] == b'[' {
            let start = i + 2;
            let mut j = start;
            let mut t_end = None;
            while j < n && bytes[j] != b']' {
                if bytes[j] == b'|' || bytes[j] == b'#' {
                    t_end = Some(j);
                    break;
                }
                j += 1;
            }
            let target_end = match t_end {
                Some(te) => te,
                None => j,
            };
            if target_end == start {
                i += 2;
                continue;
            }
            let mut k = target_end;
            let mut valid = true;
            if k < n && bytes[k] == b'#' {
                k += 1;
                let sec_start = k;
                while k < n && bytes[k] != b']' && bytes[k] != b'|' {
                    k += 1;
                }
                if k == sec_start {
                    valid = false;
                }
            }
            if valid && k < n && bytes[k] == b'|' {
                k += 1;
                while k < n && bytes[k] != b']' {
                    k += 1;
                }
            }
            if valid && k + 1 < n && bytes[k] == b']' && bytes[k + 1] == b']' {
                out.push(text[start..target_end].to_string());
                i = k + 2;
                continue;
            }
        }
        i += 1;
    }
    out
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_word_boundary_left(bytes: &[u8], idx: usize) -> bool {
    idx == 0 || !is_word_byte(bytes[idx - 1])
}

fn is_word_boundary_right(bytes: &[u8], idx: usize) -> bool {
    idx >= bytes.len() || !is_word_byte(bytes[idx])
}

fn match_prefixed_token(
    bytes: &[u8],
    prefix: &[u8],
    allowed: fn(u8) -> bool,
    min_len: usize,
    require_right_boundary: bool,
) -> bool {
    let plen = prefix.len();
    if bytes.len() < plen + min_len {
        return false;
    }
    let mut i = 0;
    while i + plen + min_len <= bytes.len() {
        if &bytes[i..i + plen] == prefix && is_word_boundary_left(bytes, i) {
            let mut j = i + plen;
            while j < bytes.len() && allowed(bytes[j]) {
                j += 1;
            }
            if j - (i + plen) >= min_len
                && (!require_right_boundary || is_word_boundary_right(bytes, j))
            {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn is_alnum_dash_underscore(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'-' || b == b'_'
}

fn has_private_key_header(text: &str) -> bool {
    let needle = "-----BEGIN ";
    let tail = "PRIVATE KEY-----";
    let mut pos = 0;
    while let Some(rel) = text[pos..].find(needle) {
        let start = pos + rel + needle.len();
        let rest = &text[start..];
        if let Some(tpos) = rest.find(tail)
            && rest[..tpos]
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b == b' ')
        {
            return true;
        }
        pos = start;
    }
    false
}

fn has_gh_token(bytes: &[u8]) -> bool {
    if bytes.len() < 24 {
        return false;
    }
    for i in 0..=bytes.len() - 24 {
        if bytes[i] == b'g'
            && bytes[i + 1] == b'h'
            && matches!(bytes[i + 2], b'p' | b'o' | b'u' | b's' | b'r')
            && bytes[i + 3] == b'_'
            && is_word_boundary_left(bytes, i)
        {
            let mut j = i + 4;
            while j < bytes.len() && bytes[j].is_ascii_alphanumeric() {
                j += 1;
            }
            if j - (i + 4) >= 20 && is_word_boundary_right(bytes, j) {
                return true;
            }
        }
    }
    false
}

fn has_kv_secret(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let keys: &[&[u8]] = &[b"api_key", b"secret_key", b"password", b"access_token"];
    for key in keys {
        let klen = key.len();
        let mut i = 0;
        while i + klen <= bytes.len() {
            if &bytes[i..i + klen] == *key
                && is_word_boundary_left(bytes, i)
                && is_word_boundary_right(bytes, i + klen)
            {
                let mut j = i + klen;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && (bytes[j] == b':' || bytes[j] == b'=') {
                    j += 1;
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < bytes.len() && (bytes[j] == b'\'' || bytes[j] == b'"') {
                        j += 1;
                    }
                    let mut vlen = 0;
                    while j + vlen < bytes.len() && is_alnum_dash_underscore(bytes[j + vlen]) {
                        vlen += 1;
                    }
                    if vlen >= 16 {
                        return true;
                    }
                }
            }
            i += 1;
        }
    }
    false
}

fn has_secret_pattern(text: &str) -> bool {
    let bytes = text.as_bytes();
    match_prefixed_token(bytes, b"AIza", is_alnum_dash_underscore, 20, true)
        || match_prefixed_token(bytes, b"sk-", is_alnum_dash_underscore, 20, true)
        || has_gh_token(bytes)
        || has_private_key_header(text)
        || has_kv_secret(text)
}

fn scan_secrets(root: &Path) -> Vec<String> {
    let mut findings = Vec::new();
    for p in collect_md_files(root, SECRET_SKIP_DIRS) {
        let text = read_text_lossy(&p);
        if has_secret_pattern(&text)
            && let Ok(rel) = p.strip_prefix(root)
        {
            findings.push(format!("Secret pattern detected in {}", rel.display()));
        }
    }
    findings
}

fn resolve_wikilink(root: &Path, target: &str) -> bool {
    let clean = target.trim().trim_end_matches('/');
    if clean.is_empty() {
        return true;
    }
    let tp = Path::new(clean);
    if tp.is_absolute()
        || tp.components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return false;
    }
    let Ok(canon_root) = fs::canonicalize(root) else {
        return false;
    };
    let c1 = root.join(format!("{clean}.md"));
    let c2 = root.join(clean);
    let c3 = root.join(clean).join("_index.md");
    [c1, c2, c3]
        .iter()
        .any(|cand| fs::canonicalize(cand).is_ok_and(|cp| cp.starts_with(&canon_root)))
}

fn generate_llms_txt(l1_nodes: &mut [(String, String, String)]) -> String {
    l1_nodes.sort();
    let mut lines = vec![
        "# Atlas — Progressive-Disclosure Knowledge Base (llms.txt)".to_string(),
        String::new(),
        "> Start at `00-ATLAS.md` (L0) -> Domain/Project `_index.md` (L1, <=100L) -> Concept/ADR (L2, <=100L) -> Literature/Lab (L3). Never scan `90-raw-archive/` (L4) unless verifying a specific L3 citation.".to_string(),
        String::new(),
        "## L1 Routers".to_string(),
    ];
    for (rel, title, summary) in l1_nodes.iter() {
        lines.push(format!("- [{title}]({rel}): {summary}"));
    }
    lines.push(String::new());
    lines.join("\n")
}

#[cfg(test)]
fn lint_vault(root: &Path, write_llms: bool, secret_only: bool) -> LintReport {
    lint_vault_with_strict_l3(root, write_llms, secret_only, false)
}

fn lint_vault_with_strict_l3(
    root: &Path,
    write_llms: bool,
    secret_only: bool,
    strict_l3: bool,
) -> LintReport {
    if !root.is_dir() {
        return LintReport {
            errors: vec![format!("Vault root not found: {}", root.display())],
            warnings: Vec::new(),
            checked: 0,
            private_files: Vec::new(),
            l1_count: 0,
        };
    }

    let mut errors = scan_secrets(root);
    let mut warnings = Vec::new();
    let mut private_files = Vec::new();
    let mut l1_nodes: Vec<(String, String, String)> = Vec::new();
    let mut checked = 0;

    if secret_only {
        return LintReport {
            errors,
            warnings,
            checked,
            private_files,
            l1_count: 0,
        };
    }

    // Syncthing conflict detection
    let mut all_paths = Vec::new();
    collect_all_paths(root, &mut all_paths);
    let mut conflicts: Vec<PathBuf> = all_paths
        .into_iter()
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.contains("sync-conflict-"))
        })
        .collect();
    conflicts.sort();
    for conflict in conflicts {
        if let Ok(rel_c) = conflict.strip_prefix(root)
            && !has_skip_part(rel_c, CONFLICT_SKIP_DIRS)
        {
            errors.push(format!(
                "{}: unresolved Syncthing conflict file",
                rel_c.display()
            ));
        }
    }

    for p in collect_md_files(root, SKIP_DIRS) {
        let Ok(rel) = p.strip_prefix(root) else {
            continue;
        };
        let rel_str = rel.to_string_lossy().into_owned();
        checked += 1;

        let raw = read_text_lossy(&p);
        let (meta, body) = parse_frontmatter(&raw);

        if meta
            .get("private")
            .map(|v| v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
        {
            private_files.push(rel_str.clone());
        }

        let missing = missing_atlas_frontmatter_keys(&meta);
        if !missing.is_empty() {
            errors.push(format!(
                "{rel_str}: missing frontmatter keys: {}",
                missing.join(", ")
            ));
        }

        let layer = meta
            .get("layer")
            .map(|s| s.to_ascii_uppercase())
            .unwrap_or_default();
        if strict_l3
            && layer == "L3"
            && let Err(l3_errs) = validate_l3_frontmatter(&meta)
        {
            for err in l3_errs {
                if !missing.is_empty() && err.starts_with("missing frontmatter keys:") {
                    continue;
                }
                errors.push(format!("{rel_str}: L3 frontmatter: {err}"));
            }
        }
        let line_count = raw.lines().count();
        let byte_count = raw.len();
        if layer == "L0" && (line_count > 80 || byte_count > 6144) {
            errors.push(format!(
                "{rel_str}: L0 exceeds budget ({line_count}L / {byte_count}B; max 80L / 6144B)"
            ));
        } else if (layer == "L1" || layer == "L2") && (line_count > 100 || byte_count > 6144) {
            errors.push(format!(
                "{rel_str}: {layer} exceeds token_guard budget ({line_count}L / {byte_count}B; max 100L / 6144B)"
            ));
        }

        if layer == "L1" {
            let stem = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            let title = meta.get("title").cloned().unwrap_or(stem);
            let summary = meta.get("summary").cloned().unwrap_or_default();
            l1_nodes.push((rel_str.clone(), title, summary));
        }

        let body_links = extract_wikilinks(body);
        if p.file_name().and_then(|s| s.to_str()) == Some("_index.md") && body_links.len() > 25 {
            warnings.push(format!(
                "{rel_str}: RAPTOR Auto-Mitosis recommended ({} child links > 25 threshold)",
                body_links.len()
            ));
        }

        for target in extract_wikilinks(&raw) {
            if !resolve_wikilink(root, &target) {
                errors.push(format!("{rel_str}: broken link [[{target}]]"));
            }
        }

        let body_nonempty: Vec<&str> = body.lines().filter(|ln| !ln.trim().is_empty()).collect();
        let in_papers = rel
            .components()
            .any(|c| matches!(c, Component::Normal(s) if s == "papers"));
        let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if layer == "L3" && in_papers && fname.starts_with("2026-") && body_nonempty.len() < 10 {
            warnings.push(format!(
                "{rel_str}: L3 paper stub ({} non-empty body lines < 10)",
                body_nonempty.len()
            ));
        }
        if body.contains("Only Parts ") && body.contains("were supplied") {
            warnings.push(format!(
                "{rel_str}: partial-chunk stub detected ('Only Parts ... were supplied')"
            ));
        }
        if let Some(last) = body_nonempty.last()
            && last.matches("**").count() % 2 == 1
        {
            warnings.push(format!(
                "{rel_str}: possible mid-word/unclosed-bold truncation on final line"
            ));
        }
    }

    let l1_count = l1_nodes.len();
    if write_llms {
        let content = generate_llms_txt(&mut l1_nodes);
        let _ = atomic_write(&root.join("llms.txt"), content.as_bytes());
    }

    LintReport {
        errors,
        warnings,
        checked,
        private_files,
        l1_count,
    }
}

fn kebab_slug(name: &str) -> String {
    let chars: Vec<char> = name.chars().collect();
    let mut out = String::with_capacity(name.len() + 4);
    for i in 0..chars.len() {
        let ch = chars[i];
        if i > 0
            && (chars[i - 1].is_ascii_lowercase() || chars[i - 1].is_ascii_digit())
            && ch.is_ascii_uppercase()
        {
            out.push('-');
        }
        for lc in ch.to_lowercase() {
            out.push(lc);
        }
    }
    out
}

fn session_digest(root: &Path, workspace_dir: &str) -> String {
    if !root.is_dir() {
        return String::new();
    }
    let ws_name = Path::new(workspace_dir)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let repo_name = ws_name.to_ascii_lowercase();
    let mut dossier_dir = root.join("30-projects").join(&repo_name);
    if !dossier_dir.is_dir() {
        dossier_dir = root.join("30-projects").join(kebab_slug(ws_name));
    }
    if !dossier_dir.is_dir() {
        return format!("ATLAS | {ws_name}: no dossier yet (run /spec)");
    }
    let rubric_path = dossier_dir.join("rubric-questions.json");
    let mut q_count = 0usize;
    if rubric_path.is_file() {
        let raw = read_text_lossy(&rubric_path);
        // Minimal count of keys inside "questions": { ... }
        if let Some(pos) = raw.find("\"questions\"")
            && let Some(brace) = raw[pos..].find('{')
        {
            let slice = &raw[pos + brace + 1..];
            let mut depth = 1i32;
            let mut in_str = false;
            let mut escape = false;
            let mut top_keys = 0usize;
            for ch in slice.chars() {
                if escape {
                    escape = false;
                    continue;
                }
                if ch == '\\' && in_str {
                    escape = true;
                    continue;
                }
                if ch == '"' {
                    in_str = !in_str;
                    if depth == 1 && !in_str {
                        top_keys += 1;
                    }
                    continue;
                }
                if !in_str {
                    if ch == '{' {
                        depth += 1;
                    } else if ch == '}' {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    } else if ch == ':' && depth == 1 {
                        // count key once per colon at depth 1
                        q_count += 1;
                    }
                }
            }
            let _ = top_keys;
        }
    }
    let inbox_dir = root.join("00-inbox").join("drive-drops");
    let pending_inbox = fs::read_dir(&inbox_dir)
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.file_name().to_str().is_some_and(|n| !n.starts_with('.')))
                .count()
        })
        .unwrap_or(0);
    let dname = dossier_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    format!("ATLAS | {dname}: L1 linked | Rubric: {q_count} Qs | Drive Inbox: {pending_inbox}")
}

fn write_graph_report(root: &Path) -> std::io::Result<PathBuf> {
    let mut in_deg: HashMap<String, usize> = HashMap::new();
    let mut by_layer: BTreeMap<String, usize> = BTreeMap::new();
    for p in collect_md_files(root, SKIP_DIRS) {
        let Ok(rel) = p.strip_prefix(root) else {
            continue;
        };
        if rel.file_name().and_then(|n| n.to_str()) == Some("GRAPH_REPORT.md") {
            continue;
        }
        let raw = read_text_lossy(&p);
        let (meta, _) = parse_frontmatter(&raw);
        let layer = meta
            .get("layer")
            .map(|s| s.to_ascii_uppercase())
            .unwrap_or_else(|| "UNK".to_string());
        *by_layer.entry(layer).or_insert(0) += 1;
        for tgt in extract_wikilinks(&raw) {
            let clean = tgt.trim().trim_end_matches('/').to_string();
            *in_deg.entry(clean).or_insert(0) += 1;
        }
    }
    let mut god_nodes: Vec<(String, usize)> = in_deg.into_iter().collect();
    god_nodes.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    god_nodes.truncate(8);

    let today = current_date_ymd();
    let mut lines = vec![
        "---".to_string(),
        "id: atlas-graph-report".to_string(),
        "title: \"Atlas Knowledge Graph Report\"".to_string(),
        "layer: L2".to_string(),
        "domain: identity-and-agents".to_string(),
        "summary: \"Auto-generated degree centrality, layer distribution, and god-node report for Atlas.\"".to_string(),
        "status: verified".to_string(),
        "private: false".to_string(),
        format!("updated: {today}"),
        "parents: [\"[[10-identity-and-agents/_index|Identity & Agents]]\"]".to_string(),
        "cites: []".to_string(),
        "supports: []".to_string(),
        "contradicts: []".to_string(),
        "applies_to: []".to_string(),
        "confidence: 1.0".to_string(),
        "---".to_string(),
        "# Atlas Knowledge Graph Report (L2)".to_string(),
        String::new(),
        "## Layer Distribution".to_string(),
    ];
    for (k, v) in by_layer {
        lines.push(format!("- **{k}:** {v} nodes"));
    }
    lines.push(String::new());
    lines.push("## Top God Nodes (In-Degree Centrality)".to_string());
    for (k, deg) in god_nodes {
        lines.push(format!("- `[[{k}]]` — {deg} inbound links"));
    }
    lines.push(String::new());

    let out_path = root.join("10-identity-and-agents").join("GRAPH_REPORT.md");
    atomic_write(&out_path, lines.join("\n").as_bytes())?;
    Ok(out_path)
}

fn seed_project_dossiers(root: &Path) -> usize {
    let pdir = home_dir().join("Documents").join("projects");
    if !pdir.is_dir() {
        return 0;
    }
    let today = current_date_ymd();
    let mut created = 0usize;
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut entries: Vec<PathBuf> = fs::read_dir(&pdir)
        .map(|rd| rd.flatten().map(|e| e.path()).collect())
        .unwrap_or_default();
    entries.sort();

    for entry in entries {
        if !entry.is_dir() {
            continue;
        }
        let Some(name) = entry.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        let slug = kebab_slug(name);
        if !seen.insert(slug.clone()) {
            continue;
        }
        let dossier_dir = root.join("30-projects").join(&slug);
        let idx = dossier_dir.join("_index.md");
        if !idx.is_file() {
            let _ = fs::create_dir_all(&dossier_dir);
            let esc_slug = json_escape(&slug);
            let esc_sum = json_escape(&format!(
                "Academic engineering dossier linked to ~/Documents/projects/{slug}."
            ));
            let content = format!(
                "---\nid: proj-{slug}\ntitle: {esc_slug}\nlayer: L1\ndomain: projects\nsummary: {esc_sum}\nstatus: draft\nprivate: false\nupdated: {today}\nparents: [\"[[30-projects/_index|Projects]]\"]\ncites: []\nsupports: []\ncontradicts: []\napplies_to: []\nconfidence: 0.85\n---\n# {slug} (L1 Project Dossier)\n\n- **Git Repo:** `~/Documents/projects/{slug}`\n- Run `/spec` to populate `01-literature-review.md`, `02-hypothesis-and-spec.md`, and `rubric-questions.json`.\n"
            );
            if atomic_write(&idx, content.as_bytes()).is_ok() {
                created += 1;
            }
        }
    }

    let proj_idx = root.join("30-projects").join("_index.md");
    if proj_idx.is_file() {
        let mut lines = vec![
            "---".to_string(),
            "id: domain-projects".to_string(),
            "title: \"Projects & Academic Dossiers\"".to_string(),
            "layer: L1".to_string(),
            "domain: projects".to_string(),
            "summary: \"5-phase research-first engineering dossiers linked 1:1 to git repos in ~/Documents/projects/.\"".to_string(),
            "status: verified".to_string(),
            "private: false".to_string(),
            format!("updated: {today}"),
            "parents: [\"[[00-ATLAS|Atlas]]\"]".to_string(),
            "cites: []".to_string(),
            "supports: []".to_string(),
            "contradicts: []".to_string(),
            "applies_to: []".to_string(),
            "confidence: 0.95".to_string(),
            "---".to_string(),
            "# Projects & Academic Dossiers (L1)".to_string(),
            String::new(),
            "> **Database View:** `30-projects/projects.base`".to_string(),
            String::new(),
            "## Linked Project Dossiers".to_string(),
        ];
        for s in &seen {
            lines.push(format!("- [[30-projects/{s}/_index|{s}]]"));
        }
        lines.push(String::new());
        let _ = atomic_write(&proj_idx, lines.join("\n").as_bytes());
    }
    created
}

fn search_atlas(atlas_dir: &Path, query: &str, limit: usize) -> Vec<SearchHit> {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() || !atlas_dir.is_dir() {
        return Vec::new();
    }
    let tokens: Vec<&str> = q.split_whitespace().collect();
    if tokens.is_empty() {
        return Vec::new();
    }

    let mut docs = Vec::new();
    let mut by_key: HashMap<String, String> = HashMap::new();
    for p in collect_md_files(atlas_dir, SKIP_DIRS) {
        let Ok(rel) = p.strip_prefix(atlas_dir) else {
            continue;
        };
        let rel_path = rel.to_string_lossy().into_owned();
        let raw = read_text_capped(&p, MAX_SEARCH_FILE_BYTES);
        let (meta, body) = parse_frontmatter(&raw);
        if meta
            .get("private")
            .is_some_and(|v| v.eq_ignore_ascii_case("true"))
        {
            continue;
        }
        let stem = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let title = meta.get("title").cloned().unwrap_or_else(|| stem.clone());
        let layer = meta.get("layer").cloned().unwrap_or_default();
        let domain = meta.get("domain").cloned().unwrap_or_default();
        let updated = meta.get("updated").cloned().unwrap_or_default();
        let summary = meta.get("summary").cloned().unwrap_or_default();
        let links: Vec<String> = extract_wikilinks(&raw)
            .into_iter()
            .map(|l| l.trim().trim_end_matches('/').to_ascii_lowercase())
            .collect();
        by_key.insert(rel_path.to_ascii_lowercase(), rel_path.clone());
        if let Some(no_ext) = rel_path.strip_suffix(".md") {
            by_key.insert(no_ext.to_ascii_lowercase(), rel_path.clone());
        }
        by_key
            .entry(stem.clone())
            .or_insert_with(|| rel_path.clone());
        docs.push(SearchDoc {
            rel_path,
            stem,
            title,
            layer,
            domain,
            updated,
            summary,
            plain: body.to_ascii_lowercase(),
            links,
        });
    }

    let mut base_scores: HashMap<String, f64> = HashMap::new();
    let mut doc_map: HashMap<String, &SearchDoc> = HashMap::new();
    for doc in &docs {
        let _ = &doc.stem;
        doc_map.insert(doc.rel_path.clone(), doc);
        let hay_title = format!("{} {}", doc.title, doc.rel_path).to_ascii_lowercase();
        let hay_sum = doc.summary.to_ascii_lowercase();
        let hay_body = &doc.plain;
        let mut score = 0.0f64;
        for tok in &tokens {
            if hay_title.contains(tok) {
                score += 6.0;
            } else if hay_sum.contains(tok) {
                score += 4.0;
            } else if hay_body.contains(tok) {
                score += 1.0;
            } else {
                score = 0.0;
                break;
            }
        }
        if score > 0.0 {
            base_scores.insert(doc.rel_path.clone(), score);
        }
    }

    // Undirected wikilink graph for 3-iteration Personalized PageRank (alpha = 0.50)
    let mut neighbors: HashMap<String, HashSet<String>> = docs
        .iter()
        .map(|d| (d.rel_path.clone(), HashSet::new()))
        .collect();
    for doc in &docs {
        for target in &doc.links {
            let tail = target.rsplit('/').next().unwrap_or(target);
            if let Some(dst) = by_key.get(target).or_else(|| by_key.get(tail))
                && dst != &doc.rel_path
            {
                if let Some(set) = neighbors.get_mut(&doc.rel_path) {
                    set.insert(dst.clone());
                }
                if let Some(set) = neighbors.get_mut(dst) {
                    set.insert(doc.rel_path.clone());
                }
            }
        }
    }

    let alpha = 0.50f64;
    let mut scores: HashMap<String, f64> = base_scores.clone();
    for _ in 0..3 {
        let mut nxt: HashMap<String, f64> = docs
            .iter()
            .map(|d| {
                (
                    d.rel_path.clone(),
                    (1.0 - alpha) * base_scores.get(&d.rel_path).copied().unwrap_or(0.0),
                )
            })
            .collect();
        for (rp, s) in &scores {
            if *s <= 0.0 {
                continue;
            }
            if let Some(nbs) = neighbors.get(rp)
                && !nbs.is_empty()
            {
                let share = alpha * s / (nbs.len() as f64);
                for nb in nbs {
                    *nxt.entry(nb.clone()).or_insert(0.0) += share;
                }
            } else {
                *nxt.entry(rp.clone()).or_insert(0.0) += alpha * s;
            }
        }
        scores = nxt;
    }

    let mut hits: Vec<SearchHit> = scores
        .into_iter()
        .filter(|(_, s)| *s > 0.01)
        .filter_map(|(rp, s)| {
            let d = doc_map.get(&rp)?;
            let mut snip = d.summary.clone();
            if snip.is_empty()
                && let Some(idx) = d.plain.find(tokens[0])
            {
                let start = d.plain.floor_char_boundary(idx.saturating_sub(60));
                let end = d
                    .plain
                    .floor_char_boundary((start + 180).min(d.plain.len()));
                snip = d.plain[start..end].to_string();
            }
            let snippet: String = snip.chars().take(180).collect();
            Some(SearchHit {
                graph_hop: !base_scores.contains_key(&rp),
                rel_path: rp,
                title: d.title.clone(),
                layer: d.layer.clone(),
                domain: d.domain.clone(),
                updated: d.updated.clone(),
                summary: d.summary.clone(),
                snippet,
                score: (s * 10000.0).round() / 10000.0,
            })
        })
        .collect();
    hits.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.rel_path.cmp(&b.rel_path))
    });
    hits.truncate(limit);
    hits
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_str_array(items: &[String]) -> String {
    if items.is_empty() {
        return "[]".to_string();
    }
    let inner: Vec<String> = items
        .iter()
        .map(|s| format!("    {}", json_escape(s)))
        .collect();
    format!("[\n{}\n  ]", inner.join(",\n"))
}

fn report_to_json(r: &LintReport) -> String {
    format!(
        "{{\n  \"errors\": {},\n  \"warnings\": {},\n  \"checked\": {},\n  \"private_files\": {},\n  \"l1_count\": {}\n}}",
        json_str_array(&r.errors),
        json_str_array(&r.warnings),
        r.checked,
        json_str_array(&r.private_files),
        r.l1_count
    )
}

fn hits_to_json(hits: &[SearchHit]) -> String {
    if hits.is_empty() {
        return "[]".to_string();
    }
    let items: Vec<String> = hits
        .iter()
        .map(|h| {
            format!(
                "  {{\n    \"rel_path\": {},\n    \"title\": {},\n    \"layer\": {},\n    \"domain\": {},\n    \"updated\": {},\n    \"summary\": {},\n    \"snippet\": {},\n    \"graph_hop\": {},\n    \"score\": {:.4}\n  }}",
                json_escape(&h.rel_path),
                json_escape(&h.title),
                json_escape(&h.layer),
                json_escape(&h.domain),
                json_escape(&h.updated),
                json_escape(&h.summary),
                json_escape(&h.snippet),
                if h.graph_hop { "true" } else { "false" },
                h.score
            )
        })
        .collect();
    format!("[\n{}\n]", items.join(",\n"))
}

fn print_help() {
    println!(
        "atlas-rs — Fast Rust drop-in Atlas linter & HippoRAG PPR search\n\
         Usage:\n\
           atlas-rs [vault] [--strict] [--strict-l3] [--secret-scan] [--write-llms] [--graph-report] [--seed-projects] [--session-digest DIR] [--json]\n\
           atlas-rs search <query> [--vault PATH] [--limit 25] [--json]"
    );
}

struct LintArgs {
    vault: PathBuf,
    strict: bool,
    strict_l3: bool,
    secret_scan: bool,
    write_llms: bool,
    graph_report: bool,
    seed_projects: bool,
    session_digest_dir: String,
    as_json: bool,
}

fn parse_lint_args(args: &[String]) -> Result<Option<LintArgs>, String> {
    let mut vault = default_atlas_root();
    let mut strict = false;
    let mut strict_l3 = false;
    let mut secret_scan = false;
    let mut write_llms = false;
    let mut graph_report = false;
    let mut seed_projects = false;
    let mut session_digest_dir = String::new();
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--strict" => strict = true,
            "--strict-l3" => strict_l3 = true,
            "--secret-scan" => secret_scan = true,
            "--write-llms" => write_llms = true,
            "--graph-report" => graph_report = true,
            "--seed-projects" => seed_projects = true,
            "--json" => as_json = true,
            "--session-digest" if i + 1 < args.len() => {
                session_digest_dir = args[i + 1].clone();
                i += 1;
            }
            "-h" | "--help" => return Ok(None),
            s if !s.starts_with('-') => {
                vault = PathBuf::from(s);
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
        i += 1;
    }

    Ok(Some(LintArgs {
        vault,
        strict,
        strict_l3,
        secret_scan,
        write_llms,
        graph_report,
        seed_projects,
        session_digest_dir,
        as_json,
    }))
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("search") {
        let mut query = String::new();
        let mut vault = default_atlas_root();
        let mut limit = 25usize;
        let mut as_json = false;
        let mut after_double_dash = false;
        let mut i = 1;
        while i < args.len() {
            if after_double_dash {
                if !query.is_empty() {
                    query.push(' ');
                }
                query.push_str(&args[i]);
                i += 1;
                continue;
            }
            match args[i].as_str() {
                "--" => {
                    after_double_dash = true;
                    i += 1;
                }
                "--vault" if i + 1 < args.len() => {
                    vault = PathBuf::from(&args[i + 1]);
                    i += 2;
                }
                "--limit" if i + 1 < args.len() => {
                    limit = args[i + 1].parse::<usize>().unwrap_or(25).clamp(1, 200);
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
                    if !query.is_empty() {
                        query.push(' ');
                    }
                    query.push_str(s);
                    i += 1;
                }
                _ => {
                    eprintln!("atlas-rs search: unknown arg '{}'", args[i]);
                    process::exit(2);
                }
            }
        }
        let hits = search_atlas(&vault, &query, limit);
        if as_json {
            println!("{}", hits_to_json(&hits));
        } else {
            for h in &hits {
                println!("{:.4}\t{}\t{}", h.score, h.rel_path, h.title);
            }
        }
        return;
    }

    let parsed = match parse_lint_args(&args) {
        Ok(Some(p)) => p,
        Ok(None) => {
            print_help();
            return;
        }
        Err(msg) => {
            eprintln!("atlas-rs: {msg}");
            process::exit(2);
        }
    };

    let root = fs::canonicalize(&parsed.vault).unwrap_or(parsed.vault);
    if !parsed.session_digest_dir.is_empty() {
        let msg = session_digest(&root, &parsed.session_digest_dir);
        if !msg.is_empty() {
            println!("{msg}");
        }
        return;
    }

    if parsed.seed_projects {
        seed_project_dossiers(&root);
    }
    if parsed.graph_report {
        let _ = write_graph_report(&root);
    }

    let report = lint_vault_with_strict_l3(
        &root,
        parsed.write_llms,
        parsed.secret_scan,
        parsed.strict_l3,
    );
    if parsed.as_json {
        println!("{}", report_to_json(&report));
    } else {
        println!(
            "Atlas lint: {} files checked, {} errors, {} warnings.",
            report.checked,
            report.errors.len(),
            report.warnings.len()
        );
        for err in &report.errors {
            eprintln!("ERROR: {err}");
        }
        for warn in &report.warnings {
            eprintln!("WARN: {warn}");
        }
    }

    if !report.errors.is_empty() && (parsed.strict || parsed.strict_l3 || parsed.secret_scan) {
        process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_frontmatter_and_quotes() {
        let txt = "---\nid: a\ntitle: \"Hello World\"\nsummary: 'Short'\n# comment\nbadline\n---\n\nBody line\n";
        let (meta, body) = parse_frontmatter(txt);
        assert_eq!(meta.get("id").map(String::as_str), Some("a"));
        assert_eq!(meta.get("title").map(String::as_str), Some("Hello World"));
        assert_eq!(meta.get("summary").map(String::as_str), Some("Short"));
        assert!(!meta.contains_key("badline"));
        assert_eq!(body.trim_start_matches('\n'), "Body line\n");
    }

    #[test]
    fn test_extract_wikilinks_variants() {
        let txt = "See [[a/b#sec|Label]], [[c/d]], [[e/f|Alias]], and [[#bad]] or [].";
        let links = extract_wikilinks(txt);
        assert_eq!(links, vec!["a/b", "c/d", "e/f"]);
    }

    #[test]
    fn test_secret_patterns_positive_and_negative() {
        assert!(has_secret_pattern("key AIzaSyAbCdEfGhIjKlMnOpQrStUv1234"));
        assert!(has_secret_pattern("token sk-1234567890abcdefghij"));
        assert!(has_secret_pattern("ghp_1234567890abcdefghij"));
        assert!(has_secret_pattern("-----BEGIN RSA PRIVATE KEY-----"));
        assert!(has_secret_pattern("PASSWORD = 'supersecretpassword123'"));
        assert!(!has_secret_pattern("password = short"));
        assert!(!has_secret_pattern(
            "Regular note discussing risk-management."
        ));
    }

    #[test]
    fn test_ppr_search_propagates_to_linked_neighbor() {
        let tmp = env::temp_dir().join(format!("atlas_rs_ppr_{}", process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let make_doc = |id: &str, title: &str, body: &str| {
            format!(
                "---\nid: {id}\ntitle: \"{title}\"\nlayer: L2\ndomain: ai\nsummary: \"\"\nstatus: verified\nprivate: false\nupdated: 2026-12-22\nparents: []\ncites: []\nsupports: []\ncontradicts: []\napplies_to: []\nconfidence: 1.0\n---\n{body}\n"
            )
        };
        fs::write(
            tmp.join("seed.md"),
            make_doc(
                "s",
                "HippoRAG Paper",
                "Uses Personalized PageRank [[neighbor|N]].",
            ),
        )
        .unwrap();
        fs::write(
            tmp.join("neighbor.md"),
            make_doc("n", "Graph Concept", "Linked concept without query term."),
        )
        .unwrap();
        let hits = search_atlas(&tmp, "hipporag", 10);
        let _ = fs::remove_dir_all(&tmp);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].rel_path, "seed.md");
        assert_eq!(hits[1].rel_path, "neighbor.md");
        assert!(hits[0].score > hits[1].score);
    }

    #[test]
    fn test_line_count_matches_python_splitlines() {
        assert_eq!("a\nb\n".lines().count(), 2);
        assert_eq!("a\r\nb\r\n".lines().count(), 2);
        assert_eq!("".lines().count(), 0);
    }

    #[test]
    fn test_resolve_wikilink_rejects_traversal_and_absolute() {
        let tmp = env::temp_dir();
        assert!(!resolve_wikilink(&tmp, "../etc/passwd"));
        assert!(!resolve_wikilink(&tmp, "/etc/passwd"));
    }

    #[test]
    fn test_search_skips_private_and_raw_archive() {
        let tmp = env::temp_dir().join(format!("atlas_rs_priv_{}", process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("90-raw-archive")).unwrap();
        let make = |priv_flag: &str| {
            format!(
                "---\nid: x\ntitle: \"Secretword\"\nlayer: L3\ndomain: ai\nsummary: \"\"\nstatus: verified\nprivate: {priv_flag}\nupdated: 2026-12-22\nparents: []\ncites: []\nsupports: []\ncontradicts: []\napplies_to: []\nconfidence: 1.0\n---\nbody\n"
            )
        };
        fs::write(tmp.join("priv.md"), make("true")).unwrap();
        fs::write(tmp.join("90-raw-archive").join("raw.md"), make("false")).unwrap();
        fs::write(tmp.join("pub.md"), make("false")).unwrap();
        let hits = search_atlas(&tmp, "secretword", 10);
        let _ = fs::remove_dir_all(&tmp);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].rel_path, "pub.md");
    }

    #[test]
    fn test_resolve_wikilink_rejects_external_symlink() {
        let base = env::temp_dir().join(format!("atlas_rs_symlink_{}", process::id()));
        let vault = base.join("vault");
        let outside = base.join("outside");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&vault).unwrap();
        fs::create_dir_all(&outside).unwrap();
        let secret = outside.join("secret.md");
        fs::write(&secret, "secret").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&secret, vault.join("escape.md")).unwrap();
        let resolved = resolve_wikilink(&vault, "escape");
        let _ = fs::remove_dir_all(&base);
        assert!(
            !resolved,
            "wikilink symlink escaping vault root must be rejected"
        );
    }

    #[test]
    fn test_l3_frontmatter_validator_parity_with_atlas_lint() {
        use homelab_core::{REQUIRED_ATLAS_FRONTMATTER_KEYS, validate_l3_frontmatter};

        let tmp = env::temp_dir().join(format!("atlas_rs_l3_parity_{}", process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let valid_l3 = "---\n\
id: \"2026-deadbeef-parity\"\n\
title: \"Schema Parity Note\"\n\
layer: L3\n\
domain: ai-and-ml\n\
summary: \"Validates shared L3 frontmatter helper parity.\"\n\
status: verified\n\
private: false\n\
updated: 2026-12-23\n\
parents: []\n\
cites: []\n\
supports: []\n\
contradicts: []\n\
applies_to: []\n\
confidence: 0.95\n\
---\n\
# Schema Parity Note\n\nBody line.\n";
        let (valid_meta, _) = parse_frontmatter(valid_l3);
        assert_eq!(validate_l3_frontmatter(&valid_meta), Ok(()));
        fs::write(tmp.join("valid.md"), valid_l3).unwrap();
        let clean_report = lint_vault(&tmp, false, false);
        assert!(
            clean_report.errors.is_empty(),
            "valid L3 note failed lint: {:?}",
            clean_report.errors
        );

        // Removing any key from REQUIRED_ATLAS_FRONTMATTER_KEYS must fail BOTH validator and lint_vault.
        for key in REQUIRED_ATLAS_FRONTMATTER_KEYS {
            let prefix = format!("{key}:");
            let mutated: String = valid_l3
                .lines()
                .filter(|ln| !ln.starts_with(&prefix))
                .collect::<Vec<_>>()
                .join("\n")
                + "\n";
            let (m_meta, _) = parse_frontmatter(&mutated);
            assert!(
                validate_l3_frontmatter(&m_meta).is_err(),
                "validator must reject L3 note missing key '{key}'"
            );
            fs::write(tmp.join("valid.md"), &mutated).unwrap();
            let rep = lint_vault(&tmp, false, false);
            assert!(
                rep.errors
                    .iter()
                    .any(|e| e.contains("missing frontmatter keys") && e.contains(key)),
                "lint_vault must reject L3 note missing key '{key}', got: {:?}",
                rep.errors
            );
        }

        // Invalid L3 fields (wrong layer, out-of-range confidence) are rejected by shared helper.
        let mut invalid_meta = valid_meta.clone();
        invalid_meta.insert("layer".into(), "L2".into());
        invalid_meta.insert("confidence".into(), "2.0".into());
        assert!(validate_l3_frontmatter(&invalid_meta).is_err());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_strict_l3_flags_invalid_l3_values_and_keeps_strict_backward_compatible() {
        let tmp = env::temp_dir().join(format!("atlas_rs_strict_l3_{}", process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let valid_l3 = "---\n\
id: \"2026-abcd1234-valid\"\n\
title: \"Valid L3\"\n\
layer: L3\n\
domain: ai-and-ml\n\
summary: \"Valid L3 summary.\"\n\
status: verified\n\
private: false\n\
updated: 2026-12-23\n\
parents: []\n\
cites: []\n\
supports: []\n\
contradicts: []\n\
applies_to: []\n\
confidence: 0.92\n\
---\n\
# Valid L3\n\nBody.\n";

        let bad_l3 = "---\n\
id: \"2026-abcd1234-bad\"\n\
title: \"Legacy Bad L3\"\n\
layer: L3\n\
domain: ai-and-ml\n\
summary: \"Has all 14 keys but invalid L3 values.\"\n\
status: legacy_unknown\n\
private: maybe\n\
updated: 2025/01/01\n\
parents: []\n\
cites: []\n\
supports: []\n\
contradicts: []\n\
applies_to: []\n\
confidence: 1.5\n\
---\n\
# Legacy Bad L3\n\nBody.\n";

        let valid_l2 = "---\n\
id: \"l2-router\"\n\
title: \"L2 Router\"\n\
layer: L2\n\
domain: ai-and-ml\n\
summary: \"L2 note should not be audited by strict-l3.\"\n\
status: custom-l2-status\n\
private: false\n\
updated: 2026-12-23\n\
parents: []\n\
cites: []\n\
supports: []\n\
contradicts: []\n\
applies_to: []\n\
confidence: 0.9\n\
---\n\
# L2 Router\n\nBody.\n";

        fs::write(tmp.join("valid_l3.md"), valid_l3).unwrap();
        fs::write(tmp.join("bad_l3.md"), bad_l3).unwrap();
        fs::write(tmp.join("valid_l2.md"), valid_l2).unwrap();

        // Backward-compatible default (--strict without --strict-l3) reports 0 errors.
        let compat_report = lint_vault_with_strict_l3(&tmp, false, false, false);
        assert!(
            compat_report.errors.is_empty(),
            "existing --strict behavior must remain backward-compatible, got: {:?}",
            compat_report.errors
        );

        // --strict-l3 validates L3 values via homelab_core::validate_l3_frontmatter and skips L2.
        let strict_l3_report = lint_vault_with_strict_l3(&tmp, false, false, true);
        assert!(
            strict_l3_report
                .errors
                .iter()
                .any(|e| e.contains("bad_l3.md") && e.contains("invalid status")),
            "expected invalid status on bad_l3.md, got: {:?}",
            strict_l3_report.errors
        );
        assert!(
            strict_l3_report
                .errors
                .iter()
                .any(|e| e.contains("bad_l3.md") && e.contains("invalid boolean private")),
            "expected invalid private on bad_l3.md, got: {:?}",
            strict_l3_report.errors
        );
        assert!(
            strict_l3_report
                .errors
                .iter()
                .any(|e| e.contains("bad_l3.md") && e.contains("invalid YYYY-MM-DD updated date")),
            "expected invalid updated date on bad_l3.md, got: {:?}",
            strict_l3_report.errors
        );
        assert!(
            strict_l3_report
                .errors
                .iter()
                .any(|e| e.contains("bad_l3.md") && e.contains("invalid confidence")),
            "expected invalid confidence on bad_l3.md, got: {:?}",
            strict_l3_report.errors
        );
        assert!(
            !strict_l3_report
                .errors
                .iter()
                .any(|e| e.contains("valid_l3.md")),
            "valid_l3.md must pass --strict-l3: {:?}",
            strict_l3_report.errors
        );
        assert!(
            !strict_l3_report
                .errors
                .iter()
                .any(|e| e.contains("valid_l2.md")),
            "L2 notes must not be flagged by --strict-l3: {:?}",
            strict_l3_report.errors
        );

        // Missing-key L3 note must report missing frontmatter keys once (no duplicate error).
        let missing_key_l3 = valid_l3.replace("updated: 2026-12-23\n", "");
        fs::write(tmp.join("missing_l3.md"), missing_key_l3).unwrap();
        let dup_report = lint_vault_with_strict_l3(&tmp, false, false, true);
        let missing_count = dup_report
            .errors
            .iter()
            .filter(|e| e.contains("missing_l3.md") && e.contains("missing frontmatter keys"))
            .count();
        assert_eq!(
            missing_count, 1,
            "missing frontmatter keys should not be duplicated under --strict-l3: {:?}",
            dup_report.errors
        );

        // CLI parser supports --strict-l3 independently of --strict.
        let parsed = parse_lint_args(&["--strict-l3".to_string(), tmp.display().to_string()])
            .unwrap()
            .unwrap();
        assert!(parsed.strict_l3);
        assert!(!parsed.strict);
        assert_eq!(parsed.vault, tmp);

        let _ = fs::remove_dir_all(&tmp);
    }
}
