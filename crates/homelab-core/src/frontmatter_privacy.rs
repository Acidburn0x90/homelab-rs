use crate::{is_private_meta, parse_frontmatter};

fn next_line_with_end(s: &str) -> Option<(&str, &str, &str)> {
    if s.is_empty() {
        return None;
    }
    let bytes = s.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            let line = s[..i].strip_suffix('\r').unwrap_or(&s[..i]);
            return Some((line, &s[..=i], &s[i + 1..]));
        } else if b == b'\r' {
            return if bytes.get(i + 1) == Some(&b'\n') {
                Some((&s[..i], &s[..i + 2], &s[i + 2..]))
            } else {
                Some((&s[..i], &s[..=i], &s[i + 1..]))
            };
        }
    }
    Some((s, s, ""))
}

fn match_private_true_kv(s: &str) -> Option<&str> {
    let s = s.strip_prefix(['\'', '"']).unwrap_or(s);
    if s.len() < 7 || !s.is_char_boundary(7) || !s[..7].eq_ignore_ascii_case("private") {
        return None;
    }
    let s = s[7..].strip_prefix(['\'', '"']).unwrap_or(&s[7..]);
    let s = s
        .trim_start_matches([' ', '\t', '\r', '\n'])
        .strip_prefix(':')?;
    let s = s.trim_start_matches([' ', '\t', '\r', '\n']);
    let (s, quoted) = match s.strip_prefix(['\'', '"']) {
        Some(r) => (r.trim_start_matches([' ', '\t']), true),
        None => (s, false),
    };
    if s.len() < 4 || !s.is_char_boundary(4) || !s[..4].eq_ignore_ascii_case("true") {
        return None;
    }
    let mut s = &s[4..];
    if quoted {
        s = s.trim_start_matches([' ', '\t']);
        s = s.strip_prefix(['\'', '"']).unwrap_or(s);
    }
    Some(s)
}

fn fm_raw_has_private_true(fm_raw: &str) -> bool {
    let mut rem = fm_raw;
    while let Some((line, _, next_rem)) = next_line_with_end(rem) {
        let mut s = line.trim_start_matches([' ', '\t']);
        while let Some(after_dash) = s.strip_prefix('-') {
            if !after_dash.starts_with([' ', '\t']) {
                break;
            }
            s = after_dash.trim_start_matches([' ', '\t']);
        }
        if let Some(rest) = match_private_true_kv(s) {
            let rest = rest.strip_prefix(['\'', '"']).unwrap_or(rest);
            let tail = rest.trim_start_matches([' ', '\t']);
            if tail.is_empty() || tail.starts_with('#') {
                return true;
            }
        }
        rem = next_rem;
    }
    let bytes = fm_raw.as_bytes();
    for i in 0..bytes.len() {
        if !fm_raw.is_char_boundary(i)
            || (i > 0
                && !matches!(
                    bytes[i - 1],
                    b'{' | b'[' | b',' | b' ' | b'\t' | b'\r' | b'\n'
                ))
        {
            continue;
        }
        if let Some(rest) = match_private_true_kv(&fm_raw[i..]) {
            let tail = rest.trim_start_matches([' ', '\t', '\r', '\n']);
            if tail.is_empty() || tail.starts_with([',', '}', ']', '#']) {
                return true;
            }
        }
    }
    false
}

/// Fail-closed frontmatter privacy detector aligned with `agy_core.is_private_text_content(".md", text)`.
pub fn is_private_markdown_text(text: &str) -> bool {
    let clean = text.trim_start_matches('\u{feff}');
    let Some((first_line, _, after_open)) = next_line_with_end(clean) else {
        return false;
    };
    if first_line.trim_end_matches([' ', '\t']) != "---" {
        return false;
    }
    let mut rem = after_open;
    let mut fm_len = 0usize;
    while let Some((line, raw_chunk, next_rem)) = next_line_with_end(rem) {
        if line.trim_end_matches([' ', '\t']) == "---" {
            let (meta, _) = parse_frontmatter(clean);
            return is_private_meta(&meta) || fm_raw_has_private_true(&after_open[..fm_len]);
        }
        fm_len += raw_chunk.len();
        rem = next_rem;
    }
    true
}

/// Alias for [`is_private_markdown_text`] checking fail-closed YAML frontmatter privacy.
pub fn is_private_frontmatter(text: &str) -> bool {
    is_private_markdown_text(text)
}
