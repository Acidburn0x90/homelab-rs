use homelab_core::html_to_clean_text;
use quick_xml::Reader;
use quick_xml::events::{BytesStart, Event};

use super::date::parse_date_to_epoch;
use super::{
    FeedEntry, MAX_CAPTURE_BYTES, MAX_ENTRIES_PER_FEED, MAX_PULSE_SNIPPET_CHARS, MAX_XML_DEPTH,
};

fn clean_text(raw: &str, max_chars: usize) -> String {
    let cleaned = html_to_clean_text(raw, max_chars.saturating_mul(2));
    cleaned
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(max_chars)
        .collect()
}

fn field_for_tag(raw_tag: &str) -> Option<&'static str> {
    match raw_tag {
        "title" => Some("title"),
        "link" => Some("link"),
        "guid" | "id" => Some("id"),
        "description" | "summary" => Some("summary"),
        "content" | "content:encoded" => Some("content"),
        "pubdate" | "published" | "updated" | "dc:date" | "date" => Some("date"),
        _ => None,
    }
}

fn resolve_general_ref(e: &quick_xml::events::BytesRef) -> Option<String> {
    if let Ok(Some(ch)) = e.resolve_char_ref() {
        return Some(ch.to_string());
    }
    let raw = e
        .xml_content(quick_xml::XmlVersion::Explicit1_0)
        .into_owned();
    let name = raw.trim_start_matches('&').trim_end_matches(';');
    match name {
        "amp" => Some("&".to_string()),
        "lt" => Some("<".to_string()),
        "gt" => Some(">".to_string()),
        "quot" => Some("\"".to_string()),
        "apos" => Some("'".to_string()),
        _ => None,
    }
}

fn push_capped(buf: &mut String, chunk: &str, max_bytes: usize) {
    let remaining = max_bytes.saturating_sub(buf.len());
    if remaining == 0 || chunk.is_empty() {
        return;
    }
    if chunk.len() <= remaining {
        buf.push_str(chunk);
        return;
    }
    let mut end = remaining;
    while end > 0 && !chunk.is_char_boundary(end) {
        end -= 1;
    }
    if let Some(prefix) = chunk.get(..end) {
        buf.push_str(prefix);
    }
}

fn extract_link_href(e: &BytesStart<'_>) -> Option<String> {
    let mut href: Option<String> = None;
    let mut rel: Option<String> = None;
    for attr in e.attributes().flatten() {
        let key = attr.key.local_name().as_ref().to_ascii_lowercase();
        let Ok(value) = attr.normalized_value(quick_xml::XmlVersion::Explicit1_0) else {
            continue;
        };
        if key == "href" {
            href = Some(value.trim().to_string());
        } else if key == "rel" {
            rel = Some(value.trim().to_ascii_lowercase());
        }
    }
    match href {
        Some(h) if !h.is_empty() && rel.as_deref().is_none_or(|r| r == "alternate") => Some(h),
        _ => None,
    }
}

fn sanitize_entry_url(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("http:///") || lower.starts_with("https:///") {
        return None;
    }
    let parsed = url::Url::parse(trimmed).ok()?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return None;
    }
    if parsed.host_str().is_none_or(str::is_empty) {
        return None;
    }
    Some(parsed.as_str().to_string())
}

pub(crate) fn parse_feed_xml_checked(
    xml: &str,
    fallback_title: &str,
) -> Result<Vec<FeedEntry>, String> {
    struct Draft {
        title: String,
        link: String,
        id: String,
        summary: String,
        content: String,
        date: String,
    }
    impl Draft {
        fn new() -> Self {
            Self {
                title: String::new(),
                link: String::new(),
                id: String::new(),
                summary: String::new(),
                content: String::new(),
                date: String::new(),
            }
        }
    }

    let mut reader = Reader::from_str(xml);
    let mut depth: usize = 0;
    let mut entry_depth: Option<usize> = None;
    let mut draft = Draft::new();
    let mut entries = Vec::new();
    let mut capture: Option<(&'static str, usize, String)> = None;

    loop {
        match reader.read_event() {
            Ok(Event::Start(e)) => {
                depth += 1;
                if depth > MAX_XML_DEPTH {
                    return Err("XML nesting depth limit exceeded".to_string());
                }
                let raw_tag = e.name().as_ref().to_ascii_lowercase();
                if entry_depth.is_none() && (raw_tag == "item" || raw_tag == "entry") {
                    entry_depth = Some(depth);
                    draft = Draft::new();
                    capture = None;
                } else if let Some(ed) = entry_depth
                    && depth == ed + 1
                {
                    if raw_tag == "link"
                        && draft.link.is_empty()
                        && let Some(href) = extract_link_href(&e)
                    {
                        draft.link = href;
                    }
                    if capture.is_none()
                        && let Some(field) = field_for_tag(&raw_tag)
                    {
                        capture = Some((field, depth, String::new()));
                    }
                }
            }
            Ok(Event::Empty(e)) => {
                if let Some(ed) = entry_depth
                    && depth == ed
                    && draft.link.is_empty()
                    && e.name().as_ref().eq_ignore_ascii_case("link")
                    && let Some(href) = extract_link_href(&e)
                {
                    draft.link = href;
                }
            }
            Ok(Event::End(e)) => {
                let raw_tag = e.name().as_ref().to_ascii_lowercase();
                if capture
                    .as_ref()
                    .is_some_and(|(_, cap_depth, _)| *cap_depth == depth)
                    && let Some((field, _, text)) = capture.take()
                {
                    let value = text.trim();
                    match field {
                        "title" => draft.title = value.to_string(),
                        "link" => {
                            if draft.link.is_empty() {
                                draft.link = value.to_string();
                            }
                        }
                        "id" => draft.id = value.to_string(),
                        "summary" => {
                            if !value.is_empty() {
                                if !draft.summary.is_empty() {
                                    push_capped(&mut draft.summary, " ", MAX_CAPTURE_BYTES);
                                }
                                push_capped(&mut draft.summary, value, MAX_CAPTURE_BYTES);
                            }
                        }
                        "content" => {
                            if !value.is_empty() && draft.content.is_empty() {
                                draft.content = value.to_string();
                            }
                        }
                        "date" if draft.date.is_empty() => draft.date = value.to_string(),
                        _ => {}
                    }
                }
                let closing_entry =
                    entry_depth == Some(depth) && (raw_tag == "item" || raw_tag == "entry");
                depth = depth.saturating_sub(1);
                if closing_entry {
                    entry_depth = None;
                    let url = if !draft.link.trim().is_empty() {
                        sanitize_entry_url(&draft.link)
                    } else {
                        sanitize_entry_url(&draft.id)
                    };
                    let Some(url) = url else {
                        continue;
                    };
                    let summary_source = if draft.summary.trim().is_empty() {
                        draft.content.as_str()
                    } else {
                        draft.summary.as_str()
                    };
                    let summary = clean_text(summary_source, MAX_PULSE_SNIPPET_CHARS);
                    let mut title = clean_text(&draft.title, 280);
                    if title.is_empty() {
                        title = summary.chars().take(120).collect();
                    }
                    if title.is_empty() {
                        title = fallback_title.to_string();
                    }
                    let entry_key = if !draft.id.trim().is_empty() {
                        draft.id.trim().to_string()
                    } else {
                        url.clone()
                    };
                    if !entry_key.is_empty() && !title.is_empty() {
                        entries.push(FeedEntry {
                            entry_key,
                            url,
                            title,
                            summary,
                            published_at: parse_date_to_epoch(&draft.date),
                        });
                        if entries.len() >= MAX_ENTRIES_PER_FEED {
                            return Ok(entries);
                        }
                    }
                }
            }
            Ok(Event::Text(e)) => {
                if let Some((_, _, text)) = capture.as_mut() {
                    let decoded = e.xml_content(quick_xml::XmlVersion::Explicit1_0);
                    push_capped(text, &decoded, MAX_CAPTURE_BYTES);
                }
            }
            Ok(Event::CData(e)) => {
                if let Some((_, _, text)) = capture.as_mut() {
                    let decoded = e.xml_content(quick_xml::XmlVersion::Explicit1_0);
                    push_capped(text, &decoded, MAX_CAPTURE_BYTES);
                }
            }
            Ok(Event::GeneralRef(e)) => {
                if let Some((_, _, text)) = capture.as_mut()
                    && let Some(resolved) = resolve_general_ref(&e)
                {
                    push_capped(text, &resolved, MAX_CAPTURE_BYTES);
                }
            }
            Ok(Event::Eof) => {
                if depth != 0 {
                    return Err("malformed XML: unclosed element at EOF".to_string());
                }
                break;
            }
            Err(e) => return Err(format!("malformed XML: {e}")),
            _ => {}
        }
    }
    Ok(entries)
}

#[cfg(test)]
pub(crate) fn parse_feed_xml(xml: &str, fallback_title: &str) -> Vec<FeedEntry> {
    parse_feed_xml_checked(xml, fallback_title).unwrap_or_default()
}
