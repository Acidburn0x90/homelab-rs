use crate::http_retry::days_from_civil;

pub(super) fn parse_date_to_epoch(raw: &str) -> Option<i64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if s.len() >= 10 && s.as_bytes().get(4) == Some(&b'-') {
        return parse_iso8601_date(s);
    }
    parse_rfc2822_date(s)
}

fn parse_ascii_digits_i64(bytes: &[u8]) -> Option<i64> {
    if bytes.is_empty() || !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    std::str::from_utf8(bytes).ok()?.parse().ok()
}

fn parse_tz_offset_secs(raw: &str) -> Option<i64> {
    let trimmed = raw.trim();
    let (sign, rest) = if let Some(r) = trimmed.strip_prefix('+') {
        (1i64, r)
    } else {
        (-1i64, trimmed.strip_prefix('-')?)
    };
    let mut digits = [0u8; 4];
    let mut count = 0usize;
    for b in rest.bytes() {
        if b.is_ascii_digit() {
            digits[count] = b;
            count += 1;
            if count == 4 {
                break;
            }
        } else if b != b':' {
            break;
        }
    }
    if count < 4 {
        return None;
    }
    let hh = parse_ascii_digits_i64(&digits[0..2])?;
    let mm = parse_ascii_digits_i64(&digits[2..4])?;
    if !(0..=23).contains(&hh) || !(0..=59).contains(&mm) {
        return None;
    }
    hh.checked_mul(3600)?
        .checked_add(mm.checked_mul(60)?)?
        .checked_mul(sign)
}

fn parse_iso8601_date(raw: &str) -> Option<i64> {
    let bytes = raw.as_bytes();
    if bytes.get(4) != Some(&b'-') || bytes.get(7) != Some(&b'-') {
        return None;
    }
    let year = parse_ascii_digits_i64(bytes.get(0..4)?)?;
    let month = parse_ascii_digits_i64(bytes.get(5..7)?)?;
    let day = parse_ascii_digits_i64(bytes.get(8..10)?)?;
    if !(1900..=9999).contains(&year) || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let mut secs = days_from_civil(year, month, day).checked_mul(86_400)?;
    if bytes.len() == 10 {
        return Some(secs);
    }
    if matches!(bytes.get(10), Some(&b'T' | &b't' | &b' ')) {
        if bytes.get(13) != Some(&b':') || bytes.get(16) != Some(&b':') {
            return None;
        }
        let hour = parse_ascii_digits_i64(bytes.get(11..13)?)?;
        let minute = parse_ascii_digits_i64(bytes.get(14..16)?)?;
        let second = parse_ascii_digits_i64(bytes.get(17..19)?)?;
        if !(0..=23).contains(&hour) || !(0..=59).contains(&minute) || !(0..=60).contains(&second) {
            return None;
        }
        let tod = hour
            .checked_mul(3600)?
            .checked_add(minute.checked_mul(60)?)?
            .checked_add(second)?;
        secs = secs.checked_add(tod)?;
        let rest = raw.get(19..)?;
        let rest = if let Some(after_dot) = rest.strip_prefix('.') {
            after_dot.trim_start_matches(|c: char| c.is_ascii_digit())
        } else {
            rest
        };
        let rest_trimmed = rest.trim();
        if !rest_trimmed.is_empty() && !rest_trimmed.eq_ignore_ascii_case("z") {
            let offset = parse_tz_offset_secs(rest_trimmed)?;
            secs = secs.saturating_sub(offset);
        }
        return Some(secs);
    }
    None
}

fn parse_rfc2822_date(raw: &str) -> Option<i64> {
    let tokens: Vec<&str> = raw
        .split_whitespace()
        .map(|t| t.trim_matches(','))
        .filter(|t| !t.is_empty())
        .collect();
    let month_names = [
        "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
    ];
    let month_idx = tokens.iter().position(|t| {
        let lower = t.to_ascii_lowercase();
        month_names.iter().any(|m| lower.starts_with(m))
    })?;
    let month_name = tokens.get(month_idx)?.to_ascii_lowercase();
    let month = month_names.iter().position(|m| month_name.starts_with(m))? as i64 + 1;
    let day = if month_idx > 0 {
        parse_ascii_digits_i64(tokens.get(month_idx - 1)?.as_bytes())?
    } else {
        return None;
    };
    if !(1..=31).contains(&day) {
        return None;
    }
    let year_raw = tokens.get(month_idx + 1)?;
    let mut year = parse_ascii_digits_i64(year_raw.as_bytes())?;
    if (0..100).contains(&year) {
        year += if year >= 70 { 1900 } else { 2000 };
    }
    if !(1900..=9999).contains(&year) {
        return None;
    }
    let mut secs = days_from_civil(year, month, day).checked_mul(86_400)?;
    if let Some(time_tok) = tokens.get(month_idx + 2)
        && time_tok.contains(':')
    {
        let parts: Vec<&str> = time_tok.split(':').collect();
        if !(2..=3).contains(&parts.len()) {
            return None;
        }
        let hh = parse_ascii_digits_i64(parts.first()?.as_bytes())?;
        let mm = parse_ascii_digits_i64(parts.get(1)?.as_bytes())?;
        let ss = match parts.get(2) {
            Some(s) => parse_ascii_digits_i64(s.as_bytes())?,
            None => 0,
        };
        if !(0..=23).contains(&hh) || !(0..=59).contains(&mm) || !(0..=60).contains(&ss) {
            return None;
        }
        let tod = hh
            .checked_mul(3600)?
            .checked_add(mm.checked_mul(60)?)?
            .checked_add(ss)?;
        secs = secs.checked_add(tod)?;
        if let Some(tz) = tokens.get(month_idx + 3) {
            let tz = tz.trim();
            if tz.starts_with('+') || tz.starts_with('-') {
                let offset = parse_tz_offset_secs(tz)?;
                secs = secs.saturating_sub(offset);
            }
        }
    }
    Some(secs)
}

pub(super) fn year_from_epoch(ts: i64) -> u32 {
    let z = ts.div_euclid(86_400) + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    year.clamp(1970, 9999) as u32
}
