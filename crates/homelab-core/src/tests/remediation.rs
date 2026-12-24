use super::*;

#[test]
fn test_validate_l3_frontmatter_accepts_valid_and_rejects_missing_or_invalid() {
    let valid_inline = "---\n\
id: \"2026-abcd1234-test\"\n\
title: \"Test Dossier\"\n\
layer: L3\n\
domain: \"agentic-engineering\"\n\
summary: \"Concise summary.\"\n\
status: verified\n\
private: false\n\
updated: \"2026-12-23\"\n\
parents: [\"[[00-ATLAS|Atlas]]\"]\n\
cites: []\n\
supports: []\n\
contradicts: []\n\
applies_to: []\n\
confidence: 0.920\n\
---\n\
# Body\n";
    let (meta, _) = parse_frontmatter(valid_inline);
    assert!(missing_atlas_frontmatter_keys(&meta).is_empty());
    assert_eq!(validate_l3_frontmatter(&meta), Ok(()));

    let mut block_meta = meta.clone();
    block_meta.insert("status".into(), "needs_review".into());
    block_meta.insert("cites".into(), String::new());
    assert_eq!(validate_l3_frontmatter(&block_meta), Ok(()));

    let mut missing_meta = meta.clone();
    missing_meta.remove("confidence");
    missing_meta.remove("parents");
    let missing_keys = missing_atlas_frontmatter_keys(&missing_meta);
    assert_eq!(missing_keys, vec!["parents", "confidence"]);
    let errs = validate_l3_frontmatter(&missing_meta).unwrap_err();
    assert!(
        errs.iter()
            .any(|e| e.contains("parents") && e.contains("confidence")),
        "expected missing key error, got: {errs:?}"
    );

    let mut bad = meta.clone();
    bad.insert("id".into(), "   ".into());
    bad.insert("layer".into(), "L2".into());
    bad.insert("status".into(), "bogus_status".into());
    bad.insert("private".into(), "yes".into());
    bad.insert("updated".into(), "2026-13-40".into());
    bad.insert("confidence".into(), "1.5".into());
    bad.insert("parents".into(), "not-a-list".into());
    let bad_errs = validate_l3_frontmatter(&bad).unwrap_err();
    assert!(bad_errs.iter().any(|e| e.contains("id")), "{bad_errs:?}");
    assert!(bad_errs.iter().any(|e| e.contains("layer")), "{bad_errs:?}");
    assert!(
        bad_errs.iter().any(|e| e.contains("status")),
        "{bad_errs:?}"
    );
    assert!(
        bad_errs.iter().any(|e| e.contains("private")),
        "{bad_errs:?}"
    );
    assert!(
        bad_errs.iter().any(|e| e.contains("updated")),
        "{bad_errs:?}"
    );
    assert!(
        bad_errs.iter().any(|e| e.contains("confidence")),
        "{bad_errs:?}"
    );
    assert!(
        bad_errs.iter().any(|e| e.contains("parents")),
        "{bad_errs:?}"
    );

    let (empty_meta, _) = parse_frontmatter("plain markdown without frontmatter\n");
    assert_eq!(
        missing_atlas_frontmatter_keys(&empty_meta).len(),
        REQUIRED_ATLAS_FRONTMATTER_KEYS.len()
    );
    assert!(validate_l3_frontmatter(&empty_meta).is_err());
}

#[test]
fn test_rr04_rejects_ipv6_translation_and_special_prefixes() {
    use std::net::IpAddr;

    let reject = [
        "64:ff9b::127.0.0.1",
        "64:ff9b::8.8.8.8",
        "64:ff9b:1::10.0.0.1",
        "64:ff9b:1:ffff::1",
        "::127.0.0.1",
        "::93.184.216.34",
        "::2",
        "::ffff:0:127.0.0.1",
        "::ffff:0:8.8.8.8",
        "2002:7f00:1::1",
        "2002:5db8:d822::1",
        "2001::1",
        "2001:0:4136:e378:8000:63bf:3fff:fdd2",
        "100::1",
        "100::dead:beef",
        "2001:2::1",
        "2001:2:0:1::1",
    ];
    for s in reject {
        let ip: IpAddr = s.parse().unwrap();
        assert!(!is_public_unicast_ip(ip), "RR-04 must reject {s}");
    }

    let accept = [
        "2606:2800:220:1:248:1893:25c8:1946",
        "2001:4860:4860::8888",
        "2620:fe::fe",
    ];
    for s in accept {
        let ip: IpAddr = s.parse().unwrap();
        assert!(is_public_unicast_ip(ip), "RR-04 must still accept {s}");
    }
}

#[test]
fn test_pm02_bom_frontmatter_and_case_insensitive_private_meta() {
    let bom_upper = "\u{feff}\u{feff}---\nPrivate: true\ntitle: \"Secret\"\n---\nConfidential\n";
    let (meta, body) = parse_frontmatter(bom_upper);
    assert_eq!(body, "Confidential\n");
    assert!(
        is_private_meta(&meta),
        "PM-02 must block mixed-case Private: true after leading BOMs: {meta:?}"
    );

    let all_caps = "\u{feff}---\r\nPRIVATE: TRUE # comment\r\nprivate: false\r\n---\r\nBody\r\n";
    let (meta2, _) = parse_frontmatter(all_caps);
    assert!(
        is_private_meta(&meta2),
        "PM-02 must fail closed when any case-insensitive private key is true: {meta2:?}"
    );
}

#[test]
fn test_r2a06_ipv6_strict_iana_global_unicast_allowlist() {
    use std::net::IpAddr;

    let must_reject = [
        "fec0::1",
        "fec0:0:0:ffff::1",
        "3fff::1",
        "3fff:0fff::1",
        "2001:20::1",
        "2001:1ff::1",
        "5f00::1",
        "64:ff9b::7f00:1",
        "64:ff9b:1::1",
        "100::1",
        "2001:db8::1",
        "2002:7f00:1::1",
        "fc00::1",
        "fe80::1",
        "::1",
        "ff02::1",
    ];
    for raw in must_reject {
        let ip: IpAddr = raw.parse().unwrap();
        assert!(!is_public_unicast_ip(ip), "R2A-06 must reject {raw}");
    }

    let must_accept = [
        "2001:200::1",
        "2001:4860:4860::8888",
        "2606:4700:4700::1111",
        "3fff:1000::1",
    ];
    for raw in must_accept {
        let ip: IpAddr = raw.parse().unwrap();
        assert!(is_public_unicast_ip(ip), "R2A-06 must accept {raw}");
    }
}

#[test]
fn test_r2a09_frontmatter_fences_allow_trailing_horizontal_whitespace() {
    let doc = "\u{feff}---   \t\r\nid: trailing-ws\r\nprivate: true\r\n--- \t \r\n# Heading\n";
    let (meta, body) = parse_frontmatter(doc);
    assert_eq!(meta.get("id").map(String::as_str), Some("trailing-ws"));
    assert!(is_private_meta(&meta));
    assert_eq!(body, "# Heading\n");

    let eof_close = "---  \ntitle: \"Clean\"\n---\t ";
    let (meta_eof, body_eof) = parse_frontmatter(eof_close);
    assert_eq!(meta_eof.get("title").map(String::as_str), Some("Clean"));
    assert_eq!(body_eof, "");
}

#[test]
fn test_w3b_private_frontmatter_parity_with_agy_core() {
    let must_be_private = [
        "---",
        "\u{feff}--- \t\r\ntitle: Unclosed\r\n",
        "---\ntitle: Truncated without closing fence\nBody line\n",
        "\u{feff}---\n{private: true, id: x}\n---\nSecret\n",
        "---\n{\"private\": true}\n---\nSecret\n",
        "---\ntitle: Flow\nmeta: {id: 1, private: true}\n---\nSecret\n",
        "---\nitems: [{'private': \"true\"}]\n---\nSecret\n",
        "---\nmeta:\n  private: true\n---\nSecret\n",
        "---\nmeta:\n\t- private: 'true' # comment\n---\nSecret\n",
        "---\n'private': \"true\"\n---\nSecret\n",
        "---\n\"PRIVATE\": \" TRUE \"\n---\nSecret\n",
        "---\nprivate: true\nprivate: false\n---\nDuplicate key attempt\n",
        "---\nprivate: \"true\n---\nMalformed unclosed quote\n",
    ];
    for doc in must_be_private {
        assert!(
            is_private_markdown_text(doc) && is_private_frontmatter(doc),
            "W3B-1 P1: expected fail-closed private=true for:\n{doc:?}"
        );
    }

    let must_be_public = [
        "",
        "\u{feff}# Normal Heading\nMentioning {private: true} in body.\n",
        "---\ntitle: Public\nprivate: false\n---\nProse mentioning {private: true} and 'private': \"true\".\n",
        "---\ntitle: Public\nnested:\n  private: false\n---\nBody\n",
        "---\ntitle: Public\nsummary: \"Set private: true\"\nprivate: false\n---\nBody\n",
        "---\nprivate_key_id: true\nprivate: false\n---\nBody\n",
    ];
    for doc in must_be_public {
        assert!(
            !is_private_markdown_text(doc) && !is_private_frontmatter(doc),
            "W3B-1 P1: expected public=false for:\n{doc:?}"
        );
    }
}
