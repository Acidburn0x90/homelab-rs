use super::*;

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

    let compat_report = lint_vault_with_strict_l3(&tmp, false, false, false);
    assert!(
        compat_report.errors.is_empty(),
        "existing --strict behavior must remain backward-compatible, got: {:?}",
        compat_report.errors
    );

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

    let parsed = parse_lint_args(&["--strict-l3".to_string(), tmp.display().to_string()])
        .unwrap()
        .unwrap();
    assert!(parsed.strict_l3);
    assert!(!parsed.strict);
    assert_eq!(parsed.vault, tmp);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_pm02_atlas_search_and_lint_respect_bom_and_case_insensitive_private() {
    let tmp = env::temp_dir().join(format!("atlas_rs_pm02_{}", process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let bom_priv = "\u{feff}---\n\
id: p1\n\
title: \"ClassifiedTokenAlpha\"\n\
layer: L3\n\
domain: ai\n\
summary: \"\"\n\
status: verified\n\
Private: true\n\
updated: 2026-12-23\n\
parents: []\n\
cites: []\n\
supports: []\n\
contradicts: []\n\
applies_to: []\n\
confidence: 0.9\n\
---\n\
ClassifiedTokenAlpha secret content.\n";

    let pub_note = "---\n\
id: p2\n\
title: \"ClassifiedTokenAlpha Public\"\n\
layer: L3\n\
domain: ai\n\
summary: \"\"\n\
status: verified\n\
private: false\n\
updated: 2026-12-23\n\
parents: []\n\
cites: []\n\
supports: []\n\
contradicts: []\n\
applies_to: []\n\
confidence: 0.9\n\
---\n\
ClassifiedTokenAlpha public content.\n";

    fs::write(tmp.join("secret_bom.md"), bom_priv).unwrap();
    fs::write(tmp.join("public_ok.md"), pub_note).unwrap();

    let hits = search_atlas(&tmp, "classifiedtokenalpha", 10);
    assert_eq!(
        hits.len(),
        1,
        "PM-02 search_atlas must block BOM + Private: true note: {hits:?}"
    );
    assert_eq!(hits[0].rel_path, "public_ok.md");

    let rep = lint_vault_with_strict_l3(&tmp, false, false, false);
    assert!(
        rep.private_files.iter().any(|p| p == "secret_bom.md"),
        "PM-02 lint must record BOM + Private: true in private_files: {:?}",
        rep.private_files
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_w3b_atlas_search_and_lint_exclude_adversarial_private_frontmatter() {
    let tmp = env::temp_dir().join(format!("atlas_rs_w3b_priv_{}", process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let priv_cases = [
        (
            "unclosed_bom.md",
            "\u{feff}---\nid: u1\ntitle: \"ClassifiedOmegaToken Unclosed\"\nClassifiedOmegaToken secret.\n",
        ),
        (
            "flow_yaml.md",
            "---\n{private: true, id: f1, title: \"ClassifiedOmegaToken Flow\"}\n---\nClassifiedOmegaToken secret.\n",
        ),
        (
            "flow_json.md",
            "---\n{\"private\": true, \"title\": \"ClassifiedOmegaToken FlowJson\"}\n---\nClassifiedOmegaToken secret.\n",
        ),
        (
            "indented_priv.md",
            "---\nid: i1\ntitle: \"ClassifiedOmegaToken Indented\"\nmeta:\n  private: true\n---\nClassifiedOmegaToken secret.\n",
        ),
        (
            "quoted_priv.md",
            "---\nid: q1\ntitle: \"ClassifiedOmegaToken Quoted\"\n'private': \"true\"\n---\nClassifiedOmegaToken secret.\n",
        ),
    ];

    for (name, content) in priv_cases {
        fs::write(tmp.join(name), content).unwrap();
    }

    let public_ctrl = "---\n\
id: pub1\n\
title: \"ClassifiedOmegaToken Public\"\n\
layer: L3\n\
domain: ai\n\
summary: \"Public summary\"\n\
status: verified\n\
private: false\n\
updated: 2026-12-24\n\
parents: []\n\
cites: []\n\
supports: []\n\
contradicts: []\n\
applies_to: []\n\
confidence: 0.9\n\
---\n\
ClassifiedOmegaToken body mentioning {private: true} and 'private': \"true\" in prose.\n";
    fs::write(tmp.join("public_ctrl.md"), public_ctrl).unwrap();

    let hits = search_atlas(&tmp, "classifiedomegatoken", 20);
    assert_eq!(
        hits.len(),
        1,
        "W3B-1 P1: search_atlas must exclude all adversarial private frontmatter variants: {hits:?}"
    );
    assert_eq!(hits[0].rel_path, "public_ctrl.md");

    let rep = lint_vault_with_strict_l3(&tmp, false, false, false);
    for (name, _) in priv_cases {
        assert!(
            rep.private_files.iter().any(|p| p == name),
            "W3B-1 P1: lint must classify {name} as private, got: {:?}",
            rep.private_files
        );
    }
    assert!(
        !rep.private_files.iter().any(|p| p == "public_ctrl.md"),
        "public_ctrl.md must not be classified as private: {:?}",
        rep.private_files
    );

    let _ = fs::remove_dir_all(&tmp);
}
