use super::*;

fn src(index: usize, url: &str, title: &str, snippet: &str, excerpt: &str) -> Source {
    Source {
        index,
        url: url.to_string(),
        title: title.to_string(),
        snippet: snippet.to_string(),
        excerpt: excerpt.to_string(),
    }
}

fn sample_sources() -> Vec<Source> {
    vec![
        src(
            1,
            "https://arxiv.org/abs/2301.12776",
            "PAC4SAC: PAC-Bayesian Soft Actor-Critic Learning",
            "PAC-Bayesian critic objective for reinforcement learning.",
            "PAC4SAC uses a PAC-Bayesian bound as the critic-training objective.",
        ),
        src(
            2,
            "https://arxiv.org/abs/2603.17339",
            "citecheck: An MCP Server for Automated Bibliographic Verification",
            "Validates bibliographic metadata against PubMed, Crossref, and arXiv.",
            "citecheck validates bibliographic metadata with a 47-test suite.",
        ),
        src(
            3,
            "https://doi.org/10.1145/3772318.3791101",
            "PaperTrail: A Claim-Evidence Interface for Scholarly QA",
            "Provenance interface for scholarly Q&A.",
            "PaperTrail grounds provenance in LLM-based scholarly Q&A.",
        ),
        src(
            4,
            "https://example.org/hypic-photo-editor",
            "Hypic Photo Editor App Review",
            "Mobile photo editing filters and retouching.",
            "Hypic is a consumer photo-editing application.",
        ),
    ]
}

#[test]
fn test_t3_citecheck_passes_valid_citations_and_ignores_code_and_caveats() {
    let sources = sample_sources();
    let draft = "PAC4SAC uses a PAC-Bayesian bound (arXiv:2301.12776) [1]. \
        Metadata checking is handled by citecheck [2] and PaperTrail (10.1145/3772318.3791101) [3]. \
        Example array `items[99]` and fenced block:\n```rust\nlet x = arr[0];\n```\n\
        Read more at [the docs](https://arxiv.org/abs/2603.17339).\n\
        Note: arXiv:2699.99999 is not retrieved in the supplied sources.";
    let rep = precheck_citations(draft, &sources);
    assert!(rep.passed, "expected pass, got issues: {:?}", rep.issues);
    assert!(rep.issues.is_empty());
}

#[test]
fn test_t3_citecheck_flags_out_of_range_and_zero_indices() {
    let sources = sample_sources();
    let draft = "Unsupported claim [0] and hallucinated citation [9] and range [2-7].";
    let rep = precheck_citations(draft, &sources);
    assert!(!rep.passed);
    assert!(
        rep.issues.iter().any(|i| i.contains("[0]")),
        "missing [0] flag: {:?}",
        rep.issues
    );
    assert!(
        rep.issues.iter().any(|i| i.contains("[9]")),
        "missing [9] flag: {:?}",
        rep.issues
    );
    assert!(
        rep.issues.iter().any(|i| i.contains("[5]")),
        "missing expanded range [5] flag: {:?}",
        rep.issues
    );
}

#[test]
fn test_t3_citecheck_flags_swapped_and_nonexistent_arxiv_doi_and_url() {
    let sources = sample_sources();
    let draft = "The citecheck paper arXiv:2603.17339 validates references [1]. \
        Nonexistent paper arXiv:2599.12345 reports 99% accuracy [2]. \
        Swapped DOI 10.1145/3772318.3791101 appears in [2]. \
        Invented DOI 10.9999/fake.2026 reports speedup [3]. \
        Fabricated URL https://nonexistent.invalid/bench-2026 supports it [2].";
    let rep = precheck_citations(draft, &sources);
    assert!(!rep.passed);
    assert!(
        rep.issues
            .iter()
            .any(|i| i.contains("2603.17339") && i.contains("[2]") && i.contains("[1]")),
        "missing swapped arXiv flag: {:?}",
        rep.issues
    );
    assert!(
        rep.issues.iter().any(|i| i.contains("2599.12345")),
        "missing nonexistent arXiv flag: {:?}",
        rep.issues
    );
    assert!(
        rep.issues
            .iter()
            .any(|i| i.contains("10.1145/3772318.3791101") && i.contains("[3]")),
        "missing swapped DOI flag: {:?}",
        rep.issues
    );
    assert!(
        rep.issues.iter().any(|i| i.contains("10.9999/fake.2026")),
        "missing nonexistent DOI flag: {:?}",
        rep.issues
    );
    assert!(
        rep.issues.iter().any(|i| i.contains("nonexistent.invalid")),
        "missing nonexistent URL flag: {:?}",
        rep.issues
    );
}

#[test]
fn test_t3_citecheck_flags_swapped_unique_source_title_term() {
    let sources = sample_sources();
    let draft = "Hypic provides mid-context KV stitching [1]. \
        PaperTrail runs on mobile devices [2].";
    let rep = precheck_citations(draft, &sources);
    assert!(!rep.passed);
    assert!(
        rep.issues
            .iter()
            .any(|i| i.contains("Hypic") && i.contains("[4]") && i.contains("[1]")),
        "missing Hypic swap flag: {:?}",
        rep.issues
    );
    assert!(
        rep.issues
            .iter()
            .any(|i| i.contains("PaperTrail") && i.contains("[3]") && i.contains("[2]")),
        "missing PaperTrail swap flag: {:?}",
        rep.issues
    );
}

#[test]
fn test_t3_citecheck_does_not_flag_contrast_or_multi_source_valid_citation() {
    let sources = sample_sources();
    let draft = "Unlike PAC4SAC, citecheck validates bibliographic metadata [2]. \
        Both PAC4SAC and citecheck were surveyed [1][2]. \
        [1] contains no 'Hypic' reference.";
    let rep = precheck_citations(draft, &sources);
    assert!(
        rep.passed,
        "unexpected false positive issues: {:?}",
        rep.issues
    );
}
