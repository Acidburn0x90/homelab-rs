# `homelab-rs` — Compact Rust Toolkit for Federated Academic Research, Atlas Linting & Local LLM Routing

[![CI](https://github.com/Acidburn0x90/homelab-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/Acidburn0x90/homelab-rs/actions/workflows/ci.yml)
[![GitDiagram](https://img.shields.io/badge/Architecture-GitDiagram-blue)](https://gitdiagram.com/Acidburn0x90/homelab-rs)

Single Cargo workspace (`opt-level = "z"`, LTO, `panic = "abort"`) replacing CPU-, RAM-, and latency-sensitive Python daemons and CLIs with tiny native binaries while keeping external orchestration clean and composable.

## Architecture

```mermaid
flowchart LR
    CORE["homelab-core\nFrontmatter · Citations · SSRF Guard · Quality Rubrics"]
    ATLAS["atlas-rs\n0-dep Vault Linter + HippoRAG PPR Search"]
    ROUTER["ldr-router-rs\n:11439 LLM Failover + SSE\n:8081 SearXNG Circuit Breaker"]
    RESEARCH["research-rs\nFederated Academic Retrieval · LaTeXML Extract · Brief/Deep/Cite"]
    VAULT["vault-ctl\nTool Registry Verifier & Catalog"]

    CORE --> ATLAS
    CORE --> ROUTER
    CORE --> RESEARCH
    CORE --> VAULT
    RESEARCH --> ROUTER
    RESEARCH --> ATLAS
```

## Crates

| Crate | Purpose | Key Capabilities |
| --- | --- | --- |
| **`crates/homelab-core`** | Shared pure-Rust library | YAML frontmatter & L3 validator, BibTeX/APA/IEEE citation formatter, SSRF/public-unicast IP guard, HTML cleaner, quality rubrics, atomic writes |
| **`crates/atlas-rs`** | Vault linter & graph search | Pure-stdlib (`0` external crates) `--strict` / `--strict-l3` linter + 3-iteration HippoRAG Personalized PageRank search |
| **`crates/ldr-router-rs`** | Local LLM & search router | Async `tokio` + `axum` + `reqwest` (`rustls-tls`) dual-listener router (`:11439` LLM failover + live SSE token pub/sub + `--healthcheck`; `:8081` SearXNG multi-engine proxy with circuit breaker) |
| **`crates/research-rs`** | Federated research CLI | `ground` / `brief` / `deep` / `cite`; parallel `$0` federated search (SearXNG, OpenAlex, arXiv Atom, Crossref, HN Algolia, optional Brave), `5s` timeout + early-completion barrier, domain-aware routing, SSRF-safe `arxiv.org/html/<id>` LaTeXML boilerplate trimming, cross-provider arXiv/DOI dedup, bounded provenance reranking |
| **`crates/vault-ctl`** | Tool registry verifier | Native `registry.toml` verifier & Atlas tool catalog sync |

## Configuration & Privacy

All code defaults bind to loopback (`127.0.0.1`). For host-specific endpoints, copy [`endpoints.env.example`](endpoints.env.example) to `~/.config/homelab-rs/endpoints.env` (`chmod 0600`) or set `HOMELAB_ENV_FILE`. Process environment variables always override file values.

## Build & Verify

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

# Recommended per-crate release builds (avoids workspace tokio feature unification):
cargo build --release -p research-rs
cargo build --release -p ldr-router-rs
cargo build --release -p atlas-rs

# Full workspace release build:
cargo build --release --workspace

# Optional parity / smoke check:
python3 crates/atlas-rs/tests/diff_parity.py
```

## Measured Benchmarks (`x86_64`, `rustc 1.97.1`)

- **`atlas-rs` vs Python `atlas_lint.py` (`69` files):** `4.0 ms` vs `41.2 ms` (**`10.3×` faster**), `3.3 MiB` vs `16.9 MiB` RSS (**`5.1×` less**).
- **`atlas-rs` vs Python `atlas_lint.py` (`1,000` files):** `31.0 ms` vs `200.8 ms` (**`6.5×` faster**), `3.3 MiB` vs `17.6 MiB` RSS (**`5.3×` less**).
- **`ldr-router-rs` vs Python router (local bench):** `6.14 MiB` vs `38.46 MiB` RSS (**`6.3×` less**), `100× /health` `17.3 ms` vs `42.1 ms` (**`2.4×` faster**).
- **`ldr-router-rs` live in Docker:** **`1.363 MiB`** / `64 MiB` (`0.00%` CPU) vs **`43.38 MiB`** / `256 MiB` Python (**`31.8×` less RAM**, `-96.9%`).
- **`atlas-rs` on low-power x86_64 (`i3-1115G4`):** `14.1 ms` vs `82.3 ms` (**`5.8×` faster**).

## License

Licensed under the [Apache License, Version 2.0](LICENSE) (`Copyright 2026 Acidburn0x90`).
