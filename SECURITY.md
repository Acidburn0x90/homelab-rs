# Security Policy

## Supported Versions

Security fixes are applied to the `main` branch of `Acidburn0x90/homelab-rs`.

| Version / Branch | Supported |
| --- | --- |
| `main` | Yes |

## Reporting a Vulnerability

Please **do not** open public GitHub issues for suspected security vulnerabilities.

Report vulnerabilities privately using GitHub Private Vulnerability Reporting:

- https://github.com/Acidburn0x90/homelab-rs/security/advisories/new

Include a clear description of the issue, affected crate(s), reproduction steps or proof-of-concept, and impact assessment. You can expect an initial acknowledgement within 72 hours and coordinated disclosure once a fix is verified.

## Security Design Baselines

- **Loopback-by-Default Networking:** All built-in defaults bind to `127.0.0.1` (`endpoints.env.example` documents host-specific overrides).
- **SSRF Protection:** Outbound web fetches enforce public-unicast IP checks and redirect-hop validation via `crates/homelab-core`.
- **Authentication & Secret Handling:** `ldr-router-rs` fails closed when unauthenticated (constant-time Bearer token comparison) and supports file-based secret loading (`*_API_KEY_FILE`) for both inbound router auth and outbound LLM backends.
- **Supply-Chain Verification:** CI pins all GitHub Actions by full 40-character commit SHA and runs SHA-256 verified `actionlint`, `cargo-audit`, and `cargo-deny` (`advisories`, `licenses`, `bans`, `sources`) on every push and pull request.
