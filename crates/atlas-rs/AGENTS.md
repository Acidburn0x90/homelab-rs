# `atlas-rs` — Repository Conventions

- **Zero external dependencies:** Pure Rust `std` only (fast offline build, tiny static binary, zero supply-chain surface).
- **Drop-in parity contract:** Must remain 100% differentially equivalent to the reference Python linter (`$ATLAS_LINT_PY`, when present; run `python3 crates/atlas-rs/tests/diff_parity.py`).
- **Proof Ladder:** Rung 1 `cargo test` -> Rung 2 `tests/diff_parity.py` -> Rung 3 `hyperfine` vs Python -> Rung 4 regression tests for every bug.
