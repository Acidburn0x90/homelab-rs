# `atlas-rs` — Pure-Stdlib Rust Atlas Linter & HippoRAG PPR Search

Zero-dependency (`Cargo.toml` stdlib only, `557 KB` stripped release binary) drop-in replacement for `~/Sync/antigravity/scripts/atlas_lint.py`, plus standalone 3-iteration HippoRAG Personalized PageRank search.

## Usage
```bash
atlas-lint --strict --write-llms --graph-report
atlas-rs --json ~/Sync/atlas
atlas-rs search "HippoRAG" --json --limit 10
```

## Proof-Ladder Verification
- **Rung 1 (`cargo test`):** `5/5` passed in `0.00s` (frontmatter parsing, wikilink extraction, 5 secret regexes, PPR graph propagation, line-count parity).
- **Rung 2 (`python3 tests/diff_parity.py`):** Exact differential parity vs `atlas_lint.py` on live `~/Sync/atlas` (`69` files, `0` errors, `0` warnings) and synthetic adversarial vault (`6` files, `6` errors, `4` warnings, `--strict` exit `1`).
- **Rung 3 (`hyperfine` real benchmarks on `mainpc`, `rustc 1.97.1`):**

| Benchmark | Python (`atlas_lint.py`) | Rust (`atlas-rs`, `557 KB`) | Speedup | Peak RSS |
| --- | :---: | :---: | :---: | :---: |
| Live Atlas (`69` files, `--strict`, 20 runs) | `41.2 ± 2.4 ms` | **`4.0 ± 0.5 ms`** | **`10.3× faster`** (`-90.3%`) | `16.9` → **`3.3 MiB`** (`5.1× less`) |
| Synthetic `1,000`-file vault (`--strict`, 10 runs) | `200.8 ± 3.5 ms` | **`31.0 ± 2.5 ms`** | **`6.5× faster`** (`-84.6%`) | `17.6` → **`3.3 MiB`** (`5.3× less`) |
| Live HippoRAG PPR Search (`20` runs) | *(in-process only)* | **`14.1 ± 1.3 ms`** | standalone CLI | `13.2 MiB` |
