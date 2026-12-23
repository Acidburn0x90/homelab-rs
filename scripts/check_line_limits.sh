#!/usr/bin/env bash
# Enforce Rust file-size guardrails across crates/ (excluding */tests/*).
# - New files: WARN > 400 lines, FAIL > 800 lines.
# - Grandfathered monoliths: strict non-regression ceiling (cannot grow by +1 line).
set -euo pipefail

WARN_LINES=400
MAX_LINES=800

declare -A RATCHET=(
  ["crates/research-rs/src/main.rs"]=9987
  ["crates/ldr-router-rs/src/main.rs"]=5234
  ["crates/research-rs/src/federated.rs"]=4112
  ["crates/homelab-core/src/lib.rs"]=2502
  ["crates/atlas-rs/src/main.rs"]=1565
  ["crates/vault-ctl/src/main.rs"]=1115
)

errors=0
warnings=0
checked=0

while IFS= read -r -d '' file; do
  rel="${file#./}"
  lines="$(wc -l < "$file" | tr -d ' ')"
  checked=$((checked + 1))

  if [[ -n "${RATCHET[$rel]+x}" ]]; then
    ceil="${RATCHET[$rel]}"
    if (( lines > ceil )); then
      echo "ERROR: $rel has $lines lines (exceeds non-regression ceiling $ceil)" >&2
      errors=$((errors + 1))
    else
      echo "WARN (grandfathered): $rel has $lines / $ceil lines"
      warnings=$((warnings + 1))
    fi
    continue
  fi

  if (( lines > MAX_LINES )); then
    echo "ERROR: $rel has $lines lines (exceeds max limit $MAX_LINES)" >&2
    errors=$((errors + 1))
  elif (( lines > WARN_LINES )); then
    echo "WARN: $rel has $lines lines (exceeds warning limit $WARN_LINES)"
    warnings=$((warnings + 1))
  fi
done < <(find crates -type f -name '*.rs' ! -path '*/tests/*' -print0 | sort -z)

echo "[line-limits] checked=$checked warnings=$warnings errors=$errors"
if (( errors > 0 )); then
  exit 1
fi
