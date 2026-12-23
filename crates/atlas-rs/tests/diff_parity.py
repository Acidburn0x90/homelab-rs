#!/usr/bin/env python3
"""Rung 2 differential equivalence test: atlas-rs vs reference atlas_lint.py."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PY_LINT = Path(
    os.environ.get(
        "ATLAS_LINT_PY",
        str(Path.home() / "Sync" / "antigravity" / "scripts" / "atlas_lint.py"),
    )
)
RS_BIN = Path(
    os.environ.get(
        "ATLAS_RS_BIN",
        str(REPO_ROOT / "target" / "release" / "atlas-rs"),
    )
)
LIVE_VAULT = Path(
    os.environ.get("ATLAS_VAULT", str(Path.home() / "Sync" / "atlas"))
)

FULL_FM = """---
id: {id}
title: "{title}"
layer: {layer}
domain: test
summary: "{summary}"
status: verified
private: {private}
updated: 2026-12-22
parents: []
cites: []
supports: []
contradicts: []
applies_to: []
confidence: 0.9
---
"""


def run_json(cmd: list[str]) -> tuple[int, dict]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return proc.returncode, json.loads(proc.stdout)


def check_parity(label: str, vault: Path, expect_strict_rc: int | None = None) -> None:
    rc_rs, j_rs = run_json([str(RS_BIN), str(vault), "--json", "--strict"])
    if expect_strict_rc is not None:
        assert rc_rs == expect_strict_rc, f"[{label}] expected rc={expect_strict_rc}, got {rc_rs}"

    if not PY_LINT.is_file():
        print(
            f"PASS standalone [{label}] (Python reference retired/absent at {PY_LINT}): "
            f"checked={j_rs['checked']} errors={len(j_rs['errors'])} warnings={len(j_rs['warnings'])} rc={rc_rs}"
        )
        return

    rc_py, j_py = run_json(["python3", str(PY_LINT), str(vault), "--json", "--strict"])
    assert rc_py == rc_rs, f"[{label}] strict exit mismatch: py={rc_py} rs={rc_rs}"
    assert j_py["checked"] == j_rs["checked"], f"[{label}] checked: py={j_py['checked']} rs={j_rs['checked']}"
    assert j_py["l1_count"] == j_rs["l1_count"], f"[{label}] l1_count: py={j_py['l1_count']} rs={j_rs['l1_count']}"
    assert sorted(j_py["private_files"]) == sorted(j_rs["private_files"]), f"[{label}] private_files mismatch"
    assert sorted(j_py["errors"]) == sorted(j_rs["errors"]), (
        f"[{label}] errors mismatch:\n  PY={sorted(j_py['errors'])}\n  RS={sorted(j_rs['errors'])}"
    )
    assert sorted(j_py["warnings"]) == sorted(j_rs["warnings"]), (
        f"[{label}] warnings mismatch:\n  PY={sorted(j_py['warnings'])}\n  RS={sorted(j_rs['warnings'])}"
    )
    print(f"PASS parity [{label}]: checked={j_rs['checked']} errors={len(j_rs['errors'])} warnings={len(j_rs['warnings'])} rc={rc_rs}")


def main() -> int:
    if not RS_BIN.is_file():
        print(f"ERROR: atlas-rs binary not found at {RS_BIN} (build with `cargo build --release -p atlas-rs`)", file=sys.stderr)
        return 2

    # 1. Live Atlas vault (if present on this host)
    if LIVE_VAULT.is_dir():
        check_parity("live-atlas", LIVE_VAULT, expect_strict_rc=0)
    else:
        print(f"SKIP live-atlas: vault directory not present at {LIVE_VAULT}")

    # 2. Synthetic adversarial vault covering every rule
    with tempfile.TemporaryDirectory() as td:
        v = Path(td)
        (v / "papers").mkdir()
        (v / "sub").mkdir()
        (v / "90-raw-archive").mkdir()
        (v / "00-inbox").mkdir()

        # Valid L0
        (v / "00-ATLAS.md").write_text(
            FULL_FM.format(id="l0", title="Root", layer="L0", summary="Root", private="false")
            + "See [[sub/_index|Sub]].\n",
            encoding="utf-8",
        )
        # L1 > 100 lines & > 25 links
        many_links = "\n".join(f"- [[00-ATLAS|Link {i}]]" for i in range(28))
        extra_lines = "\n".join(f"line {i}" for i in range(80))
        (v / "sub" / "_index.md").write_text(
            FULL_FM.format(id="l1", title="Sub", layer="L1", summary="Sub", private="true")
            + many_links + "\n" + extra_lines + "\n",
            encoding="utf-8",
        )
        # Missing frontmatter + broken link
        (v / "broken.md").write_text("No FM here [[does/not/exist]].\n", encoding="utf-8")
        # Secret leaks
        (v / "secret.md").write_text(
            FULL_FM.format(id="sec", title="Sec", layer="L3", summary="Sec", private="false")
            + "key sk-1234567890abcdefghijklmn\n",
            encoding="utf-8",
        )
        # L3 2026 stub (<10 body lines) + partial chunk + unclosed bold
        (v / "papers" / "2026-abc-stub.md").write_text(
            FULL_FM.format(id="stub", title="Stub", layer="L3", summary="Stub", private="false")
            + "Only Parts 1-2 were supplied.\n**unclosed bold\n",
            encoding="utf-8",
        )
        # Syncthing conflict file
        (v / "note.sync-conflict-20261222-000000.md").write_text("dup\n", encoding="utf-8")
        # Ignored dirs (must not count)
        (v / "90-raw-archive" / "ignored.md").write_text("sk-1234567890abcdefghijklmn\n", encoding="utf-8")
        (v / "00-inbox" / "drop.md").write_text("raw drop\n", encoding="utf-8")

        check_parity("synthetic-adversarial", v, expect_strict_rc=1)

    # 3. Search subcommand smoke & ranking check
    proc = subprocess.run([str(RS_BIN), "search", "HippoRAG", "--json"], capture_output=True, text=True, check=True)
    hits = json.loads(proc.stdout)
    assert hits and hits[0]["score"] > 0, "Empty search results for HippoRAG"
    assert any("hipporag" in h["rel_path"].lower() or "hipporag" in h["title"].lower() for h in hits[:3]), (
        f"Unexpected top hits: {hits[:3]}"
    )
    print(f"PASS search [HippoRAG]: {len(hits)} hits, top={hits[0]['rel_path']} ({hits[0]['score']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
