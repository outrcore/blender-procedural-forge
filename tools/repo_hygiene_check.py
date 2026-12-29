#!/usr/bin/env python3
"""Generic open-source repository hygiene check.

Flags accidental hardcoded home/drive paths, obvious credential patterns, and
oversized files (>10 MiB) inside the repository working tree.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "output", ".venv", "venv", "dist", "build"}
TEXT_SUFFIXES = {".py", ".md", ".toml", ".txt", ".json", ".yml", ".yaml", ".cfg", ".ini", ".sh"}
MAX_FILE_BYTES = 10 * 1024 * 1024

BAD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("unix_user_path", re.compile("/" + "Users/[A-Za-z0-9._-]+/")),
    ("macos_volume_path", re.compile("/" + "Volumes/[A-Za-z0-9._-]+/")),
    ("windows_user_path", re.compile(r"C:\\Users\\[A-Za-z0-9._-]+\\")),
    ("api_key_like", re.compile(r"\b(?:" + "s" + r"k-[A-Za-z0-9]{20,}|" + "gh" + r"p_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b")),
)


def scan_repository(root_dir: Path = ROOT_DIR) -> dict[str, Any]:
    findings: list[dict[str, str]] = []
    files_scanned = 0
    for path in sorted(root_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root_dir)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        files_scanned += 1
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            findings.append({"kind": "oversized_file", "path": str(rel), "detail": f"{size} bytes"})
        if path.suffix.lower() not in TEXT_SUFFIXES or rel.as_posix() == "tools/repo_hygiene_check.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for label, pat in BAD_PATTERNS:
            m = pat.search(text)
            if m:
                findings.append({"kind": label, "path": str(rel), "detail": m.group(0)})
    return {
        "passed": len(findings) == 0,
        "files_scanned": files_scanned,
        "finding_count": len(findings),
        "findings": findings,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Scan repository for accidental paths, secrets, or large files.")
    ap.add_argument("--root", type=Path, default=ROOT_DIR)
    args = ap.parse_args(argv)
    res = scan_repository(args.root)
    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
