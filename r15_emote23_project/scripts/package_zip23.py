#!/usr/bin/env python3
"""
Clean Deliverable ZIP Packager & Integrity Verifier for Roblox R15 Emote #23.

Packages ONLY final deliverables into a clean ZIP archive:
  - emote.fbx
  - emote.blend
  - emote.glb
  - motion_data.json
  - tracking_report.json
  - tracking_preview.mp4
  - comparison_preview.mp4
  - evaluation_report.md
  - validation_report.md
  - README.md
  - preview/  (clean web preview assets only; excludes index_template.html & caches)
  - scripts/  (final Emote #23 pipeline scripts; excludes caches & superseded prior reference templates)

Explicitly excludes caches, venvs, node_modules, temp frames, backup .blend1 files,
raw input videos, intermediate candidates, and smoke-test artifacts, and runs a
post-build verification pass over the generated archive.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

REQUIRED_OUTPUT_FILES = [
    "emote.fbx",
    "emote.blend",
    "emote.glb",
    "motion_data.json",
    "tracking_report.json",
    "tracking_preview.mp4",
    "comparison_preview.mp4",
    "evaluation_report.md",
    "validation_report.md",
    "README.md",
]

# Copied read-only templates from the prior project that are superseded by *23* scripts
LEGACY_TEMPLATE_SCRIPTS = {
    "track_emote.py",
    "track_emote_v2.py",
    "retarget_emote_r15.py",
    "retarget_emote_r15_v2.py",
    "evaluate_emote.py",
    "validate_fbx.py",
    "export_preview_data.py",
    "render_comparison.py",
}

LEGACY_PREVIEW_FILES = {
    "index_template.html",
}

FORBIDDEN_DIR_NAMES = {
    "__pycache__",
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "node_modules",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".cache",
    "frames",
    "temp",
    "tmp",
    "smoke",
    "candidates",
    "input",
    "logs",
    "rig",
    "analysis",
    "tracking",
    "validation",
}

FORBIDDEN_EXTENSIONS = {
    ".pyc",
    ".pyo",
    ".pyd",
    ".so",
    ".blend1",
    ".blend2",
    ".tmp",
    ".bak",
    ".swp",
    ".swo",
    ".log",
    ".zip",
}

FORBIDDEN_FILENAMES = {
    ".DS_Store",
    "Thumbs.db",
}

ALLOWED_PREVIEW_EXTS = {
    ".html",
    ".js",
    ".mjs",
    ".css",
    ".json",
    ".mp4",
    ".svg",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".ico",
}

ALLOWED_SCRIPT_EXTS = {
    ".py",
    ".sh",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def is_forbidden_relpath(rel_parts: tuple[str, ...]) -> str | None:
    for part in rel_parts[:-1]:
        if part in FORBIDDEN_DIR_NAMES:
            return f"forbidden directory '{part}'"
    fname = rel_parts[-1]
    if fname in FORBIDDEN_FILENAMES:
        return f"forbidden filename '{fname}'"
    low = fname.lower()
    if "smoke" in low:
        return f"smoke-test file '{fname}'"
    ext = Path(fname).suffix.lower()
    if ext in FORBIDDEN_EXTENSIONS:
        return f"forbidden extension '{ext}'"
    return None


def resolve_output_file(project_root: Path, filename: str) -> Path | None:
    """Prefer output/<filename>, fallback to project_root/<filename> for markdown docs only."""
    in_output = project_root / "output" / filename
    if in_output.is_file():
        return in_output
    if filename.endswith(".md"):
        in_root = project_root / filename
        if in_root.is_file():
            return in_root
    return None


def collect_deliverables(
    project_root: Path,
    include_legacy_scripts: bool = False,
) -> tuple[list[tuple[Path, str]], list[str], list[str]]:
    """
    Returns (entries, missing_required, skipped_items)
    where entries is a sorted list of (source_path, archive_name).
    """
    entries: list[tuple[Path, str]] = []
    missing_required: list[str] = []
    skipped: list[str] = []

    # 1. Required top-level deliverables
    for fname in REQUIRED_OUTPUT_FILES:
        src = resolve_output_file(project_root, fname)
        if src is None or src.stat().st_size == 0:
            missing_required.append(fname)
        else:
            entries.append((src, fname))

    # 2. preview/ directory
    preview_dir = project_root / "preview"
    preview_added = 0
    if preview_dir.is_dir():
        for root, dirs, files in os.walk(preview_dir):
            dirs[:] = sorted(d for d in dirs if d not in FORBIDDEN_DIR_NAMES)
            for fname in sorted(files):
                fpath = Path(root) / fname
                rel_from_preview = fpath.relative_to(preview_dir)
                arcname = (Path("preview") / rel_from_preview).as_posix()
                if fpath.is_symlink():
                    skipped.append(f"{arcname} (symlink skipped)")
                    continue
                if fname in LEGACY_PREVIEW_FILES:
                    skipped.append(f"{arcname} (template skipped)")
                    continue
                reason = is_forbidden_relpath(Path(arcname).parts)
                if reason:
                    skipped.append(f"{arcname} ({reason})")
                    continue
                if fpath.suffix.lower() not in ALLOWED_PREVIEW_EXTS:
                    skipped.append(f"{arcname} (non-web preview asset '{fpath.suffix}')")
                    continue
                if fpath.stat().st_size == 0:
                    skipped.append(f"{arcname} (empty file)")
                    continue
                entries.append((fpath, arcname))
                preview_added += 1

    if not any(arc == "preview/index.html" for _, arc in entries):
        missing_required.append("preview/index.html")
    if preview_added == 0 and "preview/index.html" not in missing_required:
        missing_required.append("preview/*")

    # 3. scripts/ directory
    scripts_dir = project_root / "scripts"
    scripts_added = 0
    if scripts_dir.is_dir():
        for root, dirs, files in os.walk(scripts_dir):
            dirs[:] = sorted(d for d in dirs if d not in FORBIDDEN_DIR_NAMES)
            for fname in sorted(files):
                fpath = Path(root) / fname
                rel_from_scripts = fpath.relative_to(scripts_dir)
                arcname = (Path("scripts") / rel_from_scripts).as_posix()
                if fpath.is_symlink():
                    skipped.append(f"{arcname} (symlink skipped)")
                    continue
                if not include_legacy_scripts and fname in LEGACY_TEMPLATE_SCRIPTS:
                    skipped.append(f"{arcname} (prior reference template skipped)")
                    continue
                reason = is_forbidden_relpath(Path(arcname).parts)
                if reason:
                    skipped.append(f"{arcname} ({reason})")
                    continue
                if fpath.suffix.lower() not in ALLOWED_SCRIPT_EXTS:
                    skipped.append(f"{arcname} (non-script file '{fpath.suffix}')")
                    continue
                if fpath.stat().st_size == 0:
                    skipped.append(f"{arcname} (empty file)")
                    continue
                entries.append((fpath, arcname))
                scripts_added += 1

    if scripts_added == 0:
        missing_required.append("scripts/*.py")

    entries.sort(key=lambda pair: pair[1])
    return entries, missing_required, skipped


def verify_zip_archive(zip_path: Path, allow_missing: bool = False) -> dict:
    violations: list[str] = []
    entries_meta: list[dict] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            violations.append(f"CRC integrity failure on member: {bad_member}")

        names = set()
        for info in zf.infolist():
            arc = info.filename
            names.add(arc)
            if arc.endswith("/"):
                continue
            parts = Path(arc).parts
            reason = is_forbidden_relpath(parts)
            if reason:
                violations.append(f"Forbidden entry inside zip: {arc} ({reason})")
            if len(parts) > 1 and parts[0] not in {"preview", "scripts"}:
                violations.append(f"Unexpected directory in zip: {arc}")
            if info.file_size == 0:
                violations.append(f"Zero-byte file inside zip: {arc}")
            entries_meta.append({
                "archive_path": arc,
                "uncompressed_bytes": info.file_size,
                "compressed_bytes": info.compress_size,
            })

    missing_in_zip = []
    if not allow_missing:
        for req in REQUIRED_OUTPUT_FILES + ["preview/index.html"]:
            if req not in names:
                missing_in_zip.append(req)
        if not any(n.startswith("scripts/") and n.endswith(".py") for n in names):
            missing_in_zip.append("scripts/*.py")

    if missing_in_zip:
        violations.append(f"Missing required deliverables in zip: {missing_in_zip}")

    return {
        "zip_path": str(zip_path.resolve()),
        "zip_bytes": zip_path.stat().st_size,
        "zip_sha256": sha256_file(zip_path),
        "crc_test_ok": bad_member is None,
        "file_count": len(entries_meta),
        "total_uncompressed_bytes": sum(e["uncompressed_bytes"] for e in entries_meta),
        "missing_required": missing_in_zip,
        "violations": violations,
        "pass": len(violations) == 0,
        "entries": entries_meta,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Package final Roblox R15 Emote #23 deliverables into a clean ZIP.")
    parser.add_argument("--project-root", default="/home/antigravity/r15_emote23_project")
    parser.add_argument(
        "--out-zip",
        default="/home/antigravity/r15_emote23_project/output/roblox_r15_emote23_final.zip",
    )
    parser.add_argument(
        "--manifest-out",
        default="/home/antigravity/r15_emote23_project/validation/zip_manifest.json",
    )
    parser.add_argument("--include-legacy-scripts", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Audit deliverables without writing the ZIP")
    parser.add_argument("--allow-missing", action="store_true", help="Allow partial ZIP for dry/smoke testing")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    entries, missing_required, skipped = collect_deliverables(
        project_root,
        include_legacy_scripts=args.include_legacy_scripts,
    )

    if args.check_only:
        summary = {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "mode": "check_only",
            "project_root": str(project_root),
            "ready_to_package": len(missing_required) == 0,
            "missing_required": missing_required,
            "deliverables_found": [arc for _, arc in entries],
            "skipped": skipped,
        }
        print(json.dumps(summary, indent=2))
        sys.exit(0 if len(missing_required) == 0 else 1)

    if missing_required and not args.allow_missing:
        sys.stderr.write(
            f"ERROR: Cannot package final ZIP; missing required deliverables: {missing_required}\n"
        )
        sys.exit(1)

    out_zip = Path(args.out_zip).resolve()
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_suffix(".zip.tmp")

    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, arcname in entries:
            zf.write(src, arcname=arcname)
    tmp_zip.replace(out_zip)

    verification = verify_zip_archive(out_zip, allow_missing=args.allow_missing)
    verification["timestamp_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    verification["skipped_during_packaging"] = skipped

    if args.manifest_out:
        mpath = Path(args.manifest_out).resolve()
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(verification, indent=2))
    if not verification["pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
