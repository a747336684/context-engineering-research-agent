"""Export a clean, secret-free, canary-safe directory ready for GitHub drag-and-drop or git push."""

from __future__ import annotations

import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPORT_DIR = PROJECT_ROOT.parent / "github-upload-ready"

EXCLUDED_DIRS = {
    ".venv",
    "venv",
    "chroma_db",
    "data",
    ".pytest_cache",
    "__pycache__",
    "artifacts",
    ".git",
}

EXCLUDED_FILES = {".env"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".log"}


def export_bundle(dest_dir: Path = DEFAULT_EXPORT_DIR) -> tuple[int, int]:
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    total_bytes = 0
    for src_path in sorted(PROJECT_ROOT.rglob("*")):
        if not src_path.is_file():
            continue
        rel = src_path.relative_to(PROJECT_ROOT)
        if any(part in EXCLUDED_DIRS or part.endswith(".egg-info") for part in rel.parts):
            continue
        if rel.name in EXCLUDED_FILES or rel.name.startswith(".env.") and rel.name != ".env.example":
            continue
        if src_path.suffix.lower() in EXCLUDED_SUFFIXES:
            continue

        target = dest_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, target)
        count += 1
        total_bytes += src_path.stat().st_size

    return count, total_bytes


if __name__ == "__main__":
    n_files, n_bytes = export_bundle()
    print(f"Exported {n_files} clean files ({n_bytes / 1024:.1f} KB) -> {DEFAULT_EXPORT_DIR}")
