"""Build a deterministic portable Kaggle source bundle with embedded provenance.

python -m taskbench.bundle --repo-root . --output portable_bundle.zip
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import zipfile

from .manifest import BUNDLE_PROVENANCE_FILENAME, collect_git_state, sha256_file


BUNDLE_SCHEMA_VERSION = "1.0"

PORTABLE_SOURCE_GLOBS = (
    ("configs", "*.json"),
    ("docs", "*.md"),
    ("manifests", "**/*.json"),
    ("notebooks", "*.ipynb"),
    ("taskbench", "*.py"),
    ("tests", "*.py"),
)

PORTABLE_ROOT_FILES = (".gitignore",)

HISTORICAL_REQUIRED_FOR_TESTS = (
    "FiLM/train.py",
    "FiLM/test.py",
    "GGNN/train.py",
    "GGNN/test.py",
    "FiLM/Outputs/film_final.pth",
    "FiLM/Outputs/results_film.json",
    "GGNN/Outputs/results_v2.json",
)

EXCLUDED_HISTORICAL_REASONS = {
    "FiLM/Notebook.ipynb": "large non-test historical Kaggle notebook (~8.9 MB)",
    "GGNN/Notebook.ipynb": "large non-test historical Kaggle notebook (~8.9 MB)",
    "FiLM/Outputs/film_epoch1.pth": "non-test historical intermediate epoch checkpoint",
    "FiLM/Outputs/film_epoch2.pth": "non-test historical intermediate epoch checkpoint",
    "FiLM/Outputs/film_epoch3.pth": (
        "non-test historical intermediate epoch checkpoint "
        "(bitwise tensor-identical to FiLM/Outputs/film_final.pth)"
    ),
}

_DETERMINISTIC_ZIP_DATETIME = (2026, 1, 1, 0, 0, 0)


def _is_cache_artifact(rel_path: Path) -> bool:
    parts = set(rel_path.parts)
    if parts & {".git", "__pycache__", ".ipynb_checkpoints", ".pytest_cache"}:
        return True
    if rel_path.suffix in {".pyc", ".pyo", ".pyd"}:
        return True
    return False


def _collect_bundle_entries(repo_path: Path, *, include_tests_historical: bool):
    included = {}

    for rel_str in PORTABLE_ROOT_FILES:
        p = repo_path / rel_str
        if p.is_file():
            included[rel_str] = p

    for subdir, pattern in PORTABLE_SOURCE_GLOBS:
        dir_path = repo_path / subdir
        if not dir_path.is_dir():
            continue
        for p in sorted(dir_path.glob(pattern)):
            if not p.is_file():
                continue
            rel = p.relative_to(repo_path)
            if _is_cache_artifact(rel):
                continue
            included[rel.as_posix()] = p

    if include_tests_historical:
        for rel_str in HISTORICAL_REQUIRED_FOR_TESTS:
            p = repo_path / rel_str
            if not p.is_file():
                raise FileNotFoundError(
                    f"Required test/parity historical file missing: {p}"
                )
            included[rel_str] = p

    excluded_historical = {}
    for rel_str, reason in EXCLUDED_HISTORICAL_REASONS.items():
        p = repo_path / rel_str
        if p.is_file() and rel_str not in included:
            excluded_historical[rel_str] = (p, reason)

    if not include_tests_historical:
        for rel_str in HISTORICAL_REQUIRED_FOR_TESTS:
            p = repo_path / rel_str
            if p.is_file() and rel_str not in included:
                excluded_historical[rel_str] = (
                    p,
                    "omitted because include_tests_historical=False",
                )

    # Also capture any other non-cache files under FiLM/ or GGNN/ not explicitly included.
    for hist_dir in ("FiLM", "GGNN"):
        hpath = repo_path / hist_dir
        if not hpath.is_dir():
            continue
        for p in sorted(hpath.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(repo_path)
            if _is_cache_artifact(rel):
                continue
            rel_posix = rel.as_posix()
            if rel_posix not in included and rel_posix not in excluded_historical:
                excluded_historical[rel_posix] = (
                    p,
                    "non-test historical artifact excluded from portable bundle",
                )

    return included, excluded_historical


def _write_deterministic_zip_bytes(zf: zipfile.ZipFile, arcname: str, data: bytes):
    info = zipfile.ZipInfo(filename=arcname, date_time=_DETERMINISTIC_ZIP_DATETIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    zf.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)


def build_portable_bundle(
    repo_root,
    output_zip,
    *,
    include_tests_historical: bool = True,
) -> dict:
    """Build a deterministic portable ZIP bundle with embedded BUNDLE_PROVENANCE.json."""
    repo_path = Path(repo_root).resolve()
    if not repo_path.is_dir():
        raise FileNotFoundError(f"Repository root directory not found: {repo_path}")

    included, excluded_historical = _collect_bundle_entries(
        repo_path, include_tests_historical=include_tests_historical
    )
    if not included:
        raise ValueError(f"No portable bundle files found under {repo_path}")

    included_files = []
    for rel_posix in sorted(included):
        p = included[rel_posix]
        included_files.append(
            {
                "path": rel_posix,
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
        )

    excluded_list = []
    for rel_posix in sorted(excluded_historical):
        p, reason = excluded_historical[rel_posix]
        excluded_list.append(
            {
                "path": rel_posix,
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
                "reason": reason,
            }
        )

    provenance = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git": collect_git_state(repo_path),
        "include_tests_historical": bool(include_tests_historical),
        "included_files": included_files,
        "excluded_historical_artifacts": excluded_list,
    }

    out_zip_path = Path(output_zip).resolve()
    out_zip_path.parent.mkdir(parents=True, exist_ok=True)
    prov_bytes = (json.dumps(provenance, indent=2, allow_nan=False) + "\n").encode("utf-8")

    with zipfile.ZipFile(out_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        _write_deterministic_zip_bytes(zf, BUNDLE_PROVENANCE_FILENAME, prov_bytes)
        for entry in included_files:
            rel_posix = entry["path"]
            _write_deterministic_zip_bytes(
                zf, rel_posix, included[rel_posix].read_bytes()
            )

    return {
        "output_zip": str(out_zip_path),
        "zip_size_bytes": out_zip_path.stat().st_size,
        "zip_sha256": sha256_file(out_zip_path),
        "provenance": provenance,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", default=".", help="Repository root directory")
    ap.add_argument("--output", required=True, help="Output ZIP file path")
    ap.add_argument(
        "--exclude-tests-historical",
        action="store_true",
        help="Omit minimal historical FiLM/GGNN test/parity files from the ZIP",
    )
    args = ap.parse_args()

    result = build_portable_bundle(
        args.repo_root,
        args.output,
        include_tests_historical=not args.exclude_tests_historical,
    )
    prov = result["provenance"]
    print(
        json.dumps(
            {
                "output_zip": result["output_zip"],
                "zip_size_bytes": result["zip_size_bytes"],
                "zip_sha256": result["zip_sha256"],
                "included_file_count": len(prov["included_files"]),
                "excluded_historical_count": len(prov["excluded_historical_artifacts"]),
                "git_available": prov["git"]["available"],
                "git_commit": prov["git"].get("commit_sha"),
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
