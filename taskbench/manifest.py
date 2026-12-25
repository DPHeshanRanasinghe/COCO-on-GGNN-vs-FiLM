"""Run manifest and provenance collection utilities.

python -m taskbench.manifest --stage preflight --output manifest.json
"""

import argparse
from collections.abc import Mapping
import dataclasses
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess

from .evaluation import to_json_native


MANIFEST_SCHEMA_VERSION = "1.0"

TRACKED_PACKAGES = (
    ("torch", ("torch",)),
    ("torchvision", ("torchvision",)),
    ("numpy", ("numpy",)),
    ("PIL", ("Pillow", "PIL")),
    ("open_clip", ("open_clip_torch", "open-clip-torch", "open_clip")),
    ("ultralytics", ("ultralytics",)),
    ("pycocotools", ("pycocotools",)),
    ("onnxruntime", ("onnxruntime", "onnxruntime-gpu")),
    ("scipy", ("scipy",)),
    ("sklearn", ("scikit-learn", "sklearn")),
)


def sha256_file(path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA256 digest of a file using streaming reads."""
    p = Path(path)
    digest = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


BUNDLE_PROVENANCE_FILENAME = "BUNDLE_PROVENANCE.json"


def _load_bundle_provenance(resolved_root: str) -> tuple[dict | None, str | None]:
    """Read BUNDLE_PROVENANCE.json fallback when .git is absent (e.g. Kaggle ZIP)."""
    prov_path = Path(resolved_root) / BUNDLE_PROVENANCE_FILENAME
    if not prov_path.is_file():
        return None, None
    try:
        data = json.loads(prov_path.read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            raise ValueError("root JSON value must be an object")
        git_meta = data.get("git")
        if not isinstance(git_meta, Mapping) or git_meta.get("available") is not True:
            raise ValueError("embedded git provenance is missing or unavailable")
        commit_sha = git_meta.get("commit_sha")
        branch = git_meta.get("branch")
        is_dirty = git_meta.get("is_dirty")
        if (
            not isinstance(commit_sha, str)
            or not commit_sha.strip()
            or not isinstance(branch, str)
            or not branch.strip()
            or not isinstance(is_dirty, bool)
        ):
            raise ValueError("embedded git provenance has invalid commit_sha/branch/is_dirty")
        return {
            "available": True,
            "source": "bundle_provenance",
            "git_repo_present": False,
            "repo_root": resolved_root,
            "commit_sha": commit_sha.strip(),
            "branch": branch.strip(),
            "is_dirty": is_dirty,
            "status_short": list(git_meta.get("status_short", [])),
            "bundle_provenance_sha256": sha256_file(prov_path),
            "bundle_created_utc": data.get("created_utc"),
        }, None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return None, str(exc)


def collect_git_state(repo_root=".") -> dict:
    """Collect git commit, branch, and dirty status, with BUNDLE_PROVENANCE fallback."""
    resolved = str(Path(repo_root).resolve())

    def _run_git(*git_args):
        return subprocess.run(
            ["git", *git_args],
            cwd=resolved,
            capture_output=True,
            text=True,
            check=False,
        )

    git_error = None
    try:
        head = _run_git("rev-parse", "HEAD")
    except OSError as exc:
        git_error = str(exc)
        head = None

    if head is not None and head.returncode == 0:
        branch = _run_git("rev-parse", "--abbrev-ref", "HEAD")
        status = _run_git("status", "--porcelain")
        if branch.returncode == 0 and status.returncode == 0:
            status_lines = [line for line in status.stdout.splitlines() if line.strip()]
            return {
                "available": True,
                "source": "git",
                "git_repo_present": True,
                "repo_root": resolved,
                "commit_sha": head.stdout.strip(),
                "branch": branch.stdout.strip(),
                "is_dirty": bool(status_lines),
                "status_short": status_lines,
            }
        git_error = (branch.stderr or status.stderr or "git inspection failed").strip()
    elif head is not None:
        git_error = (head.stderr or head.stdout or "not a git repository").strip()

    fallback, prov_error = _load_bundle_provenance(resolved)
    if fallback is not None:
        return fallback

    if prov_error is not None:
        err_msg = f"git unavailable ({git_error}); invalid {BUNDLE_PROVENANCE_FILENAME}: {prov_error}"
    else:
        err_msg = git_error or "not a git repository"

    return {
        "available": False,
        "source": "none",
        "git_repo_present": False,
        "repo_root": resolved,
        "error": err_msg,
    }


def _detect_package_version(module_name: str, dist_names) -> str:
    for dist_name in dist_names:
        try:
            return importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            continue
    spec = importlib.util.find_spec(module_name)
    if spec is None:
        return "not_installed"
    try:
        mod = importlib.import_module(module_name)
        version = getattr(mod, "__version__", None)
        return str(version) if version is not None else "installed_version_unknown"
    except Exception:
        return "installed_import_error"


def collect_environment() -> dict:
    """Capture Python runtime, tracked package versions, and CPU/CUDA hardware."""
    packages = {
        pkg_key: _detect_package_version(pkg_key, dist_names)
        for pkg_key, dist_names in TRACKED_PACKAGES
    }

    hardware = {
        "cpu_count": os.cpu_count(),
        "cuda_available": False,
        "gpu_count": 0,
        "gpu_names": [],
        "cuda_version": None,
    }
    if packages["torch"] != "not_installed":
        try:
            import torch

            cuda_avail = bool(torch.cuda.is_available())
            gpu_count = int(torch.cuda.device_count()) if cuda_avail else 0
            gpu_names = (
                [torch.cuda.get_device_name(i) for i in range(gpu_count)]
                if cuda_avail
                else []
            )
            hardware.update(
                {
                    "cuda_available": cuda_avail,
                    "gpu_count": gpu_count,
                    "gpu_names": gpu_names,
                    "cuda_version": getattr(torch.version, "cuda", None),
                }
            )
        except Exception as exc:
            hardware["torch_probe_error"] = str(exc)

    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
        "hardware": hardware,
    }


def _serialize_config(config):
    if config is None:
        return None
    if dataclasses.is_dataclass(config) and not isinstance(config, type):
        return dataclasses.asdict(config)
    return config


def _inspect_artifacts(artifacts) -> dict:
    if artifacts is None:
        return {}
    if isinstance(artifacts, Mapping):
        items = list(artifacts.items())
    else:
        items = [(str(p), p) for p in artifacts]

    inspected = {}
    for label, raw_path in items:
        p = Path(raw_path)
        if p.is_file():
            inspected[str(label)] = {
                "path": str(p),
                "exists": True,
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
        else:
            inspected[str(label)] = {
                "path": str(p),
                "exists": False,
                "size_bytes": None,
                "sha256": None,
            }
    return inspected


def build_run_manifest(
    *,
    stage,
    config=None,
    seed=None,
    dataset_fingerprint=None,
    split_fingerprint=None,
    artifacts=None,
    repo_root=".",
    extra=None,
) -> dict:
    """Build a structured JSON-serializable run provenance manifest."""
    if not isinstance(stage, str) or not stage.strip():
        raise ValueError("stage must be a non-empty string")
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "stage": stage.strip(),
        "git": collect_git_state(repo_root=repo_root),
        "environment": collect_environment(),
        "seed": seed,
        "config": _serialize_config(config),
        "dataset_fingerprint": dataset_fingerprint,
        "split_fingerprint": split_fingerprint,
        "artifacts": _inspect_artifacts(artifacts),
        "extra": dict(extra) if isinstance(extra, Mapping) else ({} if extra is None else extra),
    }


def write_run_manifest(path, manifest) -> Path:
    """Write a run manifest dictionary to disk as formatted UTF-8 JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    normalized = to_json_native(manifest)
    out_path.write_text(
        json.dumps(normalized, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return out_path


def _parse_artifact_args(raw_items):
    parsed = {}
    for item in raw_items or []:
        if "=" in item:
            name, raw_path = item.split("=", 1)
            parsed[name.strip()] = raw_path.strip()
        else:
            parsed[item] = item
    return parsed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, help="Pipeline stage name (e.g. preflight, train, eval)")
    ap.add_argument("--output", required=True, help="Output JSON manifest path")
    ap.add_argument("--repo-root", default=".", help="Git repository root path")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--dataset-fingerprint", default=None)
    ap.add_argument("--split-fingerprint", default=None)
    ap.add_argument("--config-json", default=None, help="Optional JSON file to embed under 'config'")
    ap.add_argument(
        "--artifact",
        action="append",
        default=[],
        help="Artifact to hash as NAME=PATH or PATH (repeatable)",
    )
    args = ap.parse_args()

    config = (
        json.loads(Path(args.config_json).read_text(encoding="utf-8"))
        if args.config_json
        else None
    )
    manifest = build_run_manifest(
        stage=args.stage,
        config=config,
        seed=args.seed,
        dataset_fingerprint=args.dataset_fingerprint,
        split_fingerprint=args.split_fingerprint,
        artifacts=_parse_artifact_args(args.artifact),
        repo_root=args.repo_root,
    )
    out_path = write_run_manifest(args.output, manifest)
    print(
        json.dumps(
            to_json_native(
                {
                    "output": str(out_path),
                    "stage": manifest["stage"],
                    "git_available": manifest["git"]["available"],
                    "git_commit": manifest["git"].get("commit_sha"),
                    "artifact_count": len(manifest["artifacts"]),
                }
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
