"""Contract-enforced checkpoint serialization, loading, and legacy migration.

All structured checkpoint bundles store only pure Python primitives and PyTorch
tensors so `torch.load(..., weights_only=True)` succeeds cleanly in PyTorch 2.8+.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import random
from typing import Any, Mapping, Optional

import torch
import torch.nn as nn

from .protocol import CONTRACT_FIELDS, validate_contract

CHECKPOINT_SCHEMA_VERSION = "1.0"
CHECKPOINT_FORMAT = "taskbench_checkpoint_v1"


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, and PyTorch (CPU + CUDA) RNG state in a weights_only-safe dict.

    All non-tensor values are stored as pure Python primitives (no raw NumPy arrays)
    so `torch.load(..., weights_only=True)` succeeds cleanly in PyTorch 2.8+.
    """
    py_version, py_internal, py_gauss = random.getstate()
    state: dict[str, Any] = {
        "python": {
            "version": int(py_version),
            "internal_state": [int(x) for x in py_internal],
            "gauss_next": py_gauss,
        },
        "numpy": None,
        "torch_cpu": torch.get_rng_state().detach().to(device="cpu", dtype=torch.uint8).clone(),
        "torch_cuda": None,
    }

    try:
        import numpy as np
    except ImportError:
        np = None  # type: ignore[assignment]

    if np is not None:
        np_bitgen, np_keys, np_pos, np_has_gauss, np_cached_gauss = np.random.get_state()
        state["numpy"] = {
            "bitgen": str(np_bitgen),
            "keys": [int(x) for x in np_keys.tolist()],
            "pos": int(np_pos),
            "has_gauss": int(np_has_gauss),
            "cached_gaussian": float(np_cached_gauss),
        }

    if torch.cuda.is_available():
        state["torch_cuda"] = [
            s.detach().to(device="cpu", dtype=torch.uint8).clone()
            for s in torch.cuda.get_rng_state_all()
        ]

    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    """Restore Python, NumPy, and PyTorch (CPU + CUDA) RNG state captured by `capture_rng_state`."""
    if not isinstance(state, Mapping):
        raise ValueError("rng_state must be a mapping")

    py_state = state.get("python")
    if py_state is not None:
        random.setstate(
            (
                int(py_state["version"]),
                tuple(int(x) for x in py_state["internal_state"]),
                py_state["gauss_next"],
            )
        )

    np_state = state.get("numpy")
    if np_state is not None:
        import numpy as np

        np_keys = np.array(np_state["keys"], dtype=np.uint32)
        np.random.set_state(
            (
                str(np_state["bitgen"]),
                np_keys,
                int(np_state["pos"]),
                int(np_state["has_gauss"]),
                float(np_state["cached_gaussian"]),
            )
        )

    torch_cpu = state.get("torch_cpu")
    if torch_cpu is not None:
        if not isinstance(torch_cpu, torch.Tensor):
            raise ValueError("rng_state['torch_cpu'] must be a torch.Tensor")
        torch.set_rng_state(
            torch_cpu.detach().to(device="cpu", dtype=torch.uint8).contiguous()
        )

    torch_cuda = state.get("torch_cuda")
    if torch_cuda is not None and torch.cuda.is_available():
        cuda_states = [
            s.detach().to(device="cpu", dtype=torch.uint8).contiguous()
            for s in torch_cuda
        ]
        torch.cuda.set_rng_state_all(cuda_states)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_contract(contract: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(contract, Mapping):
        raise ValueError("contract must be a mapping")
    missing = [key for key in CONTRACT_FIELDS if key not in contract or contract[key] is None]
    if missing:
        raise ValueError(f"checkpoint contract missing required fields: {missing}")

    normalized: dict[str, Any] = {}
    for key in CONTRACT_FIELDS:
        val = contract[key]
        if isinstance(val, str) and not val.strip():
            raise ValueError(f"checkpoint contract field '{key}' must be non-empty")
        normalized[key] = val
    return normalized


def _is_raw_state_dict(payload: Any) -> bool:
    if not isinstance(payload, Mapping) or not payload:
        return False
    return all(
        isinstance(k, str) and isinstance(v, torch.Tensor)
        for k, v in payload.items()
    )


def _to_plain_primitives(obj: Any) -> Any:
    """Convert nested metadata into pure Python primitives compatible with weights_only=True."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _to_plain_primitives(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain_primitives(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        return obj
    raise ValueError(
        f"Unsupported metadata type for weights_only-safe checkpoint: {type(obj).__name__}"
    )


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    contract: Mapping[str, Any],
    *,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    epoch: Optional[int] = None,
    global_step: Optional[int] = None,
    rng_state: Optional[Mapping[str, Any]] = None,
    sample_cursor: Optional[int] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Save a structured checkpoint bundle after verifying all CONTRACT_FIELDS."""
    contract_dict = _normalize_contract(contract)

    bundle: dict[str, Any] = {
        "format": CHECKPOINT_FORMAT,
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "contract": contract_dict,
        "state_dict": model.state_dict(),
    }
    if optimizer is not None:
        bundle["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        bundle["scheduler_state_dict"] = scheduler.state_dict()
    if epoch is not None:
        bundle["epoch"] = int(epoch)
    if global_step is not None:
        bundle["global_step"] = int(global_step)
    if rng_state is not None:
        if not isinstance(rng_state, Mapping):
            raise ValueError("rng_state must be a mapping when provided")
        bundle["rng_state"] = _to_plain_primitives(dict(rng_state))
    if sample_cursor is not None:
        if isinstance(sample_cursor, bool) or not isinstance(sample_cursor, int) or sample_cursor < 0:
            raise ValueError(f"sample_cursor must be a non-negative int, got {sample_cursor!r}")
        bundle["sample_cursor"] = int(sample_cursor)
    if extra is not None:
        if not isinstance(extra, Mapping):
            raise ValueError("extra must be a mapping when provided")
        bundle["extra"] = _to_plain_primitives(dict(extra))

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, out_path)
    return out_path


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    expected_contract: Mapping[str, Any],
    *,
    map_location: str | torch.device = "cpu",
    allow_legacy_raw: bool = False,
    legacy_declared_contract: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Load a checkpoint into `model` only after strict contract verification.

    - Structured `taskbench_checkpoint_v1` bundles must pass
      `validate_contract(bundle["contract"], expected_contract)` BEFORE
      `model.load_state_dict(..., strict=True)` is called.
    - Raw metadata-free `state_dict` files are rejected with `ValueError` unless
      `allow_legacy_raw=True` AND `legacy_declared_contract` is explicitly supplied
      and passes `validate_contract`.
    """
    ckpt_path = Path(path)
    payload = torch.load(ckpt_path, map_location=map_location, weights_only=True)

    if not isinstance(payload, Mapping):
        raise ValueError(
            f"Unsupported checkpoint object type: {type(payload).__name__}"
        )

    is_structured = payload.get("format") == CHECKPOINT_FORMAT
    if is_structured:
        if "contract" not in payload or "state_dict" not in payload:
            raise ValueError(
                "Malformed taskbench checkpoint bundle: missing 'contract' or 'state_dict'"
            )
        contract = payload["contract"]
        if not isinstance(contract, Mapping):
            raise ValueError("Malformed taskbench checkpoint bundle: 'contract' must be a mapping")

        # Validate contract BEFORE touching model parameters.
        validate_contract(contract, expected_contract)
        model.load_state_dict(payload["state_dict"], strict=True)

        result: dict[str, Any] = {
            "format": CHECKPOINT_FORMAT,
            "schema_version": payload.get("schema_version", CHECKPOINT_SCHEMA_VERSION),
            "contract": dict(contract),
            "loaded_legacy_raw": False,
            "path": str(ckpt_path),
        }
        for optional_key in (
            "epoch",
            "global_step",
            "rng_state",
            "sample_cursor",
            "extra",
            "optimizer_state_dict",
            "scheduler_state_dict",
            "source_file_sha256",
            "source_path",
            "migrated_from_legacy_raw",
        ):
            if optional_key in payload:
                result[optional_key] = payload[optional_key]
        return result

    # Not a structured taskbench bundle: treat as raw/legacy only if explicitly allowed.
    if not _is_raw_state_dict(payload):
        raise ValueError(
            "Checkpoint is neither a valid taskbench_checkpoint_v1 bundle nor a raw state_dict"
        )

    if not allow_legacy_raw:
        raise ValueError(
            "Refusing to load metadata-free raw state_dict checkpoint by default. "
            "Migrate it via migrate_legacy_state_dict() or pass allow_legacy_raw=True "
            "with an explicit legacy_declared_contract."
        )
    if legacy_declared_contract is None:
        raise ValueError(
            "legacy_declared_contract must be explicitly provided when allow_legacy_raw=True"
        )

    validate_contract(legacy_declared_contract, expected_contract)
    model.load_state_dict(payload, strict=True)

    return {
        "format": "legacy_raw_state_dict",
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "contract": dict(legacy_declared_contract),
        "loaded_legacy_raw": True,
        "path": str(ckpt_path),
    }


def migrate_legacy_state_dict(
    src_path: str | Path,
    dst_path: str | Path,
    declared_contract: Mapping[str, Any],
    *,
    extra: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Wrap a metadata-free legacy `.pth` state_dict into a structured checkpoint.

    Reads `src_path` without modifying it, verifies `declared_contract` has all
    `CONTRACT_FIELDS`, records `source_file_sha256` and `source_path`, and writes
    the structured checkpoint bundle to `dst_path`.
    """
    src = Path(src_path)
    dst = Path(dst_path)

    if not src.exists():
        raise FileNotFoundError(f"Legacy checkpoint not found: {src}")
    if src.resolve() == dst.resolve():
        raise ValueError(
            "dst_path must be distinct from src_path to avoid modifying legacy artifacts"
        )

    contract_dict = _normalize_contract(declared_contract)
    payload = torch.load(src, map_location="cpu", weights_only=True)

    if isinstance(payload, Mapping) and payload.get("format") == CHECKPOINT_FORMAT:
        raise ValueError(
            "src_path is already a structured taskbench_checkpoint_v1 bundle"
        )
    if not _is_raw_state_dict(payload):
        raise ValueError(
            "src_path does not contain a raw tensor state_dict suitable for migration"
        )

    source_sha256 = _sha256_file(src)
    bundle: dict[str, Any] = {
        "format": CHECKPOINT_FORMAT,
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "contract": contract_dict,
        "state_dict": dict(payload),
        "migrated_from_legacy_raw": True,
        "source_path": str(src),
        "source_file_sha256": source_sha256,
    }
    if extra is not None:
        if not isinstance(extra, Mapping):
            raise ValueError("extra must be a mapping when provided")
        bundle["extra"] = _to_plain_primitives(dict(extra))

    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, dst)
    return dst
