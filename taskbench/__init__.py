"""TaskBench: shared reproducibility foundation for COCO-Tasks detection experiments.

Lightweight package entrypoint with zero import-time side effects. Pure-Python
configuration helpers are imported eagerly; PyTorch and protocol/evaluation
symbols are resolved lazily so non-PyTorch modules (`taskbench.protocol`,
`taskbench.validate_data`) can be imported cleanly without requiring `torch`.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .config import (
    CONTRACT_SCHEMA_VERSION,
    DEFAULT_PREPROCESSING_ID,
    DEFAULT_RELEASE_MANIFEST,
    DatasetPaths,
    ExperimentConfig,
    TASK_NUMBERS,
    TASK_PROMPTS,
    config_to_contract,
    load_config,
    save_config,
    task_prompts_fingerprint,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # taskbench.protocol
    "CONTRACT_FIELDS": (".protocol", "CONTRACT_FIELDS"),
    "checked_box": (".protocol", "checked_box"),
    "iou_xywh": (".protocol", "iou_xywh"),
    "maximum_matches": (".protocol", "maximum_matches"),
    "selection_metrics": (".protocol", "selection_metrics"),
    "strict_macro_ap50": (".protocol", "strict_macro_ap50"),
    "validate_contract": (".protocol", "validate_contract"),
    # taskbench.models (requires torch)
    "FiLMGenerator": (".models", "FiLMGenerator"),
    "FiLMScorer": (".models", "FiLMScorer"),
    "GGNNNode": (".models", "GGNNNode"),
    "build_head": (".models", "build_head"),
    "fuse_ggnn_features": (".models", "fuse_ggnn_features"),
    "l2_normalize": (".models", "l2_normalize"),
    "score_candidates": (".models", "score_candidates"),
    # taskbench.checkpoints (requires torch + protocol)
    "CHECKPOINT_FORMAT": (".checkpoints", "CHECKPOINT_FORMAT"),
    "CHECKPOINT_SCHEMA_VERSION": (".checkpoints", "CHECKPOINT_SCHEMA_VERSION"),
    "load_checkpoint": (".checkpoints", "load_checkpoint"),
    "migrate_legacy_state_dict": (".checkpoints", "migrate_legacy_state_dict"),
    "save_checkpoint": (".checkpoints", "save_checkpoint"),
}

__all__ = [
    # config
    "CONTRACT_SCHEMA_VERSION",
    "DEFAULT_PREPROCESSING_ID",
    "DEFAULT_RELEASE_MANIFEST",
    "TASK_NUMBERS",
    "TASK_PROMPTS",
    "DatasetPaths",
    "ExperimentConfig",
    "config_to_contract",
    "load_config",
    "save_config",
    "task_prompts_fingerprint",
    # lazy exports
    *_LAZY_EXPORTS.keys(),
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
