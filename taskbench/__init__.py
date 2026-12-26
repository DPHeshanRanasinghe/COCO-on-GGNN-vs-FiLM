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

_LAZY_SUBMODULES: dict[str, str] = {
    "data_utils": ".data_utils",
    "encoders": ".encoders",
    "official_test_eval": ".official_test_eval",
    "visualize": ".visualize",
}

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
    # taskbench.encoders (lazy torch/open_clip inside classes/functions)
    "DeterministicStubEncoder": (".encoders", "DeterministicStubEncoder"),
    "FrozenOpenCLIPEncoder": (".encoders", "FrozenOpenCLIPEncoder"),
    "assert_module_frozen": (".encoders", "assert_module_frozen"),
    "compute_module_weights_sha256": (".encoders", "compute_module_weights_sha256"),
    # taskbench.checkpoints (requires torch + protocol)
    "CHECKPOINT_FORMAT": (".checkpoints", "CHECKPOINT_FORMAT"),
    "CHECKPOINT_SCHEMA_VERSION": (".checkpoints", "CHECKPOINT_SCHEMA_VERSION"),
    "capture_rng_state": (".checkpoints", "capture_rng_state"),
    "load_checkpoint": (".checkpoints", "load_checkpoint"),
    "migrate_legacy_state_dict": (".checkpoints", "migrate_legacy_state_dict"),
    "restore_rng_state": (".checkpoints", "restore_rng_state"),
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
    # lazy submodules and exports
    *_LAZY_SUBMODULES.keys(),
    *_LAZY_EXPORTS.keys(),
]


def __getattr__(name: str) -> Any:
    submodule_name = _LAZY_SUBMODULES.get(name)
    if submodule_name is not None:
        module = import_module(submodule_name, __name__)
        globals()[name] = module
        return module
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
