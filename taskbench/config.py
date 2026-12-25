"""Configuration schemas, canonical task prompts, and checkpoint contract helpers.

Pure Python standard-library module with zero import-time side effects.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Optional

CONTRACT_SCHEMA_VERSION = "1.0"
DEFAULT_RELEASE_MANIFEST = "configs/cvpr2019_lfs_manifest.json"
DEFAULT_PREPROCESSING_ID = (
    "open_clip:MobileCLIP-S1:datacompdr:crop_xyxy_clamped_fallback_full"
)

# Canonical 14 COCO-Tasks prompts matching main:FiLM/train.py, FiLM/test.py,
# GGNN/train.py, and GGNN/test.py exactly.
TASK_PROMPTS: dict[int, str] = {
    1: "step on something to reach the top of a shelf",
    2: "sit comfortably",
    3: "place flowers in something",
    4: "get potatoes out of fire",
    5: "water a plant",
    6: "get lemon out of tea",
    7: "dig a hole",
    8: "open a bottle of beer",
    9: "open a parcel",
    10: "serve wine",
    11: "pour sugar",
    12: "smear butter",
    13: "extinguish fire",
    14: "pound a carpet",
}

TASK_NUMBERS: tuple[int, ...] = tuple(range(1, 15))

VALID_VARIANT_KINDS = frozenset({"legacy", "experimental_variant"})
VALID_HEAD_IDS = frozenset({"film_legacy", "ggnn_legacy", "film_ext_conf"})
VALID_SCORE_SEMANTICS = frozenset({"prob_sigmoid_in_head", "logits_bce_with_logits"})
VALID_LOSS_TYPES = frozenset({"bce", "bce_with_logits"})
VALID_POS_WEIGHT_MODES = frozenset({"none", "fit_computed"})
VALID_GRAPH_NORMALIZATIONS = frozenset({"none", "mean"})


def _compute_task_prompts_fingerprint(
    prompts: Mapping[int | str, str] = TASK_PROMPTS,
) -> str:
    """Compute a deterministic SHA-256 fingerprint over canonical prompt JSON."""
    if not isinstance(prompts, Mapping) or not prompts:
        raise ValueError("prompts must be a non-empty mapping")

    normalized: dict[str, str] = {}
    for raw_key, raw_val in prompts.items():
        if isinstance(raw_key, bool):
            raise ValueError(f"Invalid task prompt key: {raw_key!r}")
        try:
            task_id = int(raw_key)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid task prompt key: {raw_key!r}") from exc
        if not isinstance(raw_val, str) or not raw_val.strip():
            raise ValueError(f"Task prompt for task {task_id} must be a non-empty string")
        key_str = str(task_id)
        if key_str in normalized:
            raise ValueError(f"Duplicate task prompt key after normalization: {task_id}")
        normalized[key_str] = raw_val

    canonical_json = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def task_prompts_fingerprint(
    prompts: Mapping[int | str, str] = TASK_PROMPTS,
) -> str:
    """Return the deterministic SHA-256 hex digest of canonical prompt JSON."""
    return _compute_task_prompts_fingerprint(prompts)


def _clean_optional_path(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    stripped = str(value).strip()
    return stripped if stripped else None


@dataclass
class DatasetPaths:
    """Explicit external dataset and release manifest locations.

    Never hardcodes Kaggle dataset slugs or environment-specific paths.
    """

    annotations_dir: str
    train_images_dir: Optional[str] = None
    test_images_dir: Optional[str] = None
    release_manifest: str = DEFAULT_RELEASE_MANIFEST

    def __post_init__(self) -> None:
        self.annotations_dir = (
            "" if self.annotations_dir is None else str(self.annotations_dir).strip()
        )
        self.train_images_dir = _clean_optional_path(self.train_images_dir)
        self.test_images_dir = _clean_optional_path(self.test_images_dir)
        manifest = _clean_optional_path(self.release_manifest)
        self.release_manifest = (
            manifest if manifest is not None else DEFAULT_RELEASE_MANIFEST
        )

    def validate(
        self,
        *,
        require_annotations: bool = True,
        require_train: bool = False,
        require_test: bool = False,
        check_exists: bool = False,
    ) -> None:
        """Validate that required paths are non-empty (and optionally exist on disk)."""
        checks: list[tuple[str, str, Optional[str], bool]] = [
            (
                "annotations_dir",
                "TASK_ANNOTATIONS_DIR",
                self.annotations_dir,
                require_annotations,
            ),
            (
                "train_images_dir",
                "COCO_TRAIN_IMAGES_DIR",
                self.train_images_dir,
                require_train,
            ),
            (
                "test_images_dir",
                "COCO_VAL_IMAGES_DIR",
                self.test_images_dir,
                require_test,
            ),
        ]
        for field_name, env_var, value, required in checks:
            if required and (value is None or not value.strip()):
                raise ValueError(
                    f"Required dataset path '{field_name}' is empty or unset "
                    f"(set {env_var} or pass an explicit path)."
                )
            if check_exists and value is not None and value.strip():
                if not Path(value).exists():
                    raise FileNotFoundError(
                        f"Configured dataset path '{field_name}' does not exist: {value}"
                    )

        if not self.release_manifest or not self.release_manifest.strip():
            raise ValueError("release_manifest must be a non-empty path string")
        if check_exists and not Path(self.release_manifest).exists():
            raise FileNotFoundError(
                f"Configured release_manifest does not exist: {self.release_manifest}"
            )

    @classmethod
    def from_env(
        cls,
        env: Optional[Mapping[str, str]] = None,
        *,
        require_annotations: bool = True,
        require_train: bool = False,
        require_test: bool = False,
    ) -> "DatasetPaths":
        """Construct DatasetPaths from explicit environment variables.

        Environment variables:
            TASK_ANNOTATIONS_DIR
            COCO_TRAIN_IMAGES_DIR
            COCO_VAL_IMAGES_DIR
            TASK_RELEASE_MANIFEST (optional; defaults to configs/cvpr2019_lfs_manifest.json)
        """
        source = os.environ if env is None else env
        paths = cls(
            annotations_dir=source.get("TASK_ANNOTATIONS_DIR", ""),
            train_images_dir=source.get("COCO_TRAIN_IMAGES_DIR"),
            test_images_dir=source.get("COCO_VAL_IMAGES_DIR"),
            release_manifest=source.get(
                "TASK_RELEASE_MANIFEST", DEFAULT_RELEASE_MANIFEST
            )
            or DEFAULT_RELEASE_MANIFEST,
        )
        paths.validate(
            require_annotations=require_annotations,
            require_train=require_train,
            require_test=require_test,
        )
        return paths

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DatasetPaths":
        if not isinstance(data, Mapping):
            raise ValueError("DatasetPaths data must be a mapping")
        allowed = {
            "annotations_dir",
            "train_images_dir",
            "test_images_dir",
            "release_manifest",
        }
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Unknown DatasetPaths fields: {sorted(unknown)}")
        if "annotations_dir" not in data:
            raise ValueError("Missing required DatasetPaths field: 'annotations_dir'")
        return cls(
            annotations_dir=data["annotations_dir"],
            train_images_dir=data.get("train_images_dir"),
            test_images_dir=data.get("test_images_dir"),
            release_manifest=data.get("release_manifest", DEFAULT_RELEASE_MANIFEST),
        )


@dataclass
class ExperimentConfig:
    """Declarative experiment configuration for legacy parity and controlled variants."""

    name: str
    variant_kind: str
    head_id: str
    encoder_model: str = "MobileCLIP-S1"
    encoder_pretrained: str = "datacompdr"
    preprocessing_id: str = DEFAULT_PREPROCESSING_ID
    feature_dim: int = 512
    hidden_dim: int = 256
    ggnn_steps: int = 3
    detector_model: str = "yolov8n.pt"
    detector_conf_thresh: float = 0.2
    score_semantics: str = "prob_sigmoid_in_head"
    internal_confidence: bool = True
    external_confidence: bool = True
    loss_type: str = "bce"
    pos_weight_mode: str = "none"
    graph_normalization: str = "none"
    seed: int = 42
    epochs: int = 3
    lr: float = 1e-3
    dev_fraction: float = 0.2
    retain_negative_pairs: bool = False

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate field types, allowed enum values, and semantic invariants."""
        for field_name in (
            "name",
            "encoder_model",
            "encoder_pretrained",
            "preprocessing_id",
            "detector_model",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")

        if self.variant_kind not in VALID_VARIANT_KINDS:
            raise ValueError(
                f"variant_kind must be one of {sorted(VALID_VARIANT_KINDS)}, "
                f"got {self.variant_kind!r}"
            )
        if self.head_id not in VALID_HEAD_IDS:
            raise ValueError(
                f"head_id must be one of {sorted(VALID_HEAD_IDS)}, got {self.head_id!r}"
            )
        if self.score_semantics not in VALID_SCORE_SEMANTICS:
            raise ValueError(
                f"score_semantics must be one of {sorted(VALID_SCORE_SEMANTICS)}, "
                f"got {self.score_semantics!r}"
            )
        if self.loss_type not in VALID_LOSS_TYPES:
            raise ValueError(
                f"loss_type must be one of {sorted(VALID_LOSS_TYPES)}, "
                f"got {self.loss_type!r}"
            )
        if self.pos_weight_mode not in VALID_POS_WEIGHT_MODES:
            raise ValueError(
                f"pos_weight_mode must be one of {sorted(VALID_POS_WEIGHT_MODES)}, "
                f"got {self.pos_weight_mode!r}"
            )
        if self.graph_normalization not in VALID_GRAPH_NORMALIZATIONS:
            raise ValueError(
                f"graph_normalization must be one of {sorted(VALID_GRAPH_NORMALIZATIONS)}, "
                f"got {self.graph_normalization!r}"
            )

        for field_name in ("feature_dim", "hidden_dim", "ggnn_steps", "epochs"):
            val = getattr(self, field_name)
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"{field_name} must be a positive integer, got {val!r}")

        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError(f"seed must be an integer, got {self.seed!r}")

        for field_name in (
            "internal_confidence",
            "external_confidence",
            "retain_negative_pairs",
        ):
            if not isinstance(getattr(self, field_name), bool):
                raise ValueError(
                    f"{field_name} must be a bool, got {getattr(self, field_name)!r}"
                )

        if (
            isinstance(self.detector_conf_thresh, bool)
            or not isinstance(self.detector_conf_thresh, (int, float))
            or not math.isfinite(self.detector_conf_thresh)
            or not 0.0 <= float(self.detector_conf_thresh) <= 1.0
        ):
            raise ValueError(
                f"detector_conf_thresh must be finite in [0.0, 1.0], "
                f"got {self.detector_conf_thresh!r}"
            )

        if (
            isinstance(self.lr, bool)
            or not isinstance(self.lr, (int, float))
            or not math.isfinite(self.lr)
            or float(self.lr) <= 0.0
        ):
            raise ValueError(f"lr must be a finite positive float, got {self.lr!r}")

        if (
            isinstance(self.dev_fraction, bool)
            or not isinstance(self.dev_fraction, (int, float))
            or not math.isfinite(self.dev_fraction)
            or not 0.0 < float(self.dev_fraction) < 1.0
        ):
            raise ValueError(
                f"dev_fraction must be finite in (0.0, 1.0), got {self.dev_fraction!r}"
            )

        # Enforce mathematical compatibility between head output semantics and loss.
        if self.score_semantics == "prob_sigmoid_in_head" and self.loss_type != "bce":
            raise ValueError(
                "score_semantics='prob_sigmoid_in_head' requires loss_type='bce'"
            )
        if (
            self.score_semantics == "logits_bce_with_logits"
            and self.loss_type != "bce_with_logits"
        ):
            raise ValueError(
                "score_semantics='logits_bce_with_logits' requires "
                "loss_type='bce_with_logits'"
            )
        if (
            self.pos_weight_mode == "fit_computed"
            and self.loss_type != "bce_with_logits"
        ):
            raise ValueError(
                "pos_weight_mode='fit_computed' requires loss_type='bce_with_logits'"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExperimentConfig":
        if not isinstance(data, Mapping):
            raise ValueError("ExperimentConfig data must be a mapping")
        allowed = set(cls.__dataclass_fields__.keys())
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Unknown ExperimentConfig fields: {sorted(unknown)}")
        required = ("name", "variant_kind", "head_id")
        missing = [k for k in required if k not in data]
        if missing:
            raise ValueError(f"Missing required ExperimentConfig fields: {missing}")
        return cls(**dict(data))


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from a JSON file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return ExperimentConfig.from_dict(payload)


def save_config(cfg: ExperimentConfig, path: str | Path) -> Path:
    """Validate and save an ExperimentConfig as canonical indented JSON."""
    if not isinstance(cfg, ExperimentConfig):
        raise ValueError("cfg must be an ExperimentConfig instance")
    cfg.validate()
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(cfg.to_dict(), fh, indent=2)
        fh.write("\n")
    return out_path


def config_to_contract(
    cfg: ExperimentConfig,
    encoder_weights_sha256: str,
    dataset_fingerprint: str,
    task_prompts_fingerprint: Optional[str] = None,
    *,
    schema_version: str = CONTRACT_SCHEMA_VERSION,
) -> dict[str, Any]:
    """Build a complete 10-field checkpoint contract from an ExperimentConfig.

    Returns a plain dict containing all fields in `taskbench.protocol.CONTRACT_FIELDS`.
    """
    if not isinstance(cfg, ExperimentConfig):
        raise ValueError("cfg must be an ExperimentConfig instance")
    cfg.validate()

    if not isinstance(encoder_weights_sha256, str) or not encoder_weights_sha256.strip():
        raise ValueError("encoder_weights_sha256 must be a non-empty string")
    if not isinstance(dataset_fingerprint, str) or not dataset_fingerprint.strip():
        raise ValueError("dataset_fingerprint must be a non-empty string")
    if not isinstance(schema_version, str) or not schema_version.strip():
        raise ValueError("schema_version must be a non-empty string")

    if task_prompts_fingerprint is None:
        prompts_fp = _compute_task_prompts_fingerprint(TASK_PROMPTS)
    else:
        if (
            not isinstance(task_prompts_fingerprint, str)
            or not task_prompts_fingerprint.strip()
        ):
            raise ValueError("task_prompts_fingerprint must be a non-empty string")
        prompts_fp = task_prompts_fingerprint.strip()

    return {
        "schema_version": schema_version.strip(),
        "head_id": cfg.head_id,
        "encoder_model": cfg.encoder_model,
        "encoder_weights_sha256": encoder_weights_sha256.strip(),
        "preprocessing_id": cfg.preprocessing_id,
        "feature_dim": int(cfg.feature_dim),
        "score_semantics": cfg.score_semantics,
        "internal_confidence": bool(cfg.internal_confidence),
        "dataset_fingerprint": dataset_fingerprint.strip(),
        "task_prompts_fingerprint": prompts_fp,
    }
