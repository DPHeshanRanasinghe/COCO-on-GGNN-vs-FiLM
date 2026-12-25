import ast
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from taskbench.checkpoints import (
    CHECKPOINT_FORMAT,
    load_checkpoint,
    migrate_legacy_state_dict,
    save_checkpoint,
)
from taskbench.config import (
    DEFAULT_RELEASE_MANIFEST,
    TASK_PROMPTS,
    DatasetPaths,
    config_to_contract,
    load_config,
    task_prompts_fingerprint,
)
from taskbench.evaluation import (
    build_gt_coco,
    create_empty_coco_dt,
    evaluate_all_tasks,
    evaluate_task_coco,
    validate_prediction_coverage,
)
from taskbench.manifest import build_run_manifest, sha256_file, write_run_manifest
from taskbench.models import (
    FiLMScorer,
    GGNNNode,
    build_head,
    fuse_ggnn_features,
    l2_normalize,
    score_candidates,
)
from taskbench.validate_data import compute_split_fingerprint, validate


REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_FILM_CKPT = REPO_ROOT / "FiLM" / "Outputs" / "film_final.pth"
PREFLIGHT_NOTEBOOK = REPO_ROOT / "notebooks" / "00_kaggle_preflight.ipynb"


class _LegacyFiLMGeneratorRef(nn.Module):
    """Exact copy of main:FiLM/{train,test}.py FiLMGenerator for parity checks."""

    def __init__(self, text_dim=512, film_dim=256, out_dim=512):
        super().__init__()
        self.gamma_net = nn.Sequential(
            nn.Linear(text_dim, film_dim),
            nn.ReLU(),
            nn.Linear(film_dim, out_dim),
        )
        self.beta_net = nn.Sequential(
            nn.Linear(text_dim, film_dim),
            nn.ReLU(),
            nn.Linear(film_dim, out_dim),
        )

    def forward(self, text_feat):
        return self.gamma_net(text_feat), self.beta_net(text_feat)


class _LegacyFiLMScorerRef(nn.Module):
    """Exact copy of main:FiLM/{train,test}.py FiLMScorer for parity checks."""

    def __init__(self, clip_dim=512, film_dim=256):
        super().__init__()
        self.film_gen = _LegacyFiLMGeneratorRef(
            text_dim=clip_dim, film_dim=film_dim, out_dim=clip_dim
        )
        self.scorer = nn.Sequential(
            nn.Linear(clip_dim, film_dim),
            nn.ReLU(),
            nn.Linear(film_dim, film_dim // 2),
            nn.ReLU(),
            nn.Linear(film_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, img_feats, text_feat, det_scores):
        n = img_feats.size(0)
        if n == 0:
            return torch.zeros(0, device=img_feats.device)
        gamma, beta = self.film_gen(text_feat)
        modulated = gamma.unsqueeze(0) * img_feats + beta.unsqueeze(0)
        modulated = modulated * det_scores.unsqueeze(1)
        return self.scorer(modulated).squeeze(1)


class _LegacyGGNNNodeRef(nn.Module):
    """Exact copy of main:GGNN/{train,test}.py GGNNNode for parity checks."""

    def __init__(self, feat_dim=1024, h_dim=256, steps=3):
        super().__init__()
        self.steps = steps
        self.init_proj = nn.Sequential(nn.Linear(feat_dim, h_dim), nn.ReLU())
        self.gru = nn.GRUCell(h_dim, h_dim)
        self.agg_layer = nn.Linear(h_dim, h_dim)
        self.output_mlp = nn.Sequential(
            nn.Linear(h_dim * 2, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, fused, confs):
        n = fused.size(0)
        if n == 0:
            return torch.zeros(0, device=fused.device)
        h = self.init_proj(fused)
        h0 = h.clone()
        for _ in range(self.steps):
            w = h * confs.unsqueeze(1)
            agg = self.agg_layer(w.sum(0, keepdim=True).expand(n, -1) - w)
            h = self.gru(agg, h)
        return self.output_mlp(torch.cat([h0, h], dim=1)).squeeze(1)


class _FakeCOCO:
    """Minimal dependency-injected COCO stub for offline unit testing."""

    load_res_calls = []

    def __init__(self):
        self.dataset = {}
        self.indexed = False

    def createIndex(self):
        self.indexed = True

    def loadRes(self, detections):
        type(self).load_res_calls.append(list(detections))
        if not detections:
            raise AssertionError("loadRes must NEVER be called with empty detections")
        dt = _FakeCOCO()
        dt.dataset = {
            "images": list(self.dataset.get("images", [])),
            "categories": list(self.dataset.get("categories", [])),
            "annotations": list(detections),
        }
        dt.createIndex()
        return dt


class _FakeParams:
    def __init__(self):
        self.catIds = [1]
        self.iouThrs = [0.5, 0.75]
        self.maxDets = [1, 10, 100]
        self.areaRngLbl = ["all", "small", "medium", "large"]


class _FakeCOCOeval:
    """Minimal dependency-injected COCOeval stub."""

    def __init__(self, coco_gt, coco_dt, iou_type):
        self.coco_gt = coco_gt
        self.coco_dt = coco_dt
        self.iou_type = iou_type
        self.params = _FakeParams()
        self.stats = None

    def evaluate(self):
        pass

    def accumulate(self):
        pass

    def summarize(self):
        if not self.coco_dt.dataset.get("annotations"):
            self.stats = [0.0, 0.0, 0.0]
        else:
            self.stats = [0.42, 0.75, 0.50]


class _FailingCOCOeval(_FakeCOCOeval):
    def evaluate(self):
        raise RuntimeError("simulated evaluator failure")


def _extract_legacy_task_prompts(script_path: Path) -> dict[int, str]:
    """Parse TASK_PROMPTS literal from a legacy script via AST (zero import)."""
    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "TASK_PROMPTS":
                    return ast.literal_eval(node.value)
    raise AssertionError(f"TASK_PROMPTS not found in {script_path}")


def _make_sample_contract(cfg, **overrides):
    contract = config_to_contract(
        cfg,
        encoder_weights_sha256="a" * 64,
        dataset_fingerprint="b" * 64,
    )
    contract.update(overrides)
    return contract


def _write_synthetic_28_dataset(root: Path) -> tuple[set[int], set[int]]:
    """Create a valid minimal 28-file COCO-Tasks dataset (3600 train, 900 test)."""
    train_ids = set(range(1, 3601))
    test_ids = set(range(10001, 10901))
    for split, ids in (("train", sorted(train_ids)), ("test", sorted(test_ids))):
        data = {
            "images": [{"id": img_id, "file_name": f"{img_id}.jpg"} for img_id in ids],
            "annotations": [
                {
                    "id": 1,
                    "image_id": ids[0],
                    "category_id": 1,
                    "COCO_category_id": 1,
                    "bbox": [1.0, 2.0, 10.0, 12.0],
                    "area": 120.0,
                    "iscrowd": 0,
                },
                {
                    "id": 2,
                    "image_id": ids[1],
                    "category_id": 0,
                    "COCO_category_id": 2,
                    "bbox": [3.0, 4.0, 8.0, 8.0],
                    "area": 64.0,
                    "iscrowd": 0,
                },
            ],
        }
        payload = json.dumps(data)
        for task_id in range(1, 15):
            (root / f"task_{task_id}_{split}.json").write_text(
                payload, encoding="utf-8"
            )
    return train_ids, test_ids


class ImportSideEffectsTests(unittest.TestCase):
    def test_pure_modules_have_zero_import_side_effects_and_no_heavy_imports(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env = os.environ.copy()
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = (
                str(REPO_ROOT)
                if not existing_pp
                else f"{REPO_ROOT}{os.pathsep}{existing_pp}"
            )
            code = (
                "import json, sys\n"
                "import taskbench\n"
                "import taskbench.config\n"
                "import taskbench.protocol\n"
                "import taskbench.validate_data\n"
                "import taskbench.evaluation\n"
                "import taskbench.manifest\n"
                "forbidden = ['torch', 'open_clip', 'ultralytics', 'pycocotools']\n"
                "loaded = [m for m in forbidden if m in sys.modules]\n"
                "print(json.dumps({'loaded': loaded}))\n"
            )
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=tmpdir,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                msg=f"Import subprocess failed: stderr={proc.stderr}",
            )
            result = json.loads(proc.stdout.strip())
            self.assertEqual(result["loaded"], [])
            # Verify no directories or files were created in the clean working directory.
            self.assertEqual(list(Path(tmpdir).iterdir()), [])


class ConfigAndPathsTests(unittest.TestCase):
    def test_shipped_experiment_configs_load_with_expected_semantics(self):
        legacy_film = load_config(REPO_ROOT / "configs" / "legacy_s1_film.json")
        self.assertEqual(legacy_film.variant_kind, "legacy")
        self.assertEqual(legacy_film.head_id, "film_legacy")
        self.assertEqual(legacy_film.encoder_model, "MobileCLIP-S1")
        self.assertEqual(legacy_film.score_semantics, "prob_sigmoid_in_head")
        self.assertTrue(legacy_film.internal_confidence)
        self.assertTrue(legacy_film.external_confidence)
        self.assertEqual(legacy_film.loss_type, "bce")
        self.assertFalse(legacy_film.retain_negative_pairs)

        legacy_ggnn = load_config(REPO_ROOT / "configs" / "legacy_s1_ggnn.json")
        self.assertEqual(legacy_ggnn.variant_kind, "legacy")
        self.assertEqual(legacy_ggnn.head_id, "ggnn_legacy")
        self.assertEqual(legacy_ggnn.ggnn_steps, 3)
        self.assertEqual(legacy_ggnn.graph_normalization, "none")
        self.assertTrue(legacy_ggnn.internal_confidence)
        self.assertTrue(legacy_ggnn.external_confidence)
        self.assertFalse(legacy_ggnn.retain_negative_pairs)

        ext_conf = load_config(
            REPO_ROOT / "configs" / "variant_s1_film_ext_conf.json"
        )
        self.assertEqual(ext_conf.variant_kind, "experimental_variant")
        self.assertEqual(ext_conf.head_id, "film_ext_conf")
        self.assertEqual(ext_conf.score_semantics, "logits_bce_with_logits")
        self.assertFalse(ext_conf.internal_confidence)
        self.assertTrue(ext_conf.external_confidence)
        self.assertEqual(ext_conf.loss_type, "bce_with_logits")
        self.assertTrue(ext_conf.retain_negative_pairs)

    def test_dataset_paths_from_env_fails_visibly_when_missing_and_succeeds_when_set(
        self,
    ):
        with self.assertRaises(ValueError):
            DatasetPaths.from_env(env={})
        with self.assertRaises(ValueError):
            DatasetPaths.from_env(env={"TASK_ANNOTATIONS_DIR": "   "})
        with self.assertRaises(ValueError):
            DatasetPaths.from_env(
                env={"TASK_ANNOTATIONS_DIR": "/data/anns"},
                require_train=True,
            )
        with self.assertRaises(ValueError):
            DatasetPaths.from_env(
                env={
                    "TASK_ANNOTATIONS_DIR": "/data/anns",
                    "COCO_TRAIN_IMAGES_DIR": "/data/train2014",
                },
                require_train=True,
                require_test=True,
            )

        paths = DatasetPaths.from_env(
            env={
                "TASK_ANNOTATIONS_DIR": "/data/anns",
                "COCO_TRAIN_IMAGES_DIR": "/data/train2014",
                "COCO_VAL_IMAGES_DIR": "/data/val2014",
            },
            require_train=True,
            require_test=True,
        )
        self.assertEqual(paths.annotations_dir, "/data/anns")
        self.assertEqual(paths.train_images_dir, "/data/train2014")
        self.assertEqual(paths.test_images_dir, "/data/val2014")
        self.assertEqual(paths.release_manifest, DEFAULT_RELEASE_MANIFEST)

    def test_task_prompts_fingerprint_matches_main_film_train_prompts(self):
        legacy_prompts = _extract_legacy_task_prompts(REPO_ROOT / "FiLM" / "train.py")
        self.assertEqual(len(legacy_prompts), 14)
        self.assertEqual(TASK_PROMPTS, legacy_prompts)
        self.assertEqual(
            task_prompts_fingerprint(TASK_PROMPTS),
            task_prompts_fingerprint(legacy_prompts),
        )


class ModelParityTests(unittest.TestCase):
    def test_legacy_film_parameter_count_keys_and_forward_parity(self):
        torch.manual_seed(42)
        cfg = load_config(REPO_ROOT / "configs" / "legacy_s1_film.json")
        head = build_head(cfg)
        ref = _LegacyFiLMScorerRef()

        self.assertIsInstance(head, FiLMScorer)
        self.assertEqual(sum(p.numel() for p in head.parameters()), 690177)
        self.assertEqual(list(head.state_dict().keys()), list(ref.state_dict().keys()))
        head.load_state_dict(ref.state_dict(), strict=True)
        head.eval()
        ref.eval()

        text_feat = l2_normalize(torch.randn(512))
        for n, conf_vals in (
            (0, []),
            (1, [1.0]),
            (5, [1.0, 1.0, 1.0, 1.0, 1.0]),
            (5, [0.2, 0.35, 0.55, 0.78, 0.95]),
        ):
            img_feats = l2_normalize(torch.randn(n, 512))
            det_scores = torch.tensor(conf_vals, dtype=torch.float32)

            with torch.no_grad():
                expected_prob = ref(img_feats, text_feat, det_scores)
                actual_prob = head(img_feats, text_feat, det_scores)
                raw, prob, final = score_candidates(
                    head, cfg, img_feats, text_feat, det_scores
                )

            self.assertTrue(torch.equal(actual_prob, expected_prob))
            self.assertTrue(torch.equal(raw, expected_prob))
            self.assertTrue(torch.equal(prob, expected_prob))
            self.assertTrue(torch.equal(final, det_scores * expected_prob))

    def test_legacy_ggnn_parameter_count_keys_and_forward_parity(self):
        torch.manual_seed(43)
        cfg = load_config(REPO_ROOT / "configs" / "legacy_s1_ggnn.json")
        head = build_head(cfg)
        ref = _LegacyGGNNNodeRef()

        self.assertIsInstance(head, GGNNNode)
        self.assertEqual(sum(p.numel() for p in head.parameters()), 854529)
        self.assertEqual(list(head.state_dict().keys()), list(ref.state_dict().keys()))
        head.load_state_dict(ref.state_dict(), strict=True)
        head.eval()
        ref.eval()

        text_feat = l2_normalize(torch.randn(512))
        for n, conf_vals in (
            (0, []),
            (1, [0.85]),
            (5, [1.0, 1.0, 1.0, 1.0, 1.0]),
            (5, [0.2, 0.35, 0.55, 0.78, 0.95]),
        ):
            img_feats = l2_normalize(torch.randn(n, 512))
            det_scores = torch.tensor(conf_vals, dtype=torch.float32)
            fused = fuse_ggnn_features(img_feats, text_feat)

            with torch.no_grad():
                expected_prob = ref(fused, det_scores)
                actual_prob = head(fused, det_scores)
                raw, prob, final = score_candidates(
                    head, cfg, img_feats, text_feat, det_scores
                )

            self.assertTrue(torch.equal(actual_prob, expected_prob))
            self.assertTrue(torch.equal(raw, expected_prob))
            self.assertTrue(torch.equal(prob, expected_prob))
            self.assertTrue(torch.equal(final, det_scores * expected_prob))

    def test_variant_film_ext_conf_logits_single_sigmoid_and_no_internal_conf(self):
        torch.manual_seed(44)
        cfg = load_config(REPO_ROOT / "configs" / "variant_s1_film_ext_conf.json")
        head = build_head(cfg)
        self.assertIsInstance(head, FiLMScorer)
        self.assertFalse(head.use_sigmoid)
        self.assertFalse(head.internal_confidence)
        # Force final bias strongly positive to ensure raw logits exceed 1.0.
        with torch.no_grad():
            head.scorer[4].bias.fill_(3.0)
        head.eval()

        img_feats = l2_normalize(torch.randn(4, 512))
        text_feat = l2_normalize(torch.randn(512))
        confs_a = torch.tensor([0.2, 0.4, 0.7, 0.95], dtype=torch.float32)
        confs_b = torch.tensor([0.9, 0.1, 0.5, 0.3], dtype=torch.float32)

        with torch.no_grad():
            raw_a, prob_a, final_a = score_candidates(
                head, cfg, img_feats, text_feat, confs_a
            )
            raw_b, prob_b, final_b = score_candidates(
                head, cfg, img_feats, text_feat, confs_b
            )

        self.assertTrue(bool((raw_a > 1.0).any()))
        self.assertTrue(torch.equal(raw_a, raw_b))
        self.assertTrue(torch.equal(prob_a, torch.sigmoid(raw_a)))
        self.assertTrue(torch.equal(prob_a, prob_b))
        self.assertTrue(torch.equal(final_a, confs_a * prob_a))
        self.assertTrue(torch.equal(final_b, confs_b * prob_b))

    def test_l2_normalize_handles_zero_vectors_without_nan(self):
        x = torch.tensor([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]], dtype=torch.float32)
        y = l2_normalize(x)
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue(torch.equal(y[0], torch.zeros(3)))
        self.assertTrue(torch.allclose(y[1], torch.tensor([0.6, 0.8, 0.0])))

    def test_models_and_score_candidates_reject_nonfinite_and_invalid_confidences(self):
        film_cfg = load_config(REPO_ROOT / "configs" / "legacy_s1_film.json")
        ggnn_cfg = load_config(REPO_ROOT / "configs" / "legacy_s1_ggnn.json")
        film_head = build_head(film_cfg).eval()
        ggnn_head = build_head(ggnn_cfg).eval()

        valid_img = l2_normalize(torch.randn(2, 512))
        valid_txt = l2_normalize(torch.randn(512))
        valid_conf = torch.tensor([0.0, 1.0], dtype=torch.float32)

        # N=0 with finite text_feat succeeds cleanly.
        empty_img = torch.zeros((0, 512), dtype=torch.float32)
        empty_conf = torch.zeros((0,), dtype=torch.float32)
        with torch.no_grad():
            for head, cfg in ((film_head, film_cfg), (ggnn_head, ggnn_cfg)):
                raw, prob, final = score_candidates(
                    head, cfg, empty_img, valid_txt, empty_conf
                )
                self.assertEqual(tuple(raw.shape), (0,))
                self.assertEqual(tuple(prob.shape), (0,))
                self.assertEqual(tuple(final.shape), (0,))

        # Non-finite embeddings (NaN / Inf) must raise ValueError (including N=0 text_feat).
        nan_img = valid_img.clone()
        nan_img[0, 0] = float("nan")
        inf_txt = valid_txt.clone()
        inf_txt[0] = float("inf")
        nan_txt = valid_txt.clone()
        nan_txt[0] = float("nan")

        for head, cfg in ((film_head, film_cfg), (ggnn_head, ggnn_cfg)):
            with self.assertRaises(ValueError):
                score_candidates(head, cfg, nan_img, valid_txt, valid_conf)
            with self.assertRaises(ValueError):
                score_candidates(head, cfg, valid_img, inf_txt, valid_conf)
            with self.assertRaises(ValueError):
                score_candidates(head, cfg, empty_img, nan_txt, empty_conf)

        # Direct forward() also rejects NaN/Inf and out-of-[0, 1] confidences.
        with self.assertRaises(ValueError):
            film_head(nan_img, valid_txt, valid_conf)
        with self.assertRaises(ValueError):
            film_head(valid_img, inf_txt, valid_conf)
        with self.assertRaises(ValueError):
            ggnn_head(fuse_ggnn_features(nan_img, valid_txt), valid_conf)

        for bad_conf in (
            torch.tensor([-0.01, 0.5], dtype=torch.float32),
            torch.tensor([0.5, 1.01], dtype=torch.float32),
            torch.tensor([float("nan"), 0.5], dtype=torch.float32),
            torch.tensor([float("inf"), 0.5], dtype=torch.float32),
        ):
            with self.assertRaises(ValueError):
                score_candidates(film_head, film_cfg, valid_img, valid_txt, bad_conf)
            with self.assertRaises(ValueError):
                score_candidates(ggnn_head, ggnn_cfg, valid_img, valid_txt, bad_conf)
            with self.assertRaises(ValueError):
                film_head(valid_img, valid_txt, bad_conf)
            with self.assertRaises(ValueError):
                ggnn_head(fuse_ggnn_features(valid_img, valid_txt), bad_conf)

    def test_score_candidates_rejects_hidden_dim_steps_and_graph_norm_mismatches(self):
        film_cfg = load_config(REPO_ROOT / "configs" / "legacy_s1_film.json")
        ggnn_cfg = load_config(REPO_ROOT / "configs" / "legacy_s1_ggnn.json")
        valid_img = l2_normalize(torch.randn(2, 512))
        valid_txt = l2_normalize(torch.randn(512))
        valid_conf = torch.tensor([0.4, 0.8], dtype=torch.float32)

        wrong_film_dim = FiLMScorer(
            clip_dim=512, film_dim=128, use_sigmoid=True, internal_confidence=True
        )
        with self.assertRaises(ValueError):
            score_candidates(
                wrong_film_dim, film_cfg, valid_img, valid_txt, valid_conf
            )

        wrong_ggnn_hdim = GGNNNode(
            feat_dim=1024, h_dim=128, steps=3, use_sigmoid=True, internal_confidence=True
        )
        wrong_ggnn_steps = GGNNNode(
            feat_dim=1024, h_dim=256, steps=2, use_sigmoid=True, internal_confidence=True
        )
        wrong_ggnn_norm = GGNNNode(
            feat_dim=1024,
            h_dim=256,
            steps=3,
            use_sigmoid=True,
            internal_confidence=True,
            graph_normalization="mean",
        )
        for bad_ggnn in (wrong_ggnn_hdim, wrong_ggnn_steps, wrong_ggnn_norm):
            with self.assertRaises(ValueError):
                score_candidates(
                    bad_ggnn, ggnn_cfg, valid_img, valid_txt, valid_conf
                )


class CheckpointContractTests(unittest.TestCase):
    def setUp(self):
        self.legacy_cfg = load_config(REPO_ROOT / "configs" / "legacy_s1_film.json")
        self.expected_contract = _make_sample_contract(self.legacy_cfg)

    def test_real_legacy_checkpoint_rejected_by_default_and_gated_when_opted_in(self):
        self.assertTrue(REAL_FILM_CKPT.is_file(), f"Missing {REAL_FILM_CKPT}")
        model = build_head(self.legacy_cfg)
        before = copy.deepcopy(model.state_dict())

        # Default load must reject metadata-free raw state_dict without mutating weights.
        with self.assertRaises(ValueError):
            load_checkpoint(REAL_FILM_CKPT, model, self.expected_contract)
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, before[k]))

        # Opt-in with shape-compatible but semantically drifted contract must fail.
        for field, bad_val in (
            ("encoder_model", "MobileCLIP2-S0"),
            ("score_semantics", "logits_bce_with_logits"),
            ("internal_confidence", False),
        ):
            drifted = {**self.expected_contract, field: bad_val}
            with self.assertRaises(ValueError):
                load_checkpoint(
                    REAL_FILM_CKPT,
                    model,
                    self.expected_contract,
                    allow_legacy_raw=True,
                    legacy_declared_contract=drifted,
                )
            for k, v in model.state_dict().items():
                self.assertTrue(torch.equal(v, before[k]))

        # Matching declared contract loads cleanly.
        meta = load_checkpoint(
            REAL_FILM_CKPT,
            model,
            self.expected_contract,
            allow_legacy_raw=True,
            legacy_declared_contract=self.expected_contract,
        )
        self.assertTrue(meta["loaded_legacy_raw"])
        raw_sd = torch.load(REAL_FILM_CKPT, map_location="cpu", weights_only=True)
        for k, v in raw_sd.items():
            self.assertTrue(torch.equal(model.state_dict()[k], v))

    def test_structured_roundtrip_and_drift_rejection_without_mutation(self):
        torch.manual_seed(7)
        model_src = build_head(self.legacy_cfg)
        opt = torch.optim.Adam(model_src.parameters(), lr=1e-3)

        # Perform one optimizer step so optimizer state tensors are populated.
        img_feats = l2_normalize(torch.randn(3, 512))
        text_feat = l2_normalize(torch.randn(512))
        confs = torch.ones(3)
        loss = model_src(img_feats, text_feat, confs).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "film_structured.pt"
            save_checkpoint(
                ckpt_path,
                model_src,
                self.expected_contract,
                optimizer=opt,
                epoch=2,
                global_step=15,
            )

            # Matching contract loads cleanly (weights_only=True inside load_checkpoint).
            model_dst = build_head(self.legacy_cfg)
            meta = load_checkpoint(ckpt_path, model_dst, self.expected_contract)
            self.assertEqual(meta["format"], CHECKPOINT_FORMAT)
            self.assertFalse(meta["loaded_legacy_raw"])
            self.assertEqual(meta["epoch"], 2)
            self.assertEqual(meta["global_step"], 15)
            self.assertIn("optimizer_state_dict", meta)
            for k, v in model_src.state_dict().items():
                self.assertTrue(torch.equal(model_dst.state_dict()[k], v))

            # Shape-compatible contract drift must raise without mutating weights.
            model_guard = build_head(self.legacy_cfg)
            before = copy.deepcopy(model_guard.state_dict())
            for field, bad_val in (
                ("encoder_model", "MobileCLIP2-S0"),
                ("score_semantics", "logits_bce_with_logits"),
                ("internal_confidence", False),
                ("dataset_fingerprint", "c" * 64),
            ):
                drifted_expected = {**self.expected_contract, field: bad_val}
                with self.assertRaises(ValueError):
                    load_checkpoint(ckpt_path, model_guard, drifted_expected)
                for k, v in model_guard.state_dict().items():
                    self.assertTrue(torch.equal(v, before[k]))

    def test_migrate_legacy_state_dict_preserves_original_file_byte_for_byte(self):
        sha_before = sha256_file(REAL_FILM_CKPT)
        with tempfile.TemporaryDirectory() as tmpdir:
            dst = Path(tmpdir) / "film_final_migrated.pt"
            out = migrate_legacy_state_dict(
                REAL_FILM_CKPT,
                dst,
                self.expected_contract,
                extra={"note": "historical_reported_migration_test"},
            )
            self.assertEqual(out, dst)
            self.assertTrue(dst.is_file())
            self.assertEqual(sha256_file(REAL_FILM_CKPT), sha_before)

            # Migrated file loads via default allow_legacy_raw=False.
            model = build_head(self.legacy_cfg)
            meta = load_checkpoint(dst, model, self.expected_contract)
            self.assertFalse(meta["loaded_legacy_raw"])
            self.assertTrue(meta["migrated_from_legacy_raw"])
            self.assertEqual(meta["source_file_sha256"], sha_before)


class ValidationCLITests(unittest.TestCase):
    def test_validate_data_cli_writes_train_only_grouped_split_and_fails_on_lfs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ann_dir = root / "anns"
            ann_dir.mkdir()
            train_ids, test_ids = _write_synthetic_28_dataset(ann_dir)

            report_path = root / "validation_report.json"
            split_path = root / "grouped_split.json"

            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "taskbench.validate_data",
                    "--annotations",
                    str(ann_dir),
                    "--output",
                    str(report_path),
                    "--split-output",
                    str(split_path),
                    "--seed",
                    "42",
                    "--dev-fraction",
                    "0.2",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}")
            report = json.loads(report_path.read_text(encoding="utf-8"))
            split = json.loads(split_path.read_text(encoding="utf-8"))

            self.assertEqual(report["status"], "passed")
            self.assertEqual(split["dataset_fingerprint"], report["dataset_fingerprint"])
            self.assertEqual(
                split["split_fingerprint"],
                compute_split_fingerprint(
                    split["fit_image_ids"], split["dev_image_ids"]
                ),
            )
            self.assertEqual(
                split["train_only_policy"]["drawn_from"], "official_train_only"
            )
            self.assertTrue(split["train_only_policy"]["official_test_excluded"])
            self.assertTrue(split["train_only_policy"]["fit_dev_disjoint"])
            self.assertEqual(split["train_only_policy"]["test_overlap_count"], 0)

            fit_set = set(split["fit_image_ids"])
            dev_set = set(split["dev_image_ids"])
            self.assertFalse(fit_set & dev_set)
            self.assertFalse((fit_set | dev_set) & test_ids)
            self.assertEqual(fit_set | dev_set, train_ids)

            # Corrupt one file into a Git-LFS pointer and verify non-zero exit.
            bad_dir = root / "bad_anns"
            bad_dir.mkdir()
            (bad_dir / "task_1_train.json").write_text(
                "version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 10\n",
                encoding="utf-8",
            )
            bad_report = root / "bad_report.json"
            bad_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "taskbench.validate_data",
                    "--annotations",
                    str(bad_dir),
                    "--output",
                    str(bad_report),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad_proc.returncode, 0)
            failed = json.loads(bad_report.read_text(encoding="utf-8"))
            self.assertEqual(failed["status"], "failed")
            self.assertEqual(len(failed["errors"]), 28)

    def test_validate_records_degenerate_nonpreferred_box_and_fails_on_preferred_or_negative(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_synthetic_28_dataset(root)

            # Inject real cvpr2019 task_8_test.json pattern: string info + non-preferred h=0.0 box.
            t8_path = root / "task_8_test.json"
            t8 = json.loads(t8_path.read_text(encoding="utf-8"))
            t8["info"] = "COCO-Tasks Dataset."
            t8["annotations"].append(
                {
                    "id": 918,
                    "image_id": 10002,
                    "category_id": 0,
                    "COCO_category_id": 58,
                    "bbox": [296.65, 388.33, 1.03, 0.0],
                    "area": 0.0,
                    "iscrowd": 0,
                }
            )
            t8_path.write_text(json.dumps(t8), encoding="utf-8")

            report = validate(root)
            self.assertEqual(report["status"], "passed")
            t8_row = next(
                r for r in report["tasks"] if r["task"] == 8 and r["split"] == "test"
            )
            self.assertEqual(t8_row["degenerate_nonpreferred_boxes"], 1)
            self.assertEqual(t8_row["degenerate_nonpreferred_annotation_ids"], [918])

            # Negative dimension on non-preferred annotation must fail validation.
            t8_neg = copy.deepcopy(t8)
            t8_neg["annotations"][-1]["bbox"] = [296.65, 388.33, 1.03, -1.0]
            t8_path.write_text(json.dumps(t8_neg), encoding="utf-8")
            neg_report = validate(root)
            self.assertEqual(neg_report["status"], "failed")
            self.assertTrue(any("task_8_test.json" in e for e in neg_report["errors"]))

            # Zero-height on preferred (category_id == 1) annotation must fail validation.
            t8_pref = copy.deepcopy(t8)
            t8_pref["annotations"][-1]["category_id"] = 1
            t8_path.write_text(json.dumps(t8_pref), encoding="utf-8")
            pref_report = validate(root)
            self.assertEqual(pref_report["status"], "failed")
            self.assertTrue(
                any("task_8_test.json" in e for e in pref_report["errors"])
            )


class EvaluationContractTests(unittest.TestCase):
    def setUp(self):
        _FakeCOCO.load_res_calls.clear()

    def test_build_gt_coco_retains_all_images_and_preserves_iscrowd_and_area(self):
        raw = {
            "images": [
                {"id": 10, "file_name": "pos.jpg"},
                {"id": 20, "file_name": "neg_only.jpg"},
                {"id": 30, "file_name": "ann_free.jpg"},
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 10,
                    "category_id": 1,
                    "bbox": [0, 0, 10, 10],
                    "area": 95.5,
                    "iscrowd": 0,
                },
                {
                    "id": 2,
                    "image_id": 10,
                    "category_id": 1,
                    "bbox": [20, 20, 5, 4],
                    "area": 20.0,
                    "iscrowd": 1,
                },
                {
                    "id": 3,
                    "image_id": 20,
                    "category_id": 0,
                    "bbox": [1, 1, 5, 5],
                    "area": 25.0,
                    "iscrowd": 0,
                },
            ],
        }
        gt = build_gt_coco(raw)
        self.assertEqual([im["id"] for im in gt["images"]], [10, 20, 30])
        self.assertEqual(len(gt["annotations"]), 2)
        self.assertEqual(gt["annotations"][0]["iscrowd"], 0)
        self.assertEqual(gt["annotations"][0]["area"], 95.5)
        self.assertEqual(gt["annotations"][1]["iscrowd"], 1)
        self.assertEqual(gt["annotations"][1]["area"], 20.0)

    def test_build_gt_coco_handles_cvpr2019_string_info_and_nonpreferred_zero_height_box(
        self,
    ):
        raw = {
            "info": "COCO-Tasks Dataset.",
            "images": [
                {"id": 200365, "file_name": "COCO_val2014_000000200365.jpg"},
                {"id": 200366, "file_name": "COCO_val2014_000000200366.jpg"},
            ],
            "annotations": [
                {
                    "id": 918,
                    "image_id": 200365,
                    "category_id": 0,
                    "COCO_category_id": 58,
                    "bbox": [296.65, 388.33, 1.03, 0.0],
                    "area": 0.0,
                    "iscrowd": 0,
                },
                {
                    "id": 919,
                    "image_id": 200366,
                    "category_id": 1,
                    "COCO_category_id": 1,
                    "bbox": [10.0, 20.0, 30.0, 40.0],
                    "area": 1200.0,
                    "iscrowd": 0,
                },
            ],
        }
        gt = build_gt_coco(raw)
        self.assertEqual(gt["info"], {"description": "COCO-Tasks Dataset."})
        self.assertEqual([im["id"] for im in gt["images"]], [200365, 200366])
        self.assertEqual(len(gt["annotations"]), 1)
        self.assertEqual(gt["annotations"][0]["id"], 919)

        # Zero-height on preferred (category_id == 1) annotation must raise ValueError.
        raw_bad_pref = copy.deepcopy(raw)
        raw_bad_pref["annotations"][0]["category_id"] = 1
        with self.assertRaises(ValueError):
            build_gt_coco(raw_bad_pref)

        # Negative height on non-preferred annotation must also raise ValueError.
        raw_neg_nonpref = copy.deepcopy(raw)
        raw_neg_nonpref["annotations"][0]["bbox"] = [296.65, 388.33, 1.03, -0.5]
        with self.assertRaises(ValueError):
            build_gt_coco(raw_neg_nonpref)

    def test_validate_prediction_coverage_rejects_incomplete_duplicate_or_failed(self):
        ok = validate_prediction_coverage([1, 2, 3], [3, 1, 2], task_id=1)
        self.assertTrue(ok["complete"])

        with self.assertRaises(ValueError):
            validate_prediction_coverage([1, 2, 3], [1, 2], task_id=1)
        with self.assertRaises(ValueError):
            validate_prediction_coverage([1, 2], [1, 2, 99], task_id=1)
        with self.assertRaises(ValueError):
            validate_prediction_coverage([1, 2], [1, 1, 2], task_id=1)
        with self.assertRaises(ValueError):
            validate_prediction_coverage(
                [1, 2], [1, 2], task_id=1, failed_images=[2]
            )

    def test_evaluate_task_coco_empty_predictions_and_exception_propagation(self):
        gt = build_gt_coco(
            {
                "images": [{"id": 1, "file_name": "a.jpg"}],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [0, 0, 10, 10],
                        "area": 100.0,
                        "iscrowd": 0,
                    }
                ],
            }
        )
        # Valid empty predictions must use create_empty_coco_dt and NEVER call loadRes([]).
        res_empty = evaluate_task_coco(
            gt, [], coco_cls=_FakeCOCO, cocoeval_cls=_FakeCOCOeval
        )
        self.assertTrue(res_empty["empty_predictions"])
        self.assertEqual(res_empty["ap50"], 0.0)
        self.assertEqual(res_empty["num_detections"], 0)
        self.assertEqual(_FakeCOCO.load_res_calls, [])

        # Direct create_empty_coco_dt check.
        coco_gt = _FakeCOCO()
        coco_gt.dataset = gt
        coco_gt.createIndex()
        empty_dt = create_empty_coco_dt(coco_gt, coco_cls=_FakeCOCO)
        self.assertTrue(empty_dt.indexed)
        self.assertEqual(empty_dt.dataset["annotations"], [])

        # Real evaluator exceptions must propagate (never silently turned into 0.0).
        with self.assertRaises(RuntimeError):
            evaluate_task_coco(
                gt,
                [
                    {
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [0, 0, 10, 10],
                        "score": 0.9,
                    }
                ],
                coco_cls=_FakeCOCO,
                cocoeval_cls=_FailingCOCOeval,
            )

    def test_evaluate_all_tasks_requires_14_tasks_and_combines_metrics(self):
        def _payload(with_detection: bool):
            raw = {
                "images": [
                    {"id": 1, "file_name": "p.jpg"},
                    {"id": 2, "file_name": "n.jpg"},
                ],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [0, 0, 10, 10],
                        "area": 100.0,
                        "iscrowd": 0,
                    }
                ],
            }
            dets = (
                [
                    {
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [0, 0, 10, 10],
                        "score": 0.9,
                    }
                ]
                if with_detection
                else []
            )
            return {
                "raw_task_data": raw,
                "detections": dets,
                "processed_image_ids": [1, 2],
            }

        # Missing 14th task must fail.
        incomplete = {t: _payload(True) for t in range(1, 14)}
        with self.assertRaises(ValueError):
            evaluate_all_tasks(
                incomplete, coco_cls=_FakeCOCO, cocoeval_cls=_FakeCOCOeval
            )

        # Complete 14 tasks (task 14 has valid empty predictions -> 0.0; tasks 1..13 -> 0.75).
        complete = {t: _payload(t != 14) for t in range(1, 15)}
        out = evaluate_all_tasks(
            complete, coco_cls=_FakeCOCO, cocoeval_cls=_FakeCOCOeval
        )
        self.assertAlmostEqual(out["macro_ap50"], (13 * 0.75 + 0.0) / 14.0)
        self.assertAlmostEqual(out["macro_ap_coco"], (13 * 0.42 + 0.0) / 14.0)
        self.assertEqual(out["coverage"]["tasks_evaluated"], 14)
        self.assertTrue(out["coverage"]["all_complete"])
        self.assertEqual(out["pooled_selection"]["positive_pairs"], 14)
        self.assertEqual(out["pooled_selection"]["hits"], 13)
        self.assertTrue(out["per_task"][14]["coco"]["empty_predictions"])


class ManifestAndPreflightNotebookTests(unittest.TestCase):
    def test_build_and_write_run_manifest_records_provenance_and_artifacts(self):
        cfg = load_config(REPO_ROOT / "configs" / "legacy_s1_film.json")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            present_file = tmp / "sample.txt"
            present_file.write_text("repro-check\n", encoding="utf-8")
            missing_file = tmp / "does_not_exist.bin"
            out_path = tmp / "run_manifest.json"

            manifest = build_run_manifest(
                stage="unit_test",
                config=cfg,
                seed=42,
                dataset_fingerprint="d" * 64,
                split_fingerprint="s" * 64,
                artifacts={"present": present_file, "missing": missing_file},
                repo_root=REPO_ROOT,
            )
            written = write_run_manifest(out_path, manifest)
            self.assertEqual(written, out_path)
            loaded = json.loads(out_path.read_text(encoding="utf-8"))

            self.assertEqual(loaded["stage"], "unit_test")
            self.assertEqual(loaded["seed"], 42)
            self.assertEqual(loaded["config"]["name"], "legacy_s1_film")
            self.assertEqual(loaded["dataset_fingerprint"], "d" * 64)
            self.assertEqual(loaded["split_fingerprint"], "s" * 64)

            self.assertTrue(loaded["git"]["available"])
            self.assertTrue(loaded["git"]["commit_sha"])
            self.assertTrue(loaded["git"]["branch"])
            self.assertIn("packages", loaded["environment"])
            self.assertIn("hardware", loaded["environment"])

            art_present = loaded["artifacts"]["present"]
            self.assertTrue(art_present["exists"])
            self.assertEqual(art_present["sha256"], sha256_file(present_file))
            self.assertEqual(art_present["size_bytes"], present_file.stat().st_size)

            art_missing = loaded["artifacts"]["missing"]
            self.assertFalse(art_missing["exists"])
            self.assertIsNone(art_missing["sha256"])
            self.assertIsNone(art_missing["size_bytes"])

    def test_kaggle_preflight_notebook_is_clean_valid_and_free_of_hardcoded_slugs(
        self,
    ):
        self.assertTrue(PREFLIGHT_NOTEBOOK.is_file())
        raw_text = PREFLIGHT_NOTEBOOK.read_text(encoding="utf-8")
        nb = json.loads(raw_text)

        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(len(nb.get("cells", [])), 1)

        code_sources = []
        for idx, cell in enumerate(nb["cells"]):
            src = "".join(cell.get("source", []))
            if cell.get("cell_type") == "code":
                self.assertEqual(
                    cell.get("outputs", []),
                    [],
                    msg=f"Code cell {idx} has saved outputs",
                )
                self.assertIsNone(
                    cell.get("execution_count"),
                    msg=f"Code cell {idx} has non-null execution_count",
                )
                ast.parse(src)
                code_sources.append(src)

        combined = "\n".join(code_sources)
        self.assertIn("taskbench.validate_data", combined)
        self.assertIn("configs/cvpr2019_lfs_manifest.json", combined)

        for forbidden in (
            "yashfinulhoque",
            "sasithinduwara",
            "dpheshanranasinghe",
            "ghp_",
            "github_pat_",
        ):
            self.assertNotIn(
                forbidden,
                raw_text.lower(),
                msg=f"Notebook must not contain hardcoded slug/token: {forbidden}",
            )


if __name__ == "__main__":
    unittest.main()
