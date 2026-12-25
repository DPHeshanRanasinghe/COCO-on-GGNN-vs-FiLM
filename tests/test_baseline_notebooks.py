import ast
import json
import re
import tempfile
import unittest
import zipfile
from pathlib import Path

from taskbench.baseline_train import (
    DEFAULT_BASELINE_CONFIGS,
    build_arg_parser as build_baseline_train_parser,
)
from taskbench.bundle import build_portable_bundle
from taskbench.feature_cache import (
    DEFAULT_PINNED_ULTRALYTICS_VERSION,
    VERIFIED_DEV_IMAGE_COUNT,
    VERIFIED_FIT_IMAGE_COUNT,
    VERIFIED_YOLOV8N_WEIGHTS_SHA256,
    build_cli_parser as build_feature_cache_parser,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
NB03_PATH = REPO_ROOT / "notebooks" / "03_kaggle_build_dev_and_gt_caches.ipynb"
NB04_PATH = REPO_ROOT / "notebooks" / "04_kaggle_train_3epoch_baselines.ipynb"
DECISION_LOG_PATH = REPO_ROOT / "docs" / "DECISION_LOG.md"
STAGE2_EVIDENCE_PATH = (
    REPO_ROOT / "manifests" / "stage2_smoke_93dafbe" / "STAGE2_SMOKE_EVIDENCE.json"
)

FORBIDDEN_STRINGS = (
    "yashfinulhoque",
    "sasithinduwara",
    "dpheshanranasinghe",
    "ghp_",
    "github_pat_",
)


def _reject_non_finite(token: str):
    raise ValueError(f"Non-finite JSON constant: {token}")


def _load_and_validate_notebook(nb_path: Path):
    raw_text = nb_path.read_text(encoding="utf-8")
    nb = json.loads(raw_text, parse_constant=_reject_non_finite)
    if nb.get("nbformat") != 4:
        raise AssertionError(f"{nb_path.name} nbformat != 4: {nb.get('nbformat')!r}")

    code_cells = []
    for idx, cell in enumerate(nb["cells"]):
        src = "".join(cell.get("source", []))
        if cell.get("cell_type") == "code":
            if cell.get("outputs", []) != []:
                raise AssertionError(f"{nb_path.name} cell {idx} has saved outputs")
            if cell.get("execution_count") is not None:
                raise AssertionError(
                    f"{nb_path.name} cell {idx} has non-null execution_count"
                )
            ast.parse(src)
            code_cells.append(src)
    return raw_text, nb, "\n".join(code_cells)


def _subparser_option_strings(parser, subcommand: str) -> set[str]:
    for action in parser._actions:
        if getattr(action, "choices", None) and isinstance(action.choices, dict):
            if subcommand in action.choices:
                sub = action.choices[subcommand]
                opts = set()
                for sub_act in sub._actions:
                    opts.update(sub_act.option_strings)
                return opts
    raise AssertionError(f"Subcommand {subcommand!r} not found in parser")


def _extract_flags_for_list_var(combined_code: str, var_name: str) -> set[str]:
    """Extract string literal CLI flags ('--...') assigned/appended to a command list."""
    tree = ast.parse(combined_code)
    flags: set[str] = set()

    def _collect_str_flags(node):
        for child in ast.walk(node):
            if (
                isinstance(child, ast.Constant)
                and isinstance(child.value, str)
                and child.value.startswith("--")
            ):
                flags.add(child.value)

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == var_name:
                    _collect_str_flags(node.value)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                isinstance(node.func.value, ast.Name)
                and node.func.value.id == var_name
                and node.func.attr in {"append", "extend"}
            ):
                for arg in node.args:
                    _collect_str_flags(arg)
    return flags


class BaselineNotebooksTests(unittest.TestCase):
    def _assert_common_hardened_kaggle_rules(self, nb_path: Path):
        self.assertTrue(nb_path.is_file(), msg=f"Missing notebook: {nb_path}")
        raw_text, nb, combined_code = _load_and_validate_notebook(nb_path)
        self.assertGreaterEqual(len(nb["cells"]), 6)

        stage2_ev = json.loads(
            STAGE2_EVIDENCE_PATH.read_text(encoding="utf-8"),
            parse_constant=_reject_non_finite,
        )
        pinned_weights_sha = stage2_ev["detector_cache"]["detector"]["weights_sha256"]
        self.assertEqual(pinned_weights_sha, VERIFIED_YOLOV8N_WEIGHTS_SHA256)

        for required in (
            "KAGGLE_INPUT_ROOT",
            "MAX_SCAN_DEPTH",
            "grouped_split_seed42.json",
            "torch_constraints.txt",
            "--constraint",
            "INSTALL_MISSING_DEPS = True",
            f'PINNED_ULTRALYTICS_VERSION = "{DEFAULT_PINNED_ULTRALYTICS_VERSION}"',
            'importlib.metadata.version("ultralytics")',
            f'DETECTOR_WEIGHTS_SHA256 = "{VERIFIED_YOLOV8N_WEIGHTS_SHA256}"',
            "cwd=str(RUNTIME_DIR)",
            '"PYTHONPATH"',
            '"PYTHONDONTWRITEBYTECODE": "1"',
            '"PYTHONUNBUFFERED": "1"',
            '"YOLO_CONFIG_DIR"',
            '"ULTRALYTICS_CONFIG_DIR"',
            '"HF_HOME"',
            '"TORCH_HOME"',
            '"MPLCONFIGDIR"',
            "DETECTOR_WEIGHTS_DIR",
            "verify_code",
            "ultralytics_attr",
            "ultralytics_dist",
            "subprocess.Popen",
            "parse_constant",
            "ABSTAIN_BELOW = None",
            "official_test_evaluated",
        ):
            self.assertIn(
                required,
                combined_code,
                msg=f"{nb_path.name} missing hardened Kaggle invariant: {required!r}",
            )

        # Must NEVER execute subprocess with cwd inside read-only REPO_PATH.
        self.assertNotIn("cwd=str(REPO_PATH)", combined_code)

        # Official test paths must NEVER appear in executable code cells.
        self.assertNotIn("COCO_VAL_IMAGES_DIR", combined_code)
        self.assertNotIn("task_1_test.json", combined_code)

        # Zero hardcoded personal slugs or tokens anywhere in notebook JSON.
        raw_lower = raw_text.lower()
        for forbidden in FORBIDDEN_STRINGS:
            self.assertNotIn(
                forbidden,
                raw_lower,
                msg=f"{nb_path.name} contains forbidden string {forbidden!r}",
            )

        return raw_text, nb, combined_code

    def test_notebook_03_cache_builder_hygiene_and_cli_alignment(self):
        _, _, combined_code = self._assert_common_hardened_kaggle_rules(NB03_PATH)

        for required in (
            "/kaggle/working/baseline_caches",
            "/kaggle/working/baseline_caches_runtime",
            "taskbench.feature_cache",
            '"build-all"',
            '"verify-parity"',
            f"EXPECTED_FIT_COUNT = {VERIFIED_FIT_IMAGE_COUNT}",
            f"EXPECTED_DEV_COUNT = {VERIFIED_DEV_IMAGE_COUNT}",
            "cache_build_summary.json",
            "parity_fit_gt.json",
            "parity_dev_gt.json",
            "parity_dev_detector.json",
            "fit_gt_features",
            "dev_gt_features",
            "dev_yolo_candidates",
            "dev_detector_features",
            "cache_build_subprocess.log",
            "baseline_caches_summary.zip",
            "official_test_excluded",
            "storage_usage",
        ):
            self.assertIn(required, combined_code)

        # Verify every CLI flag emitted by Notebook 03 matches taskbench.feature_cache CLI parser.
        fc_parser = build_feature_cache_parser()
        build_all_opts = _subparser_option_strings(fc_parser, "build-all")
        verify_parity_opts = _subparser_option_strings(fc_parser, "verify-parity")

        nb_build_all_flags = _extract_flags_for_list_var(combined_code, "cache_cmd")
        nb_verify_parity_flags = _extract_flags_for_list_var(combined_code, "p_cmd")

        self.assertGreaterEqual(len(nb_build_all_flags), 15)
        self.assertGreaterEqual(len(nb_verify_parity_flags), 8)
        self.assertEqual(
            nb_build_all_flags - build_all_opts,
            set(),
            msg=f"Notebook 03 uses unknown build-all CLI flags: {nb_build_all_flags - build_all_opts}",
        )
        self.assertEqual(
            nb_verify_parity_flags - verify_parity_opts,
            set(),
            msg=f"Notebook 03 uses unknown verify-parity CLI flags: {nb_verify_parity_flags - verify_parity_opts}",
        )

    def test_notebook_04_baseline_training_hygiene_and_cli_alignment(self):
        _, _, combined_code = self._assert_common_hardened_kaggle_rules(NB04_PATH)

        for cfg_rel in DEFAULT_BASELINE_CONFIGS:
            self.assertIn(cfg_rel, combined_code)

        for required in (
            "/kaggle/working/baseline_3epoch",
            "/kaggle/working/baseline_3epoch_results.zip",
            "RUN_CONFIGS",
            "taskbench.baseline_train",
            '"train-suite"',
            '"compare"',
            "baseline_suite_manifest.json",
            "baseline_run_manifest.json",
            "baseline_comparison.json",
            "dev_eval_best.json",
            "oracle_dev_eval.json",
            "epoch_history.json",
            "baseline_train_subprocess.log",
            "changes_training_population",
            "architecture_only_attribution_valid",
            "preferred_proposal_image_recall",
            "oracle_preferred_instance_recall",
            "conditional_selection_accuracy",
            "negative_false_selection_rate",
            "threshold_tuning_performed",
            "historical_checkpoints_excluded",
            "parity_fit_gt.json",
            "parity_dev_detector.json",
            "storage_usage",
        ):
            self.assertIn(required, combined_code)

        # Verify every CLI flag emitted by Notebook 04 matches taskbench.baseline_train CLI parser.
        bt_parser = build_baseline_train_parser()
        suite_opts = _subparser_option_strings(bt_parser, "train-suite")
        compare_opts = _subparser_option_strings(bt_parser, "compare")

        nb_suite_flags = _extract_flags_for_list_var(combined_code, "train_cmd")
        nb_compare_flags = _extract_flags_for_list_var(combined_code, "compare_cmd")

        self.assertGreaterEqual(len(nb_suite_flags), 9)
        self.assertGreaterEqual(len(nb_compare_flags), 3)
        self.assertEqual(
            nb_suite_flags - suite_opts,
            set(),
            msg=f"Notebook 04 uses unknown train-suite CLI flags: {nb_suite_flags - suite_opts}",
        )
        self.assertEqual(
            nb_compare_flags - compare_opts,
            set(),
            msg=f"Notebook 04 uses unknown compare CLI flags: {nb_compare_flags - compare_opts}",
        )

    def test_portable_bundle_includes_baseline_pipeline_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            zp = Path(tmpdir) / "baseline_bundle.zip"
            res = build_portable_bundle(REPO_ROOT, zp)
            with zipfile.ZipFile(zp, "r") as zf:
                self.assertIsNone(zf.testzip())
                names = set(zf.namelist())
            for req in (
                "BUNDLE_PROVENANCE.json",
                "taskbench/feature_cache.py",
                "taskbench/baseline_train.py",
                "notebooks/03_kaggle_build_dev_and_gt_caches.ipynb",
                "notebooks/04_kaggle_train_3epoch_baselines.ipynb",
                "tests/test_feature_cache.py",
                "tests/test_baseline_train.py",
                "tests/test_baseline_notebooks.py",
                "docs/DECISION_LOG.md",
                "manifests/preflight_150a540/grouped_split_seed42.json",
                "manifests/stage2_smoke_93dafbe/STAGE2_SMOKE_EVIDENCE.json",
            ):
                self.assertIn(req, names, msg=f"Portable bundle missing {req}")
            self.assertFalse(any(n.endswith(".pt") for n in names))
            self.assertEqual(res["provenance"]["schema_version"], "1.0")

    def test_decision_log_contains_d16(self):
        text = DECISION_LOG_PATH.read_text(encoding="utf-8")
        self.assertIsNotNone(re.search(r"^## D16\.", text, flags=re.MULTILINE))
        for token in (
            "taskbench/feature_cache.py",
            "taskbench/baseline_train.py",
            "03_kaggle_build_dev_and_gt_caches.ipynb",
            "04_kaggle_train_3epoch_baselines.ipynb",
            "changes_training_population",
            "f59b3d83",
        ):
            self.assertIn(token, text)


if __name__ == "__main__":
    unittest.main()
