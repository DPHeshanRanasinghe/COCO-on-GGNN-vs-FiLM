import ast
import hashlib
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
    DEFAULT_STORAGE_DTYPE,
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
            cell_id = cell.get("id", f"cell_{idx}")
            ast.parse(src)
            # Full bytecode compilation catches scope/symtable errors (e.g. module-level nonlocal)
            # that ast.parse() alone does not reject.
            compile(src, f"{nb_path.name}:{cell_id}", "exec")
            code_cells.append(src)
    return raw_text, nb, "\n".join(code_cells)


def _get_code_cell_source(nb_path: Path, cell_id: str) -> str:
    nb = json.loads(nb_path.read_text(encoding="utf-8"), parse_constant=_reject_non_finite)
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code" and cell.get("id") == cell_id:
            return "".join(cell.get("source", []))
    raise AssertionError(f"Code cell {cell_id!r} not found in {nb_path.name}")


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int, str]]:
    snap: dict[str, tuple[int, int, str]] = {}
    for fp in sorted(root.rglob("*")):
        if fp.is_file():
            st = fp.stat()
            snap[fp.relative_to(root).as_posix()] = (
                int(st.st_size),
                int(st.st_mtime_ns),
                hashlib.sha256(fp.read_bytes()).hexdigest(),
            )
    return snap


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
        raw_text, nb, combined_code = self._assert_common_hardened_kaggle_rules(NB03_PATH)
        markdown_text = "\n".join(
            "".join(c.get("source", []))
            for c in nb["cells"]
            if c.get("cell_type") == "markdown"
        )
        full_text = markdown_text + "\n" + combined_code

        # Item 2: first baseline MUST default to float32; float16 is an explicitly labeled
        # optional precision experiment with separate bindings and NOT numerically identical.
        self.assertEqual(DEFAULT_STORAGE_DTYPE, "float32")
        self.assertIn(
            'STORAGE_DTYPE = os.environ.get("CACHE_STORAGE_DTYPE", "float32").strip()',
            combined_code,
        )
        self.assertNotIn(
            'os.environ.get("CACHE_STORAGE_DTYPE", "float16")',
            combined_code,
        )
        for precision_token in (
            "optional precision experiment",
            "cache_binding_fingerprint",
            "numerically identical to float32",
        ):
            self.assertIn(precision_token, full_text.lower())

        # Item 4: cross-session Kaggle cache movement (export -> attach -> writable restore)
        # and explicit warning that RESUME=True alone does not restore /kaggle/working.
        for cross_session_token in (
            "PRIOR_CACHE_INPUT_DIR",
            "PRIOR_CACHE_INPUT_PATH",
            "shutil.copy2",
            "RESTORABLE_CACHE_SUBDIRS",
        ):
            self.assertIn(cross_session_token, combined_code)
        for doc_token in (
            "resume=true alone does not restore",
            "save version",
            "create/update dataset",
            "prior_cache_input_dir",
            "/kaggle/working/baseline_caches",
            "/kaggle/input",
        ):
            self.assertIn(doc_token, full_text.lower())

        # Item 1: mandatory underlying parity report verification & manifest freshness anchors.
        for parity_token in (
            "parity_fit_gt.json",
            "parity_dev_gt.json",
            "parity_dev_detector.json",
            "feature_cache_manifest_sha256",
            "candidate_cache_manifest_sha256",
            "sampled_images",
            "Mandatory underlying parity report missing",
        ):
            self.assertIn(parity_token, combined_code)

        for required in (
            "/kaggle/working/baseline_caches",
            "/kaggle/working/baseline_caches_runtime",
            "taskbench.feature_cache",
            '"build-all"',
            '"verify-parity"',
            f"EXPECTED_FIT_COUNT = {VERIFIED_FIT_IMAGE_COUNT}",
            f"EXPECTED_DEV_COUNT = {VERIFIED_DEV_IMAGE_COUNT}",
            "cache_build_summary.json",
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
        _, nb, combined_code = self._assert_common_hardened_kaggle_rules(NB04_PATH)
        markdown_text = "\n".join(
            "".join(c.get("source", []))
            for c in nb["cells"]
            if c.get("cell_type") == "markdown"
        )
        full_text = markdown_text + "\n" + combined_code

        for cfg_rel in DEFAULT_BASELINE_CONFIGS:
            self.assertIn(cfg_rel, combined_code)

        # Item 1: mandatory underlying parity report enforcement & explicit --parity-report passing.
        for parity_token in (
            "parity_fit_gt.json",
            "parity_dev_detector.json",
            "parity_dev_gt.json",
            "feature_cache_manifest_sha256",
            "candidate_cache_manifest_sha256",
            "REQUIRED_PARITY_REPORT_PATHS",
            '"--parity-report"',
            "cache_build_summary.json alone",
            "parity_verification",
        ):
            self.assertIn(parity_token, combined_code)

        # Item 2: float32 default & float16 optional experiment wording.
        for precision_token in (
            "optional precision experiment",
            "numerically identical to float32",
            "float32",
            "float16",
        ):
            self.assertIn(precision_token, full_text.lower())

        # Item 3: max-IoU oracle COCO AP is a diagnostic reference (never a proven AP upper bound),
        # while preferred_proposal_image_recall / oracle top1_success_positive provides selection ceiling.
        full_lower = full_text.lower()
        self.assertIn("diagnostic reference", full_lower)
        self.assertIn("selection ceiling", full_lower)
        self.assertIn("conditional_selection_accuracy == 1.0", full_lower)
        self.assertIn("is_proven_mathematical_ap_upper_bound", combined_code)
        self.assertIn("oracle_ap_interpretation", combined_code)
        self.assertIn("selection_ceiling", combined_code)
        self.assertNotIn("[ORACLE CEILING", combined_code)
        self.assertNotIn("is a proven ap upper bound", full_lower)
        self.assertNotIn("proven upper bound on ap", full_lower)

        # Item 4: cross-session Kaggle workflow (read-only CACHE_ROOT + writable PRIOR_TRAIN_OUTPUT_DIR).
        for cross_session_token in (
            "PRIOR_TRAIN_OUTPUT_DIR",
            "PRIOR_TRAIN_OUTPUT_PATH",
            "shutil.copy2",
        ):
            self.assertIn(cross_session_token, combined_code)
        self.assertIn("resume=true alone does not restore", full_lower)
        self.assertIn("cache_root", full_lower)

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
            "storage_usage",
        ):
            self.assertIn(required, combined_code)

        # Verify every CLI flag emitted by Notebook 04 matches taskbench.baseline_train CLI parser.
        bt_parser = build_baseline_train_parser()
        suite_opts = _subparser_option_strings(bt_parser, "train-suite")
        compare_opts = _subparser_option_strings(bt_parser, "compare")

        nb_suite_flags = _extract_flags_for_list_var(combined_code, "train_cmd")
        nb_compare_flags = _extract_flags_for_list_var(combined_code, "compare_cmd")

        self.assertIn("--parity-report", nb_suite_flags)
        self.assertGreaterEqual(len(nb_suite_flags), 10)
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

    def test_notebook_03_restore_prior_cache_cell_executes_all_three_scenarios(self):
        cell_id = "stage3a-03b-restore-prior-cache"
        src = _get_code_cell_source(NB03_PATH, cell_id)
        self.assertNotIn("nonlocal ", src)
        compiled = compile(src, f"{NB03_PATH.name}:{cell_id}", "exec")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            prior_dir = tmp_root / "prior_cache_dataset"
            output_dir = tmp_root / "working_baseline_caches"
            output_dir.mkdir(parents=True, exist_ok=True)

            # (a) First session (no prior cache): PRIOR_CACHE_INPUT_DIR = ""
            ns_first = {
                "__name__": "__main__",
                "PRIOR_CACHE_INPUT_DIR": "",
                "PRIOR_CACHE_INPUT_PATH": None,
                "OUTPUT_PATH": output_dir.resolve(),
            }
            exec(compiled, ns_first)
            self.assertEqual(ns_first["restored_files"], 0)
            self.assertEqual(ns_first["skipped_identical"], 0)
            self.assertEqual(ns_first["restored_bytes"], 0)
            self.assertEqual(list(output_dir.rglob("*")), [])

            # (b) Restore from a populated prior cache directory
            expected_payloads = {
                "fit_gt_features/shards/shard_0000.pt": b"fake-fit-shard-bytes-0000",
                "fit_gt_features/cache_manifest.json": b'{"cache_kind":"gt_crop_features_fit"}\n',
                "fit_gt_features/shard_progress.json": b'{"completed_shards":{"0":{}}}\n',
                "dev_yolo_candidates/cache_manifest.json": b'{"cache_kind":"dev_yolo_candidates"}\n',
                "dev_detector_features/shards/shard_0000.pt": b"fake-det-shard-bytes-0000",
                "parity_fit_gt.json": b'{"passed":true,"sampled_images":16}\n',
                "cache_build_summary.json": b'{"all_parity_passed":true}\n',
            }
            for rel, content in expected_payloads.items():
                fp = prior_dir / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_bytes(content)
            # Non-restorable top-level file must NOT be copied.
            (prior_dir / "unrelated_notes.txt").write_bytes(b"do-not-copy")

            src_before = _snapshot_tree(prior_dir)
            expected_total_bytes = sum(len(v) for v in expected_payloads.values())

            ns_restore = {
                "__name__": "__main__",
                "PRIOR_CACHE_INPUT_DIR": str(prior_dir),
                "PRIOR_CACHE_INPUT_PATH": prior_dir.resolve(),
                "OUTPUT_PATH": output_dir.resolve(),
            }
            exec(compiled, ns_restore)
            self.assertEqual(ns_restore["restored_files"], len(expected_payloads))
            self.assertEqual(ns_restore["skipped_identical"], 0)
            self.assertEqual(ns_restore["restored_bytes"], expected_total_bytes)

            for rel, content in expected_payloads.items():
                dst_fp = output_dir / rel
                self.assertTrue(dst_fp.is_file(), msg=f"Missing restored file {rel}")
                self.assertEqual(dst_fp.read_bytes(), content)
            self.assertFalse((output_dir / "unrelated_notes.txt").exists())
            self.assertEqual(_snapshot_tree(prior_dir), src_before)

            # (c) Repeat restore (idempotency): identical files skipped, destination & source unchanged
            dst_before_repeat = _snapshot_tree(output_dir)
            ns_repeat = {
                "__name__": "__main__",
                "PRIOR_CACHE_INPUT_DIR": str(prior_dir),
                "PRIOR_CACHE_INPUT_PATH": prior_dir.resolve(),
                "OUTPUT_PATH": output_dir.resolve(),
            }
            exec(compiled, ns_repeat)
            self.assertEqual(ns_repeat["restored_files"], 0)
            self.assertEqual(ns_repeat["skipped_identical"], len(expected_payloads))
            self.assertEqual(ns_repeat["restored_bytes"], 0)
            self.assertEqual(_snapshot_tree(output_dir), dst_before_repeat)
            self.assertEqual(_snapshot_tree(prior_dir), src_before)

    def test_notebook_04_restore_prior_training_cell_executes_all_three_scenarios(self):
        cell_id = "stage3b-04b-restore-prior-training"
        src = _get_code_cell_source(NB04_PATH, cell_id)
        self.assertNotIn("nonlocal ", src)
        compiled = compile(src, f"{NB04_PATH.name}:{cell_id}", "exec")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            prior_dir = tmp_root / "prior_train_dataset"
            output_dir = tmp_root / "working_baseline_3epoch"
            output_dir.mkdir(parents=True, exist_ok=True)

            # (a) First session (no prior training outputs): PRIOR_TRAIN_OUTPUT_DIR = ""
            ns_first = {
                "__name__": "__main__",
                "PRIOR_TRAIN_OUTPUT_DIR": "",
                "PRIOR_TRAIN_OUTPUT_PATH": None,
                "OUTPUT_PATH": output_dir.resolve(),
            }
            exec(compiled, ns_first)
            self.assertEqual(ns_first["restored_files"], 0)
            self.assertEqual(ns_first["skipped_identical"], 0)
            self.assertEqual(ns_first["restored_bytes"], 0)
            self.assertEqual(list(output_dir.rglob("*")), [])

            # (b) Restore from a populated prior training output directory
            expected_payloads = {
                "legacy_s1_film/checkpoints/epoch_01.pt": b"fake-ckpt-epoch-1",
                "legacy_s1_film/baseline_run_manifest.json": b'{"config_name":"legacy_s1_film"}\n',
                "baseline_suite_manifest.json": b'{"configs_run":["legacy_s1_film"]}\n',
            }
            for rel, content in expected_payloads.items():
                fp = prior_dir / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_bytes(content)
            # Runtime caches and zip archives must be skipped during restore.
            (prior_dir / "runtime" / "hf_cache").mkdir(parents=True, exist_ok=True)
            (prior_dir / "runtime" / "hf_cache" / "blob.bin").write_bytes(b"scratch-cache")
            (prior_dir / "baseline_3epoch_results.zip").write_bytes(b"PK-fake-zip")

            src_before = _snapshot_tree(prior_dir)
            expected_total_bytes = sum(len(v) for v in expected_payloads.values())

            ns_restore = {
                "__name__": "__main__",
                "PRIOR_TRAIN_OUTPUT_DIR": str(prior_dir),
                "PRIOR_TRAIN_OUTPUT_PATH": prior_dir.resolve(),
                "OUTPUT_PATH": output_dir.resolve(),
            }
            exec(compiled, ns_restore)
            self.assertEqual(ns_restore["restored_files"], len(expected_payloads))
            self.assertEqual(ns_restore["skipped_identical"], 0)
            self.assertEqual(ns_restore["restored_bytes"], expected_total_bytes)

            for rel, content in expected_payloads.items():
                dst_fp = output_dir / rel
                self.assertTrue(dst_fp.is_file(), msg=f"Missing restored file {rel}")
                self.assertEqual(dst_fp.read_bytes(), content)
            self.assertFalse((output_dir / "runtime" / "hf_cache" / "blob.bin").exists())
            self.assertFalse((output_dir / "baseline_3epoch_results.zip").exists())
            self.assertEqual(_snapshot_tree(prior_dir), src_before)

            # (c) Repeat restore (idempotency): identical files skipped, destination & source unchanged
            dst_before_repeat = _snapshot_tree(output_dir)
            ns_repeat = {
                "__name__": "__main__",
                "PRIOR_TRAIN_OUTPUT_DIR": str(prior_dir),
                "PRIOR_TRAIN_OUTPUT_PATH": prior_dir.resolve(),
                "OUTPUT_PATH": output_dir.resolve(),
            }
            exec(compiled, ns_repeat)
            self.assertEqual(ns_repeat["restored_files"], 0)
            self.assertEqual(ns_repeat["skipped_identical"], len(expected_payloads))
            self.assertEqual(ns_repeat["restored_bytes"], 0)
            self.assertEqual(_snapshot_tree(output_dir), dst_before_repeat)
            self.assertEqual(_snapshot_tree(prior_dir), src_before)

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

    def test_decision_log_contains_d17(self):
        text = DECISION_LOG_PATH.read_text(encoding="utf-8")
        self.assertIsNotNone(re.search(r"^## D17\.", text, flags=re.MULTILINE))
        for token in (
            "feature_cache_manifest_sha256",
            "cache_build_summary.json",
            "float32",
            "float16",
            "diagnostic reference",
            "preferred_proposal_image_recall",
            "PRIOR_CACHE_INPUT_DIR",
            "PRIOR_TRAIN_OUTPUT_DIR",
        ):
            self.assertIn(token, text)


if __name__ == "__main__":
    unittest.main()
