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
from taskbench.official_test_eval import (
    build_arg_parser as build_official_test_eval_parser,
)
from taskbench.visualize import _build_arg_parser as build_visualize_parser


REPO_ROOT = Path(__file__).resolve().parents[1]
FILM_NB_PATH = REPO_ROOT / "FiLM" / "Notebook.ipynb"
GGNN_NB_PATH = REPO_ROOT / "GGNN" / "Notebook.ipynb"
NB00_PATH = REPO_ROOT / "notebooks" / "00_kaggle_preflight.ipynb"
NB03_PATH = REPO_ROOT / "notebooks" / "03_kaggle_build_dev_and_gt_caches.ipynb"
NB04_PATH = REPO_ROOT / "notebooks" / "04_kaggle_train_3epoch_baselines.ipynb"
NB05_PATH = REPO_ROOT / "notebooks" / "05_kaggle_official_test_and_gallery.ipynb"
ALL_CLEAN_NOTEBOOKS = (
    FILM_NB_PATH,
    GGNN_NB_PATH,
    NB00_PATH,
    NB03_PATH,
    NB04_PATH,
    NB05_PATH,
)
LEGACY_EVIDENCE_PATH = REPO_ROOT / "manifests" / "legacy_baseline_evidence.json"
OFFICIAL_TEST_EVIDENCE_PATH = REPO_ROOT / "manifests" / "official_test_evidence.json"
OFFICIAL_TEST_PROTOCOL_PATH = REPO_ROOT / "manifests" / "official_test_protocol.json"
GALLERY_DIR = REPO_ROOT / "docs" / "gallery"
GALLERY_MANIFEST_PATH = GALLERY_DIR / "gallery_manifest.json"
README_PATH = REPO_ROOT / "README.md"
PROTOCOL_DOC_PATH = REPO_ROOT / "docs" / "PROTOCOL.md"
GALLERY_DOC_PATH = REPO_ROOT / "docs" / "GALLERY.md"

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
            if "nonlocal " in src:
                raise AssertionError(f"{nb_path.name} cell {idx} uses nonlocal")
            cell_id = cell.get("id", f"cell_{idx}")
            ast.parse(src)
            # Full bytecode compilation catches scope/symtable errors that ast.parse() misses.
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


def _parser_option_strings(parser) -> set[str]:
    opts: set[str] = set()
    for act in parser._actions:
        opts.update(act.option_strings)
    return opts


def _subparser_option_strings(parser, subcommand: str) -> set[str]:
    for action in parser._actions:
        if getattr(action, "choices", None) and isinstance(action.choices, dict):
            if subcommand in action.choices:
                return _parser_option_strings(action.choices[subcommand])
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
    def _assert_common_hardened_kaggle_rules(
        self, nb_path: Path, *, allow_official_test_paths: bool = False
    ):
        self.assertTrue(nb_path.is_file(), msg=f"Missing notebook: {nb_path}")
        raw_text, nb, combined_code = _load_and_validate_notebook(nb_path)
        self.assertGreaterEqual(len(nb["cells"]), 6)

        ev = json.loads(
            LEGACY_EVIDENCE_PATH.read_text(encoding="utf-8"),
            parse_constant=_reject_non_finite,
        )
        pinned_weights_sha = ev["detector"]["weights_sha256"]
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
        ):
            self.assertIn(
                required,
                combined_code,
                msg=f"{nb_path.name} missing hardened Kaggle invariant: {required!r}",
            )

        # Must NEVER execute subprocess with cwd inside read-only REPO_PATH.
        self.assertNotIn("cwd=str(REPO_PATH)", combined_code)
        # Must NEVER reference removed preflight_150a540 or smoke stage folders.
        self.assertNotIn("preflight_150a540", raw_text)
        self.assertNotIn("stage2_smoke_93dafbe", raw_text)

        if not allow_official_test_paths:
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

    def test_all_six_clean_notebooks_compile_cleanly_and_have_zero_outputs_or_slugs(
        self,
    ):
        for nb_path in ALL_CLEAN_NOTEBOOKS:
            with self.subTest(notebook=nb_path.relative_to(REPO_ROOT).as_posix()):
                self.assertTrue(nb_path.is_file(), msg=f"Missing {nb_path}")
                raw_text, nb, _ = _load_and_validate_notebook(nb_path)
                self.assertGreaterEqual(len(nb["cells"]), 4)
                raw_lower = raw_text.lower()
                for forbidden in FORBIDDEN_STRINGS:
                    self.assertNotIn(forbidden, raw_lower)
                self.assertNotIn("preflight_150a540", raw_text)

        # User-facing FiLM & GGNN notebooks must delegate to shared taskbench pipeline.
        for nb_path, cfg_rel in (
            (FILM_NB_PATH, "configs/legacy_s1_film.json"),
            (GGNN_NB_PATH, "configs/legacy_s1_ggnn.json"),
        ):
            _, _, code = _load_and_validate_notebook(nb_path)
            self.assertIn(cfg_rel, code)
            self.assertIn("taskbench.feature_cache", code)
            self.assertIn("taskbench.baseline_train", code)
            self.assertIn("manifests/grouped_split_seed42.json", code)
            self.assertIn('STORAGE_DTYPE = "float32"', code)
            self.assertIn("torch_constraints.txt", code)
            self.assertIn('PINNED_ULTRALYTICS_VERSION = "8.3.100"', code)
            self.assertIn("OFFICIAL_TEST_EVALUATED = False", code)
            self.assertNotIn("COCO_VAL_IMAGES_DIR", code)

    def test_notebook_03_cache_builder_hygiene_and_cli_alignment(self):
        _, nb, combined_code = self._assert_common_hardened_kaggle_rules(NB03_PATH)
        markdown_text = "\n".join(
            "".join(c.get("source", []))
            for c in nb["cells"]
            if c.get("cell_type") == "markdown"
        )
        full_text = markdown_text + "\n" + combined_code

        self.assertEqual(DEFAULT_STORAGE_DTYPE, "float32")
        self.assertIn(
            'STORAGE_DTYPE = os.environ.get("CACHE_STORAGE_DTYPE", "float32").strip()',
            combined_code,
        )
        for token in (
            "PRIOR_CACHE_INPUT_DIR",
            "PRIOR_CACHE_INPUT_PATH",
            "shutil.copy2",
            "RESTORABLE_CACHE_SUBDIRS",
            "parity_fit_gt.json",
            "parity_dev_gt.json",
            "parity_dev_detector.json",
            "feature_cache_manifest_sha256",
            "candidate_cache_manifest_sha256",
            "taskbench.feature_cache",
            f"EXPECTED_FIT_COUNT = {VERIFIED_FIT_IMAGE_COUNT}",
            f"EXPECTED_DEV_COUNT = {VERIFIED_DEV_IMAGE_COUNT}",
        ):
            self.assertIn(token, combined_code)
        self.assertIn("resume=true alone does not restore", full_text.lower())

        fc_parser = build_feature_cache_parser()
        build_all_opts = _subparser_option_strings(fc_parser, "build-all")
        verify_parity_opts = _subparser_option_strings(fc_parser, "verify-parity")
        nb_build_all_flags = _extract_flags_for_list_var(combined_code, "cache_cmd")
        nb_verify_parity_flags = _extract_flags_for_list_var(combined_code, "p_cmd")

        self.assertGreaterEqual(len(nb_build_all_flags), 15)
        self.assertGreaterEqual(len(nb_verify_parity_flags), 8)
        self.assertEqual(nb_build_all_flags - build_all_opts, set())
        self.assertEqual(nb_verify_parity_flags - verify_parity_opts, set())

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
        self.assertNotIn("configs/variant_b_s1_film_retain_neg.json", combined_code)
        self.assertNotIn("configs/variant_c_s1_film_ext_conf.json", combined_code)

        for token in (
            "parity_fit_gt.json",
            "parity_dev_detector.json",
            "parity_dev_gt.json",
            "REQUIRED_PARITY_REPORT_PATHS",
            '"--parity-report"',
            "PRIOR_TRAIN_OUTPUT_DIR",
            "taskbench.baseline_train",
            "is_proven_mathematical_ap_upper_bound",
            "preferred_proposal_image_recall",
        ):
            self.assertIn(token, combined_code)
        self.assertIn("diagnostic reference", full_text.lower())
        self.assertIn("selection ceiling", full_text.lower())

        bt_parser = build_baseline_train_parser()
        suite_opts = _subparser_option_strings(bt_parser, "train-suite")
        compare_opts = _subparser_option_strings(bt_parser, "compare")
        nb_suite_flags = _extract_flags_for_list_var(combined_code, "train_cmd")
        nb_compare_flags = _extract_flags_for_list_var(combined_code, "compare_cmd")

        self.assertIn("--parity-report", nb_suite_flags)
        self.assertEqual(nb_suite_flags - suite_opts, set())
        self.assertEqual(nb_compare_flags - compare_opts, set())

    def test_notebook_05_official_test_and_gallery_hygiene_and_cli_alignment(self):
        _, nb, combined_code = self._assert_common_hardened_kaggle_rules(
            NB05_PATH, allow_official_test_paths=True
        )
        markdown_text = "\n".join(
            "".join(c.get("source", []))
            for c in nb["cells"]
            if c.get("cell_type") == "markdown"
        )
        full_text = markdown_text + "\n" + combined_code

        for token in (
            "manifests/official_test_protocol.json",
            "legacy_baseline_evidence.json",
            "db625f023f69ff45bbecd414a538fed2a152ec8e3b6e399eefd791e1b970c1f0",
            "7e1f236bece2e6024afc29c4e68779dae34e3d61f3c516a3186e69fb7cb893ec",
            'PINNED_OPEN_CLIP_VERSION = "4.3.0"',
            'PINNED_PYCOCOTOOLS_VERSION = "2.0.11"',
            'importlib.metadata.version("open-clip-torch")',
            'importlib.metadata.version("pycocotools")',
            "pycocotools.coco",
            "pycocotools.cocoeval",
            "open_clip_dist",
            "pycocotools_dist",
            "taskbench.official_test_eval",
            "--allow-official-test-eval",
            "--confirm-fixed-protocol-no-tuning",
            "taskbench.visualize",
            "do_not_tune_on_gallery",
            "14_coco_tasks_benchmark_prompts_only",
            "official_test_and_gallery_results.zip",
        ):
            self.assertIn(token, combined_code)
        self.assertIn("coco 2014", full_text.lower())
        self.assertIn("coco-tasks", full_text.lower())

        ote_opts = _parser_option_strings(build_official_test_eval_parser())
        viz_opts = _parser_option_strings(build_visualize_parser())
        nb_eval_flags = _extract_flags_for_list_var(combined_code, "eval_cmd")
        nb_viz_flags = _extract_flags_for_list_var(combined_code, "viz_cmd")

        self.assertIn("--allow-official-test-eval", nb_eval_flags)
        self.assertIn("--confirm-fixed-protocol-no-tuning", nb_eval_flags)
        self.assertEqual(
            nb_eval_flags - ote_opts,
            set(),
            msg=f"Notebook 05 uses unknown official_test_eval flags: {nb_eval_flags - ote_opts}",
        )
        self.assertEqual(
            nb_viz_flags - viz_opts,
            set(),
            msg=f"Notebook 05 uses unknown visualize flags: {nb_viz_flags - viz_opts}",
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

            ns_first = {
                "__name__": "__main__",
                "PRIOR_CACHE_INPUT_DIR": "",
                "PRIOR_CACHE_INPUT_PATH": None,
                "OUTPUT_PATH": output_dir.resolve(),
            }
            exec(compiled, ns_first)
            self.assertEqual(ns_first["restored_files"], 0)
            self.assertEqual(ns_first["skipped_identical"], 0)

            expected_payloads = {
                "fit_gt_features/shards/shard_0000.pt": b"fake-fit-shard-bytes-0000",
                "fit_gt_features/cache_manifest.json": b'{"cache_kind":"gt_crop_features_fit"}\n',
                "parity_fit_gt.json": b'{"passed":true,"sampled_images":16}\n',
            }
            for rel, content in expected_payloads.items():
                fp = prior_dir / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_bytes(content)
            (prior_dir / "unrelated_notes.txt").write_bytes(b"do-not-copy")
            src_before = _snapshot_tree(prior_dir)

            ns_restore = {
                "__name__": "__main__",
                "PRIOR_CACHE_INPUT_DIR": str(prior_dir),
                "PRIOR_CACHE_INPUT_PATH": prior_dir.resolve(),
                "OUTPUT_PATH": output_dir.resolve(),
            }
            exec(compiled, ns_restore)
            self.assertEqual(ns_restore["restored_files"], len(expected_payloads))
            self.assertEqual(ns_restore["skipped_identical"], 0)
            self.assertFalse((output_dir / "unrelated_notes.txt").exists())
            self.assertEqual(_snapshot_tree(prior_dir), src_before)

            ns_repeat = {
                "__name__": "__main__",
                "PRIOR_CACHE_INPUT_DIR": str(prior_dir),
                "PRIOR_CACHE_INPUT_PATH": prior_dir.resolve(),
                "OUTPUT_PATH": output_dir.resolve(),
            }
            exec(compiled, ns_repeat)
            self.assertEqual(ns_repeat["restored_files"], 0)
            self.assertEqual(ns_repeat["skipped_identical"], len(expected_payloads))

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

            ns_first = {
                "__name__": "__main__",
                "PRIOR_TRAIN_OUTPUT_DIR": "",
                "PRIOR_TRAIN_OUTPUT_PATH": None,
                "OUTPUT_PATH": output_dir.resolve(),
            }
            exec(compiled, ns_first)
            self.assertEqual(ns_first["restored_files"], 0)

            expected_payloads = {
                "legacy_s1_film/checkpoints/epoch_01.pt": b"fake-ckpt-epoch-1",
                "legacy_s1_film/baseline_run_manifest.json": b'{"config_name":"legacy_s1_film"}\n',
            }
            for rel, content in expected_payloads.items():
                fp = prior_dir / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_bytes(content)
            (prior_dir / "runtime" / "hf_cache").mkdir(parents=True, exist_ok=True)
            (prior_dir / "runtime" / "hf_cache" / "blob.bin").write_bytes(b"scratch")
            src_before = _snapshot_tree(prior_dir)

            ns_restore = {
                "__name__": "__main__",
                "PRIOR_TRAIN_OUTPUT_DIR": str(prior_dir),
                "PRIOR_TRAIN_OUTPUT_PATH": prior_dir.resolve(),
                "OUTPUT_PATH": output_dir.resolve(),
            }
            exec(compiled, ns_restore)
            self.assertEqual(ns_restore["restored_files"], len(expected_payloads))
            self.assertFalse((output_dir / "runtime" / "hf_cache" / "blob.bin").exists())
            self.assertEqual(_snapshot_tree(prior_dir), src_before)

            ns_repeat = {
                "__name__": "__main__",
                "PRIOR_TRAIN_OUTPUT_DIR": str(prior_dir),
                "PRIOR_TRAIN_OUTPUT_PATH": prior_dir.resolve(),
                "OUTPUT_PATH": output_dir.resolve(),
            }
            exec(compiled, ns_repeat)
            self.assertEqual(ns_repeat["restored_files"], 0)
            self.assertEqual(ns_repeat["skipped_identical"], len(expected_payloads))

    def test_notebook_05_restore_checkpoints_cell_dir_zip_idempotent_and_sha_guard(
        self,
    ):
        cell_id = "stage4-03b-restore-checkpoints"
        src = _get_code_cell_source(NB05_PATH, cell_id)
        self.assertNotIn("nonlocal ", src)
        compiled = compile(src, f"{NB05_PATH.name}:{cell_id}", "exec")

        film_bytes = b"synthetic-locked-film-best-dev-bytes"
        ggnn_bytes = b"synthetic-locked-ggnn-best-dev-bytes"
        film_sha = hashlib.sha256(film_bytes).hexdigest()
        ggnn_sha = hashlib.sha256(ggnn_bytes).hexdigest()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)

            # (a) Restore from a mounted zip archive (results.zip) + idempotent repeat
            zip_src = tmp_root / "baseline_3epoch_results.zip"
            with zipfile.ZipFile(zip_src, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("baseline_3epoch/legacy_s1_film/checkpoints/best_dev.pt", film_bytes)
                zf.writestr("baseline_3epoch/legacy_s1_ggnn/checkpoints/best_dev.pt", ggnn_bytes)

            ckpt_dir_a = tmp_root / "out_zip" / "checkpoints"
            ns_zip = {
                "__name__": "__main__",
                "CHECKPOINTS_DIR": ckpt_dir_a,
                "TEST_CACHE_DIR": tmp_root / "out_zip" / "test_cache",
                "CHECKPOINTS_SOURCE_PATH": zip_src,
                "FILM_CHECKPOINT_PATH": "",
                "GGNN_CHECKPOINT_PATH": "",
                "EXPECTED_FILM_SHA256": film_sha,
                "EXPECTED_GGNN_SHA256": ggnn_sha,
                "PRIOR_TEST_CACHE_PATH": None,
            }
            exec(compiled, ns_zip)
            self.assertEqual(ns_zip["restored_files"], 2)
            self.assertEqual(ns_zip["skipped_identical"], 0)
            self.assertEqual(ns_zip["RESTORED_FILM_CKPT"].read_bytes(), film_bytes)
            self.assertEqual(ns_zip["RESTORED_GGNN_CKPT"].read_bytes(), ggnn_bytes)

            # Repeat run skips identical files
            ns_zip_repeat = dict(ns_zip)
            exec(compiled, ns_zip_repeat)
            self.assertEqual(ns_zip_repeat["restored_files"], 0)
            self.assertEqual(ns_zip_repeat["skipped_identical"], 2)

            # (b) Restore from a mounted directory
            dir_src = tmp_root / "mounted_dir"
            (dir_src / "legacy_s1_film" / "checkpoints").mkdir(parents=True)
            (dir_src / "legacy_s1_ggnn" / "checkpoints").mkdir(parents=True)
            (dir_src / "legacy_s1_film" / "checkpoints" / "best_dev.pt").write_bytes(film_bytes)
            (dir_src / "legacy_s1_ggnn" / "checkpoints" / "best_dev.pt").write_bytes(ggnn_bytes)
            ns_dir = {
                "__name__": "__main__",
                "CHECKPOINTS_DIR": tmp_root / "out_dir" / "checkpoints",
                "TEST_CACHE_DIR": tmp_root / "out_dir" / "test_cache",
                "CHECKPOINTS_SOURCE_PATH": dir_src,
                "FILM_CHECKPOINT_PATH": "",
                "GGNN_CHECKPOINT_PATH": "",
                "EXPECTED_FILM_SHA256": film_sha,
                "EXPECTED_GGNN_SHA256": ggnn_sha,
                "PRIOR_TEST_CACHE_PATH": None,
            }
            exec(compiled, ns_dir)
            self.assertEqual(ns_dir["restored_files"], 2)

            # (c) Wrong SHA256 must hard-fail with ValueError
            ns_bad = dict(ns_dir, EXPECTED_FILM_SHA256="0" * 64)
            with self.assertRaises(ValueError):
                exec(compiled, ns_bad)

    def test_portable_bundle_includes_clean_pipeline_and_docs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            zp = Path(tmpdir) / "baseline_bundle.zip"
            res = build_portable_bundle(REPO_ROOT, zp)
            with zipfile.ZipFile(zp, "r") as zf:
                self.assertIsNone(zf.testzip())
                names = set(zf.namelist())
            for req in (
                "BUNDLE_PROVENANCE.json",
                "README.md",
                "docs/PROTOCOL.md",
                "docs/GALLERY.md",
                "FiLM/Notebook.ipynb",
                "GGNN/Notebook.ipynb",
                "taskbench/data_utils.py",
                "taskbench/feature_cache.py",
                "taskbench/baseline_train.py",
                "taskbench/official_test_eval.py",
                "taskbench/visualize.py",
                "notebooks/00_kaggle_preflight.ipynb",
                "notebooks/03_kaggle_build_dev_and_gt_caches.ipynb",
                "notebooks/04_kaggle_train_3epoch_baselines.ipynb",
                "notebooks/05_kaggle_official_test_and_gallery.ipynb",
                "manifests/grouped_split_seed42.json",
                "manifests/legacy_baseline_evidence.json",
                "manifests/official_test_protocol.json",
                "manifests/official_test_evidence.json",
            ):
                self.assertIn(req, names, msg=f"Portable bundle missing {req}")
            self.assertFalse(any(n.endswith((".pt", ".pth", ".zip")) for n in names))
            self.assertEqual(res["provenance"]["schema_version"], "1.0")

    def test_public_docs_gallery_evidence_and_repo_hygiene(self):
        from PIL import Image

        for doc_path in (README_PATH, PROTOCOL_DOC_PATH, GALLERY_DOC_PATH):
            self.assertTrue(doc_path.is_file(), msg=f"Missing doc: {doc_path}")
            text = doc_path.read_text(encoding="utf-8")
            lower = text.lower()
            for bad in FORBIDDEN_STRINGS + ("d:\\", "preflight_150a540", "decision_log.md"):
                self.assertNotIn(bad, lower, msg=f"{doc_path.name} contains forbidden {bad!r}")
            self.assertNotIn("<img", lower, msg=f"<img> tag in {doc_path.name}")
            # Verify all local relative markdown links (including images) resolve to real files in repo
            for target in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", text):
                if target.startswith(("http://", "https://", "#")):
                    continue
                resolved = (doc_path.parent / target).resolve()
                self.assertTrue(
                    resolved.exists(),
                    msg=f"Broken link {target!r} in {doc_path.name} -> {resolved}",
                )

        # Verify markdown image links in README.md and docs/GALLERY.md point to valid PNGs under docs/gallery/
        readme = README_PATH.read_text(encoding="utf-8")
        gallery_md = GALLERY_DOC_PATH.read_text(encoding="utf-8")
        readme_imgs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", readme)
        gallery_imgs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", gallery_md)
        self.assertEqual(len(readme_imgs), 5)
        self.assertEqual(len(gallery_imgs), 14)

        gallery_dir_resolved = GALLERY_DIR.resolve()
        for doc_path, img_targets in (
            (README_PATH, readme_imgs),
            (GALLERY_DOC_PATH, gallery_imgs),
        ):
            for target in img_targets:
                resolved = (doc_path.parent / target).resolve()
                self.assertEqual(
                    resolved.parent,
                    gallery_dir_resolved,
                    msg=f"Image {target!r} in {doc_path.name} not under docs/gallery/",
                )
                self.assertEqual(resolved.suffix.lower(), ".png")
                with Image.open(resolved) as im:
                    im.verify()

        # Verify gallery_manifest.json covers all 14 tasks & matches PNG SHA256s/sizes with zero slugs
        self.assertTrue(GALLERY_MANIFEST_PATH.is_file())
        gal_raw = GALLERY_MANIFEST_PATH.read_text(encoding="utf-8")
        for bad in FORBIDDEN_STRINGS + ("/kaggle/",):
            self.assertNotIn(bad, gal_raw.lower())
        gal_man = json.loads(gal_raw, parse_constant=_reject_non_finite)
        self.assertEqual(gal_man["tasks_covered"], list(range(1, 15)))
        self.assertEqual(gal_man["total_examples"], 14)
        self.assertTrue(gal_man["generated_from_saved_predictions_only"])
        self.assertTrue(gal_man["do_not_tune_on_gallery"])
        self.assertEqual(gal_man["unavailable_categories"], [])
        self.assertEqual(len(gal_man["examples"]), 14)
        for ex in gal_man["examples"]:
            png_path = GALLERY_DIR / ex["image_rel_path"]
            self.assertTrue(png_path.is_file(), msg=f"Missing gallery PNG: {png_path}")
            self.assertEqual(png_path.stat().st_size, ex["image_size_bytes"])
            self.assertEqual(
                hashlib.sha256(png_path.read_bytes()).hexdigest(), ex["image_sha256"]
            )

        # Verify manifests/official_test_evidence.json & manifests/legacy_baseline_evidence.json
        for mpath in (
            OFFICIAL_TEST_EVIDENCE_PATH,
            LEGACY_EVIDENCE_PATH,
            OFFICIAL_TEST_PROTOCOL_PATH,
        ):
            self.assertTrue(mpath.is_file(), msg=f"Missing manifest: {mpath}")
            mraw = mpath.read_text(encoding="utf-8")
            for bad in FORBIDDEN_STRINGS + ("/kaggle/", "d:\\"):
                self.assertNotIn(bad, mraw.lower(), msg=f"Forbidden {bad!r} in {mpath.name}")
            json.loads(mraw, parse_constant=_reject_non_finite)

        ot_ev = json.loads(
            OFFICIAL_TEST_EVIDENCE_PATH.read_text(encoding="utf-8"),
            parse_constant=_reject_non_finite,
        )
        leg_ev = json.loads(
            LEGACY_EVIDENCE_PATH.read_text(encoding="utf-8"),
            parse_constant=_reject_non_finite,
        )
        self.assertEqual(ot_ev["official_test_status"], "completed_verified")
        self.assertTrue(ot_ev["official_test_evaluated"])
        self.assertFalse(ot_ev["retraining_performed"])
        self.assertFalse(ot_ev["test_based_checkpoint_selection"])
        self.assertFalse(ot_ev["threshold_tuning_performed"])
        self.assertIsNone(ot_ev["abstain_below"])
        self.assertEqual(ot_ev["test_coverage"]["tasks_evaluated"], 14)
        self.assertEqual(ot_ev["test_coverage"]["unique_test_images"], 9505)
        self.assertEqual(ot_ev["test_coverage"]["total_task_image_pairs"], 12600)
        self.assertEqual(ot_ev["test_coverage"]["fit_dev_test_overlap_count"], 0)
        self.assertTrue(ot_ev["test_fp32_caches_and_parity"]["parity_test_detector"]["passed"])
        self.assertIs(
            ot_ev["oracle_detector_test_diagnostic_reference"][
                "is_proven_mathematical_ap_upper_bound"
            ],
            False,
        )
        self.assertEqual(leg_ev["official_test_status"], "completed_verified")
        self.assertEqual(
            leg_ev["official_test_evidence_path"], "manifests/official_test_evidence.json"
        )
        self.assertEqual(
            leg_ev["official_test_summary"]["evidence_sha256"],
            hashlib.sha256(OFFICIAL_TEST_EVIDENCE_PATH.read_bytes()).hexdigest(),
        )

        # Verify zero heavy binaries, test shards, or prediction JSONs inside the Git working tree
        for fp in REPO_ROOT.rglob("*"):
            if not fp.is_file():
                continue
            rel = fp.relative_to(REPO_ROOT).as_posix()
            if rel.startswith(".git/"):
                continue
            self.assertFalse(
                rel.endswith((".pt", ".pth", ".zip")),
                msg=f"Heavy binary present in repo: {rel}",
            )
            self.assertFalse(
                "official_test_predictions_" in rel,
                msg=f"Official-test prediction JSON present in repo: {rel}",
            )
            self.assertFalse(
                "/shards/" in rel,
                msg=f"Cache shard present in repo: {rel}",
            )

        self.assertIn("14 COCO-Tasks benchmark prompts", readme)
        self.assertIn("0.2969", readme)
        self.assertIn("0.2628", readme)
        self.assertIn("0.5122", readme)
        self.assertIn("0.7152", readme)
        self.assertNotIn("Pending Execution", readme)
        self.assertIn("COCO 2014", readme)
        self.assertIn("Sawatzky", readme)
        self.assertIn("research/film-ggnn-ablation-bc", readme)
        self.assertNotIn("FPGA", readme)


if __name__ == "__main__":
    unittest.main()
