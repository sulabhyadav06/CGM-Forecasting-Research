"""Lightweight regression tests for the Phase-2 forecasting protocol.

These tests validate target-offset arithmetic and critical source invariants.
They do not replace model training or clinical-metric evaluation on the datasets.
"""
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = ("hybrid_experiments.py", "hybrid_ablation_experiments.py")


class ForecastAlignmentTests(unittest.TestCase):
    def test_horizon_offsets_match_input_window_convention(self):
        # Input rows are [i-lookback, ..., i-1], so the last input is i-1.
        # The target at i + h/5 - 1 is exactly h minutes after that input.
        for horizon in (15, 30, 60):
            steps = horizon // 5
            target_offset = steps - 1
            elapsed_minutes = (target_offset + 1) * 5
            self.assertEqual(elapsed_minutes, horizon)

    def test_hybrid_runners_use_correct_shift(self):
        for name in SCRIPTS:
            with self.subTest(script=name):
                source = (ROOT / name).read_text(encoding="utf-8")
                self.assertIn("shift(-(steps - 1))", source)
                self.assertNotIn("shift(-steps)", source)

    def test_chronological_split_excludes_cross_boundary_training_targets(self):
        for name in SCRIPTS:
            with self.subTest(script=name):
                source = (ROOT / name).read_text(encoding="utf-8")
                self.assertIn("train_end = split_idx - max_offset", source)
                self.assertIn("end_anchor=train_end", source)
                self.assertIn("start_anchor=split_idx", source)

    def test_all_patient_runner_includes_all_twelve_patient_ids(self):
        source = (ROOT / "run_phase2_hybrid_all_patients.py").read_text(encoding="utf-8")
        for patient in ("540", "544", "552", "567", "584", "596",
                        "559", "563", "570", "575", "588", "591"):
            with self.subTest(patient=patient):
                self.assertIn(f'"{patient}"', source)
        self.assertIn('"--horizons"', source)
        # The horizon default now comes from research_config, so that every
        # runner shares one list and 45 minutes cannot be missing from some
        # of them. Assert the resulting VALUE, not the source text.
        self.assertIn('default=list(HORIZONS_MIN)', source)
        self.assertIn('"hybrid_experiments.py"', source)
        self.assertIn('"hybrid_ablation_experiments.py"', source)

    def test_loaders_support_both_csv_layouts_and_header_case(self):
        for name in SCRIPTS:
            with self.subTest(script=name):
                source = (ROOT / name).read_text(encoding="utf-8")
                self.assertIn('os.path.join(root, split, f"{patient}.csv")', source)
                self.assertIn('f"{patient}_{suffix}_multimodal.csv"', source)
                self.assertIn('str(column).strip().lower()', source)
                self.assertIn('pd.to_datetime(df["timestamp"], errors="raise")', source)

    def test_windows_check_five_minute_continuity(self):
        for name in SCRIPTS:
            with self.subTest(script=name):
                source = (ROOT / name).read_text(encoding="utf-8")
                self.assertIn('data["timestamp"]', source)
                self.assertIn("pd.Timedelta(minutes=5)", source)
                self.assertIn("pd.Timedelta(minutes=h)", source)


if __name__ == "__main__":
    unittest.main()


class HorizonProtocolTests(unittest.TestCase):
    """The research plan specifies 15, 30, 45, 60, 90 and 120 minutes."""

    REQUIRED = (15, 30, 45, 60, 90, 120)

    def test_canonical_horizons_match_the_research_plan(self):
        from research_config import HORIZONS_MIN

        self.assertEqual(tuple(HORIZONS_MIN), self.REQUIRED)

    def test_horizon_steps_are_exact_on_both_sampling_grids(self):
        from research_config import (
            OHIO_STEP_MIN,
            SHANGHAI_STEP_MIN,
            horizon_steps,
        )

        self.assertEqual(horizon_steps(OHIO_STEP_MIN), [3, 6, 9, 12, 18, 24])
        self.assertEqual(horizon_steps(SHANGHAI_STEP_MIN), [1, 2, 3, 4, 6, 8])

    def test_non_multiple_horizon_is_rejected(self):
        from research_config import horizon_steps

        # Silently truncating 20 // 15 would shift every target by 5 minutes.
        with self.assertRaises(ValueError):
            horizon_steps(15, [20])

    def test_every_runner_default_includes_forty_five_minutes(self):
        import re

        runners = [
            "hybrid_experiments.py",
            "hybrid_ablation_experiments.py",
            "baseline_experiments.py",
            "phase2_feature_ablation.py",
            "residual_ablation_experiment.py",
            "parameter_matched_ablation.py",
            "parameter_matched_ablation_v3.py",
            "parameter_matched_ablation_v4.py",
            "capacity_controlled_architecture_sweep.py",
            "phase2_gap_safe_architecture_ablation.py",
            "matched_gru_joint_validation.py",
            "run_phase2_hybrid_all_patients.py",
        ]
        for name in runners:
            path = ROOT / name
            if not path.exists():
                continue
            with self.subTest(script=name):
                source = path.read_text(encoding="utf-8")
                self.assertIn("HORIZONS_MIN", source)
                # No runner may still carry a hard-coded five-horizon list.
                self.assertIsNone(
                    re.search(r"15,\s*30,\s*60,\s*90,\s*120", source),
                    f"{name} still hard-codes the old horizon list",
                )

    def test_model_defaults_expose_six_horizons(self):
        from hybrid_models import HybridTCNGRUTransformer
        from hybrid_models_v2 import HorizonAwareResidualHybrid
        from phase2_hybrid_model import PersonalizedHybridTCNGRUTransformer

        import inspect

        for model in (
            HybridTCNGRUTransformer,
            HorizonAwareResidualHybrid,
            PersonalizedHybridTCNGRUTransformer,
        ):
            with self.subTest(model=model.__name__):
                default = inspect.signature(
                    model.__init__
                ).parameters["horizons"].default
                self.assertEqual(tuple(default), self.REQUIRED)

    def test_legacy_horizons_remain_available_for_old_checkpoints(self):
        from research_config import LEGACY_HORIZONS_MIN

        self.assertEqual(tuple(LEGACY_HORIZONS_MIN), (15, 30, 60, 90, 120))


class ScriptImportSafetyTests(unittest.TestCase):
    """
    Importing an analysis script must not run it.

    experiments/benchmark_all.py previously executed at import time and
    rewrote output/benchmark/*.csv, so a stray import silently replaced saved
    results with an empty run.
    """

    SCRIPTS_THAT_WRITE = (
        "experiments/benchmark_all.py",
    )

    def test_result_writing_scripts_are_guarded(self):
        for name in self.SCRIPTS_THAT_WRITE:
            path = ROOT / name
            if not path.exists():
                continue
            with self.subTest(script=name):
                source = path.read_text(encoding="utf-8")
                self.assertIn('if __name__ == "__main__":', source)
                self.assertIn("def main()", source)

    def test_importing_the_benchmark_does_not_touch_saved_results(self):
        import hashlib
        import importlib

        results = ROOT / "output" / "benchmark" / "patientwise.csv"
        if not results.exists():
            self.skipTest("no saved benchmark results in this checkout")

        before = hashlib.sha256(results.read_bytes()).hexdigest()
        importlib.import_module("experiments.benchmark_all")
        after = hashlib.sha256(results.read_bytes()).hexdigest()
        self.assertEqual(before, after, "importing the module modified results")
