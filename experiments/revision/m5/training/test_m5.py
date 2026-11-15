"""Verification against frozen real inputs, plus synthetic CPU training smoke tests.

Run inside the extracted package: python -B -m unittest -v test_m5
Synthetic tests do not produce formal experiment results or completion markers.
"""
from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run_m5 as m5


class FrozenExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = m5.plan()
        m5.add_sources()

    def test_bundle_integrity_and_exact_matrix(self):
        m5.verify_bundle()
        runs = self.plan["runs"]
        self.assertEqual(len(runs), 105)
        self.assertEqual(Counter(run["modality"] for run in runs), {"csi": 60, "video": 45})
        self.assertEqual(len({r["partition_file"] for r in runs}), 15)
        audit = m5.read_json(m5.BUNDLE / "build_audit.json")
        self.assertEqual(audit["saved_assignment_files_verified"], 65)
        self.assertTrue(audit["all_105_test_orders_match_original_predictions"])

    def test_filter_preserves_membership_order_and_all_other_ids(self):
        excluded = set(self.plan["excluded_human_ids"])
        self.assertEqual(len(excluded), 17)
        for path in {r["partition_file"] for r in self.plan["runs"]}:
            p = m5.read_json(m5.BUNDLE / path)
            before = [sid for ids in p["original"].values() for sid in ids]
            after = [sid for ids in p["retained"].values() for sid in ids]
            self.assertEqual(len(before), len(set(before)))
            self.assertEqual(len(after), 6943)
            self.assertEqual(set(before) - set(after), excluded)
            for part in ("train", "val", "test"):
                self.assertEqual(p["retained"][part], [sid for sid in p["original"][part] if sid not in excluded])

    def test_all_original_parameters_and_clean_test_comparisons(self):
        for run in self.plan["runs"]:
            saved = m5.read_json(m5.BUNDLE / "reference" / run["id"] / "run_config.json")
            self.assertEqual(saved, run["config"])
            expected = set(m5.partitions(run)["retained"]["test"])
            rows = m5.read_csv(m5.BUNDLE / "reference" / run["id"] / "predictions.csv")
            clean = [row for row in rows if row["sample_id"] in expected]
            comparison = m5.compare(run, clean)
            self.assertEqual(comparison["retraining_delta_pp"], {key: 0.0 for key in m5.METRICS})
            self.assertEqual(comparison["clean_test_n"], len(expected))

    def test_missing_duplicate_or_relabelled_prediction_is_rejected(self):
        run = self.plan["runs"][0]
        expected = set(m5.partitions(run)["retained"]["test"])
        clean = [row for row in m5.read_csv(m5.BUNDLE / "reference" / run["id"] / "predictions.csv") if row["sample_id"] in expected]
        with self.assertRaises(ValueError):
            m5.compare(run, clean[:-1])
        with self.assertRaises(ValueError):
            m5.compare(run, clean + clean[:1])
        changed = [dict(row) for row in clean]
        changed[0]["true_label"] = "changed"
        with self.assertRaises(ValueError):
            m5.compare(run, changed)

    def test_missing_run_cannot_be_reported_as_complete(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            m5.write_json(output / "experiment.json", {})
            with self.assertRaises(ValueError):
                m5.summarize(output, allow_partial=False)
            status = m5.read_json(output / "summary/status.json")
            self.assertFalse(status["complete"])
            self.assertEqual(status["completed"], 0)

    def test_dataset_label_change_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            rows = m5.read_csv(m5.BUNDLE / "reference/human_manifest.csv")
            m5.write_csv(Path(temporary) / "manifests/archive_index.csv", rows)
            self.assertEqual(m5.validate_dataset(temporary)["human_samples_verified"], 6960)
            rows[0]["action_id"] = "changed"
            m5.write_csv(Path(temporary) / "manifests/archive_index.csv", rows)
            with self.assertRaises(ValueError):
                m5.validate_dataset(temporary)

    def test_archived_configs_construct_exactly_without_defaults_changing(self):
        from axhome_csi.training import TrainingConfig as CSITraining
        from axhome_video.training import TrainingConfig as VideoTraining
        from axhome_csi.cache import CacheConfig
        from axhome_video.cache import VideoCacheConfig
        for run in self.plan["runs"]:
            config = run["config"]
            training = CSITraining if run["modality"] == "csi" else VideoTraining
            cache = CacheConfig if run["modality"] == "csi" else VideoCacheConfig
            self.assertEqual(asdict(training(**config["training_config"])), config["training_config"])
            values = {k: v for k, v in config["cache_config"].items() if k != "signature"}
            self.assertEqual(cache(**values).as_dict(), config["cache_config"])

    def test_worker_parameter_wiring_failure_restart_and_completion_tamper(self):
        from axhome_csi import training as engine
        run = self.plan["runs"][0]
        p = m5.partitions(run)
        samples = {row["sample_id"]: SimpleNamespace(**row) for row in m5.read_csv(m5.BUNDLE / "reference/human_manifest.csv")}
        original = m5.read_csv(m5.BUNDLE / "reference" / run["id"] / "predictions.csv")
        clean = [row for row in original if row["sample_id"] in set(p["retained"]["test"])]
        with tempfile.TemporaryDirectory(prefix="m5-worker-test-") as temporary:
            root = Path(temporary)
            settings = {"bundle_id": m5.sha(m5.BUNDLE / "bundle_manifest.json"), "dataset_root": temporary, "csi_cache_root": temporary}
            args = SimpleNamespace(output_root=str(root), run_id=run["id"])

            def fake_training(dataset_root, **kwargs):
                self.assertEqual(asdict(kwargs["training_config"]), run["config"]["training_config"])
                for part in ("train", "val", "test"):
                    self.assertEqual([s.sample_id for s in kwargs[part + "_samples"]], p["retained"][part])
                out = kwargs["output_dir"]
                m5.write_csv(out / "predictions.csv", clean)
                m5.write_json(out / "metrics.json", {**m5.scores(clean, run["config"]["class_names"]), "num_samples": len(clean)})
                m5.write_json(out / "run_config.json", {"training_config": asdict(kwargs["training_config"]), "cache_config": kwargs["cache_config"].as_dict()})
                (out / "history.csv").write_text("epoch\n1\n", encoding="utf-8")
                (out / "best_model.pt").write_bytes(b"synthetic unit test only")

            def fake_lock(path):
                path.parent.mkdir(parents=True, exist_ok=True)
                return nullcontext()

            with patch.object(m5, "validate_prepared", return_value=settings), patch.object(m5, "environment", return_value={}), \
                 patch.object(m5, "exclusive_lock", side_effect=fake_lock), patch.object(m5, "records_by_id", return_value=samples):
                with patch.object(engine, "train_sample_split", side_effect=RuntimeError("simulated interruption")):
                    with self.assertRaises(RuntimeError):
                        m5.train_one(args)
                self.assertIsNone(m5.completed(root, run))
                with patch.object(engine, "train_sample_split", side_effect=fake_training) as call:
                    m5.train_one(args)
                    m5.train_one(args)
                    self.assertEqual(call.call_count, 1)
                marker = m5.read_json(root / "runs" / run["id"] / "completed.json")
                self.assertEqual(marker["attempt"], "attempt_002")
                m5.completed(root, run)
                with (root / "runs" / run["id"] / "attempt_002/predictions.csv").open("a", encoding="utf-8") as handle:
                    handle.write("tampered\n")
                with self.assertRaises(ValueError):
                    m5.completed(root, run)


class SyntheticEngineSmokeTests(unittest.TestCase):
    def run_engine(self, modality):
        import numpy as np
        import torch
        m5.add_sources()
        torch.set_num_threads(1)
        classes = ("bed_fall_sim", "bend_pick")
        with tempfile.TemporaryDirectory(prefix="m5-synthetic-") as temporary:
            base = Path(temporary)
            cache = base / "cache"
            output = base / "synthetic_result"
            samples = [SimpleNamespace(sample_id=f"synthetic_{i}", action_id=classes[i % 2], archive_session_id="S00") for i in range(6)]
            if modality == "csi":
                from axhome_csi import training as engine
                from axhome_csi.cache import CacheConfig, cache_path
                config = CacheConfig()
                for sample in samples:
                    path = cache_path(cache, sample, config)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(path, np.random.default_rng(12).normal(size=(2, 256, 128)).astype(np.float32))
                train_config = engine.TrainingConfig(epochs=1, batch_size=2, num_workers=0, device="cpu")
                extra = {}
            else:
                from axhome_video import training as engine
                from axhome_video.cache import VideoCacheConfig, cache_path
                config = VideoCacheConfig()
                for sample in samples:
                    path = cache_path(cache, sample, config)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(path, np.random.default_rng(12).integers(0, 256, (16, 128, 171, 3), dtype=np.uint8))
                train_config = engine.TrainingConfig(epochs=1, batch_size=2, num_workers=0, device="cpu", amp=False, pretrained=False)
                extra = {"model_factory": lambda count: torch.nn.Sequential(torch.nn.AdaptiveAvgPool3d(1), torch.nn.Flatten(), torch.nn.Linear(3, count))}
            result = engine.train_sample_split(base, train_samples=samples[:2], val_samples=samples[2:4], test_samples=samples[4:],
                         output_dir=output, run_metadata={"synthetic_smoke_only": True}, cache_root=cache,
                         cache_config=config, training_config=train_config, class_names=classes, **extra)
            self.assertEqual(result["num_samples"], 2)
            self.assertTrue((output / "best_model.pt").is_file())
            self.assertEqual([r["sample_id"] for r in m5.read_csv(output / "predictions.csv")], ["synthetic_4", "synthetic_5"])
            recalculated = m5.scores(m5.read_csv(output / "predictions.csv"), classes)
            for key in m5.METRICS:
                self.assertAlmostEqual(result[key], recalculated[key], places=12)

    def test_csi_actual_engine_cpu_smoke(self):
        self.run_engine("csi")

    def test_video_actual_engine_tiny_factory_cpu_smoke(self):
        self.run_engine("video")


if __name__ == "__main__":
    unittest.main(verbosity=2)
