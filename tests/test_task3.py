"""Task 3 contract tests. No challenge data or network access required."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from task3.data import N, fingerprints, group_windows, read_rows, read_wave
from task3.ensemble import DEFAULT_MODEL, RiskModel
from task3.evaluation import metrics, split
from task3.features import extract
from task3.patch import patches
from task3.predict import predict_manifest
from task3.prepare import prepare
from task3.trees import fit_trees, predict_trees


class Task3Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.wave = (140 + 10 * np.sin(np.linspace(0, 40, N))).astype(np.float32)
        self.manifest = self.root / "input.csv"

    def test_grouping_is_transitive_and_preserves_sources(self):
        a, b, c, d = np.random.default_rng(7).normal(140, 5, (4, N // 2))
        keys = [
            fingerprints(w)
            for w in (
                np.r_[a, b],
                np.r_[b, c],
                np.r_[c, d],
                self.wave,
                self.wave.copy(),
                155 + self.wave / 10,
            )
        ]
        groups = group_windows(keys, ["", "", "", "patient", "", "patient"])
        self.assertEqual(len(set(groups[:3])), 1)
        self.assertEqual(len(set(groups[3:])), 1)
        self.assertNotEqual(groups[0], groups[3])
        all_groups = np.repeat(np.arange(100), 2)
        partitions = split(all_groups)
        sets = [set(all_groups[i]) for i in partitions]
        self.assertEqual(sum(map(len, sets)), len(set.union(*sets)))
        self.assertEqual(sum(map(len, partitions)), len(all_groups))

    def test_csv_only_fhr_and_missing_values(self):
        path = self.root / "input.csv"
        path.write_text("UC,FHR\n7,\n" + "unneeded,145\n" * (N - 1), encoding="utf-8")
        signal = read_wave(path)
        self.assertTrue(np.isnan(signal[0]))
        self.assertTrue(np.all(signal[1:] == 145))
        for invalid in [
            "version https://git-lfs.github.com/spec/v1\n",
            "FHR\n1\n",
            "FHR,UC\nbad,0\n" + "140,0\n" * (N - 1),
        ]:
            path.write_text(invalid, encoding="utf-8")
            with self.assertRaises(ValueError):
                read_wave(path)

    def test_manifest_validation_and_label_isolation(self):
        for row in ["aa,a.npy,0\naa,b.npy,1", "aa,../b.npy,0", "aa,,0"]:
            self.manifest.write_text("record_id,fhr_path,label\n" + row, encoding="utf-8")
            with self.assertRaises(ValueError):
                read_rows(self.manifest, self.root)
        self.manifest.write_text("record_id,fhr_path,label\naa,a.npy,ignore", encoding="utf-8")
        self.assertEqual(set(read_rows(self.manifest, self.root)[0]), {"record_id", "path"})
        with self.assertRaises(ValueError):
            read_rows(self.manifest, self.root, training=True)

    def test_segment_contract_and_extreme_inputs(self):
        p = np.zeros((3, N))
        p[0] = 1
        for x in [np.full(N, np.nan), np.full(N, np.inf), np.full(N, 120.0), self.wave]:
            features, tokens = extract(x, p)
            self.assertTrue(np.isfinite(list(features.values())).all())
            self.assertTrue(np.isfinite(tokens).all())
            self.assertTrue(np.isfinite(patches(x)).all())
            self.assertEqual(features["seg_1_mass"], 0.0)
        for bad in [p.T, p * 2, p * np.nan]:
            with self.assertRaises(ValueError):
                extract(self.wave, bad)

    def test_ties_constant_predictions_and_metrology(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(metrics(y, y)["normalized_mcc"], 1.0)
        self.assertEqual(metrics(y, 1 - y)["normalized_mcc"], 0.0)
        tie = metrics(y, np.full(4, 0.5))
        self.assertEqual((tie["auroc"], tie["normalized_mcc"]), (0.5, 0.5))
        self.assertAlmostEqual(tie["f1"], 2 / 3)
        self.assertAlmostEqual(metrics(y, [0.1, 0.4, 0.35, 0.8])["auroc"], 0.75)
        with self.assertRaises(ValueError):
            metrics(y, [0, np.nan, 1, 0])

    def test_tree_cut_equality_on_discrete_features(self):
        x = np.repeat([[0.0], [1.0]], 80, axis=0)
        y = x[:, 0].astype(int)
        m = fit_trees(x, y, seed=41, rounds=4, depth=2)
        np.testing.assert_array_equal(predict_trees(m, x) > 0, y)

    def test_cache_integrity(self):
        from task3.train import load_waves

        np.save(self.root / "a.npy", self.wave)
        self.manifest.write_text("record_id,fhr_path,label\na,a.npy,1\n", encoding="utf-8")
        cache = self.root / "x.npz"
        prepare(self.manifest, self.root, cache, workers=1)
        with np.load(cache) as data:
            digest = str(data["wave_sha256"])
        np.testing.assert_array_equal(load_waves(cache, digest)[0], self.wave)
        np.save(cache.with_suffix(".waves.npy"), self.wave[None, :] + 1)
        with self.assertRaises(ValueError):
            load_waves(cache, digest)

    def test_released_model_and_manifest(self):
        self.assertTrue(DEFAULT_MODEL.is_file())
        predictor = RiskModel()
        batch = predictor.predict([self.wave, np.zeros(N), self.wave[::-1]])
        self.assertAlmostEqual(
            predictor.run(self.wave)["risk_probability"], batch[0]["risk_probability"], places=6
        )
        self.assertEqual(batch[1]["risk_probability"], predictor.prior)
        np.save(self.root / "a.npy", self.wave)
        self.manifest.write_text("record_id,fhr_path\nz,a.npy\na,a.npy\n", encoding="utf-8")
        output = predict_manifest(self.manifest, self.root, self.root)
        self.assertEqual(output.relative_to(self.root).as_posix(), "task3/classification.jsonl")
        records = [json.loads(line) for line in output.read_text().splitlines()]
        self.assertEqual([obj["record_id"] for obj in records], ["z", "a"])
        for obj in records:
            self.assertEqual(set(obj), {"record_id", "risk_probability", "risk_class"})
            self.assertTrue(0 <= obj["risk_probability"] <= 1)
            self.assertEqual(obj["risk_class"], int(obj["risk_probability"] >= 0.5))
        before = output.read_bytes()
        np.save(self.root / "a.npy", self.wave[:-1])
        with self.assertRaises(ValueError):
            predict_manifest(self.manifest, self.root, self.root)
        self.assertEqual(output.read_bytes(), before)
