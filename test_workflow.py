from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from data import CLASSES, ELEMENTS, FEATURES, SCHEMA, align_well, features, folds, permute_history, prepare, transform
from explain import explain_fold
from models import PARAMETERS, SequenceModel
from synthetic import to_sqlite

DATA = Path(__file__).resolve().parent / "data"


class ExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base, cls.windows, cls.meta = prepare(DATA)

    def test_example(self):
        self.assertEqual(self.base.shape, (1532, 33))
        self.assertEqual(self.windows.shape, (1484, 31))
        self.assertEqual(self.meta.well.nunique(), 16)
        self.assertEqual(self.meta.label.value_counts().reindex(CLASSES).tolist(), [165, 534, 580, 205])
        self.assertTrue((np.diff(self.windows) >= 0).all())
        self.assertEqual((self.meta.padding > 0).sum(), 580)
        self.assertEqual(len(set(FEATURES)), 53)
        self.assertTrue(self.meta.well.str.startswith("SYN-").all())

    def test_csv_database_equivalence(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "example.sqlite"
            to_sqlite(DATA, path)
            base, win, meta = prepare(path)
            np.testing.assert_array_equal(self.base, base)
            np.testing.assert_array_equal(self.windows, win)
            pd.testing.assert_frame_equal(self.meta, meta)

    def test_alignment(self):
        e = pd.DataFrame(1., index=range(9), columns=ELEMENTS)
        e["md"] = [1, 2, 2, 3, 4, 5, 6, 13, 14]
        e.loc[[3, 7], "Na"] = np.nan
        g = pd.DataFrame({"md": [0, 0, 2, 2, 3.1, 6, 13, 14], "GR": [50, 50, 70, 80, 61, 71, 12, 15]})
        layers = pd.DataFrame([["A", 0, 6, "L112"], ["A", 5, 14, "L111"]], columns=SCHEMA["layers"])
        md, vals, y, windows = align_well(e, g, layers)
        np.testing.assert_array_equal(md, [1, 4, 5, 6, 14])
        np.testing.assert_array_equal(vals[:, -1], [50, 61, 61, 71, 15])
        np.testing.assert_array_equal(y, [1, 1, -1, 2, -1])
        np.testing.assert_array_equal(windows[1], np.ones(31))
        np.testing.assert_array_equal(windows[3, -3:], [1, 2, 3])
        np.testing.assert_array_equal(windows[4], np.full(31, 4))

    def test_ratios(self):
        base = np.ones((1, 33))
        base[0, ELEMENTS.index("Co")] = 0
        actual = features(base)[0]
        self.assertAlmostEqual(actual[FEATURES.index("Ni/Co")], np.log1p(100), places=6)
        self.assertAlmostEqual(actual[51], np.log1p(3 / 4.000001), places=6)

    def test_held_out_and_shuffling(self):
        coverage = np.zeros(len(self.meta), int)
        for _, tr, va, te in folds(self.meta):
            groups = [set(self.meta.well.iloc[i]) for i in (tr, va, te)]
            self.assertEqual(list(map(len, groups)), [9, 3, 4])
            self.assertEqual(len(set.union(*groups)), 16)
            coverage[te] += 1
            x, stats = transform(self.base, self.windows, tr)
            altered = self.base.copy()
            altered[np.unique(self.windows[te])] *= 3
            x2, stats2 = transform(altered, self.windows, tr)
            self.assertEqual(stats, stats2)
            np.testing.assert_array_equal(x[tr], x2[tr])
        np.testing.assert_array_equal(coverage, np.ones(len(self.meta)))
        shuffled = permute_history(x, self.meta.row_id)
        np.testing.assert_array_equal(shuffled[:, -1], x[:, -1])
        np.testing.assert_array_equal(np.sort(shuffled[:, :-1], axis=1), np.sort(x[:, :-1], axis=1))
        self.assertTrue(np.any(shuffled != x))

    def test_capacity(self):
        for name, n in PARAMETERS.items():
            self.assertEqual(sum(p.numel() for p in SequenceModel(name).parameters()), n)

    def test_interactions(self):
        k, tr, _, te = next(folds(self.meta))
        x = np.zeros((len(self.meta), 31, 53), dtype=np.float32)
        ni, ratio = FEATURES.index("Ni"), FEATURES.index("Ni/Co")
        x[te, -1, ni] = x[te, -1, ratio] = 1

        def f(z):
            a = .1 * z[:, -1, ni] * z[:, -1, ratio]
            return np.stack([.25 + a, .25 - a, .25 + 0 * a, .25 + 0 * a], axis=1)

        result = explain_fold(f, x, self.meta, tr, te, k, True)
        self.assertEqual(len(result), 420)
        rows = result[result.output_class == "L113"]
        for level in ("feature", "feature_pair", "group_pair"):
            self.assertAlmostEqual(rows.loc[rows.level == level, "value"].sum(), .1, places=6)


if __name__ == "__main__":
    unittest.main()
