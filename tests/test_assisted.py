import sqlite3
import unittest
from collections import Counter
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import torch
from pyproj import Transformer

from skier.free import examples, training_windows
from skier.recent import TRAIN, VALIDATION
from terrain import ORIGIN


class AssistedTraining(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE runs(run_id, split, resort, day);
            CREATE TABLE assessed(run_id, seq, time_s, observed, eligible,
                                  speed_mps, bearing_deg, lon, lat);
        """)
        self.xy = Transformer.from_crs(3157, 4326, always_xy=True).transform(*ORIGIN)

    def add(self, mask, day=None):
        self.db.execute(
            "INSERT INTO runs VALUES (?, 'train', 'Cypress Mountain', ?)",
            (mask, day or min(TRAIN)),
        )
        for i, observed in enumerate(mask):
            self.db.execute(
                "INSERT INTO assessed VALUES (?,?,?,?,1,?,?,?,?)",
                (mask, i, i, int(observed), 10 + i, 90 - 12 * i, *self.xy),
            )

    def test_history_stays_measured(self):
        for mask in ("1111", "1110", "1101", "1100", "1010", "0111", "0011"):
            self.add(mask)
            for assisted in (False, True):
                windows = list(training_windows(self.db, mask, assisted))
                self.assertEqual(
                    len(windows),
                    int(mask.startswith("11") if assisted else mask == "1111"),
                )

    def test_full_includes_alternating_gps_and_reconstructed_states(self):
        self.add("1010")
        self.add("0101")
        self.add("1111", min(VALIDATION))
        self.db.execute(
            "UPDATE assessed SET speed_mps=16, bearing_deg=102 WHERE observed=0"
        )
        counts = Counter()

        class Site:
            def features(self, pos, current, previous):
                return np.r_[current, previous]

        with patch("skier.free.connect", side_effect=lambda _: nullcontext(self.db)):
            x, y, speed = examples(Site(), TRAIN, full=True, counts=counts)
            validation = examples(Site(), VALIDATION)
        self.assertEqual(counts, {"0101": 1, "1010": 1})
        self.assertEqual(len(validation[0]), 1)
        torch.testing.assert_close(x[:, :2].norm(dim=1), torch.tensor([11., 16.]))
        self.assertEqual(y.tolist(), [7, 5])
        self.assertEqual(speed.tolist(), [0.25, 1.0])

    def test_quality_rejection_breaks_a_window(self):
        self.add("1101")
        self.db.execute("UPDATE assessed SET eligible=0 WHERE seq=2")
        self.assertFalse(list(training_windows(self.db, "1101", True)))
        self.assertFalse(list(training_windows(self.db, "1101", True, full=True)))

    def test_reconstruction_changes_targets_only(self):
        self.add("1111")
        self.add("1110")
        self.add("1101", min(VALIDATION))
        self.db.execute(
            "UPDATE assessed SET speed_mps=16, bearing_deg=102 WHERE observed=0"
        )
        counts = Counter()

        class Site:
            def features(self, pos, current, previous):
                return np.r_[pos, current, previous]

        with patch("skier.free.connect", side_effect=lambda _: nullcontext(self.db)):
            x, y, speed = examples(Site(), TRAIN, assisted=True, counts=counts)
            original = examples(Site(), TRAIN)
        self.assertEqual(counts, {"1111": 1, "1110": 1})
        self.assertEqual(len(original[0]), 1)
        torch.testing.assert_close(x[0], x[1])
        torch.testing.assert_close(x[1], original[0][0])
        self.assertEqual(y.tolist(), [3, 7])
        self.assertEqual(speed.tolist(), [1.0, 0.25])


class PairedComparison(unittest.TestCase):
    def test_swapped_success_is_counted(self):
        from skier.compare_assisted import changes

        a = {"a": {"clear": True}, "b": {"clear": False}}
        b = {"a": {"clear": False}, "b": {"clear": True}}
        self.assertEqual(
            changes(a, b, "clear"),
            {"measured": 1, "assisted": 1, "gained": 1, "lost": 1, "attempts": 2},
        )
        with self.assertRaises(ValueError):
            changes(a, {"a": b["a"]}, "clear")
