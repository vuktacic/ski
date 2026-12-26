from pathlib import Path
import sqlite3
import unittest
from types import SimpleNamespace
from dataset.build import Run, insert, classify
from dataset.loader import fixes, windows, policy_history
from dataset.report import continuity


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(Path("dataset/schema.sql").read_text())
        self.p = [(t, 0.0, t * 0.0001, 110.0, 90.0, 10.0) for t in (0, 1, 3, 4)]
        self.fake = dict(
            time=2,
            after_index=1,
            east_m=10,
            north_m=0,
            east_mps=10,
            north_mps=0,
            bearing_deg=90,
            heading_risk_deg=2,
        )

    def store(self, points, estimates):
        net = SimpleNamespace(
            ck={"patterns": [(1, 2, 1)]}, name="mock", gaps=lambda p, c: iter(estimates)
        )
        run = Run("slopes", "session", 1, "day", None, "train", points, points)
        insert(self.db, run, net)
        self.db.commit()
        return run.key

    def test_future_fix_never_enters_history(self):
        rid = self.store(self.p, [self.fake])
        self.assertEqual(len(list(fixes(self.db, rid))), 4)
        self.assertFalse(list(windows(self.db, rid, 3)))
        rows = next(windows(self.db, rid, 5, assisted=True))
        self.assertEqual(rows[2]["observed"], 0)
        self.assertIsNone(rows[2]["altitude_m"])
        self.assertEqual(rows[2]["left_index"], 1)
        self.assertIsNone(policy_history(self.db, rid, 3, 3))
        self.assertEqual(
            [r["time_s"] for r in policy_history(self.db, rid, 2, 2)], [0, 1]
        )

    def test_duplicate_and_empty(self):
        p = [self.p[0], self.p[0], self.p[1]]
        rid = self.store(p, [])
        self.assertEqual(len(list(fixes(self.db, rid))), 3)
        self.assertEqual(classify(p, 0, []), "duplicate")
        self.assertFalse(list(windows(self.db, rid, 3)))

    def test_no_gps(self):
        rid = self.store([], [])
        self.assertEqual(list(fixes(self.db, rid)), [])
        self.assertEqual(
            self.db.execute("select source_count from runs").fetchone()[0], 0
        )

    def test_invalid_insert_rejected(self):
        with self.assertRaises(ValueError):
            self.store(self.p, [dict(self.fake, time=3)])

    def test_window_count(self):
        rows = [
            dict(time_s=t, speed_mps=10, bearing_deg=0, run_id="a") for t in range(14)
        ]
        self.assertEqual(continuity(rows)["windows"], 2)
        self.assertEqual(continuity(rows)["long_s"], 13)
        rows[6]["speed_mps"] = 0
        self.assertEqual(continuity(rows)["windows"], 0)
