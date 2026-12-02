"""Модульні тести MouseID (запуск: python -m unittest -v)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mouseid.collector import MouseEvent, MOVE, PRESS, RELEASE, load_events, save_events
from mouseid.features import extract_features, stroke_kinematics, FEATURE_NAMES
from mouseid.identifier import Identifier, analyse
from mouseid.preprocessing import segment, clean_events
from mouseid.profiles import ProfileDatabase
from mouseid.simulator import generate_session, random_user
from mouseid.stats_methods import (describe, mahalanobis, welch_t_test,
                                   redundant_features, shrunk_covariance,
                                   correlation_matrix)


class TestStatistics(unittest.TestCase):
    def test_describe(self):
        d = describe(np.array([[1.0, 10], [3.0, 10]]))
        np.testing.assert_allclose(d["mean"], [2, 10])
        np.testing.assert_allclose(d["var"], [2, 0])
        self.assertAlmostEqual(d["cv"][0], np.sqrt(2) / 2)

    def test_mahalanobis_identity(self):
        self.assertAlmostEqual(mahalanobis([3, 4], [0, 0], np.eye(2)), 5.0)

    def test_shrunk_covariance_invertible(self):
        x = np.random.default_rng(0).normal(size=(5, 16))   # n < p
        self.assertTrue(np.all(np.linalg.eigvalsh(shrunk_covariance(x)) > 0))

    def test_t_test(self):
        rng = np.random.default_rng(1)
        _, p_same = welch_t_test(rng.normal(0, 1, 200), rng.normal(0, 1, 200))
        _, p_diff = welch_t_test(rng.normal(0, 1, 200), rng.normal(1, 1, 200))
        self.assertGreater(p_same, 0.01)
        self.assertLess(p_diff, 0.001)

    def test_redundant(self):
        a = np.arange(10.0)
        x = np.column_stack([a, 2 * a + 1, np.sin(a)])
        self.assertEqual(redundant_features(x), [1])

    def test_one_feature_edge_cases(self):
        np.testing.assert_allclose(describe([1.0, 2.0])["mean"], [1.5])
        np.testing.assert_allclose(correlation_matrix([1.0, 2.0, 3.0]), [[1.0]])
        self.assertEqual(redundant_features([1.0, 2.0, 3.0]), [])
        cov = shrunk_covariance([1.0, 2.0, 3.0])
        self.assertEqual(cov.shape, (1, 1))
        self.assertGreater(cov[0, 0], 0.0)


class TestPreprocessing(unittest.TestCase):
    def test_clean_duplicates(self):
        ev = [MouseEvent(MOVE, 0.0, 1, 1), MouseEvent(MOVE, 0.01, 1, 1),
              MouseEvent(MOVE, 0.02, 2, 2)]
        self.assertEqual(len(clean_events(ev)), 2)

    def test_segmentation_by_pause_and_click(self):
        ev = [MouseEvent(MOVE, i * 0.01, i * 10, 0) for i in range(10)]
        ev += [MouseEvent(MOVE, 1.0 + i * 0.01, i * 10, 50) for i in range(10)]
        ev += [MouseEvent(PRESS, 1.2, 90, 50, "left"), MouseEvent(RELEASE, 1.3, 90, 50, "left")]
        s = segment(ev)
        self.assertEqual(len(s.strokes), 2)
        self.assertEqual(len(s.clicks), 1)
        self.assertAlmostEqual(s.clicks[0].duration, 0.1)

    def test_kinematics_straight_line(self):
        stroke = np.array([[i * 0.01, i * 5.0, 0.0] for i in range(20)])
        k = stroke_kinematics(stroke)
        np.testing.assert_allclose(k["v"], 500.0)
        self.assertAlmostEqual(k["straight"], 1.0)


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(7)
        cls.rng = rng
        cls.u1, cls.u2 = random_user("A", rng), random_user("B", rng)
        cls.db = ProfileDatabase(Path(tempfile.mkdtemp()) / "p.json")
        cls.idf = Identifier(cls.db)
        for u in (cls.u1, cls.u2):
            cls.idf.enroll(u.name, [generate_session(u, rng) for _ in range(10)])

    def test_feature_vector(self):
        vec, _, _ = analyse(generate_session(self.u1, self.rng))
        self.assertEqual(vec.shape, (len(FEATURE_NAMES),))
        self.assertTrue(np.all(np.isfinite(vec)))

    def test_too_short_session(self):
        with self.assertRaises(ValueError):
            extract_features(segment(generate_session(self.u1, self.rng, n_moves=3)))

    def test_identify_genuine(self):
        hits = sum(self.idf.identify(generate_session(self.u1, self.rng)).user == "A"
                   for _ in range(5))
        self.assertGreaterEqual(hits, 4)

    def test_verify_impostor_rejected(self):
        rejected = sum(not self.idf.verify("A", generate_session(self.u2, self.rng)).accepted
                       for _ in range(5))
        self.assertGreaterEqual(rejected, 4)

    def test_database_persistence(self):
        db2 = ProfileDatabase(self.db.path)
        self.assertEqual(db2.names(), ["A", "B"])

    def test_csv_roundtrip(self):
        ev = generate_session(self.u1, self.rng, n_moves=5)
        path = Path(tempfile.mkdtemp()) / "s.csv"
        save_events(ev, path)
        self.assertEqual(len(load_events(path)), len(ev))


if __name__ == "__main__":
    unittest.main()
