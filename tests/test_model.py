from pathlib import Path
import unittest

import numpy as np
import yaml

from movement_test.model import LandingModel, ModelMismatch


def initial_prior():
    path = Path(__file__).resolve().parents[1] / "config" / "lms.yaml"
    return np.array(yaml.safe_load(path.read_text())["/**"]["ros__parameters"]["initial_weights"]).reshape(4, 17)


class TestModel(unittest.TestCase):
    def setUp(self):
        self.model = LandingModel(initial_prior(), 0.1, 0.04)
        self.sent = []

    def publish(self, xy, down):
        self.sent.append((xy.copy(), down))

    def step(self, k, x, speed=0.):
        self.model.step(0.1*k, np.array([x, 0.]), np.array([speed, 0.]), self.publish)

    def test_update_uses_aruco_displacement_and_applied_xy(self):
        for k in range(3):
            self.step(k, -1.)
        xy, down = self.sent[-1]
        self.assertEqual([v for _, v in self.sent], [0., 0., 0.2])
        np.testing.assert_allclose(xy, [.05, 0])
        features, predicted = self.model.pending
        np.testing.assert_allclose(features[10:12], xy / .5)
        w = self.model.weights.copy()
        error = np.array([.01/.05, 0., .02/.5, 0.]) - predicted
        self.step(3, -.99, .02)
        np.testing.assert_allclose(self.model.weights,
                                   w + .04*np.outer(error, features)/(.001 + features @ features))
        self.assertLessEqual(np.linalg.norm(self.sent[-1][0] - xy), .050000001)

    def test_gap_restarts_and_outlier_aborts(self):
        for k in range(3):
            self.step(k, 1.)
        with self.assertRaises(ModelMismatch):
            self.step(3, 2.)
        self.assertEqual(len(self.sent), 3)
        self.step(6, 2.)
        self.assertEqual(self.sent[-1][1], 0.)
        self.assertIsNone(self.model.pending)
