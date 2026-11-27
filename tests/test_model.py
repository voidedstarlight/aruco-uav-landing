from pathlib import Path
import unittest

import numpy as np
import yaml

from aruco_uav_landing.model import DESCENT_RATE, LandingModel, ModelMismatch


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
            self.step(k, -.4)
        xy, down = self.sent[-1]
        self.assertEqual([v for _, v in self.sent], [0., 0., DESCENT_RATE])
        np.testing.assert_allclose(xy, [.05, 0])
        features, predicted = self.model.pending
        np.testing.assert_allclose(features[10:12], xy / .5)
        w = self.model.weights.copy()
        error = np.array([.01/.05, 0., .02/.5, 0.]) - predicted
        self.step(3, -.39, .02)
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

    def test_variable_mu_uses_only_consecutive_aligned_feedback(self):
        self.model = LandingModel(initial_prior(), .1, .04, mu_max=.06)
        for k in range(3):
            self.step(k, 0.)
        feature = np.zeros(17)
        feature[-1] = 1.

        def feedback(k, speed):
            self.model.pending = feature, np.zeros(4)
            self.step(k, 0., speed)
            return self.model.last_mu

        self.assertEqual(feedback(3, .5), .04)
        self.assertAlmostEqual(feedback(4, .1), .048)
        self.assertEqual(feedback(5, -.5), .04)
        before = self.model.weights.copy()
        self.assertEqual(feedback(6, -.5), .06)
        self.assertAlmostEqual(self.model.weights[2, -1] - before[2, -1], -.06/1.001)
        self.step(8, 0., -.5)  # A gap invalidates the preceding one-step prediction.
        self.assertIsNone(self.model.last_mu)
        self.assertEqual(feedback(9, -.5), .04)
        self.model.record_hold()
        self.assertIsNone(self.model.previous_error)
        self.model.reset()
        self.assertIsNone(self.model.last_mu)

    def test_parameter_bounds_and_frozen_prior(self):
        for kwargs in (dict(mu_max=.03), dict(mu_max=2.), dict(mu_max=np.nan),
                       dict(command_regularization=0.), dict(approach_time_s=np.inf)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                LandingModel(initial_prior(), .1, .04, **kwargs)
        self.model = LandingModel(initial_prior(), .1, 0., mu_max=.04)
        for k in range(8):
            self.step(k, .01*k, .1)
        self.assertEqual(self.model.last_mu, 0.)
        np.testing.assert_array_equal(self.model.weights, self.model.initial)

    def test_outside_radial_gate_guides_without_descent(self):
        for k in range(3):
            self.model.step(k * .1, np.array([.3, .3]), np.zeros(2), self.publish)
        xy, down = self.sent[-1]
        self.assertTrue((xy < 0).all())
        self.assertEqual(down, 0.)

    def test_reversed_or_weak_gain_blocks_publication(self):
        for factor in (-1., .05, 0.):
            self.model.reset()
            self.model.weights[:, 10:12] *= factor
            for k in range(2):
                self.step(k, 0.)
            with self.assertRaises(ModelMismatch):
                self.step(2, 0.)

    def test_displacement_scaled_to_nominal_interval(self):
        self.model = LandingModel(initial_prior(), .2, 0.)
        for t in (0., .18, .40, .68):
            self.model.step(t, np.array([.5*t, 0.]), np.array([.5, 0.]), self.publish)
        features, _ = self.model.pending
        np.testing.assert_allclose(features[6:10], [1., 0., 1., 0.])
