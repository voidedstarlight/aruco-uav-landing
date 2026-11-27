import unittest
from importlib.util import find_spec

import numpy as np

from aruco_uav_landing.model import LandingModel
from tests.test_model import initial_prior


class TestPredictor(unittest.TestCase):
    @unittest.skipUnless(find_spec("clarabel") and find_spec("scipy"), "requires predictor extra")
    def test_radial_ceiling_and_abrupt_height_change(self):
        for steps in (0, 10):
            with self.subTest(steps=steps):
                model = LandingModel(initial_prior(), .125, 0., prediction_steps=steps)
                sent = []
                def update(k, limit):
                    model.step(k*.125, np.array([.5, -.5]), np.zeros(2),
                               lambda xy, down: sent.append(xy.copy()), speed_limit=limit)
                for k in range(6):
                    update(k, .15)
                self.assertLessEqual(max(np.linalg.norm(x) for x in sent), .150001)
                self.assertGreater(np.linalg.norm(sent[-1]), .12)
                self.assertLessEqual(max(np.linalg.norm(x) for x in np.diff(sent, axis=0)), .062501)
                previous = sent[-1]
                update(6, .02)
                np.testing.assert_allclose(sent[-1], .02 * previous / np.linalg.norm(previous))
                np.testing.assert_allclose(model.pending[0][10:12] * .5, sent[-1])

    def test_invalid_horizon(self):
        for steps in (-1, 1.5, True):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                LandingModel(initial_prior(), 1/6, .04, prediction_steps=steps)

    @unittest.skipUnless(find_spec("clarabel") and find_spec("scipy"), "requires predictor extra")
    def test_only_executed_move_enters_feedback(self):
        model = LandingModel(initial_prior(), 1/6, .04, prediction_steps=6)
        sent = []
        for k in range(5):
            model.step(k/6, np.array([.2, -.1]), np.zeros(2),
                       lambda xy, down: sent.append(xy.copy()))
        np.testing.assert_equal(sent[:2], np.zeros((2, 2)))
        self.assertLess(sent[2][0], 0.)
        self.assertGreater(sent[2][1], 0.)
        self.assertTrue(np.all(np.linalg.norm(np.diff(sent, axis=0), axis=1) <= .5/6 + 1e-6))
        np.testing.assert_allclose(model.pending[0][10:12] * .5, sent[-1])
        np.testing.assert_allclose(model.pending[1], model.weights @ model.pending[0])
