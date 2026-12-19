"""CPU checks for event-specific Team Gap, without match files."""

import unittest

import numpy as np

from src.defense import WEIGHTS, evaluate, evaluate_event, rolling
from src.planner import score, search, support
from src.viewer import exposure


class EventCoverageTests(unittest.TestCase):
    def setUp(self):
        self.info = dict(actor=8, receiver=0, defender=16, goal=0, gka=4, gkd=11)
        self.profile = np.tile([8.0, 4.0, 5.0], (22, 1))
        self.x = np.zeros((21, 23, 2))
        self.x[:, :, 0] = 12 + np.arange(23) * 3
        self.x[:, :11, 1] = 48
        self.x[:, 11:22, 1] = 6
        self.x[:, 8] = self.x[:, 22] = [18, 34]
        self.x[:, 11] = [1, 34]
        self.x[11:, 22, 0] -= np.arange(1, 11) * 1.5
        self.hist = self.x[:6].copy()
        self.shot = dict(kind="shot", seconds=1.0, receiver=-1)

    def event(self, event, x=None):
        return evaluate_event(
            self.x if x is None else x, self.hist, self.profile, self.info, event
        )

    def test_old_scores_and_new_receiver(self):
        old = evaluate(self.x, self.hist, self.profile, self.info, 8, 0, 1.0)
        legacy = score(self.x, self.hist, self.profile, self.info)
        self.assertEqual(legacy, ("", rolling(old["gap"])))
        for kind, r in (("carry", -1), ("pass", 0), ("pass", 5)):
            expected = evaluate(
                self.x, self.hist, self.profile, self.info, 8, max(0, r), float(kind == "pass")
            )
            ev = self.event(dict(kind=kind, receiver=r, seconds=1.0))
            np.testing.assert_array_equal(ev["gap"], expected["gap"])
            if kind == "carry":
                self.assertIsNone(ev["pl"])
            elif r == 5:
                self.assertFalse(np.array_equal(old["pl"], ev["pl"]))
        for r in (-1, 8, 4, 15):
            with self.assertRaises(ValueError):
                self.event(dict(kind="pass", receiver=r, seconds=1.0))

    def test_shot_goal_mouth_and_keeper(self):
        ev = self.event(self.shot)
        self.assertIsNone(ev["p"])
        self.assertIsNone(ev["pl"])
        lines = ev["cl"].reshape(len(self.x), 7, 13, 2)
        np.testing.assert_allclose(lines[:, :, -1, 0], 0.0, atol=1e-12)
        self.assertTrue((np.abs(lines[:, :, -1, 1] - 34) < 3.66).all())
        self.assertEqual(len(np.unique(lines[0, :, -1, 1])), 7)
        np.testing.assert_allclose(ev["parts"] @ WEIGHTS, ev["gap"])
        best = ev["cways"].reshape(len(self.x), 7, 13).max(-1)
        loss = ev["shot_uncovered"].reshape(len(self.x), 7, 13).sum(-1)
        np.testing.assert_allclose(loss, (1 - best) / 7)
        np.testing.assert_allclose(100 * loss.sum(-1), ev["parts"][:, 0], atol=1e-10)
        field = exposure(ev, False, dict(self.info, receiver=-1))
        self.assertTrue(np.isfinite(field).all())
        away = self.x.copy()
        away[:, 11, 1] = 8
        self.assertLess(ev["parts"][-1, 0], self.event(self.shot, away)["parts"][-1, 0])

    def test_shot_time_and_causality(self):
        ev = self.event(self.shot)
        later = self.event(dict(self.shot, seconds=1.5))
        self.assertLess(later["parts"][0, 0], ev["parts"][0, 0])
        altered = self.x.copy()
        altered[11:, 16] = self.x[11:, 8]
        changed = self.event(self.shot, altered)
        np.testing.assert_array_equal(changed["gap"][:11], ev["gap"][:11])
        np.testing.assert_allclose(changed["parts"][11:, 1], ev["parts"][10, 1])
        # The goal can be at either end of the pitch.
        mirrored = self.x.copy()
        mirrored[:, :, 0] = 105 - mirrored[:, :, 0]
        reverse = evaluate_event(
            mirrored, mirrored[:6], self.profile, dict(self.info, goal=105), self.shot
        )
        np.testing.assert_allclose(reverse["gap"], ev["gap"])

    def test_planner_endpoint_and_boundary(self):
        info = dict(self.info, receiver=-1, end_event=self.shot)
        expected = rolling(self.event(self.shot)["gap"])
        self.assertEqual(score(self.x, self.hist, self.profile, info), ("", expected))
        result, _, _, _ = search(
            self.x, self.hist, self.profile, info, controls=[(2, 0, 0.5, 1.0)]
        )
        self.assertEqual(result["baseline"], expected)
        self.x[-1, 22, 0] = -0.01
        self.assertEqual(support(self.x, 8), 19)
        self.assertEqual(score(self.x, self.hist, self.profile, info), ("boundary", None))
        with self.assertRaises(ValueError):
            self.event(self.shot)
