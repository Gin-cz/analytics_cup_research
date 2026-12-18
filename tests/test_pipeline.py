"""Run with python -m unittest discover -s tests. No match files or GPUs required."""

import unittest

import numpy as np
import torch

from src.analysis import select_draw
from src.data import DEV, TEST, TRAIN
from src.defense import WEIGHTS, evaluate
from src.generators import GENERATORS, Condition
from src.planner import CONTROLS, exclusion, rank, scenarios
from src.train import batches


class ForecastTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.data = dict(
            x=torch.randn(2, 172, 23, 2),
            detect=torch.ones(2, 172, 23, dtype=torch.bool),
            actor=torch.tensor([8, 8]),
            target=torch.tensor([-1, 0]),
            action=torch.tensor([0, 1]),
        )
        self.inputs, self.y, self.mask = next(batches(self.data, 2))

    def test_split_and_history(self):
        self.assertEqual([len(s) for s in [TRAIN, DEV, TEST]], [16, 3, 1])
        self.assertEqual(len(set(TRAIN + DEV + TEST)), 20)
        self.data["x"][:, 108:] = float("nan")
        self.data["detect"][:, 108:] = False
        new, _, _ = next(batches(self.data, 2))
        for a, b in zip(new, self.inputs):
            torch.testing.assert_close(a, b)

    def test_training_objectives(self):
        for name, cls in GENERATORS.items():
            with self.subTest(name=name):
                model = cls()
                model.calibrate([(self.inputs, self.y, self.mask)])
                if model.epochs:
                    loss = model.loss(self.inputs, self.y, self.mask)
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    for p in model.parameters():
                        if p.requires_grad:
                            self.assertTrue(p.grad is not None and p.grad.isfinite().all())
                        else:
                            self.assertIsNone(p.grad)

    @torch.no_grad()
    def test_replay_and_carry_invariance(self):
        for name, cls in GENERATORS.items():
            with self.subTest(name=name):
                model = cls().eval()
                noise = model.noise(2, torch.Generator().manual_seed(3))
                pred = model.generate(self.inputs, noise)
                self.assertEqual(pred.shape, (2, 64, 23, 2))
                self.assertTrue(pred.isfinite().all())
                torch.testing.assert_close(pred, model.generate(self.inputs, noise))
                changed = self.inputs._replace(receiver=torch.tensor([4, 4]))
                other = model.generate(changed, noise)
                torch.testing.assert_close(pred[0], other[0])
                self.assertFalse(torch.allclose(pred[1], other[1]))
                if model.noise_shape != (0,):
                    self.assertFalse(torch.allclose(pred, model.generate(self.inputs, -noise)))

    @torch.no_grad()
    def test_response_reference(self):
        one = Condition(*(v[1:] for v in self.inputs))
        offsets = torch.zeros(2, 21, 2)
        offsets[1, 5:, 0] = torch.linspace(0, 2, 16)
        for name, cls in GENERATORS.items():
            with self.subTest(name=name):
                model = cls().eval()
                if not callable(model.react):
                    continue
                z = model.noise(1, torch.Generator().manual_seed(9))
                shift = model.react(one, z, 16, offsets)
                self.assertEqual(shift.shape, (2, 20, 23, 2))
                self.assertTrue(shift.isfinite().all())
                torch.testing.assert_close(shift[0], torch.zeros_like(shift[0]), atol=1e-5, rtol=0)


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.meta = dict(actor=8, receiver=0, defender=16, goal=0, gka=4, gkd=11)
        self.profile = np.tile([8.0, 4.0, 5.0], (22, 1))
        self.base = np.zeros((21, 23, 2))
        self.base[:, :22, 0] = np.arange(22) * 3 + 15
        self.base[:, :, 1] = 34
        self.base[:, 22] = self.base[:, 8]

    def test_same_run_and_prefix(self):
        self.assertEqual(len(CONTROLS), 3120)

        def react(offsets):
            return np.broadcast_to(offsets[:, 1:, None], (len(offsets), 20, 23, 2))

        controls = [(2, 0, 0.5, 1.0), (14, 90, 0.25, 0.5)]
        fixed, paired = scenarios(self.base, self.profile, 16, controls, react)
        np.testing.assert_array_equal(fixed[:, :, 16], paired[:, :, 16])
        for i, (start, *_) in enumerate(controls, 1):
            np.testing.assert_array_equal(paired[i, : start + 1], self.base[: start + 1])
            np.testing.assert_array_equal(fixed[i, :, 22], self.base[:, 22])
            self.assertTrue(np.any(paired[i, :, 22] != self.base[:, 22]))

    def test_score_and_support(self):
        history = self.base[:6]
        for level in (0, 0.5, 1):
            result = evaluate(self.base, history, self.profile, self.meta, 8, 0, level)
            np.testing.assert_allclose(result["gap"], result["parts"] @ WEIGHTS)
            self.assertTrue(((result["gap"] >= 0) & (result["gap"] <= 100)).all())
        self.assertFalse(exclusion(self.base, self.meta))
        self.base[10:, 22] = self.base[10:, 0]
        self.assertEqual(exclusion(self.base, self.meta), "new_control")
        self.base[10:, 16, 0] = -1
        self.assertEqual(exclusion(self.base, self.meta), "boundary")

    def test_early_reception_shortens_fixed_search(self):
        worlds = np.broadcast_to(self.base, (1, 9, 21, 23, 2)).copy()
        worlds[0, -1, 18:, 22] = worlds[0, -1, 18:, 0]
        self.assertEqual(select_draw(worlds, self.meta, False)[-1], [1])
        self.assertEqual(select_draw(worlds, self.meta, True)[-1], [])
        with self.assertRaises(ValueError):
            select_draw(worlds, self.meta, True, draw=2)

    def test_ranking_uses_common_support_and_keeps_ties(self):
        result, weights = rank([6, 2, None, 4], [6, 10, 0, 9])
        self.assertEqual(result["winner"], 0)
        self.assertEqual(result["feasible"], 2)
        self.assertEqual([w["winner_index"] for w in weights[::10]], [1, 0])
        self.assertAlmostEqual(weights[5]["default_regret"], 0)
        fixed, weights = rank([6, 3, None], None)
        self.assertEqual(fixed["winner"], 1)
        self.assertEqual(weights, [])
