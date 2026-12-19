"""CPU checks for shared-noise interventions. No match files needed."""

import unittest

import numpy as np
import torch

from src.analysis import common_draw, level_scores, sweep
from src.defense import evaluate_event
from src.generators import Condition, EVENT_MODELS
from src.generators.attack import Attack, interpolate
from src.interventions import PATHS, endpoints, path_gap
from src.train import batches


class InterventionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(4)
        self.meta = dict(actor=8, defender=16, gka=4, gkd=11, goal=0,
                         shirts=[19, 2, 12, 9, 13, 14, 29, 7, 17, 24, 26] + list(range(11)))
        self.base = Condition(
            torch.randn(1, 108, 23, 2), torch.ones(1, 108, 23, dtype=torch.bool),
            torch.tensor([8]), torch.tensor([0]), torch.tensor([1.0]),
        )
        self.levels = torch.arange(9) / 8

    def request(self, name):
        return interpolate(self.base, *endpoints(name, self.meta), self.levels)

    def test_attack_and_release(self):
        switch = self.request("switch-receiver")
        torch.testing.assert_close(switch.receiver[:, 0], 1 - self.levels)
        torch.testing.assert_close(switch.receiver[:, 5], self.levels)
        for name in PATHS:
            c = self.request(name)
            torch.testing.assert_close(c.receiver.sum(1), c.action[:, 1])
            torch.testing.assert_close(c.action[:, :3].sum(1), torch.ones(9))
            if name.endswith("timing"):
                torch.testing.assert_close(c.action[:, 3], self.levels + 0.5)
            if name.endswith("shot"):
                self.assertEqual(float(c.receiver[-1].sum()), 0.0)
                target = Attack(c.receiver, c.action).destination(c.history)
                torch.testing.assert_close(target[-1, 0], torch.tensor([-52.5, 0.0]))
        for shirt in (13, 17, 19, 99):
            with self.assertRaises(ValueError):
                endpoints("switch-receiver", self.meta, 19, shirt)
        self.assertEqual(endpoints("switch-receiver", self.meta, 19, 7)[1]["receiver"], 7)

    def test_training_labels_and_gradients(self):
        data = dict(x=torch.randn(3, 172, 23, 2), actor=torch.tensor([8] * 3),
                    detect=torch.ones(3, 172, 23, dtype=torch.bool),
                    target=torch.tensor([-1, 0, -1]), action=torch.arange(3),
                    release=torch.tensor([0, 5, 15]))
        c, y, m = next(batches(data, 3))
        self.assertEqual(c.receiver.sum(1).tolist(), [0.0, 1.0, 0.0])
        self.assertEqual(c.action[:, 3].tolist(), [0.0, 0.5, 1.5])
        for cls in EVENT_MODELS.values():
            model = cls()
            model.calibrate([(c, y, m)])
            loss = model.loss(c, y, m)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for p in model.parameters():
                if p.requires_grad:
                    self.assertTrue(p.grad is not None and p.grad.isfinite().all())

    @torch.no_grad()
    def test_same_noise_and_consistent_endpoints(self):
        origin = np.zeros((23, 2))
        for cls in EVENT_MODELS.values():
            model = cls().eval()
            shared = {}
            for name in PATHS:
                pair = endpoints(name, self.meta)
                xy, z = sweep(model, self.base, origin, pair, draws=2)
                self.assertEqual(xy.shape[1:], (9, 65, 23, 2))
                self.assertTrue(np.isfinite(xy).all())
                for index, event in zip((0, -1), pair):
                    key = event["kind"], event["receiver"], event["seconds"]
                    if key in shared:
                        np.testing.assert_allclose(shared[key], xy[:, index], atol=1e-4, rtol=0)
                    shared[key] = xy[:, index]
                self.assertTrue(np.all(np.linalg.norm(np.diff(xy[0], axis=0), axis=(1, 3)) > 0))
                # Rerun the midpoint independently, with the same draw.
                c = self.request(name)
                mid = model.generate(Condition(*(v[4:5] for v in c)), z[:1])
                world = mid + mid.new_tensor([52.5, 34.0])
                np.testing.assert_allclose(xy[0, 4, 1:], world[0].numpy(), atol=2e-4)
            if callable(model.react):
                for name in ("switch-receiver", "pass-shot"):
                    c = Condition(*(v[-1:] for v in self.request(name)))
                    change = model.react(c, z[:1], 16, torch.zeros(2, 21, 2))
                    torch.testing.assert_close(change, torch.zeros_like(change), atol=2e-5, rtol=0)

    def test_shared_draw_even_when_no_draw_supports_all_plans(self):
        reports = [
            dict(worlds=range(3), scorable=[2], preferred=[2]),
            dict(worlds=range(3), scorable=[1, 2], preferred=[1]),
            dict(worlds=range(3), scorable=[3], preferred=[3]),
        ]
        self.assertEqual(common_draw(reports), 2)

    def test_conditional_scoring_and_support(self):
        scene = np.zeros((21, 23, 2))
        scene[:, :, 1] = 34
        scene[:, :, 0] = np.arange(23) * 3 + 12
        scene[:, 22] = scene[:, 8]
        hist = scene[:6].copy()
        profile = np.tile([8.0, 4.0, 5.0], (22, 1))
        a, b = endpoints("switch-receiver", self.meta)
        meta = dict(self.meta, start_event=a, end_event=b)
        ga, gb = [evaluate_event(scene, hist, profile, meta, ev)["gap"] for ev in (a, b)]
        np.testing.assert_allclose(path_gap(scene, hist, profile, meta, .25), .75 * ga + .25 * gb)
        tracks = np.repeat(scene[None], 9, axis=0)
        tracks[1, 10, 22, 0] = -1
        rows = list(level_scores(tracks, hist, profile, meta))
        self.assertIsNotNone(rows[0]["mean_gap_2s"])
        self.assertIsNone(rows[1]["mean_gap_2s"])
        self.assertIsNone(rows[1]["gap_10"])
        self.assertEqual(rows[1]["last_valid_frame"], 9)
