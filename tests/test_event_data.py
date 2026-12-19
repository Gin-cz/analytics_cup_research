"""Check event labelling and the compatibility of the original carry/pass cache."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src import data


def possession(event, start, end, kind, target="", matched=True):
    return dict(
        event_type="player_possession",
        event_id=event,
        attacking_side="right_to_left",
        period=1,
        player_id=3,
        team_id=1,
        frame_start=start,
        frame_end=end,
        end_type=kind,
        player_targeted_id=target,
        is_player_possession_end_matched=matched,
        pass_outcome="unsuccessful",
    )


class EventDataTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cache = Path(folder.name)
        self.csv = self.cache / "events.csv"
        events = [
            possession("pass", 130, 170, "pass", 6),
            possession("shot", 220, 240, "shot", 9),
            possession("early", 270, 280, "shot"),
            possession("too_short", 310, 319, "shot"),
            possession("no_target", 330, 350, "pass"),
            possession("unmatched", 360, 380, "shot", matched=False),
        ]
        with self.csv.open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(events[0]))
            writer.writeheader()
            writer.writerows(events)

    def test_release_offsets_and_legacy_selection(self):
        original = list(data.anchors(self.csv, "match"))
        new = list(data.anchors(self.csv, "match", with_events=True))
        self.assertEqual(original, [x for x in new if x[1] == 0 or x[0] == 160])
        self.assertEqual([x[1] for x in original], [0, 1])
        self.assertTrue(135 <= original[0][0] <= 150)
        self.assertEqual(
            [x[:3] for x in new[1:]],
            [(165, 1, 6), (160, 1, 6), (155, 1, 6),
             (235, 2, -1), (230, 2, -1), (225, 2, -1), (275, 2, -1)],
        )

    def test_window_masks_and_missing_coordinates(self):
        slots = {pid: i for i, pid in enumerate(list(range(1, 23)) + [0])}
        players = {i: {"team_id": 1 if i <= 11 else 2} for i in slots if i}
        x = np.zeros((460, 23, 2))
        x[:, :, 0] = np.arange(len(x))[:, None]
        x[335, 22] = np.nan  # Exclude the final shot window only.
        mask = np.ones((460, 23), dtype=bool)
        mask[230, 22] = False  # Finite but extrapolated ball position must retain its flag.
        with patch.object(data, "paths", return_value=(None, self.csv, None)), patch.object(
            data, "meta_for", return_value=(players, None)
        ), patch.object(data, "tracking", return_value=(slots, x, mask, np.ones(len(x)))):
            data.one("match", None, self.cache, with_events=True)
        with np.load(self.cache / "match.npz") as z:
            np.testing.assert_array_equal(z["release"], [0, 5, 10, 15, 5, 10, 15])
            np.testing.assert_array_equal(z["action"], [0, 1, 1, 1, 2, 2, 2])
            np.testing.assert_array_equal(z["target"], [-1, 5, 5, 5, -1, -1, -1])
            np.testing.assert_array_equal(z["ids"][5], list(slots))
            self.assertEqual(z["actor"][5], 2)
            self.assertFalse(z["detect"][5, 107, 22])
            np.testing.assert_array_equal(z["x"][5], x[123:295])
            np.testing.assert_array_equal(z["detect"][5], mask[123:295])

    def test_cache_collision_rejected_before_writes(self):
        first = self.cache / (data.TRAIN[0] + ".npz")
        np.savez(first, action=[0, 1])
        content = first.read_bytes()
        with patch.object(data, "paths", return_value=()):
            with self.assertRaisesRegex(ValueError, "separate cache"):
                data.prepare_events(self.cache, self.cache)
        self.assertEqual(first.read_bytes(), content)
