"""Condition a joint forecast on the action, outlet and time of the kick."""

import torch
from torch.nn import functional as F

from .base import Condition


def labelled(inputs, release):
    """Encode factual labels. A shot has no receiver. Release is in 10 Hz frames."""
    kinds = F.one_hot(inputs.action.long(), 3).float()
    action = torch.cat([kinds, release[:, None].float() / 10], -1)
    outlet = F.one_hot(inputs.receiver.clamp_min(0), 23) * kinds[:, 1:2]
    return Condition(inputs.history, inputs.detected, inputs.actor, outlet, action)


def interpolate(base, start, end, levels):
    """One history, one row per level. Interpolate requests, never output coordinates.

    Receiver mass sums to the pass weight. Carry has no kick clock, so a
    carry-to-kick path uses the specified kick time throughout.
    """
    if len(base.actor) != 1 or levels.ndim != 1 or not ((0 <= levels) & (levels <= 1)).all():
        raise ValueError("Expected a single history and levels between zero and one")

    def encode(event):
        k = ("carry", "pass", "shot").index(event["kind"])
        target = event["receiver"]
        if k == 1:
            if not 0 <= target < 11 or target == int(base.actor[0]):
                raise ValueError("A pass needs a different teammate")
        elif target != -1:
            raise ValueError("Only passes have receivers")
        t = event["seconds"]
        if (k == 0 and t != 0) or (k != 0 and not 0.5 <= t <= 1.5):
            raise ValueError("Unsupported kick time")
        row = base._replace(action=base.action.new_tensor([k]), receiver=base.actor.new_tensor([target]))
        return labelled(row, base.history.new_tensor([10 * t]))

    a, b = encode(start), encode(end)
    level = levels[:, None].to(base.history)
    modes = (1 - level) * a.action + level * b.action
    if "carry" in (start["kind"], end["kind"]):
        modes[:, 3] = start["seconds"] + end["seconds"]
    outlet = (1 - level) * a.receiver + level * b.receiver
    return base.repeat(len(levels))._replace(receiver=outlet, action=modes)


class Attack:
    """Action weights, timing and spatial cues for the event models only."""

    def __init__(self, receiver, action):
        self.modes = action[:, None, :3]
        self.release = action[:, None, 3:]
        self.kick = self.modes[:, :, 1:].sum(-1, keepdim=True)
        self.receiver = receiver
        self.timing = (self.release - 1.0) * self.kick

    def destination(self, positions):
        # [batch, time, 23, 2]. All training windows are oriented to attack left.
        # Use the centre of the goal as a cue, never the observed shot endpoint.
        player = (positions[:, :, :11] * self.receiver[:, None, :11, None]).sum(2)
        goal = positions.new_tensor([-52.5, 0.0])
        return (player + self.modes[:, :, 2:] * goal) / self.kick.clamp_min(1.0e-8)
