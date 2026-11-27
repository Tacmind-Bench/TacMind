"""TacMind's orientation rule for the fourfold-symmetric X recess."""

import math

import torch
from robobench.suites.puzzle.scenes.push_shapes import PushShapesScene


class TacMindPushShapesScene(PushShapesScene):
    def orientation_error(self, key):
        if key != "x":
            return super().orientation_error(key)
        block = self.blocks[key].data.root_quat_w
        pad = self.pads[key].data.root_quat_w
        # Dot products with the pad and its local half-turn. The two quarter
        # turns are the sum and difference of those quaternions divided by √2.
        w, x, y, z = pad.unbind(dim=-1)
        half_turn = torch.stack((-z, y, -x, w), dim=-1)
        a = (block * pad).sum(dim=-1).abs()
        b = (block * half_turn).sum(dim=-1).abs()
        best = torch.maximum(torch.maximum(a, b), (a + b) / math.sqrt(2.0))
        return 2.0 * torch.acos(best.clamp(max=1.0))
