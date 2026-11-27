"""Prepared asset identities and numerical specifications used at runtime."""

from dataclasses import dataclass
from itertools import product

import numpy as np

SPECS = {
    'spreader_thickness_m': .0088,
    'grasp_point_module_m': [0., 0., -.005],
}


@dataclass
class RamInterface:
    edge_corners: np.ndarray
    channel_min: np.ndarray
    channel_max: np.ndarray
    key_corners: np.ndarray
    notch_x: tuple[float, float]
    notch_top: float

    @classmethod
    def from_assets(cls, objects):
        from pxr import Usd, UsdGeom, UsdPhysics
        from benchmark.catalog import object_asset

        def collider_boxes(role, names):
            spec = objects[role]
            stage = Usd.Stage.Open(str(object_asset(spec['type'])))
            body = stage.GetDefaultPrim().GetChild('Body')
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'proxy'], False, True)
            boxes = []
            for name in names:
                prim = body.GetChild(name)
                if not prim or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                    raise ValueError(f'Missing RAM interface collider {role}/{name}')
                box = cache.ComputeRelativeBound(prim, body).ComputeAlignedRange()
                boxes.append(np.array([box.GetMin(), box.GetMax()]) * spec['scale'])
            return boxes

        left, right = collider_boxes('mechanism', ('PCB_left', 'PCB_right'))
        floor, front, back, end_left, end_right, key = collider_boxes(
            'socket', ('Floor', 'Wall_front', 'Wall_back', 'End_left', 'End_right', 'Key'))
        edge = np.array(list(product((left[0, 0], right[1, 0]), left[:, 1], [left[0, 2]])))
        return cls(edge, np.array([end_left[1, 0], back[1, 1], floor[1, 2]]),
                   np.array([end_right[0, 0], front[0, 1], front[1, 2]]),
                   np.array(list(product(*key.T))), (left[1, 0], right[0, 0]), left[1, 2])

    def fits(self, position, orientation, penetration):
        """Check the PCB from its lower edge to the rim and the key inside the notch."""
        up = orientation.apply([0., 0., 1.])
        if up[2] <= 0.:
            return False
        edge = position + orientation.apply(self.edge_corners)
        if np.any(edge[:, 2] < self.channel_min[2] - penetration) or np.any(edge[:, 2] >= self.channel_max[2]):
            return False
        rim = edge + ((self.channel_max[2] - edge[:, 2]) / up[2])[:, None] * up
        sides = np.concatenate((edge[:, :2], rim[:, :2]))
        key = orientation.inv().apply(self.key_corners - position)
        return bool(np.all(sides >= self.channel_min[:2] - penetration)
                    and np.all(sides <= self.channel_max[:2] + penetration)
                    and key[:, 0].min() >= self.notch_x[0] - penetration
                    and key[:, 0].max() <= self.notch_x[1] + penetration
                    and key[:, 2].max() <= self.notch_top + penetration)
