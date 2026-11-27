"""Geometry used by contact tasks and their runtime collision checks."""

from __future__ import annotations

from copy import deepcopy
import math
from types import MappingProxyType

from benchmark.backends.gsmini.geometry import tabletop_height

# Measurements from the prepared objects' provenance.json files. Keep runtime
# geometry available to planners and reports without opening the asset bundle.
CONTACT_GEOMETRY = {
    "extra_roll_can": MappingProxyType({"radius_m": 0.03384, "length_m": 0.101855}),
    "extra_hanging_mug": MappingProxyType({
        "body_center_x_m": -0.017,
        "body_radius_m": 0.03,
        "body_top_m": 0.04075,
        "handle_center_local_m": (-0.017, 0.0, 0.0698),
        "handle_grip_center_local_m": (-0.017, 0.0, 0.1348),
        "handle_plane_normal_local": (0, 1, 0),
        "handle_ellipse_radii_m": (0.0175, 0.026),
        "handle_inner_ellipse_radii_xz_m": (0.0137, 0.0222),
        "handle_tube_radius_m": 0.0038,
    }),
    "extra_mug_hook": MappingProxyType({
        "tip_local_m": (0, -0.005, 0.138),
        "seat_local_m": (0, 0, 0.122),
        "shaft_radius_m": 0.002,
    }),
    "extra_slip_rod": MappingProxyType({"length_m": 0.12}),
}


def supported_roll_reset_poses(env, poses):
    """Place the reset cylinder on the native tabletop without an initial fall."""
    from scipy.spatial.transform import Rotation
    from benchmark.tasks.extra.contact import cylinder_minimum_z

    if not env._resetting:
        raise RuntimeError("Rolling support placement is allowed only during reset")
    result = deepcopy(poses)
    pose = result["mechanism"]
    height = tabletop_height(pose["position"], missing="No native tabletop beneath the rolling cylinder")
    q = pose["quaternion_wxyz"]
    axis_z = Rotation.from_quat(q, scalar_first=True).apply([0.,1.,0.])[2]
    radius = env.task["goals"][0]["radius_m"]
    extent = -cylinder_minimum_z(0.,float(axis_z),radius,CONTACT_GEOMETRY["extra_roll_can"]["length_m"])
    pose["position"][2] = height + extent
    return result


def roll_collision_support(prim, matrix, rotation, position, scale):
    """Check the actual can collider; native primitives have no mesh vertices."""
    import numpy as np
    from pxr import Gf, UsdGeom
    from benchmark.tasks.extra.contact import cylinder_minimum_z

    geometry = CONTACT_GEOMETRY["extra_roll_can"]
    radius, length, axis = geometry["radius_m"], geometry["length_m"], "Y"
    matches = np.allclose(np.asarray(matrix), np.eye(4), atol=1e-7, rtol=0.) and scale[0] == scale[2]
    primitive = prim.IsA(UsdGeom.Cylinder)
    if primitive:
        shape = UsdGeom.Cylinder(prim)
        radius, length, axis = shape.GetRadiusAttr().Get(), shape.GetHeightAttr().Get(), shape.GetAxisAttr().Get()
        matches &= (axis == "Y" and math.isclose(radius, geometry["radius_m"], abs_tol=1e-8)
                    and math.isclose(length, geometry["length_m"], abs_tol=1e-8))
    elif not prim.IsA(UsdGeom.Mesh):
        raise ValueError(f"Unsupported rolling collider: {prim.GetPath()} ({prim.GetTypeName()})")
    axis_z = float(rotation.apply(np.eye(3)[("X", "Y", "Z").index(axis)])[2])
    minimum = cylinder_minimum_z(float(position[2]), axis_z, radius*scale[0], length*scale[1])
    report = {"support_method": "finite_cylinder", "collision_primitive": prim.GetTypeName()}
    if not primitive:
        points = [matrix.Transform(Gf.Vec3d(*point)) for point in UsdGeom.Mesh(prim).GetPointsAttr().Get()]
        vertex_minimum = float((rotation.apply(np.asarray(points))+position)[:, 2].min())
        difference = abs(minimum-vertex_minimum)
        report.update(collision_vertex_minimum_z_m=vertex_minimum, analytic_vertex_difference_m=difference)
        matches &= difference <= .0001
    report["matches_declared_geometry"] = bool(matches)
    return minimum, report


