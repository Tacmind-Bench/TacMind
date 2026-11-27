"""Read authored asset geometry for collection and benchmark scoring."""


from functools import lru_cache

from benchmark.catalog import object_asset
from benchmark.scene.collision_geometry import bounds_corners


def tabletop_height(position, *, missing=None):
    """Return the highest native table collider hit by the vertical one-metre ray."""
    import omni.physx

    heights = []

    def hit(item):
        if "/Table/" in item.collision:
            heights.append(float(item.position[2]))
        return True

    omni.physx.get_physx_scene_query_interface().raycast_all(
        (float(position[0]), float(position[1]), 1.), (0., 0., -1.), 1., hit)
    if not heights and missing is not None:
        raise RuntimeError(missing)
    return max(heights, default=None)


def _set_housing_rest_offsets(stage, robot_path: str, offsets_m: dict[str, float]) -> None:
    """Preserve the contact-generation band of each configured GSmini shell part."""
    for side in ("left", "right"):
        for part, rest_offset_m in offsets_m.items():
            mesh = stage.GetPrimAtPath(f"{robot_path}/gelsight_mini_case_{side}/{part}/mesh")
            rest = mesh.GetAttribute("physxCollision:restOffset")
            contact = mesh.GetAttribute("physxCollision:contactOffset")
            contact.Set(rest_offset_m + (contact.Get() - rest.Get()))
            rest.Set(rest_offset_m)


def spawn_with_housing_rest_offsets(prim_path, cfg, *args, spawner, offsets_m, **kwargs):
    """Apply task-specific shell contact distances before the robot enters physics."""
    from pxr import Usd

    robot = spawner(prim_path, cfg, *args, **kwargs)
    stage = robot.GetStage()
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        _set_housing_rest_offsets(stage, str(robot.GetPath()), offsets_m)
    return robot


def spawn_with_gel_compliance(prim_path, cfg, *args, spawner, compliance, **kwargs):
    """Override the robot instance's shared gel material before physics starts."""
    from pxr import Usd

    robot = spawner(prim_path, cfg, *args, **kwargs)
    stage = robot.GetStage()
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        material = robot.GetChild("PhysicsMaterial")
        material.GetAttribute("physxMaterial:compliantContactStiffness").Set(compliance["stiffness_n_per_m"])
        material.GetAttribute("physxMaterial:compliantContactDamping").Set(compliance["damping_n_s_per_m"])
    return robot


def asset_bounds_cache(*, include_guides=False):
    """Create a fresh USD bounds cache for authored assets at their default pose."""
    from pxr import Usd, UsdGeom

    purposes = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy]
    if include_guides:
        purposes.append(UsdGeom.Tokens.guide)
    return UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes, useExtentsHint=True)


@lru_cache(maxsize=128)
def _asset_geometry(asset_type: str):
    """Cache local asset bounds."""
    from pxr import Usd

    asset_path = object_asset(asset_type)
    stage = Usd.Stage.Open(str(asset_path))
    prim = stage.GetDefaultPrim() if stage else None
    if not prim:
        raise ValueError(f"USD asset has no default prim: {asset_path}")
    local = asset_bounds_cache().ComputeLocalBound(prim).ComputeAlignedRange()
    return (
        tuple(float(value) for value in local.GetMin()),
        tuple(float(value) for value in local.GetMax()),
    )



def _mesh_points_in_asset(prim):
    import numpy as np
    from pxr import UsdGeom

    transform = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0))
    return np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get()) @ transform[:3, :3] + transform[3, :3]


@lru_cache(maxsize=16)
def _retrieval_opening(asset_type):
    """Read the source walls' footprint and lip in the unscaled asset frame."""
    import numpy as np
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(object_asset(asset_type)))
    root = stage.GetDefaultPrim()
    # The covered trays author each wall as a distinct collision box.
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide])
    walls = [root.GetPrimAtPath(f"wall_{side}/Geometry") for side in ("left", "right", "front", "back")]
    if not all(walls):
        raise ValueError(f"Missing retrieval walls in {asset_type}")
    ranges = [cache.ComputeWorldBound(wall).ComputeAlignedRange() for wall in walls]
    return (np.min([r.GetMin() for r in ranges], axis=0),
            np.max([r.GetMax() for r in ranges], axis=0))


@lru_cache(maxsize=16)
def _retrieval_payload_hull(asset_type):
    """Cache the convex collision envelope used to test clearance of the whole payload."""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics
    from scipy.spatial import ConvexHull

    stage = Usd.Stage.Open(str(object_asset(asset_type)))
    vertices = np.concatenate([_mesh_points_in_asset(p) for p in stage.Traverse()
                               if p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI)
                               and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()])
    hull = ConvexHull(vertices)
    # Compact the triangle indices together with the vertex array.
    ids, faces = np.unique(hull.simplices, return_inverse=True)
    faces = faces.reshape(hull.simplices.shape)
    edges = np.concatenate((faces[:, :2], faces[:, 1:], faces[:, [2, 0]]))
    return vertices[ids], np.unique(np.sort(edges, axis=1), axis=0)


def _retrieval_side_clearance(points, edges, low, high):
    """Separate the payload below the lip from the rectangular source opening."""
    import numpy as np
    from scipy.spatial import ConvexHull

    xy = points[:, :2]
    side = max(np.max(low[:2] - xy.max(axis=0)), np.max(xy.min(axis=0) - high[:2]))
    below = points[:, 2] <= high[2]
    footprint = xy[below]
    if side > 0 or not len(footprint) or np.any(np.all((low[:2] <= footprint) & (footprint <= high[:2]), axis=1)):
        return side

    # A tilted object can clear a corner or pass diagonally over a lip even
    # when its axis-aligned bounds overlap. Clip its hull at the lip first.
    crossing = edges[below[edges[:, 0]] != below[edges[:, 1]]]
    if len(crossing):
        start = points[crossing[:, 0]]
        delta = points[crossing[:, 1]] - start
        rim_xy = start[:, :2] + delta[:, :2] * ((high[2] - start[:, 2]) / delta[:, 2])[:, None]
        footprint = np.concatenate((footprint, rim_xy))
    corners = np.array([[x, y] for x in (low[0], high[0]) for y in (low[1], high[1])])
    # The two convex footprints intersect exactly when their difference contains the origin.
    difference = (footprint[:, None, :] - corners).reshape(-1, 2)
    return ConvexHull(difference).equations[:, -1].max()


def retrieval_clearances(env, task, goal):
    """Signed clearance of the entire payload above the lip and beyond the source sides."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    source = env.scene[goal["target"]].data
    payload = env.scene["object"].data
    fixture = task["objects"][goal["target"]]
    target = task["objects"][goal["ref_obj"]]
    low, high = np.asarray(_retrieval_opening(fixture["type"])) * fixture["scale"]
    points, edges = _retrieval_payload_hull(target["type"])
    source_rotation = Rotation.from_quat(source.root_quat_w[0].detach().cpu().numpy(), scalar_first=True)
    payload_rotation = Rotation.from_quat(payload.root_quat_w[0].detach().cpu().numpy(), scalar_first=True)
    displacement = (payload.root_pos_w[0] - source.root_pos_w[0]).detach().cpu().numpy()
    local = source_rotation.inv().apply(payload_rotation.apply(points * target["scale"]) + displacement)
    return float(local[:, 2].min() - high[2]), float(_retrieval_side_clearance(local, edges, low, high))


@lru_cache(maxsize=32)
def _placement_collision_mesh(asset_type, scale):
    """Read the collision surfaces of the recognition trays, tokens and fuses in body coordinates."""
    import numpy as np
    import trimesh
    from pxr import Usd, UsdGeom, UsdPhysics
    from benchmark.scene.collision_geometry import mesh_geometry

    stage = Usd.Stage.Open(str(object_asset(asset_type)))
    transforms = UsdGeom.XformCache()
    parts = []
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            continue
        if prim.IsA(UsdGeom.Mesh):
            mesh = mesh_geometry(prim)
        elif prim.IsA(UsdGeom.Cube):
            mesh = trimesh.creation.box(extents=[UsdGeom.Cube(prim).GetSizeAttr().Get()] * 3)
        elif prim.IsA(UsdGeom.Cylinder):
            cylinder = UsdGeom.Cylinder(prim)
            mesh = trimesh.creation.cylinder(radius=cylinder.GetRadiusAttr().Get(),
                                             height=cylinder.GetHeightAttr().Get(), sections=64)
            axis = cylinder.GetAxisAttr().Get()
            if axis != "Z":
                mesh.apply_transform(trimesh.transformations.rotation_matrix(
                    np.pi / 2, [0, 1, 0] if axis == "X" else [1, 0, 0]))
        else:
            raise ValueError(f"Unsupported placement collider {prim.GetPath()}")
        mesh.apply_transform(np.asarray(transforms.GetLocalToWorldTransform(prim)).T)
        parts.append(mesh)
    if not parts:
        raise ValueError(f"No enabled placement collider on {asset_type}")
    result = trimesh.util.concatenate(parts)
    result.apply_scale(scale)
    return result


def _edge_plane_gap(edges, faces, sign):
    """Minimum signed vertical gap along edges clipped to the projected CCW triangles."""
    import numpy as np

    def cross_xy(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    direction = np.roll(edges, -1, axis=1) - edges
    boundary = np.roll(faces, -1, axis=1) - faces
    # Intersect each segment's [0, 1] interval with the three interior half-planes.
    start = cross_xy(boundary[:, None], edges[:, :, None] - faces[:, None])
    rate = cross_xy(boundary[:, None], direction[:, :, None])
    parallel = np.abs(rate) < 1e-14
    crossing = np.divide(-start, rate, out=np.zeros_like(start), where=~parallel)
    enter = np.max(crossing, axis=2, where=(rate > 0) & ~parallel, initial=0.)
    leave = np.min(crossing, axis=2, where=(rate < 0) & ~parallel, initial=1.)
    overlap = (enter <= leave + 1e-10) & ~np.any(parallel & (start < -1e-14), axis=2)
    normal = np.cross(boundary[:, 0], boundary[:, 1])
    vertical = sign * normal / normal[:, 2, None]
    start_gap = np.einsum('nij,nj->ni', edges - faces[:, :1], vertical)
    change = np.einsum('nij,nj->ni', direction, vertical)
    return np.min(start_gap + np.minimum(enter * change, leave * change), where=overlap, initial=np.inf)


def placement_support_gap(task, name, obj, target, support, max_gap):
    """Return signed vertical separation within the contact band, or infinity when clearly above it."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    parts = task["objects"]
    payload = _placement_collision_mesh(parts[name]["type"], tuple(parts[name]["scale"]))
    plate = _placement_collision_mesh(parts[target]["type"], tuple(parts[target]["scale"]))
    orientation = Rotation.from_quat(obj.root_quat_w[0].detach().cpu().numpy(), scalar_first=True)
    plate_rotation = Rotation.from_quat(support.root_quat_w[0].detach().cpu().numpy(), scalar_first=True)
    offset = (obj.root_pos_w[0] - support.root_pos_w[0]).detach().cpu().numpy()
    relative = plate_rotation.inv() * orientation
    points = relative.apply(payload.vertices) + plate_rotation.inv().apply(offset)
    # Both projected face sets must wind counterclockwise for half-plane clipping.
    lower = points[payload.faces[(payload.face_normals @ relative.as_matrix()[2]) < -1e-6, ::-1]]
    upper = plate.triangles[plate.face_normals[:, 2] > 1e-6]
    lower = lower[lower[:, :, 2].min(axis=1) <= plate.bounds[1, 2] + max_gap]
    if not len(lower):
        return np.inf
    low, high = lower.min(axis=1), lower.max(axis=1)
    start, end = upper.min(axis=1), upper.max(axis=1)
    nearby = ((end[:, :2] >= low[:, :2].min(axis=0)) & (start[:, :2] <= high[:, :2].max(axis=0))).all(axis=1)
    upper, start, end = upper[nearby], start[nearby], end[nearby]
    xy = (low[:, None, :2] <= end[:, :2]) & (high[:, None, :2] >= start[:, :2])
    i, j = np.where(xy.all(axis=2) & (low[:, None, 2] <= end[:, 2] + max_gap))
    # The height difference is linear on each overlapping pair. Its minimum is
    # on the boundary, including a rim crossing the middle of a flat payload.
    return float(min(_edge_plane_gap(lower[i], upper[j], 1), _edge_plane_gap(upper[j], lower[i], -1)))


def _collision_z_bounds(env, name: str) -> tuple[float, float]:
    """Return the world-space bottom and top of the object's enabled colliders."""
    from pxr import Usd, UsdPhysics

    prim = env.sim.stage.GetPrimAtPath(f"/World/envs/env_0/{name}")
    if not prim:
        raise ValueError(f"Missing support object: {name}")
    cache = asset_bounds_cache()
    ranges = [cache.ComputeWorldBound(collider).ComputeAlignedRange()
              for collider in Usd.PrimRange(prim)
              if collider.HasAPI(UsdPhysics.CollisionAPI)
              and UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Get()]
    if not ranges:
        raise ValueError(f"No enabled collision geometry on {name}")
    return (min(float(bounds.GetMin()[2]) for bounds in ranges),
            max(float(bounds.GetMax()[2]) for bounds in ranges))


def _object_center_local(env, task: dict, local_offset=None, *, object_name=None):
    import torch

    spec = task["objects"][object_name or task["obj_of_interest"][0]]
    if local_offset is None:
        minimum, maximum = _asset_geometry(spec["type"])
        local_offset = tuple((low + high) * 0.5 for low, high in zip(minimum, maximum))
    dtype = env.scene["object"].data.root_pos_w.dtype
    return torch.as_tensor(
        local_offset, device=env.device, dtype=dtype,
    ) * torch.as_tensor(spec["scale"], device=env.device, dtype=dtype)



def _object_bottom_offset(env, task: dict, *, object_name=None):
    """Return the scaled asset bounds' lowest world-z offset from its root."""
    import torch
    from curobo.types import Pose

    selected = task["obj_of_interest"][0]
    object_name = object_name or selected
    spec = task["objects"][object_name]
    minimum, maximum = _asset_geometry(spec["type"])
    data = env.scene["object" if object_name == selected else object_name].data
    scale = torch.as_tensor(spec["scale"], device=env.device, dtype=data.root_pos_w.dtype)
    rotation = Pose(torch.zeros_like(data.root_pos_w), data.root_quat_w)
    if spec["type"] in {"ball_class_golf", "ball_class_tabletennis"}:
        center = _object_center_local(env, task, object_name=object_name)
        center_offset = rotation.transform_points(center.expand_as(data.root_pos_w))
        radius = (maximum[2] - minimum[2]) * scale[2] * 0.5
        return center_offset[:, 2] - radius
    corners = torch.tensor(bounds_corners((minimum, maximum)),
                           device=env.device, dtype=scale.dtype) * scale
    points = corners.unsqueeze(0).expand(data.root_pos_w.shape[0], -1, -1).contiguous()
    return rotation.batch_transform_points(points)[:, :, 2].amin(dim=1)

