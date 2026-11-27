"""Read composed geometry for collision planning and contact calculations."""

from itertools import product


def bounds_corners(bounds):
    """Return the box corners in x, y, z product order."""
    return list(product(*zip(*bounds)))


def mesh_geometry(prim):
    """Triangulate polygons and weld duplicate exported vertices, without decimation."""
    import numpy as np
    import trimesh
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(prim)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    if counts.size and indices.size == 3 * counts.size and np.all(counts == 3):
        faces = indices.reshape(-1, 3)
    else:
        polygons = [face for face in np.split(indices, np.cumsum(counts))[:-1] if len(face) >= 3]
        faces = trimesh.util.triangle_fans_to_faces(polygons) if polygons else []
    result = trimesh.Trimesh(np.asarray(mesh.GetPointsAttr().Get()), faces, process=False)
    result.merge_vertices()
    return result


def triangulate_planning_mesh(prim):
    """Convert unsupported faces in a clone using the authored collider semantics."""
    import mapbox_earcut
    import numpy as np
    from pxr import UsdGeom, UsdPhysics

    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    if UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "convexHull":
        # Scanned fruit contains folded/self-crossing surface polygons, but its
        # authored physical collider is a hull of the vertices. Honor that
        # existing collider in the planning clone instead of projecting the scan.
        from trimesh.convex import convex_hull
        hull = convex_hull(points)
        mesh.GetPointsAttr().Set(hull.vertices.astype(np.float32))
        mesh.GetFaceVertexCountsAttr().Set([3] * len(hull.faces))
        mesh.GetFaceVertexIndicesAttr().Set(hull.faces.reshape(-1).tolist())
        return
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    output_indices, counts, offset = [], [], 0
    for count in mesh.GetFaceVertexCountsAttr().Get():
        face = indices[offset:offset+count]
        offset += count
        if count < 3:
            raise ValueError(f"Degenerate planning face at {prim.GetPath()}")
        # cuRobo already handles triangles/quads, including nonplanar scan
        # faces. Project only unsupported n-gons; flattening a folded quad can
        # create an apparent self-intersection and discard part of its surface.
        if count <= 4:
            counts.append(count)
            output_indices.extend(face.tolist())
            continue
        polygon = points[face]
        normal = np.cross(polygon, np.roll(polygon, -1, axis=0)).sum(axis=0)
        if np.linalg.norm(normal) <= 1e-12:
            raise ValueError(f"Degenerate planning polygon at {prim.GetPath()}")
        projected = np.delete(polygon, np.abs(normal).argmax(), axis=1)
        local = mapbox_earcut.triangulate_float64(
            np.ascontiguousarray(projected), np.array([count], dtype=np.uint32)).reshape(-1, 3)
        if len(local) != count-2:
            raise ValueError(f"Incomplete planning triangulation at {prim.GetPath()}")
        counts.extend([3] * len(local))
        for triangle in face[local]:
            a, b, c = points[triangle]
            if np.dot(np.cross(b-a, c-a), normal) < 0:
                triangle = triangle[[0, 2, 1]]
            output_indices.extend(triangle.tolist())
    mesh.GetFaceVertexCountsAttr().Set(counts)
    mesh.GetFaceVertexIndicesAttr().Set(output_indices)


def scale_collision_offsets(stage, paths, factor):
    """Scale the authored contact and rest distances of each resized collider."""
    from pxr import Usd, UsdPhysics

    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for path in paths:
            for prim in Usd.PrimRange(stage.GetPrimAtPath(path), Usd.TraverseInstanceProxies()):
                collider = UsdPhysics.CollisionAPI(prim)
                if not collider or not collider.GetCollisionEnabledAttr().Get():
                    continue
                for name in ("physxCollision:contactOffset", "physxCollision:restOffset"):
                    attr = prim.GetAttribute(name)
                    if attr and attr.HasAuthoredValue():
                        attr.Set(attr.Get() * factor)



def spawn_scaled_usd(prim_path, cfg, *args, collision_scale, **kwargs):
    """Apply scaled collision distances before the spawned body enters physics."""
    from isaaclab.sim import spawn_from_usd

    prim = spawn_from_usd(prim_path, cfg, *args, **kwargs)
    scale_collision_offsets(prim.GetStage(), [prim.GetPath()], collision_scale)
    return prim
