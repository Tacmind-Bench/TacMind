"""Coffee scene collision geometry and mass properties."""

from __future__ import annotations

from benchmark.catalog import ASSETS
from benchmark.tasks.extra.scene_assets import configure_after_spawn

COLLISIONS = ASSETS / "scenes/coffee/collisions.usda"


def _copy_properties(source, target, *, omit=()):
    from pxr import Sdf

    target.SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit(source.GetAppliedSchemas()))
    for attribute in source.GetAuthoredAttributes():
        if attribute.GetName() in omit:
            continue
        result = target.CreateAttribute(attribute.GetName(), attribute.GetTypeName(),
                                        custom=attribute.IsCustom(), variability=attribute.GetVariability())
        value = attribute.Get()
        if value is not None:
            result.Set(value)
        if attribute.GetConnections():
            result.SetConnections(attribute.GetConnections())
    for relation in source.GetAuthoredRelationships():
        target.CreateRelationship(relation.GetName(), custom=relation.IsCustom()).SetTargets(relation.GetTargets())


def _complete_floor(root, first_name):
    """Complete the octagonal floor with perpendicular copies of its bars."""
    from pxr import UsdGeom

    stage = root.GetStage()
    source = root.GetChild(first_name)
    for angle in (90., 135.):
        path = root.GetPath().AppendChild("collision_floor_complement_" + str(int(angle)))
        shape = UsdGeom.Cube.Define(stage, path)
        _copy_properties(source, shape.GetPrim())
        shape.GetPrim().GetAttribute("xformOp:rotateZ").Set(angle)


def _configure_collisions(root, collision_stage, name, first_name):
    """Use the asset's handle hulls and mass tensor with the spawner's contact settings."""
    from pxr import UsdGeom, UsdPhysics

    _complete_floor(root, first_name)
    source = collision_stage.GetDefaultPrim().GetChild(name)
    stage = root.GetStage()
    wall = root.GetChild("wall_0")
    for part in source.GetChildren():
        path = root.GetPath().AppendChild(part.GetName())
        mesh = UsdGeom.Mesh.Define(stage, path)
        _copy_properties(wall, mesh.GetPrim(),
                         omit=("size", "xformOpOrder", "xformOp:translate", "xformOp:rotateZ", "xformOp:scale"))
        geometry = UsdGeom.Mesh(part)
        mesh.CreatePointsAttr(geometry.GetPointsAttr().Get())
        mesh.CreateFaceVertexCountsAttr(geometry.GetFaceVertexCountsAttr().Get())
        mesh.CreateFaceVertexIndicesAttr(geometry.GetFaceVertexIndicesAttr().Get())
        mesh.CreateSubdivisionSchemeAttr("none")
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        UsdGeom.Imageable(mesh).MakeInvisible()
    original = UsdPhysics.MassAPI(source)
    mass = UsdPhysics.MassAPI.Apply(root)
    mass.CreateMassAttr(original.GetMassAttr().Get())
    mass.CreateCenterOfMassAttr(original.GetCenterOfMassAttr().Get())
    mass.CreateDiagonalInertiaAttr(original.GetDiagonalInertiaAttr().Get())
    mass.CreatePrincipalAxesAttr(original.GetPrincipalAxesAttr().Get())


def configure_assets(assets, task):
    """Complete coffee object collisions without changing upstream spawners."""
    if task["source"]["scene"] != "coffee":
        return
    from pxr import Usd

    data = Usd.Stage.Open(str(COLLISIONS))
    for name, first_name in (("cup", "bottom_0"), ("tray", "col_dish_0"), ("pod", "core_0")):
        configure_after_spawn(assets[name].spawn, _configure_collisions, data, name, first_name)
