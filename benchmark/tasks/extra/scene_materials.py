"""Render-only detail and shader graph corrections for Extra scenes."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

from benchmark.catalog import ASSETS, ROOT
from benchmark.tasks.extra import scene_assets

PROFILES = ASSETS / "scenes/extra/scene_materials.json"


@lru_cache(maxsize=1)
def _profiles():
    """Read the installed bundle's material profiles once per process."""
    return json.loads(PROFILES.read_text())


def _detail_uv(mesh, frequency, transforms):
    """Face-varying box projection in asset metres; preserve the source UV set."""
    import numpy as np
    from pxr import Sdf, UsdGeom, Vt

    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    transform = np.asarray(transforms.GetLocalToWorldTransform(mesh.GetPrim()))
    points = points @ transform[:3, :3] + transform[3, :3]
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    first = points[indices[starts]]
    normal = np.cross(points[indices[starts + 1]] - first, points[indices[starts + 2]] - first)
    dominant = np.argmax(np.abs(normal), axis=1)
    projection = np.array([(1, 2), (2, 0), (0, 1)])[dominant]
    uv = np.take_along_axis(points[indices], projection.repeat(counts, axis=0), axis=1).astype(np.float32)
    # Orient each chart consistently with its geometric normal, including
    # negative-facing surfaces, so tangent-space normals do not get mirrored.
    negative = normal[np.arange(len(counts)), dominant] < 0
    uv[negative.repeat(counts), 0] *= -1
    # Isaac's native USD spawner consumes these coordinates directly; stage
    # metersPerUnit metadata is not an additional geometry conversion here.
    uv *= frequency
    primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        'tacmind_detail_st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    primvar.Set(Vt.Vec2fArray.FromNumpy(uv))


def _material_meshes(stage):
    """Index rendered mesh bindings once for all detail shaders in an overlay."""
    from pxr import Usd, UsdGeom, UsdShade

    meshes = {}
    for prim in Usd.PrimRange(stage.GetDefaultPrim()):
        mesh = UsdGeom.Mesh(prim)
        if not mesh or mesh.ComputeVisibility() == 'invisible' or mesh.ComputePurpose() in ('guide', 'proxy'):
            continue
        used = set()
        for part in (prim, *UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets()):
            material, _ = UsdShade.MaterialBindingAPI(part).ComputeBoundMaterial()
            if material:
                used.add(str(material.GetPath()))
        for path in used:
            meshes.setdefault(path, []).append(mesh)
    return meshes


def _add_detail(stage, shader, spec, resources, mesh_bindings):
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    base = str(shader.GetPath().GetParentPath())
    meshes = mesh_bindings.get(base, ())
    if not meshes:
        return
    transforms = UsdGeom.XformCache()
    for mesh in meshes:
        _detail_uv(mesh, spec['frequency_per_m'], transforms)
    reader = UsdShade.Shader.Define(stage, base+'/TacMindDetailUV')
    reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname', Sdf.ValueTypeNames.String).Set('tacmind_detail_st')
    texture = UsdShade.Shader.Define(stage, base+'/TacMindDetailNormal')
    texture.CreateIdAttr('UsdUVTexture')
    texture.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(str(ROOT/resources[spec['resource']]['path']))
    texture.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('raw')
    texture.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
    texture.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
    strength = spec['strength']
    texture.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2*strength, 2*strength, 2, 1))
    texture.CreateInput('bias', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-strength, -strength, -1, 0))
    texture.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
    shader.CreateInput('normal', Sdf.ValueTypeNames.Normal3f).ConnectToSource(texture.ConnectableAPI(), 'rgb')


def _add_gltf_normal(stage, shader, spec, resources):
    """Keep the glTF material and feed its native normal-lookup structure."""
    from pxr import Sdf, UsdShade

    path = shader.GetPrim().GetParent().GetPath().AppendChild('TacMindGltfNormal')
    lookup = UsdShade.Shader.Define(stage, path)
    lookup.SetSourceAsset(Sdf.AssetPath('gltf/pbr.mdl'), 'mdl')
    lookup.SetSourceAssetSubIdentifier('gltf_normal_texture_lookup', 'mdl')
    attr = lookup.CreateInput('texture', Sdf.ValueTypeNames.Asset).GetAttr()
    attr.Set(Sdf.AssetPath(str((ROOT/resources[spec['resource']]['path']).resolve())))
    attr.SetMetadata('colorSpace', 'raw')
    lookup.CreateInput('normal_scale_factor', Sdf.ValueTypeNames.Float).Set(spec['strength'])
    lookup.CreateInput('scale', Sdf.ValueTypeNames.Float2).Set(tuple(spec['uv_scale']))
    lookup.CreateOutput('out', Sdf.ValueTypeNames.Token)
    shader.CreateInput('normal_texture', Sdf.ValueTypeNames.Token).ConnectToSource(lookup.ConnectableAPI(), 'out')


def build_overlay(composed, output, profile, resources, *, material_references):
    """Only shader inputs/new detail UVs may be authored, never physics data."""
    from pxr import Sdf, Usd, UsdShade

    original = Usd.Stage.Open(str(composed))
    stage = scene_assets.referenced_overlay(original, composed)
    for key in ('upAxis', 'metersPerUnit'):
        if original.HasAuthoredMetadata(key):
            stage.SetMetadata(key, original.GetMetadata(key))
    # Edit the referenced visual layer before instancing, so its geometry and
    # material subsets remain instanced and no opinions target proxy prims.
    for path in profile.get('material_references', {}):
        prim = stage.GetPrimAtPath(path)
        references = prim.GetMetadata('references').GetAppliedItems()
        reference = references[0]
        prim.GetReferences().SetReferences([Sdf.Reference(
            material_references[path], reference.primPath, reference.layerOffset, reference.customData),
            *references[1:]])
    for path, changes in profile.get('inputs', {}).items():
        shader = UsdShade.Shader(stage.GetPrimAtPath(path))
        for name, spec in changes.items():
            value = (Sdf.AssetPath(str((ROOT/resources[spec['resource']]['path']).resolve()))
                     if spec.get('resource') else spec['value'])
            type_name = getattr(Sdf.ValueTypeNames, spec['type'])
            attribute = shader.CreateInput(name, type_name).GetAttr()
            attribute.Set(tuple(value) if isinstance(value, list) else value)
            if spec.get('color_space'):
                attribute.SetMetadata('colorSpace', spec['color_space'])
    detail = profile.get('detail', {})
    mesh_bindings = _material_meshes(stage) if any(not spec.get('mdl') for spec in detail.values()) else {}
    for path, spec in detail.items():
        shader = UsdShade.Shader(stage.GetPrimAtPath(path))
        if spec.get('mdl'):
            shader.CreateInput('normalmap_texture', Sdf.ValueTypeNames.Asset).Set(str(ROOT/resources[spec['resource']]['path']))
            shader.CreateInput('bump_factor', Sdf.ValueTypeNames.Float).Set(spec['strength'])
            shader.CreateInput('project_uvw', Sdf.ValueTypeNames.Bool).Set(True)
            shader.CreateInput('texture_scale', Sdf.ValueTypeNames.Float2).Set((spec['frequency_per_m'],)*2)
        else:
            _add_detail(stage, shader, spec, resources, mesh_bindings)
    for path, spec in profile.get('gltf_normal', {}).items():
        shader = UsdShade.Shader(stage.GetPrimAtPath(path))
        _add_gltf_normal(stage, shader, spec, resources)
    stage.GetRootLayer().Export(str(output))


def enhanced_usd(source, composed=None):
    """Apply visual changes over a localized source or an already composed layer."""
    from pxr import Sdf

    if '://' in str(source):
        return str(source if composed is None else composed)
    if composed is None:
        composed = scene_assets.localized_usd(source)
    source = Path(source).resolve()
    try:
        relative = source.relative_to(ASSETS.resolve()).as_posix()
    except ValueError:
        return str(composed)
    config = _profiles()
    profile = config['usd'].get(relative)
    if not profile:
        return str(composed)
    material_references = {path: enhanced_usd(ASSETS / spec['source'])
                           for path, spec in profile.get('material_references', {}).items()}
    output = source.with_suffix('.tacmind-materials.usda')
    with scene_assets.staged_usd(output) as temporary:
        build_overlay(composed, temporary, profile, config['resources'], material_references=material_references)
    layer = Sdf.Layer.Find(str(output))
    if layer:
        layer.Reload()
    return str(output)


def _replace_visual_reference(root, composed):
    from pxr import Sdf

    root.GetChild('visual').GetReferences().SetReferences([Sdf.Reference(composed)])


def configure_assets(assets):
    """Enhance procedural visual references after their physics cook."""
    for asset in assets.values():
        cfg = asset.spawn
        source = getattr(cfg, 'visual_usd', None)
        if not source:
            continue
        composed = enhanced_usd(source, source)
        if composed != str(source):
            scene_assets.configure_after_spawn(cfg, _replace_visual_reference, composed)
