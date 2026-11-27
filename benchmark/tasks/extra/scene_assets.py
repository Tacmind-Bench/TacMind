"""Resolve, compose and publish local USD assets for the Extra scenes."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from functools import lru_cache, wraps
import json
import os
from pathlib import Path
import sys

from benchmark.catalog import ASSETS, ROOT
from benchmark.io import staged_file
from benchmark.tools.asset_layout import inventory, load_asset_manifest, relocate_path

SOURCE = (ROOT / "third_party/robobench").resolve()
GROUPS = tuple(f"robobench/suites/{suite}/assets" for suite in
               ("assembly", "packing", "puzzle", "cutting")) + tuple(
    f"robobench/assets/rooms/{room}" for room in
    ("factory", "factory001", "kitchen"))


def upstream():
    """Import upstream modules with the benchmark's asset paths."""
    os.environ["COSIGEN_ASSET_DIR"] = str(ASSETS)
    if str(SOURCE) not in sys.path:
        sys.path.insert(0, str(SOURCE))
    import robobench
    # Upstream room/environment preparation otherwise downloads missing files.
    # Keep that source unchanged and route its asset boundary to our local bundle.
    from robobench.core import assets as upstream_assets
    upstream_assets.ensure_assets = skip_asset_downloads
    upstream_assets.asset_path = asset_path
    return robobench


def asset_path(path):
    """Translate source asset files while retaining upstream directory arithmetic."""
    original = Path(path)
    path = original.resolve()
    try:
        relative = path.relative_to(SOURCE)
    except ValueError:
        return original
    # Upstream builds paths through suite roots and their parents, and reads
    # source JSON metadata there. Resolve only the final file at our boundary.
    if not path.suffix:
        return path
    source_key = "assets/robobench/" + relative.as_posix()
    relocated = relocate_path(source_key)
    return ROOT / relocated if relocated != source_key else path


def relocate_config_assets(value):
    """Resolve scene inputs and spawn paths without changing upstream classes."""
    if isinstance(value, (str, Path)):
        relocated = asset_path(value)
        if relocated == Path(value):
            return value
        return str(relocated) if isinstance(value, str) else relocated
    if is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            setattr(value, field.name, relocate_config_assets(getattr(value, field.name)))
    elif isinstance(value, dict):
        for key, item in value.items():
            value[key] = relocate_config_assets(item)
    elif isinstance(value, list):
        value[:] = [relocate_config_assets(item) for item in value]
    elif isinstance(value, tuple):
        return tuple(relocate_config_assets(item) for item in value)
    return value


def _path_suffixes(path):
    """Yield proper suffixes, longest first, down to a directory and filename."""
    parts = path.parts
    for start in range(1, len(parts) - 1):
        yield parts[start:]


@lru_cache(maxsize=1)
def _published_asset_suffixes():
    """Index the preferred published path for every relocatable texture suffix."""
    manifest = json.loads((SOURCE / "robobench/assets_manifest.json").read_text())["files"]
    release = load_asset_manifest(ROOT / "benchmark/config/asset_manifest.json")
    released = inventory(release["groups"], release)
    authored = json.loads((SOURCE / "source_manifest.json").read_text())["files"]
    records = set()
    group_prefixes = tuple(group + "/" for group in GROUPS)
    for path in manifest.keys() | set(authored):
        if not path.startswith(group_prefixes):
            continue
        relocated = relocate_path("assets/robobench/" + path)
        if relocated in released and relocated.startswith("assets/"):
            records.add(Path(relocated).relative_to("assets").as_posix())
    targets = {}
    for relative in sorted(records, key=lambda name: (len(name), name)):
        for suffix in _path_suffixes(Path(relative)):
            targets.setdefault(suffix, relative)
    return targets


def skip_asset_downloads(groups):
    """TacMind assets import/fetch manages installation outside scene startup."""


@contextmanager
def staged_usd(output: Path):
    """Publish a complete layer from a sibling file so relative USD references resolve."""
    with staged_file(output, suffix=output.suffix) as stream:
        temporary = Path(stream.name)
        stream.close()
        yield temporary


def referenced_overlay(source, path):
    """Reference the default prim, or the sole root of an asset fragment."""
    from pxr import Sdf, Usd

    root = source.GetDefaultPrim()
    prim_path = Sdf.Path.emptyPath
    if not root:
        roots = source.GetPseudoRoot().GetChildren()
        if len(roots) != 1:
            raise RuntimeError(f"USD asset has no default prim and {len(roots)} root prims: {path}")
        root = roots[0]
        prim_path = root.GetPath()
    overlay = Usd.Stage.CreateInMemory()
    target = overlay.DefinePrim(root.GetPath(), root.GetTypeName())
    target.GetReferences().AddReference(str(Path(path).resolve()), prim_path)
    overlay.SetDefaultPrim(target)
    return overlay


def configure_after_spawn(cfg, configure, *args):
    """Apply an asset-specific edit after its configured spawner returns the root."""
    original = cfg.func

    @wraps(original)
    def spawn(prim_path, spawn_cfg, translation=None, orientation=None, **kwargs):
        root = original(prim_path, spawn_cfg, translation=translation, orientation=orientation, **kwargs)
        configure(root, *args)
        return root

    cfg.func = spawn


def spawn_with_fixed_mount(path, cfg, body_name, translation=None, orientation=None, **kwargs):
    """Align the world mount before PhysX parses the authored fixed joint."""
    import isaaclab.sim as sim_utils
    from pxr import Gf, UsdGeom, UsdPhysics

    prim = sim_utils.spawn_from_usd(path, cfg, translation=translation, orientation=orientation, **kwargs)
    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(prim.GetChild(body_name))
    joint = UsdPhysics.FixedJoint(prim.GetChild('Mount'))
    joint.CreateLocalPos0Attr(Gf.Vec3f(*matrix.ExtractTranslation()))
    rotation = matrix.ExtractRotationQuat()
    joint.CreateLocalRot0Attr(Gf.Quatf(rotation.GetReal(), Gf.Vec3f(*rotation.GetImaginary())))
    return prim


def localized_usd(path):
    """Resolve local shader assets without changing source or physics bytes."""
    from pxr import Sdf, Usd, UsdGeom
    path = Path(path).resolve()
    stage = Usd.Stage.Open(str(path))
    replacements = {}
    for prim in stage.Traverse():
        for attr in prim.GetAttributes():
            if attr.GetTypeName() != Sdf.ValueTypeNames.Asset or not (value := attr.Get()):
                continue
            authored = Path(value.path)
            if authored.is_absolute():
                if authored.is_file():
                    continue
                targets = _published_asset_suffixes()
                relative = next((targets[key] for key in _path_suffixes(authored) if key in targets), None)
                if relative is None:
                    continue
                target = ASSETS / relative
            elif attr.GetName() == "info:mdl:sourceAsset" and Path(value.resolvedPath).suffix.lower() == ".mdl":
                # Fabric pools materials outside their source layer. Preserve the resolved module.
                target = Path(value.resolvedPath)
            else:
                continue
            replacements[str(attr.GetPath())] = {"original": value.path, "local": str(target)}
    if not replacements:
        return str(path)
    output = path.with_suffix(".tacmind.usda")
    overlay = referenced_overlay(stage, path)
    UsdGeom.SetStageUpAxis(overlay, UsdGeom.GetStageUpAxis(stage))
    UsdGeom.SetStageMetersPerUnit(overlay, UsdGeom.GetStageMetersPerUnit(stage))
    for attr_path, replacement in replacements.items():
        attr = overlay.GetAttributeAtPath(attr_path)
        target = replacement["local"]
        attr.Set(Sdf.AssetPath(target if attr.GetName() == "info:mdl:sourceAsset"
                               else os.path.relpath(target, output.parent)))
    overlay.GetRootLayer().customLayerData = {"TacMindTextureRelocations": json.dumps(replacements, sort_keys=True)}
    with staged_usd(output) as temporary:
        overlay.GetRootLayer().Export(str(temporary))
    return str(output)
