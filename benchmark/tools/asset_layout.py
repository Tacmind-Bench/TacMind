"""Translate the published asset bundle into the current repository layout."""

from functools import cache
import json
import os
from pathlib import Path
import posixpath
import re
import subprocess
import sys
import sysconfig

from benchmark import ROOT

LAYOUT = Path(__file__).resolve().parents[1] / "config/asset_layout.json"
MANIFEST = LAYOUT.with_name("asset_manifest.json")


def load_asset_manifest(path):
    """Read the release manifest at the caller's configured path."""
    return json.loads(path.read_text())


def inventory(groups, manifest):
    """Map each published file in the selected groups to its manifest entry."""
    return {path: meta for group in groups
            for path, meta in manifest["groups"][group]["files"].items()}


@cache
def _published_sources():
    """Index installed file paths and their declared paths in the source archive."""
    manifest = load_asset_manifest(LAYOUT.with_name(MANIFEST.name))
    return {target: meta.get("source_path") for target, meta in inventory(manifest["groups"], manifest).items()}


@cache
def _layout():
    """Combine directory and extra reference rules with the published file paths."""
    paths = json.loads(LAYOUT.read_text())
    paths.update((source, target) for target, source in _published_sources().items() if source is not None)
    return paths


def _matching_prefixes(relative):
    """Visit declared path prefixes from the full name to its outermost parent."""
    layout = _layout()
    end = len(relative)
    while end >= 0:
        prefix = relative[:end]
        if prefix in layout:
            yield prefix, layout[prefix]
        end = relative.rfind("/", 0, end)


def relocate_path(relative):
    """Apply the most specific old repository path prefix, if one is declared."""
    relative = str(relative)
    for old, new in _matching_prefixes(relative):
        return new + relative[len(old):]
    return relative


def _reference(reference, old_dir, new_dir):
    if not reference or "://" in reference:
        return reference
    if reference.startswith("/"):
        if reference.startswith(str(ROOT) + "/"):
            relative = reference[len(str(ROOT)) + 1:]
        elif "/assets/" in reference:
            relative = "assets/" + reference.split("/assets/", 1)[1]
        elif "/materials/" in reference:
            relative = "assets/materials/" + reference.split("/materials/", 1)[1]
            if not any(old != new for old, new in _matching_prefixes(relative)):
                return reference
        else:
            return reference
    else:
        relative = posixpath.normpath(posixpath.join(old_dir, reference))
    matching = next(_matching_prefixes(relative), None)
    if matching is None:
        return reference
    relocated = matching[1] + relative[len(matching[0]):]
    if "/" not in reference and reference.endswith(".mdl"):
        # Bare names can resolve through the installed MDL SDK search path.
        # A parent-directory move does not establish a bundled local module.
        if matching[0] != relative and relocated not in _published_sources():
            return reference
    new = posixpath.relpath(relocated, new_dir)
    # Keep the original spelling when its location within the bundle is stable.
    if not reference.startswith("/") and posixpath.normpath(reference) == new:
        return reference
    return "./" + new if reference.startswith("./") and not new.startswith(".") else new


def _rewrite_with_isaac(layers):
    """Rewrite the staged layers in one process with the SDK's CPU USD libraries."""
    configured = os.environ.get("ISAAC_PATH") or os.environ.get("TACMIND_ISAAC_SIM")
    sdk = Path(configured).expanduser() if configured else ROOT / "third_party/IsaacLab/_isaac_sim"
    abi = f"cp{sys.version_info.major}{sys.version_info.minor}"
    candidates = sorted((sdk / "extscache").glob(f"omni.usd.libs-*{abi}*"))
    library = next((candidate for candidate in candidates
                    if (candidate / "pxr").is_dir() and (candidate / "bin").is_dir()), None)
    if library is None:
        raise ImportError("Importing the published USD bundle requires the Isaac Sim 5.1 USD libraries. "
                          "Activate the tacmind environment and follow README.md#installation.")
    environment = dict(os.environ)
    for key, paths in (("PYTHONPATH", [str(ROOT), str(library)]),
                       ("LD_LIBRARY_PATH", [str(library / "bin"), sysconfig.get_config_var("LIBDIR")])):
        environment[key] = os.pathsep.join([*paths, environment.get(key, "")])
    # The native loader reads LD_LIBRARY_PATH at process startup, so setting it
    # in this Python process cannot make the SDK extension's libraries visible.
    command = [sys.executable, "-c", "import json, sys; from pxr import Sdf, UsdUtils; "
               "from benchmark.tools.asset_layout import rewrite_usd_layers; "
               "rewrite_usd_layers(json.load(sys.stdin))"]
    result = subprocess.run(command, env=environment, input=json.dumps(layers), capture_output=True, text=True)
    if result.returncode:
        raise ValueError(f"Cannot relocate USD layers: {result.stderr.strip()}")


def _repair_material_bindings(layer, canonical_path):
    """Remove known dangling opinions without creating replacement materials."""
    repairs = {
        "assets/scenes/bin_stacking/ur10_bin_stacking_short_suction_no_robot.usda": (
            ("/Stage/staticPlaneActor.material:binding", "/Stage/pallet_holder/Looks/BlackMetallic"),
        ),
        "assets/objects/ur10_mount/ur10_mount.usd": (
            ("/Root/Base/None.material:binding", "/Root/Looks/Extruded_aluminum"),
        ),
        "assets/objects/ClothDemo_002/cloth_demo_001.usd": (
            ("/World/sim_scene.material:binding", "/World/table/OmniPBR"),
        ),
        "assets/objects/waterbottle_7/waterbottle_7.usd": (
            ("/root.material:binding", "/root/Looks/bottle_lid"),
            ("/root/emptyenv/Ground/Plane001.material:binding:physics", "/World/PhysicsMaterial"),
        ),
        "assets/objects/SM_P_Flavour_04/SM_P_Flavour_04.usd": (
            ("/World/SM_P_Flavour_04/d.material:binding", "/World/Looks/_"),
            ("/World/SM_P_Flavour_04/_3.material:binding", "/World/Looks/_4"),
        ),
        "assets/objects/SM_P_Tray_01/SM_P_Tray_01.usd": (
            ("/World/SM_P_Tray_01/_3.material:binding", "/World/Looks/_"),
        ),
        "assets/objects/Kitchen_Flowers001/Kitchen_Flowers001.usd": (
            ("/root/Kitchen_Flowers001/Collider/Kitchen_Flowers001_Collider2/boom100214.material:binding",
             "/root/flower01_Collider/Looks/boom100214"),
            ("/root/Kitchen_Flowers001/Collider/Kitchen_Flowers001_Collider2/boom100215.material:binding",
             "/root/flower01_Collider/Looks/boom100215"),
        ),
        "assets/objects/SM_P_Flavour_03_Cover/SM_P_Flavour_03_Cover.usd": (
            ("/World/SM_P_Flavour_03_Cover/AM134_14_Paint.material:binding",
             "/World/Looks/AM134_14_Paint"),
        ),
    }
    changed = False
    for property_path, target in repairs.get(canonical_path, ()):
        relationship = layer.GetRelationshipAtPath(property_path)
        if relationship is not None and [str(p) for p in relationship.targetPathList.GetAppliedItems()] == [target]:
            relationship.owner.RemoveProperty(relationship)
            changed = True
    return changed


def rewrite_usd_layers(layers):
    """Rewrite (staged filename, archive path) pairs, saving only changed layers."""
    if not layers:
        return
    try:
        from pxr import Sdf, Tf, UsdUtils
    except ImportError:
        _rewrite_with_isaac(layers)
        return

    for path, old_path in layers:
        canonical_path = relocate_path(old_path)
        old_dir, new_dir = posixpath.dirname(old_path), posixpath.dirname(canonical_path)
        changed = False

        def replace(reference):
            nonlocal changed
            updated = _reference(reference, old_dir, new_dir)
            changed |= updated != reference
            return updated

        try:
            layer = Sdf.Layer.FindOrOpen(path)
            if layer is None:
                raise ValueError(f"Cannot read relocated USD asset: {old_path}")
            UsdUtils.ModifyAssetPaths(layer, replace)
            changed |= _repair_material_bindings(layer, canonical_path)
            if changed:
                layer.Save()
        except Tf.ErrorException as error:
            raise ValueError(f"Cannot relocate USD asset {old_path}: {error}") from error


def rewrite_mdl(path, old_path):
    """Relocate an MDL module while preserving untouched source bytes."""
    old_dir, new_dir = posixpath.dirname(old_path), posixpath.dirname(relocate_path(old_path))
    source = path.read_bytes().decode("utf-8")
    # Keep comments opaque so examples and provenance are not treated as assets.
    tokens = re.compile(r'"(?:\\.|[^"\\])*"|/\*.*?\*/|//[^\r\n]*', re.S)
    comments = {}

    def hide_comment(match):
        if match[0].startswith('"'):
            return match[0]
        marker = f"\x00{len(comments)}\x00"
        comments[marker] = match[0]
        return marker

    code = tokens.sub(hide_comment, source)
    updated = re.sub(
        r'(\b(?:texture_2d|texture_3d|texture_cube|light_profile|bsdf_measurement)'
        r'\s*\(\s*(?:name\s*:\s*)?")([^"\r\n]+)(")',
        lambda match: match[1] + _reference(match[2], old_dir, new_dir) + match[3], code)
    qualified_modules = {}

    def replace_module(match):
        module = match[2]
        if module.startswith("::"):
            return match[0]
        relative = "/".join(module.split("::")) + ".mdl"
        relocated = _reference(relative, old_dir, new_dir)
        if relocated == relative:
            return match[0]
        relocated = relocated.removesuffix(".mdl")
        if "/" not in relocated:
            relocated = "./" + relocated
        relocated_module = "::".join(relocated.split("/"))
        # MDL qualified identifiers use the imported package/module path,
        # omitting the current/parent package markers from relative imports.
        before = "::".join(part for part in module.split("::") if part not in {".", ".."})
        after = "::".join(part for part in relocated_module.split("::") if part not in {".", ".."})
        if before != after:
            qualified_modules[before] = after
        return match[1] + relocated_module + match[3]

    updated = re.sub(r'(\busing\s+)([\w.:]+)(\s+import\b)', replace_module, updated)
    updated = re.sub(r'(\bimport\s+)([\w.:]+)(::(?:\*|\w+)\s*;)', replace_module, updated)
    if qualified_modules:
        # Keep rewritten declarations and quoted strings opaque. Replacing one
        # lexical identifier at a time prevents repeated namespace expansion.
        code_tokens = re.compile(r'"(?:\\.|[^"\\])*"|\b(?:using|import)\b[^;]*;|'
                                 r'(?<![\w.:])(?:::)?(?:[A-Za-z_]\w*::)+[A-Za-z_]\w*')
        module_prefixes = sorted(qualified_modules.items(), key=lambda item: -len(item[0]))

        def replace_qualified(match):
            if match[0].startswith('"') or re.match(r'(?:using|import)\b', match[0]):
                return match[0]
            qualified = match[0].removeprefix("::")
            for before, after in module_prefixes:
                if qualified.startswith(before + "::"):
                    return after + qualified[len(before):]
            return match[0]

        updated = code_tokens.sub(replace_qualified, updated)
    if updated == code:
        return False
    updated = re.sub(r"\x00[0-9]+\x00", lambda match: comments.get(match[0], match[0]), updated)
    path.write_bytes(updated.encode("utf-8"))
    return True
