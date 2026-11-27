"""Shared scene lighting, rendering and visual material profiles."""

from __future__ import annotations

from pathlib import Path

from benchmark.catalog import ASSETS


DOME_INTENSITY = 500.0
WORKSPACE_KEY_INTENSITY = 5000.0
WORKSPACE_KEY_RADIUS = 0.5
WORKSPACE_KEY_OFFSET = (0.0, -0.6, 0.7)

TASK_EXPOSURE_SETTINGS = {
    "/rtx/post/histogram/enabled": True,
    "/rtx/post/histogram/tau": 3.5,
    "/rtx/post/histogram/filterType": "median",
    "/rtx/post/histogram/whiteScale": 10.0,
    "/rtx/post/histogram/useExposureClamping": True,
    "/rtx/post/histogram/minEV": 50.0,
    "/rtx/post/histogram/maxEV": 100000.0,
    "/rtx/post/tonemap/enabled": True,
    "/rtx/post/tonemap/op": 4,
    "/rtx/post/tonemap/filmIso": 200.0,
    "/rtx/post/tonemap/whitepoint": 6500.0,
}


def task_background_path(task: dict) -> Path:
    """Resolve a tabletop task's HDR background."""
    return (ASSETS / "backgrounds" / task["background"]).resolve()


def workspace_key_position(task: dict) -> tuple[float, float, float]:
    return (WORKSPACE_KEY_OFFSET[0], WORKSPACE_KEY_OFFSET[1],
            float(task["workspace_offset"][2]) + WORKSPACE_KEY_OFFSET[2])


def configure_task_lighting(scene_cfg, task: dict) -> None:
    """Light tabletop scenes; retain an authored Dynamic scene's own lights."""
    if task.get("scene_layout"):
        scene_cfg.light = None
        scene_cfg.workspace_key = None
        return
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg

    scene_cfg.light = AssetBaseCfg(
        prim_path="/World/TaskVisuals/Background",
        spawn=sim_utils.DomeLightCfg(
            texture_file=str(task_background_path(task)),
            texture_format="latlong",
            visible_in_primary_ray=True,
            intensity=DOME_INTENSITY,
        ),
    )
    scene_cfg.workspace_key = AssetBaseCfg(
        prim_path="/World/TaskVisuals/WorkspaceKey",
        init_state=AssetBaseCfg.InitialStateCfg(pos=workspace_key_position(task)),
        spawn=sim_utils.SphereLightCfg(
            intensity=WORKSPACE_KEY_INTENSITY,
            radius=WORKSPACE_KEY_RADIUS,
        ),
    )


def expand_robot_visual_instances(stage, robot_path: str) -> None:
    """Avoid missing Hydra prototypes without changing mesh or physics properties."""
    import isaaclab.sim as sim_utils
    from pxr import Usd

    robot = stage.GetPrimAtPath(robot_path)
    paths = [str(prim.GetPath()) for prim in Usd.PrimRange(robot)
             if prim.GetName() == "visuals"]
    # Keep assets and collision instances intact; author only session metadata.
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for path in paths:
            sim_utils.make_uninstanceable(path, stage=stage)


def hide_environment_visuals(stage) -> None:
    """Expose the task HDR while retaining ground/warehouse collision geometry."""
    from pxr import UsdGeom

    for path in ("/World/GroundPlane/Environment", "/World/Background"):
        prim = stage.GetPrimAtPath(path)
        if prim:
            UsdGeom.Imageable(prim).MakeInvisible()


def replace_existing_lights(stage) -> None:
    """Mute authored USD lights while preserving task-profile lights."""
    from pxr import Sdf, UsdGeom, UsdLux

    profile_root = Sdf.Path("/World/TaskVisuals")
    light_types = {
        "DomeLight", "RectLight", "DiskLight", "SphereLight",
        "DistantLight", "CylinderLight",
    }
    for prim in stage.Traverse():
        if prim.GetTypeName() not in light_types or prim.GetPath().HasPrefix(profile_root):
            continue
        UsdLux.LightAPI(prim).GetIntensityAttr().Set(0.0)
        UsdGeom.Imageable(prim).MakeInvisible()


def apply_task_exposure_settings() -> dict[str, int | float | str | bool]:
    """Apply task-specific exposure after Isaac Lab loads the Quality preset."""
    import carb.settings

    settings = carb.settings.get_settings()
    for path, value in TASK_EXPOSURE_SETTINGS.items():
        settings.set(path, value)
    return dict(TASK_EXPOSURE_SETTINGS)


# TacBenchHub's ManiFeel runtime appearance profiles. The source task JSON
# omits them, so keep the visual-only settings here for the precision family.
PRECISION_VISUAL_MATERIALS = {
    "ball_class_golf": ((0.86, 0.86, 0.86), 0.28, 0.04),
    "ball_class_tabletennis": ((0.86, 0.86, 0.86), 0.28, 0.04),
    "ball_class_blank": ((0.86, 0.86, 0.86), 0.28, 0.04),
    "ball_class_base": ((0.08, 0.10, 0.15), 0.30, 0.70),
}

STEEL_MDL_PATH = (
    'assets/materials/Steel_A/Steel_A.mdl'
)
ROUGH_BLACK_PLASTIC_MDL_PATH = (
    'assets/materials/Plastic_Rough_Black_A/Plastic_Rough_Black_A.mdl'
)
PLASTIC_MDL_PATH = (
    'assets/materials/Plastic/Plastic.mdl'
)
# Reuse bundled PBR plastics for simple precision-family housings.
PRECISION_MDL_MATERIALS = {
    "box_battery": {
        "path": ROUGH_BLACK_PLASTIC_MDL_PATH,
        "project_uvw": True,
    },
    "power_plug": {
        "path": ROUGH_BLACK_PLASTIC_MDL_PATH,
        "project_uvw": True,
    },
    "tactile_bulb": {
        "path": PLASTIC_MDL_PATH,
        "project_uvw": True,
        "albedo_brightness": 0.94,
    },
    "power_socket": {
        "path": PLASTIC_MDL_PATH,
        "project_uvw": True,
        "albedo_brightness": 0.76,
    },
    "tactile_bulb_socket": {
        "path": PLASTIC_MDL_PATH,
        "project_uvw": True,
        "albedo_brightness": 0.82,
    },
}
PRECISION_STEEL_TYPES = frozenset({
    "gear_base", "gear_medium",
    "box_rectangular_peg_16mm",
})

DYNAMIC_APPEARANCE_MATERIALS = {
    "steel": ((0.46, 0.50, 0.54), 0.24, 0.88),
    "green": ((0.08, 0.52, 0.20), 0.12, 0.36),
    "white": ((0.92, 0.92, 0.88), 0.31, 0.02),
    "black": ((0.025, 0.025, 0.025), 0.42, 0.05),
}


def visual_material_for_task(task: dict, spec: dict) -> dict | None:
    if spec.get("visual_material"):
        return spec["visual_material"]
    if task.get("source_group") != "precision_family":
        return None
    if spec["type"] in PRECISION_STEEL_TYPES:
        return {"kind": "mdl", "path": STEEL_MDL_PATH, "project_uvw": True}
    mdl_material = PRECISION_MDL_MATERIALS.get(spec["type"])
    if mdl_material is not None:
        return {"kind": "mdl", **mdl_material}
    profile = PRECISION_VISUAL_MATERIALS.get(spec["type"])
    if profile is None:
        return None
    color, roughness, metallic = profile
    return {"kind": "preview", "color": color,
            "roughness": roughness, "metallic": metallic}


def visual_material_cfg(task: dict, spec: dict):
    """Resolve a tabletop task's authored visual material."""
    import isaaclab.sim as sim_utils
    from benchmark.catalog import ROOT

    material = visual_material_for_task(task, spec)
    if not material:
        return None
    if material["kind"] == "mdl":
        return sim_utils.MdlFileCfg(
            mdl_path=str(ROOT / material["path"]),
            project_uvw=material.get("project_uvw"),
            albedo_brightness=material.get("albedo_brightness"),
            texture_scale=material.get("texture_scale"),
        )
    if material["kind"] == "preview":
        return sim_utils.PreviewSurfaceCfg(
            diffuse_color=tuple(material["color"]),
            roughness=material["roughness"], metallic=material["metallic"],
        )
    raise ValueError(f"Unsupported visual material: {material['kind']}")


def apply_dynamic_material(stage, prim_path: str, appearance: str) -> None:
    """Apply an instance's appearance without changing physical materials."""
    import isaaclab.sim as sim_utils
    from pxr import UsdShade

    color, roughness, metallic = DYNAMIC_APPEARANCE_MATERIALS[appearance]
    cfg = sim_utils.PreviewSurfaceCfg(
        diffuse_color=color, roughness=roughness, metallic=metallic,
    )
    material_path = f"{prim_path}/TacMindMaterial"
    with sim_utils.use_stage(stage):
        cfg.func(material_path, cfg)
    binding = UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(prim_path))
    binding.Bind(UsdShade.Material(stage.GetPrimAtPath(material_path)),
                 UsdShade.Tokens.strongerThanDescendants)
