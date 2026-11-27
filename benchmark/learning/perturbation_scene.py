"""Apply opt-in evaluation camera and lighting settings to runtime scenes."""
from contextlib import contextmanager
from benchmark.scene.perturbations import horizontal_fov_rad, orbit_agentview


# Calibrate the conveyor's authored lights separately from tabletop presets.
# Night needs one additional stop; cool needs less neutral fill and a bluer tint.
# Keep camera auto-exposure unchanged.
AUTHORED_NIGHT_LIGHT_SCALE = 0.5
AUTHORED_COOL_COLOR = (0.25, 0.5, 1.0)
AUTHORED_COOL_AMBIENT_SCALE = 0.2
AMBIENT_LIGHT_INTENSITY = '/rtx/sceneDb/ambientLightIntensity'


@contextmanager
def evaluation_lighting(stage, look, *, authored_lights):
    """Scope global environment fill to the lifetime of an evaluation scene."""
    preset = look.lighting_look()
    settings = None
    if authored_lights and preset.name in ('night', 'cool'):
        from carb import settings as carb_settings
        settings = carb_settings.get_settings()
        original_ambient = settings.get(AMBIENT_LIGHT_INTENSITY)
        ambient_scale = (preset.dome_intensity_scale * 2 ** preset.exposure_ev
                         if preset.name == 'night' else AUTHORED_COOL_AMBIENT_SCALE)
        ambient = original_ambient * ambient_scale
    try:
        if settings is not None:
            settings.set(AMBIENT_LIGHT_INTENSITY, ambient)
        report = apply_eval_lighting(stage, preset, authored_lights=authored_lights)
        if settings is not None:
            report['profile'] = f'dynamic_{preset.name}_v2'
            report['ambient_light'] = {'original_intensity': original_ambient, 'intensity': ambient}
        yield report
    finally:
        if settings is not None:
            settings.set(AMBIENT_LIGHT_INTENSITY, original_ambient)


def configure_eval_camera(scene, suite, look, *, look_at_z):
    """Apply one orbit to the new scene's recorded robot-local camera pose."""
    camera = scene.agentview
    result = orbit_agentview(camera.offset.pos, camera.offset.rot, look_at_z=look_at_z,
        yaw_rad=look.signed_camera_yaw_rad, pitch_rad=look.signed_camera_pitch_rad,
        distance_scale=look.camera_distance_scale,
        horizontal_fov_rad=horizontal_fov_rad(camera.spawn.focal_length, camera.spawn.horizontal_aperture),
        clipping_range=camera.spawn.clipping_range, pull_back=suite != 'tac_dynamic')
    camera.offset.pos = result.position
    camera.offset.rot = result.rotation_wxyz
    camera.spawn.clipping_range = result.clipping_range
    return result.to_dict()




def apply_eval_lighting(stage, preset, *, authored_lights):
    """Apply the selected fixed lighting preset once to a newly constructed scene."""
    from pxr import Gf, Usd, UsdLux

    rows = []
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for prim in stage.Traverse():
            path = str(prim.GetPath())
            kind = prim.GetTypeName()
            if kind not in ('DomeLight', 'DistantLight', 'SphereLight', 'RectLight', 'DiskLight', 'CylinderLight'):
                continue
            if 'manifeel_white_bulb_light' in path.lower() or 'gsmini' in path.lower():
                continue
            if not authored_lights and not path.startswith('/World/TaskVisuals/'):
                continue
            light = UsdLux.LightAPI(prim)
            intensity = float(light.GetIntensityAttr().Get())
            exposure = float(light.GetExposureAttr().Get())
            dome = kind == 'DomeLight'
            color = preset.dome_color if dome else preset.color
            scale = preset.dome_intensity_scale if dome else preset.intensity_scale
            if authored_lights and preset.name == 'night':
                scale *= AUTHORED_NIGHT_LIGHT_SCALE
            if authored_lights and preset.name == 'cool':
                # The factory's neutral fill otherwise washes out this tint.
                color = AUTHORED_COOL_COLOR
            light.CreateColorAttr(Gf.Vec3f(*color))
            light.CreateEnableColorTemperatureAttr(False)
            light.CreateIntensityAttr(intensity * scale)
            light.CreateExposureAttr(exposure + preset.exposure_ev)
            rows.append({'path': path, 'kind': kind, 'intensity': light.GetIntensityAttr().Get(),
                         'color': list(light.GetColorAttr().Get()), 'exposure': light.GetExposureAttr().Get()})
    return {'preset': preset.name, 'authored_lights': authored_lights, 'lights': rows}
