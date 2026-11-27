"""Export GSmini RGB, Marker dots, Deformation arrows and native forces.

Drawing adapted from UniVTAC TacEx 0dafa102 and Tabero 56a3b905:
their simulation_approaches/fots/fots_marker_sim.py drawing functions.
License: Apache-2.0 (benchmark/backends/gsmini/tacex/LICENSE.Tabero).
"""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import numpy as np

from benchmark.backends.gsmini.markers import _draw_markers
from benchmark.contracts import TACTILE_CAMERAS
from benchmark.io import open_recording, staged_directory
from benchmark.io.image_storage import RGBSequence, iter_rgb_batches
from benchmark.io.video import rgb_video

SIDES = ('left', 'right')
VIEWS = ('rgb', 'marker', 'deformation')
CHANNELS = ('normal_fx', 'normal_fy', 'normal_fz', 'tangent_fx', 'tangent_fy', 'tangent_fz')


def _read_forces(observations, physics_dt):
    normal = observations['gsmini_gel_target_normal_force_w'][:]
    tangent = observations['gsmini_gel_target_tangent_force_w'][:]
    times = observations['gsmini_contact_time'][:, -1]
    steps = np.rint(times/physics_dt).astype(np.int64)
    targets = np.concatenate((normal, tangent), axis=-1).astype(np.float64)
    return dict(time_s=times, physics_step=steps, target_force6_w=targets,
                force6_w=targets.sum(axis=2, dtype=np.float64))


def export_episode(source, output, *, source_reference=None):
    """Publish the fixed combined preview, native force arrays and their metadata."""
    source, output = Path(source), Path(output)
    source_reference = source if source_reference is None else Path(source_reference)
    with staged_directory(output) as working, open_recording(source) as (episode, metadata):
        observations = episode['obs']
        dt, contact = metadata['control_dt'], metadata['gsmini_contact']
        forces = _read_forces(observations, contact['physics_dt'])
        cameras = {name: RGBSequence(observations[name]) for name in TACTILE_CAMERAS}
        markers = {name: observations[f'{name}_marker_motion'][:] for name in TACTILE_CAMERAS}
        count = len(forces['time_s'])
        tile_height, tile_width = cameras[TACTILE_CAMERAS[0]].shape[1:3]
        seed = int(episode.attrs['seed'])
        width, height = tile_width*len(SIDES), tile_height*len(VIEWS)
        path = working/'tactile.mp4'
        canvas = np.empty((height, width, 3), dtype=np.uint8)
        tactile_views = [canvas[:, side*tile_width:(side+1)*tile_width].reshape(
            len(VIEWS), tile_height, tile_width, 3) for side in range(len(SIDES))]
        with rgb_video(path, width=width, height=height, fps=1/dt, encoder_threads=2, buffered=True) as write:
            for window, batch in iter_rgb_batches(cameras, 0, count):
                for offset, index in enumerate(range(window.start, window.stop)):
                    for name, tiles in zip(TACTILE_CAMERAS, tactile_views, strict=True):
                        tiles[:] = batch[name][offset]
                        _draw_markers(tiles[1], tiles[2], markers[name][index])
                    write(canvas)
        np.savez_compressed(working/'contact_forces.npz', **forces)
        report = dict(format='tacmind.gsmini.tactile-videos', source=str(source_reference.resolve()), frame_count=count,
            suite=metadata['suite'], task_id=metadata['task_id'], task_name=metadata['task_name'],
            seed=seed, control_dt=dt, duration_s=count*dt, cameras=metadata['cameras'],
            observation_group='data/demo_0/obs', observation_clock='pre-action',
            time_range_s=[float(forces['time_s'][0]), float(forces['time_s'][-1])],
            layout=dict(rows=list(VIEWS), pad_order=list(SIDES), tile_size=[tile_width, tile_height]),
            markers=dict(color='black', coordinates='initial,current XY pixels',
                label='Marker', style='TacEx dots', radius_px=3,
                rendering='10x supersampled circle; Gaussian blur (17x17, sigma 15); cubic downsample',
                position='current + 0.5 pixels; 0.1-pixel template bins',
                source=metadata['gsmini_marker_motion'],
                rgb='raw Taxim; coordinates and raw RGB are unchanged'),
            deformation=dict(label='Deformation', style='NumPy displacement arrows', color='black',
                arrow_origin='initial marker position', arrow_endpoint='current + (current - initial)',
                coordinate_quantization='truncate initial/current XY to integers before drawing',
                arrow_scale=1, thickness_px=2, tip_length=.2,
                overlay='multiply tactile RGB by normalized arrow mask / 255'),
            forces=dict(file='contact_forces.npz', array='force6_w', shape=list(forces['force6_w'].shape),
                target_array='target_force6_w', target_shape=list(forces['target_force6_w'].shape),
                channels=list(CHANNELS), units='N', frame='world', pad_order=list(SIDES),
                filter_paths=contact['filter_paths'], time_array='time_s', physics_step_array='physics_step',
                source=['obs/gsmini_gel_target_normal_force_w', 'obs/gsmini_gel_target_tangent_force_w'],
                decomposition='native_contact_normal_and_friction',
                semantics='native contact normal and friction force acting on gel pads; not force/torque',
                aggregation='sum of configured target filters; excludes housing and unfiltered contacts'),
            videos={path.name: dict(width=width, height=height, nb_frames=count, fps=1/dt)})
        (working/'metadata.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='GSmini HDF5 with native six-dimensional forces')
    parser.add_argument('--output', type=Path, required=True, help='New directory for videos, contact forces and metadata')
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        report = export_episode(args.input, args.output)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
