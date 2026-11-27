"""Rail centerline in the mechanism frame for Extra's contour task."""

from functools import lru_cache


def contour_centerline(goal):
    """Return the x, y and tangent slope at each ordered scoring bin."""
    geometry = goal["path_geometry"]
    return _sample_centerline(geometry["length_m"], geometry["amplitude_m"], goal["bins"])


@lru_cache(maxsize=16)
def _sample_centerline(length, amplitude, bins):
    import numpy as np

    x = np.linspace(-length / 2, length / 2, bins)
    phase = 2 * np.pi * x / length
    y = amplitude * np.sin(phase)
    slopes = (amplitude * 2 * np.pi / length) * np.cos(phase)
    for array in (x, y, slopes):
        array.setflags(write=False)
    return x, y, slopes
