"""Cast shadows on a heightfield from a soft sun, in numpy.

Used when the Blender render casts only building shadows (``blender_config.cast_shadows:
"buildings"``): the land's shadows on water are computed here instead, from the same
heightmap, sun and sun-disc size as the render.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import rotate


def _hard_shadow_lit(z: np.ndarray, spacing: float, azimuth_deg: float, altitude_deg: float) -> np.ndarray:
    """1 where the sun point at (azimuth, altitude) is visible, else 0.

    The array is rotated so the light travels along +columns; then a cell is in shadow
    when some cell before it in the row satisfies z_j + j*d*tan(alt) > z_i + i*d*tan(alt),
    which a running maximum finds in one pass.
    """
    h, w = z.shape
    # Light travels toward azimuth+180. In image coords (x right, y down) that is
    # (sin, -cos) of the travel azimuth. Rotate so it points along +x.
    travel = math.radians(azimuth_deg + 180.0)
    angle = math.degrees(math.atan2(-math.cos(travel), math.sin(travel)))
    floor = float(z.min())
    zr = rotate(z, angle, reshape=True, order=1, cval=floor - 1e6)
    g = zr + np.arange(zr.shape[1], dtype=np.float64)[None, :] * (spacing * math.tan(math.radians(max(altitude_deg, 0.1))))
    best = np.maximum.accumulate(g, axis=1)
    lit = np.ones(zr.shape, dtype=np.float32)
    lit[:, 1:] = (best[:, :-1] <= g[:, 1:] + 1e-9 * (1 + np.abs(g[:, 1:]))).astype(np.float32)
    back = rotate(lit, -angle, reshape=True, order=1, cval=1.0)
    r0 = (back.shape[0] - h) // 2
    c0 = (back.shape[1] - w) // 2
    return back[r0:r0 + h, c0:c0 + w]


def light_fraction(z: np.ndarray, spacing: float, azimuth_deg: float, altitude_deg: float,
                   sun_angle_deg: float = 0.0, rings: int = 2) -> np.ndarray:
    """Fraction of the sun disc visible from each cell (1 = fully lit, 0 = in shadow).

    z and spacing share units. Azimuth is the direction the sun is in, clockwise from
    north (image up). ``sun_angle_deg`` is the disc's angular diameter (Blender's sun
    angle); the disc is sampled on ``rings`` concentric rings plus its center, across
    as well as up and down, so a thin spike only blocks the sliver of sun it covers.
    """
    z = np.asarray(z, dtype=np.float64)
    z = np.nan_to_num(z, nan=float(np.nanmin(z)))
    radius = sun_angle_deg / 2.0
    points = [(0.0, 0.0)]
    if radius > 0:
        for k in range(1, rings + 1):
            r = radius * k / rings
            n = 6 * k
            for j in range(n):
                a = 2 * math.pi * (j + 0.5 * (k % 2)) / n
                points.append((r * math.cos(a), r * math.sin(a)))
    cos_alt = max(math.cos(math.radians(altitude_deg)), 1e-3)
    lit = np.zeros(z.shape, dtype=np.float32)
    for d_across, d_up in points:
        lit += _hard_shadow_lit(z, spacing, azimuth_deg + d_across / cos_alt, altitude_deg + d_up)
    return np.clip(lit / len(points), 0.0, 1.0)
