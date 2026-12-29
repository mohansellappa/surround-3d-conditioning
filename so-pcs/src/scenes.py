"""
Deterministic 8-scene 3D procedural architectural & outdoor benchmark suite
with exact vectorized analytical ray-casting (box slabs + ground/sky dome),
procedural textures (wood, tiles, brick, plaster, foliage, bookshelves, paintings,
rugs, awnings, windows), directional soft-like lighting, exact depth, normals,
and Surround-exact sparse-view point-cloud construction with configurable
heteroscedastic depth noise, outliers, and confidence scores.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from spherical_math import (
    erp_directions,
    look_at_rotation,
    perspective_directions,
    rotation_to_yaw_pitch,
    yaw_pitch_to_rotation,
)


@dataclass
class Box:
    bmin: np.ndarray          # (3,)
    bmax: np.ndarray          # (3,)
    color: np.ndarray         # (3,) base RGB in [0,1]
    tex: str = "plaster"      # solid, plaster, wood, tile, brick, rug, bookshelf, art, foliage, window, metal, stone
    scale: float = 1.0        # texture spatial frequency
    emissive: float = 0.0     # additive self-illumination (lights, windows, sky)


@dataclass
class Scene3D:
    name: str
    category: str             # indoor / corridor / atrium / outdoor
    boxes: List[Box]
    lights: List[Tuple[np.ndarray, np.ndarray, float]]  # (pos, color, power)
    ambient: float
    sky_color_horizon: np.ndarray
    sky_color_zenith: np.ndarray
    anchor_pos: np.ndarray    # typical room center
    bounds_min: np.ndarray
    bounds_max: np.ndarray
    input_views: List[Tuple[np.ndarray, np.ndarray]]     # [(pos, target), ...]
    trajectory_centers: List[np.ndarray]                 # base camera centers for paths
    offpath_centers: List[np.ndarray]                    # off-path elevation loop centers
    candidate_views: List[Tuple[np.ndarray, np.ndarray]] # pool for SO-NBV
    is_outdoor: bool = False
    _bmin_arr: np.ndarray = field(init=False, repr=False)
    _bmax_arr: np.ndarray = field(init=False, repr=False)
    _col_arr: np.ndarray = field(init=False, repr=False)
    _emi_arr: np.ndarray = field(init=False, repr=False)
    _tex_codes: np.ndarray = field(init=False, repr=False)
    _scale_arr: np.ndarray = field(init=False, repr=False)

    TEX_MAP = {
        "solid": 0, "plaster": 1, "wood": 2, "tile": 3, "brick": 4,
        "rug": 5, "bookshelf": 6, "art": 7, "foliage": 8, "window": 9,
        "metal": 10, "stone": 11, "sky": 12,
    }

    def __post_init__(self):
        n = len(self.boxes)
        self._bmin_arr = np.array([b.bmin for b in self.boxes], dtype=np.float64)
        self._bmax_arr = np.array([b.bmax for b in self.boxes], dtype=np.float64)
        self._col_arr = np.array([b.color for b in self.boxes], dtype=np.float64)
        self._emi_arr = np.array([b.emissive for b in self.boxes], dtype=np.float64)
        self._tex_codes = np.array([self.TEX_MAP.get(b.tex, 0) for b in self.boxes], dtype=np.int32)
        self._scale_arr = np.array([b.scale for b in self.boxes], dtype=np.float64)


def _box(x0, y0, z0, x1, y1, z1, color, tex="plaster", scale=1.0, emissive=0.0) -> Box:
    return Box(
        bmin=np.array([min(x0, x1), min(y0, y1), min(z0, z1)], dtype=np.float64),
        bmax=np.array([max(x0, x1), max(y0, y1), max(z0, z1)], dtype=np.float64),
        color=np.array(color, dtype=np.float64),
        tex=tex,
        scale=scale,
        emissive=emissive,
    )


def _make_room_shell(W, H, D, wall_col=(0.86, 0.84, 0.79), floor_col=(0.56, 0.42, 0.28),
                     ceil_col=(0.93, 0.93, 0.91), floor_tex="wood", wall_tex="plaster", t=0.25):
    hx, hz = W * 0.5, D * 0.5
    return [
        _box(-hx - t, -t, -hz - t, hx + t, 0.0, hz + t, floor_col, floor_tex, 1.2),   # floor
        _box(-hx - t, H, -hz - t, hx + t, H + t, hz + t, ceil_col, "plaster", 0.7),   # ceiling
        _box(-hx - t, 0.0, -hz - t, hx + t, H, -hz, wall_col, wall_tex, 1.0),         # north (-Z)
        _box(-hx - t, 0.0, hz, hx + t, H, hz + t, wall_col, wall_tex, 1.0),           # south (+Z)
        _box(-hx - t, 0.0, -hz, -hx, H, hz, wall_col, wall_tex, 1.0),                 # west (-X)
        _box(hx, 0.0, -hz, hx + t, H, hz, wall_col, wall_tex, 1.0),                   # east (+X)
    ]


def _make_candidate_pool(positions: List[Tuple[float, float, float]], look_target: np.ndarray,
                         n_headings: int = 8) -> List[Tuple[np.ndarray, np.ndarray]]:
    pool = []
    for p in positions:
        pos = np.array(p, dtype=np.float64)
        for k in range(n_headings):
            yaw = (2.0 * math.pi * k) / n_headings
            R = yaw_pitch_to_rotation(yaw, 0.0)
            tgt = pos - R[:, 2] * 2.5
            pool.append((pos, tgt))
    return pool


# ---------------------------------------------------------------------------
# 8 Diverse 3D Scenes
# ---------------------------------------------------------------------------

def build_scene_living_room() -> Scene3D:
    b = _make_room_shell(8.0, 3.2, 7.0, wall_col=(0.88, 0.85, 0.80), floor_col=(0.58, 0.42, 0.27), floor_tex="wood")
    # Rug
    b.append(_box(-1.8, 0.0, -1.6, 1.8, 0.03, 1.5, (0.62, 0.28, 0.24), "rug", 2.0))
    # Sofa facing -Z
    b.append(_box(-1.3, 0.0, 0.9, 1.3, 0.45, 1.8, (0.28, 0.36, 0.48), "plaster", 2.5))
    b.append(_box(-1.3, 0.45, 1.55, 1.3, 0.92, 1.8, (0.25, 0.33, 0.45), "plaster", 2.5))
    b.append(_box(-1.45, 0.0, 0.9, -1.3, 0.68, 1.8, (0.25, 0.33, 0.45), "plaster", 2.5))
    b.append(_box(1.3, 0.0, 0.9, 1.45, 0.68, 1.8, (0.25, 0.33, 0.45), "plaster", 2.5))
    # Coffee table
    b.append(_box(-0.75, 0.36, -0.5, 0.75, 0.42, 0.4, (0.38, 0.26, 0.16), "wood", 2.0))
    for lx in (-0.65, 0.60):
        for lz in (-0.42, 0.32):
            b.append(_box(lx, 0.0, lz, lx + 0.06, 0.36, lz + 0.06, (0.22, 0.22, 0.24), "metal", 1.0))
    # TV console & TV on north wall (-Z)
    b.append(_box(-1.5, 0.0, -3.45, 1.5, 0.55, -2.9, (0.34, 0.24, 0.16), "wood", 2.0))
    b.append(_box(-1.05, 0.85, -3.42, 1.05, 1.95, -3.32, (0.10, 0.11, 0.13), "metal", 1.0))
    # Bookshelf on west wall (-X)
    b.append(_box(-3.95, 0.0, -2.2, -3.50, 2.35, 0.5, (0.45, 0.31, 0.19), "bookshelf", 2.2))
    # Armchair
    b.append(_box(2.0, 0.0, -0.8, 2.9, 0.45, 0.1, (0.72, 0.49, 0.22), "plaster", 3.0))
    b.append(_box(2.65, 0.45, -0.8, 2.9, 0.98, 0.1, (0.68, 0.45, 0.20), "plaster", 3.0))
    # Bright window on east wall (+X)
    b.append(_box(3.92, 0.9, -1.8, 4.02, 2.55, 1.8, (0.78, 0.88, 0.98), "window", 1.0, emissive=0.55))
    # Framed paintings
    b.append(_box(-3.98, 1.15, 1.2, -3.91, 2.15, 2.6, (0.76, 0.40, 0.32), "art", 1.6))
    b.append(_box(-1.2, 1.25, 3.41, 1.1, 2.25, 3.49, (0.34, 0.56, 0.48), "art", 1.8))
    # Ceiling lamp
    b.append(_box(-0.45, 2.98, -0.45, 0.45, 3.19, 0.45, (1.0, 0.96, 0.86), "solid", 1.0, emissive=0.6))
    # Potted plant
    b.append(_box(-3.3, 0.0, -3.2, -2.85, 0.48, -2.75, (0.68, 0.38, 0.24), "stone", 2.0))
    b.append(_box(-3.45, 0.48, -3.35, -2.70, 1.45, -2.60, (0.20, 0.48, 0.22), "foliage", 3.0))
    # Side cabinet on south-east
    b.append(_box(2.2, 0.0, 2.2, 3.7, 1.1, 3.3, (0.48, 0.36, 0.25), "wood", 2.0))

    anchor = np.array([0.0, 1.45, 0.0])
    inp = [
        (np.array([-1.6, 1.45, 1.4]), np.array([0.8, 1.2, -2.4])),
        (np.array([1.7, 1.45, 1.3]), np.array([-1.2, 1.2, -2.2])),
        (np.array([-2.2, 1.50, -1.6]), np.array([1.5, 1.25, 1.4])),
        (np.array([2.0, 1.50, -1.7]), np.array([-1.6, 1.3, 1.5])),
    ]
    traj = [np.array([-1.2 + 2.4 * u, 1.45 + 0.08 * math.sin(2 * math.pi * u), 0.7 - 1.5 * u]) for u in np.linspace(0, 1, 21)]
    off = [np.array([1.6 * math.cos(2 * math.pi * u), 1.35 + 0.55 * math.sin(2 * math.pi * u), 1.2 * math.sin(2 * math.pi * u)]) for u in np.linspace(0, 1, 21)]
    cand = _make_candidate_pool([(-2.3, 1.45, -1.8), (2.3, 1.45, -1.8), (-2.3, 1.45, 2.0), (2.3, 1.45, 2.0)], anchor, n_headings=6)
    return Scene3D(
        name="LivingRoom", category="indoor", boxes=b,
        lights=[(np.array([0.0, 2.85, 0.0]), np.array([1.0, 0.96, 0.88]), 1.35),
                (np.array([3.4, 1.8, 0.0]), np.array([0.88, 0.93, 1.0]), 0.85)],
        ambient=0.36, sky_color_horizon=np.array([0.78, 0.84, 0.92]), sky_color_zenith=np.array([0.45, 0.62, 0.88]),
        anchor_pos=anchor, bounds_min=np.array([-4, 0, -3.5]), bounds_max=np.array([4, 3.2, 3.5]),
        input_views=inp, trajectory_centers=traj, offpath_centers=off, candidate_views=cand,
    )


def build_scene_multi_room() -> Scene3D:
    b = _make_room_shell(12.0, 3.2, 7.0, wall_col=(0.86, 0.86, 0.83), floor_col=(0.66, 0.62, 0.56), floor_tex="tile")
    # Central partition wall with a doorway x=0, z in [-1.1, 1.1], h in [0, 2.25]
    b.append(_box(-0.15, 0.0, -3.5, 0.15, 3.2, -1.1, (0.76, 0.68, 0.58), "plaster", 1.2))
    b.append(_box(-0.15, 0.0, 1.1, 0.15, 3.2, 3.5, (0.76, 0.68, 0.58), "plaster", 1.2))
    b.append(_box(-0.15, 2.25, -1.1, 0.15, 3.2, 1.1, (0.76, 0.68, 0.58), "plaster", 1.2))
    # Room A (x < 0): warm study
    b.append(_box(-5.95, 0.0, -2.5, -5.4, 2.4, 2.0, (0.44, 0.28, 0.18), "bookshelf", 2.0))
    b.append(_box(-4.0, 0.0, -1.0, -2.4, 0.78, 0.5, (0.52, 0.36, 0.22), "wood", 2.0))
    b.append(_box(-3.6, 0.0, 1.8, -1.8, 0.03, 3.1, (0.28, 0.44, 0.58), "rug", 2.2))
    b.append(_box(-4.2, 1.1, -3.49, -2.0, 2.2, -3.41, (0.78, 0.36, 0.28), "art", 1.8))
    b.append(_box(-3.2, 2.95, -0.4, -2.4, 3.19, 0.4, (1.0, 0.94, 0.80), "solid", 1.0, emissive=0.55))
    # Room B (x > 0): cool lounge
    b.append(_box(1.8, 0.0, -1.8, 4.4, 0.03, 1.8, (0.64, 0.32, 0.26), "rug", 2.0))
    b.append(_box(2.2, 0.0, -3.3, 4.8, 0.5, -2.5, (0.26, 0.42, 0.38), "plaster", 2.5))
    b.append(_box(2.2, 0.5, -3.3, 4.8, 1.0, -3.05, (0.24, 0.38, 0.35), "plaster", 2.5))
    b.append(_box(5.90, 0.85, -1.6, 6.00, 2.55, 1.6, (0.76, 0.88, 0.99), "window", 1.0, emissive=0.55))
    b.append(_box(2.4, 0.0, 2.2, 4.6, 0.9, 3.3, (0.48, 0.34, 0.22), "wood", 2.0))
    b.append(_box(3.8, 0.0, -0.2, 4.35, 1.5, 0.35, (0.20, 0.49, 0.23), "foliage", 3.0))
    b.append(_box(2.6, 2.95, -0.4, 3.4, 3.19, 0.4, (0.95, 0.97, 1.0), "solid", 1.0, emissive=0.55))

    anchor = np.array([0.0, 1.45, 0.0])
    inp = [
        (np.array([-2.2, 1.45, 0.2]), np.array([1.8, 1.35, 0.0])),
        (np.array([-2.8, 1.45, 2.1]), np.array([-4.5, 1.3, -1.5])),
        (np.array([2.4, 1.45, -0.2]), np.array([-1.5, 1.35, 0.1])),
        (np.array([3.6, 1.45, 1.7]), np.array([4.5, 1.4, -2.0])),
    ]
    traj = [np.array([-3.0 + 6.0 * u, 1.45, 0.35 * math.sin(math.pi * u)]) for u in np.linspace(0, 1, 21)]
    off = [np.array([2.8 * math.cos(2 * math.pi * u), 1.4 + 0.45 * math.sin(2 * math.pi * u), 1.4 * math.sin(2 * math.pi * u)]) for u in np.linspace(0, 1, 21)]
    cand = _make_candidate_pool([(-4.0, 1.45, -1.5), (-2.0, 1.45, 1.8), (2.2, 1.45, -1.6), (4.2, 1.45, 1.5)], anchor, n_headings=6)
    return Scene3D(
        name="MultiRoom", category="indoor", boxes=b,
        lights=[(np.array([-2.8, 2.8, 0.0]), np.array([1.0, 0.92, 0.78]), 1.3),
                (np.array([3.0, 2.8, 0.0]), np.array([0.92, 0.96, 1.0]), 1.3)],
        ambient=0.33, sky_color_horizon=np.array([0.8, 0.85, 0.92]), sky_color_zenith=np.array([0.45, 0.62, 0.88]),
        anchor_pos=anchor, bounds_min=np.array([-6, 0, -3.5]), bounds_max=np.array([6, 3.2, 3.5]),
        input_views=inp, trajectory_centers=traj, offpath_centers=off, candidate_views=cand,
    )


def build_scene_long_corridor() -> Scene3D:
    b = _make_room_shell(3.6, 3.0, 26.0, wall_col=(0.82, 0.80, 0.76), floor_col=(0.56, 0.56, 0.58), floor_tex="tile", wall_tex="brick")
    # Repeating doors, pilasters, ceiling lights along corridor
    for z in np.linspace(-10.5, 10.5, 6):
        b.append(_box(-1.80, 0.0, z - 0.5, -1.72, 2.15, z + 0.5, (0.42, 0.28, 0.17), "wood", 2.0))
        b.append(_box(1.72, 0.0, z - 0.5, 1.80, 2.15, z + 0.5, (0.42, 0.28, 0.17), "wood", 2.0))
        b.append(_box(-0.35, 2.86, z - 0.4, 0.35, 2.99, z + 0.4, (1.0, 0.95, 0.84), "solid", 1.0, emissive=0.55))
        # Pilasters
        b.append(_box(-1.80, 0.0, z + 1.8, -1.62, 3.0, z + 2.05, (0.72, 0.69, 0.64), "stone", 1.5))
        b.append(_box(1.62, 0.0, z + 1.8, 1.80, 3.0, z + 2.05, (0.72, 0.69, 0.64), "stone", 1.5))
    # End bright window at -Z and art at +Z
    b.append(_box(-1.1, 0.8, -12.98, 1.1, 2.4, -12.88, (0.76, 0.88, 1.0), "window", 1.0, emissive=0.6))
    b.append(_box(-1.0, 1.0, 12.88, 1.0, 2.2, 12.98, (0.76, 0.38, 0.30), "art", 1.5))
    # Runner rug
    b.append(_box(-0.7, 0.0, -11.5, 0.7, 0.025, 11.5, (0.58, 0.24, 0.22), "rug", 1.5))

    anchor = np.array([0.0, 1.45, 0.0])
    inp = [
        (np.array([-0.5, 1.45, 6.0]), np.array([0.1, 1.4, -6.0])),
        (np.array([0.6, 1.45, 2.5]), np.array([-0.3, 1.4, -8.0])),
        (np.array([-0.4, 1.45, -3.5]), np.array([0.3, 1.4, 6.0])),
        (np.array([0.5, 1.45, -7.0]), np.array([-0.1, 1.4, 4.0])),
    ]
    traj = [np.array([0.25 * math.sin(2 * math.pi * u), 1.45, 5.0 - 10.0 * u]) for u in np.linspace(0, 1, 21)]
    off = [np.array([0.7 * math.sin(2 * math.pi * u), 1.4 + 0.4 * math.sin(4 * math.pi * u), 4.5 * math.cos(2 * math.pi * u)]) for u in np.linspace(0, 1, 21)]
    cand = _make_candidate_pool([(0.0, 1.45, -9.0), (0.0, 1.45, -3.0), (0.0, 1.45, 3.0), (0.0, 1.45, 9.0)], anchor, n_headings=6)
    return Scene3D(
        name="LongCorridor", category="corridor", boxes=b,
        lights=[(np.array([0.0, 2.7, -8.0]), np.array([1.0, 0.95, 0.86]), 1.2),
                (np.array([0.0, 2.7, 0.0]), np.array([1.0, 0.95, 0.86]), 1.2),
                (np.array([0.0, 2.7, 8.0]), np.array([1.0, 0.95, 0.86]), 1.2)],
        ambient=0.35, sky_color_horizon=np.array([0.8, 0.85, 0.92]), sky_color_zenith=np.array([0.45, 0.62, 0.88]),
        anchor_pos=anchor, bounds_min=np.array([-1.8, 0, -13]), bounds_max=np.array([1.8, 3.0, 13]),
        input_views=inp, trajectory_centers=traj, offpath_centers=off, candidate_views=cand,
    )


def build_scene_atrium() -> Scene3D:
    b = _make_room_shell(14.0, 8.5, 14.0, wall_col=(0.86, 0.84, 0.79), floor_col=(0.72, 0.69, 0.63), floor_tex="tile", wall_tex="stone")
    # Skylight at zenith
    b.append(_box(-3.6, 8.35, -3.6, 3.6, 8.49, 3.6, (0.76, 0.88, 1.0), "window", 1.0, emissive=0.72))
    # 4 tall columns
    for px in (-3.6, 3.6):
        for pz in (-3.6, 3.6):
            b.append(_box(px - 0.45, 0.0, pz - 0.45, px + 0.45, 8.5, pz + 0.45, (0.78, 0.75, 0.70), "stone", 1.8))
    # Mezzanine balcony
    b.append(_box(-7.0, 3.8, -7.0, 7.0, 4.15, -4.4, (0.58, 0.46, 0.34), "wood", 1.2))
    b.append(_box(-7.0, 4.15, -4.55, 7.0, 5.05, -4.4, (0.30, 0.32, 0.36), "metal", 1.5))
    # Central sculpture / pedestal
    b.append(_box(-1.0, 0.0, -1.0, 1.0, 1.05, 1.0, (0.64, 0.60, 0.54), "stone", 2.0))
    b.append(_box(-0.55, 1.05, -0.55, 0.55, 2.8, 0.55, (0.78, 0.50, 0.28), "art", 2.0))
    # Planters
    for sx in (-5.0, 5.0):
        for sz in (3.0, -1.5):
            b.append(_box(sx - 0.7, 0.0, sz - 0.7, sx + 0.7, 0.65, sz + 0.7, (0.56, 0.52, 0.47), "stone", 2.0))
            b.append(_box(sx - 0.85, 0.65, sz - 0.85, sx + 0.85, 2.1, sz + 0.85, (0.20, 0.49, 0.24), "foliage", 2.8))
    # Large banner artworks on walls
    b.append(_box(-6.98, 1.8, -2.5, -6.90, 6.0, 2.5, (0.76, 0.34, 0.28), "art", 1.2))
    b.append(_box(6.90, 1.8, -2.5, 6.98, 6.0, 2.5, (0.26, 0.48, 0.68), "art", 1.2))

    anchor = np.array([0.0, 2.2, 2.4])
    inp = [
        (np.array([-2.8, 1.6, 4.4]), np.array([0.5, 2.6, -2.0])),
        (np.array([2.9, 1.6, 4.2]), np.array([-0.5, 2.8, -2.2])),
        (np.array([-4.0, 2.0, -1.2]), np.array([2.0, 2.5, 1.8])),
        (np.array([3.8, 2.0, -1.4]), np.array([-2.2, 2.6, 2.0])),
    ]
    traj = [np.array([-2.2 + 4.4 * u, 1.6 + 1.8 * u, 3.6 - 1.2 * math.sin(math.pi * u)]) for u in np.linspace(0, 1, 21)]
    off = [np.array([2.8 * math.cos(2 * math.pi * u), 1.8 + 1.8 * (0.5 + 0.5 * math.sin(2 * math.pi * u)), 2.8 * math.sin(2 * math.pi * u)]) for u in np.linspace(0, 1, 21)]
    cand = _make_candidate_pool([(-4.5, 1.6, 4.5), (4.5, 1.6, 4.5), (-4.5, 4.8, -5.2), (4.5, 4.8, -5.2)], anchor, n_headings=6)
    return Scene3D(
        name="AtriumHall", category="atrium", boxes=b,
        lights=[(np.array([0.0, 7.6, 0.0]), np.array([0.96, 0.98, 1.0]), 2.0),
                (np.array([-3.0, 5.2, 3.0]), np.array([1.0, 0.94, 0.84]), 1.2)],
        ambient=0.38, sky_color_horizon=np.array([0.78, 0.86, 0.95]), sky_color_zenith=np.array([0.42, 0.62, 0.92]),
        anchor_pos=anchor, bounds_min=np.array([-7, 0, -7]), bounds_max=np.array([7, 8.5, 7]),
        input_views=inp, trajectory_centers=traj, offpath_centers=off, candidate_views=cand,
    )


def build_scene_outdoor_courtyard() -> Scene3D:
    b = [
        # Ground plaza
        _box(-35.0, -0.3, -35.0, 35.0, 0.0, 35.0, (0.64, 0.61, 0.55), "stone", 0.5),
        # Central fountain
        _box(-2.4, 0.0, -2.4, 2.4, 0.65, 2.4, (0.72, 0.70, 0.66), "stone", 1.5),
        _box(-1.9, 0.55, -1.9, 1.9, 0.68, 1.9, (0.28, 0.54, 0.74), "tile", 2.0),
        _box(-0.5, 0.65, -0.5, 0.5, 2.4, 0.5, (0.76, 0.74, 0.70), "stone", 1.5),
        # Surrounding low/mid-rise buildings
        _box(-22.0, 0.0, -18.0, -12.0, 12.0, -11.0, (0.78, 0.54, 0.42), "brick", 0.7),
        _box(-10.0, 0.0, -20.0, 8.0, 9.5, -12.5, (0.82, 0.78, 0.70), "plaster", 0.6),
        _box(11.0, 0.0, -19.0, 23.0, 14.5, -10.5, (0.62, 0.66, 0.72), "stone", 0.6),
        _box(13.0, 0.0, -7.0, 22.0, 10.0, 12.0, (0.74, 0.64, 0.52), "brick", 0.7),
        _box(-22.0, 0.0, -6.0, -13.0, 11.0, 13.0, (0.70, 0.72, 0.68), "plaster", 0.6),
        _box(-16.0, 0.0, 14.0, 16.0, 8.5, 22.0, (0.68, 0.52, 0.44), "brick", 0.6),
        # Distant skyline towers (large depth dynamic range!)
        _box(-26.0, 0.0, -34.0, -16.0, 26.0, -25.0, (0.58, 0.64, 0.74), "metal", 0.4),
        _box(16.0, 0.0, -33.0, 27.0, 22.0, -24.0, (0.62, 0.67, 0.75), "metal", 0.4),
    ]
    # Trees around courtyard
    for tx, tz in [(-7.0, -6.5), (7.5, -6.0), (-7.8, 6.8), (7.2, 6.5)]:
        b.append(_box(tx - 0.35, 0.0, tz - 0.35, tx + 0.35, 2.8, tz + 0.35, (0.40, 0.28, 0.18), "wood", 2.0))
        b.append(_box(tx - 1.8, 2.6, tz - 1.8, tx + 1.8, 5.8, tz + 1.8, (0.22, 0.50, 0.24), "foliage", 1.8))
    # Benches
    for bx, bz in [(-4.2, 0.0), (4.2, 0.0)]:
        b.append(_box(bx - 0.35, 0.0, bz - 1.1, bx + 0.35, 0.52, bz + 1.1, (0.46, 0.32, 0.20), "wood", 2.0))

    anchor = np.array([0.0, 1.7, 5.5])
    inp = [
        (np.array([-5.2, 1.7, 6.2]), np.array([0.5, 2.2, -4.0])),
        (np.array([5.4, 1.7, 5.8]), np.array([-0.5, 2.2, -4.0])),
        (np.array([-5.8, 1.8, -3.8]), np.array([2.0, 2.0, 3.0])),
        (np.array([5.8, 1.8, -4.0]), np.array([-2.0, 2.0, 3.2])),
    ]
    traj = [np.array([-4.0 + 8.0 * u, 1.75 + 0.3 * math.sin(math.pi * u), 5.6 - 1.4 * math.sin(math.pi * u)]) for u in np.linspace(0, 1, 21)]
    off = [np.array([5.0 * math.cos(2 * math.pi * u), 2.2 + 1.2 * math.sin(2 * math.pi * u), 5.0 * math.sin(2 * math.pi * u)]) for u in np.linspace(0, 1, 21)]
    cand = _make_candidate_pool([(-8.5, 1.8, 9.0), (8.5, 1.8, 9.0), (-8.5, 1.8, -8.5), (8.5, 1.8, -8.5)], anchor, n_headings=6)
    return Scene3D(
        name="Courtyard", category="outdoor", boxes=b,
        lights=[(np.array([18.0, 28.0, 14.0]), np.array([1.0, 0.96, 0.88]), 1.8)],
        ambient=0.45, sky_color_horizon=np.array([0.76, 0.84, 0.94]), sky_color_zenith=np.array([0.30, 0.54, 0.88]),
        anchor_pos=anchor, bounds_min=np.array([-30, 0, -30]), bounds_max=np.array([30, 26, 30]),
        input_views=inp, trajectory_centers=traj, offpath_centers=off, candidate_views=cand,
        is_outdoor=True,
    )


def build_scene_kitchen() -> Scene3D:
    b = _make_room_shell(8.5, 3.1, 7.2, wall_col=(0.90, 0.89, 0.85), floor_col=(0.74, 0.72, 0.68), floor_tex="tile")
    # Kitchen island
    b.append(_box(-1.3, 0.0, -0.7, 1.3, 0.92, 0.6, (0.28, 0.34, 0.40), "plaster", 2.0))
    b.append(_box(-1.4, 0.92, -0.8, 1.4, 0.98, 0.7, (0.86, 0.85, 0.82), "stone", 2.5))
    # Back counter & upper cabinets on -Z
    b.append(_box(-3.8, 0.0, -3.55, 3.8, 0.92, -2.85, (0.48, 0.36, 0.26), "wood", 2.2))
    b.append(_box(-3.8, 1.55, -3.55, 3.8, 2.55, -3.10, (0.84, 0.82, 0.78), "plaster", 1.8))
    b.append(_box(-3.8, 0.92, -3.55, 3.8, 1.55, -3.45, (0.56, 0.66, 0.72), "tile", 3.5))
    # Fridge on west wall
    b.append(_box(-4.20, 0.0, -2.6, -3.45, 2.15, -1.6, (0.72, 0.74, 0.77), "metal", 1.2))
    # Dining table & chairs on +Z
    b.append(_box(-1.4, 0.72, 1.75, 1.4, 0.78, 2.95, (0.52, 0.35, 0.21), "wood", 2.0))
    for cx in (-1.0, 0.0, 1.0):
        b.append(_box(cx - 0.22, 0.0, 1.35, cx + 0.22, 0.46, 1.72, (0.32, 0.30, 0.28), "wood", 2.0))
        b.append(_box(cx - 0.22, 0.0, 2.98, cx + 0.22, 0.46, 3.35, (0.32, 0.30, 0.28), "wood", 2.0))
    # Window on east wall
    b.append(_box(4.18, 1.0, -1.2, 4.26, 2.4, 1.8, (0.80, 0.90, 1.0), "window", 1.0, emissive=0.55))
    # Pendant lights over island
    for lx in (-0.75, 0.75):
        b.append(_box(lx - 0.16, 2.05, -0.18, lx + 0.16, 2.30, 0.18, (1.0, 0.92, 0.74), "solid", 1.0, emissive=0.6))
    # Wall art on west
    b.append(_box(-4.22, 1.15, 0.6, -4.14, 2.15, 2.1, (0.78, 0.46, 0.26), "art", 1.8))

    anchor = np.array([0.0, 1.45, 0.9])
    inp = [
        (np.array([-2.3, 1.45, 1.3]), np.array([0.8, 1.15, -2.5])),
        (np.array([2.2, 1.45, 1.2]), np.array([-0.8, 1.15, -2.5])),
        (np.array([-2.6, 1.45, -1.6]), np.array([1.2, 1.1, 1.8])),
        (np.array([2.6, 1.45, -1.5]), np.array([-1.0, 1.1, 1.9])),
    ]
    traj = [np.array([-1.8 + 3.6 * u, 1.45, 1.2 - 0.6 * math.sin(math.pi * u)]) for u in np.linspace(0, 1, 21)]
    off = [np.array([2.1 * math.cos(2 * math.pi * u), 1.4 + 0.45 * math.sin(2 * math.pi * u), 1.3 * math.sin(2 * math.pi * u)]) for u in np.linspace(0, 1, 21)]
    cand = _make_candidate_pool([(-3.0, 1.45, -1.8), (3.0, 1.45, -1.8), (-3.0, 1.45, 2.4), (3.0, 1.45, 2.4)], anchor, n_headings=6)
    return Scene3D(
        name="KitchenDining", category="indoor", boxes=b,
        lights=[(np.array([0.0, 2.5, 0.0]), np.array([1.0, 0.95, 0.85]), 1.35),
                (np.array([3.6, 1.8, 0.2]), np.array([0.88, 0.94, 1.0]), 0.85)],
        ambient=0.38, sky_color_horizon=np.array([0.8, 0.85, 0.92]), sky_color_zenith=np.array([0.45, 0.62, 0.88]),
        anchor_pos=anchor, bounds_min=np.array([-4.25, 0, -3.6]), bounds_max=np.array([4.25, 3.1, 3.6]),
        input_views=inp, trajectory_centers=traj, offpath_centers=off, candidate_views=cand,
    )


def build_scene_office_lshape() -> Scene3D:
    b = _make_room_shell(10.0, 3.1, 10.0, wall_col=(0.85, 0.86, 0.84), floor_col=(0.48, 0.50, 0.54), floor_tex="rug")
    # Block the (+X, -Z) quadrant to form an L-shape!
    b.append(_box(0.5, 0.0, -5.0, 5.0, 3.1, -0.5, (0.78, 0.77, 0.73), "plaster", 1.1))
    # Wing 1 (-X, -Z): desks & monitors
    for dz in (-3.8, -1.8):
        b.append(_box(-4.6, 0.72, dz - 0.4, -2.0, 0.78, dz + 0.4, (0.58, 0.45, 0.30), "wood", 2.0))
        b.append(_box(-3.6, 0.82, dz - 0.28, -2.7, 1.32, dz - 0.22, (0.12, 0.14, 0.18), "metal", 1.0))
    b.append(_box(-4.95, 0.0, -4.6, -4.5, 2.3, -2.8, (0.44, 0.30, 0.20), "bookshelf", 2.0))
    # Wing 2 (+X, +Z): conference area
    b.append(_box(1.5, 0.72, 1.4, 4.1, 0.78, 2.9, (0.46, 0.32, 0.21), "wood", 1.8))
    b.append(_box(4.90, 0.9, 0.6, 5.00, 2.5, 3.6, (0.78, 0.89, 1.0), "window", 1.0, emissive=0.55))
    b.append(_box(1.2, 1.1, 4.90, 3.8, 2.3, 4.98, (0.30, 0.52, 0.66), "art", 1.6))
    # Corner plant & whiteboard
    b.append(_box(-4.6, 0.0, 3.8, -3.7, 1.65, 4.7, (0.20, 0.48, 0.22), "foliage", 2.8))
    b.append(_box(-2.8, 0.95, 4.90, -0.4, 2.25, 4.98, (0.94, 0.95, 0.96), "solid", 1.0))
    # Ceiling lights
    for lx, lz in [(-2.2, -2.6), (-2.2, 2.2), (2.4, 2.2)]:
        b.append(_box(lx - 0.4, 2.92, lz - 0.4, lx + 0.4, 3.09, lz + 0.4, (1.0, 0.97, 0.90), "solid", 1.0, emissive=0.55))

    anchor = np.array([-1.8, 1.45, 2.0])
    inp = [
        (np.array([-2.2, 1.45, -0.5]), np.array([-2.4, 1.25, -3.8])),
        (np.array([-1.2, 1.45, 2.6]), np.array([-2.5, 1.35, -1.8])),
        (np.array([-0.2, 1.45, 2.1]), np.array([3.2, 1.3, 2.2])),
        (np.array([1.8, 1.45, 0.6]), np.array([3.0, 1.3, 3.8])),
    ]
    traj = [np.array([-2.0 + 4.0 * u, 1.45, -2.2 + 4.4 * u]) for u in np.linspace(0, 1, 21)]
    off = [np.array([-1.5 + 2.6 * math.cos(2 * math.pi * u), 1.4 + 0.4 * math.sin(2 * math.pi * u), 2.2 + 1.4 * math.sin(2 * math.pi * u)]) for u in np.linspace(0, 1, 21)]
    cand = _make_candidate_pool([(-2.8, 1.45, -3.2), (-3.2, 1.45, 2.2), (0.6, 1.45, 3.6), (3.4, 1.45, 0.4)], anchor, n_headings=6)
    return Scene3D(
        name="OfficeLShape", category="indoor", boxes=b,
        lights=[(np.array([-2.2, 2.75, -2.6]), np.array([1.0, 0.96, 0.90]), 1.2),
                (np.array([-2.2, 2.75, 2.2]), np.array([1.0, 0.96, 0.90]), 1.1),
                (np.array([2.4, 2.75, 2.2]), np.array([0.92, 0.96, 1.0]), 1.2)],
        ambient=0.35, sky_color_horizon=np.array([0.8, 0.86, 0.94]), sky_color_zenith=np.array([0.42, 0.60, 0.88]),
        anchor_pos=anchor, bounds_min=np.array([-5, 0, -5]), bounds_max=np.array([5, 3.1, 5]),
        input_views=inp, trajectory_centers=traj, offpath_centers=off, candidate_views=cand,
    )


def build_scene_street_canyon() -> Scene3D:
    b = [
        # Road & sidewalks
        _box(-6.0, -0.25, -45.0, 6.0, 0.0, 45.0, (0.28, 0.29, 0.31), "stone", 0.6),
        _box(-10.0, -0.15, -45.0, -5.0, 0.14, 45.0, (0.64, 0.62, 0.58), "tile", 0.8),
        _box(5.0, -0.15, -45.0, 10.0, 0.14, 45.0, (0.64, 0.62, 0.58), "tile", 0.8),
    ]
    palette = [(0.76, 0.52, 0.40), (0.66, 0.70, 0.74), (0.82, 0.76, 0.66), (0.58, 0.62, 0.56), (0.72, 0.60, 0.52)]
    texs = ["brick", "stone", "plaster", "brick", "stone"]
    for i, z in enumerate(range(-32, 33, 12)):
        col_l = palette[i % len(palette)]
        col_r = palette[(i + 2) % len(palette)]
        h_l = 10.0 + (i % 3) * 4.5
        h_r = 11.0 + ((i + 1) % 3) * 5.0
        b.append(_box(-16.0, 0.0, z - 5.6, -8.5, h_l, z + 5.6, col_l, texs[i % 5], 0.55))
        b.append(_box(8.5, 0.0, z - 5.6, 16.0, h_r, z + 5.6, col_r, texs[(i + 1) % 5], 0.55))
        # Awnings
        b.append(_box(-8.5, 2.8, z - 3.0, -6.8, 3.1, z + 3.0, (0.68, 0.24, 0.22) if i % 2 == 0 else (0.20, 0.44, 0.58), "rug", 1.5))
        b.append(_box(6.8, 2.8, z - 3.0, 8.5, 3.1, z + 3.0, (0.24, 0.50, 0.34) if i % 2 == 0 else (0.72, 0.50, 0.20), "rug", 1.5))
        # Street lamps
        b.append(_box(-5.5, 0.14, z + 4.8, -5.32, 4.8, z + 4.98, (0.22, 0.24, 0.26), "metal", 1.0))
        b.append(_box(5.32, 0.14, z + 4.8, 5.5, 4.8, z + 4.98, (0.22, 0.24, 0.26), "metal", 1.0))
    # Distant landmark tower at -Z
    b.append(_box(-4.5, 0.0, -43.0, 4.5, 28.0, -37.0, (0.60, 0.66, 0.74), "metal", 0.35))

    anchor = np.array([0.0, 1.8, 0.0])
    inp = [
        (np.array([-2.2, 1.75, 10.0]), np.array([0.4, 2.4, -10.0])),
        (np.array([2.2, 1.75, 4.5]), np.array([-0.5, 2.2, -12.0])),
        (np.array([-2.0, 1.75, -5.0]), np.array([0.6, 2.2, 10.0])),
        (np.array([2.3, 1.75, -10.5]), np.array([-0.4, 2.2, 8.0])),
    ]
    traj = [np.array([1.2 * math.sin(2 * math.pi * u), 1.8, 8.0 - 16.0 * u]) for u in np.linspace(0, 1, 21)]
    off = [np.array([3.2 * math.sin(2 * math.pi * u), 2.2 + 1.4 * math.sin(4 * math.pi * u), 7.0 * math.cos(2 * math.pi * u)]) for u in np.linspace(0, 1, 21)]
    cand = _make_candidate_pool([(-3.5, 1.8, -14.0), (3.5, 1.8, -5.0), (-3.5, 1.8, 5.0), (3.5, 1.8, 14.0)], anchor, n_headings=6)
    return Scene3D(
        name="StreetCanyon", category="outdoor", boxes=b,
        lights=[(np.array([12.0, 34.0, 18.0]), np.array([1.0, 0.96, 0.88]), 1.9)],
        ambient=0.44, sky_color_horizon=np.array([0.78, 0.84, 0.92]), sky_color_zenith=np.array([0.28, 0.52, 0.88]),
        anchor_pos=anchor, bounds_min=np.array([-16, 0, -43]), bounds_max=np.array([16, 28, 35]),
        input_views=inp, trajectory_centers=traj, offpath_centers=off, candidate_views=cand,
        is_outdoor=True,
    )


def get_all_scenes() -> List[Scene3D]:
    return [
        build_scene_living_room(),
        build_scene_multi_room(),
        build_scene_long_corridor(),
        build_scene_atrium(),
        build_scene_outdoor_courtyard(),
        build_scene_kitchen(),
        build_scene_office_lshape(),
        build_scene_street_canyon(),
    ]


# ---------------------------------------------------------------------------
# Vectorized Procedural Texturing & Analytical Ray-Caster
# ---------------------------------------------------------------------------

def _eval_texture(pos: np.ndarray, normal: np.ndarray, base_col: np.ndarray,
                  tex_code: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Fast vectorized procedural albedo modulation on hit points."""
    # Choose planar UV depending on dominant normal axis
    an = np.abs(normal)
    dom = np.argmax(an, axis=1)
    u = np.where(dom == 0, pos[:, 2], pos[:, 0]) * scale
    v = np.where(dom == 1, pos[:, 2], pos[:, 1]) * scale

    mod = np.ones((len(pos), 3), dtype=np.float64)

    # 1: plaster (subtle mottled variation)
    m = tex_code == 1
    if np.any(m):
        val = 0.93 + 0.07 * np.sin(u[m] * 3.1 + np.cos(v[m] * 2.7)) * np.cos(v[m] * 4.3)
        mod[m] = val[:, None]

    # 2: wood (planks + grain)
    m = tex_code == 2
    if np.any(m):
        uu, vv = u[m], v[m]
        plank = (np.floor(vv * 3.5) % 2) * 0.08
        grain = 0.09 * np.sin(uu * 2.3 + 2.0 * np.sin(vv * 22.0))
        seam = np.where(np.abs((vv * 3.5) % 1.0 - 0.5) > 0.46, -0.22, 0.0)
        val = 0.92 + plank + grain + seam
        mod[m] = val[:, None]

    # 3: tile (checker + grout)
    m = tex_code == 3
    if np.any(m):
        uu, vv = u[m] * 2.0, v[m] * 2.0
        chk = ((np.floor(uu) + np.floor(vv)) % 2) * 0.14 - 0.07
        fu = np.abs(uu % 1.0 - 0.5)
        fv = np.abs(vv % 1.0 - 0.5)
        grout = np.where((fu > 0.46) | (fv > 0.46), -0.25, 0.0)
        val = 0.98 + chk + grout
        mod[m] = val[:, None]

    # 4: brick
    m = tex_code == 4
    if np.any(m):
        uu, vv = u[m] * 1.8, v[m] * 3.6
        row = np.floor(vv)
        uu = uu + (row % 2) * 0.5
        fu = np.abs(uu % 1.0 - 0.5)
        fv = np.abs(vv % 1.0 - 0.5)
        var = 0.08 * np.sin(np.floor(uu) * 12.7 + row * 31.3)
        mortar = np.where((fu > 0.45) | (fv > 0.43), -0.28, var)
        mod[m] = (0.98 + mortar)[:, None]

    # 5: rug (striped/geometric woven)
    m = tex_code == 5
    if np.any(m):
        uu, vv = u[m], v[m]
        pat = 0.15 * np.sin(uu * 9.0) * np.cos(vv * 9.0) + 0.08 * np.sin(uu * 24.0)
        mod[m] = (0.95 + pat)[:, None]

    # 6: bookshelf (horizontal shelves + colorful book spines)
    m = tex_code == 6
    if np.any(m):
        uu, vv = u[m], v[m]
        shelf = (vv * 2.2) % 1.0 < 0.12
        spine = np.sin(np.floor(uu * 9.0) * 17.3 + np.floor(vv * 2.2) * 7.1)
        col = np.empty((int(np.sum(m)), 3), dtype=np.float64)
        col[:, 0] = 0.65 + 0.35 * np.sin(spine * 2.1 + 0.0)
        col[:, 1] = 0.65 + 0.35 * np.sin(spine * 2.1 + 2.1)
        col[:, 2] = 0.65 + 0.35 * np.sin(spine * 2.1 + 4.2)
        col[shelf] = np.array([0.85, 0.72, 0.58])
        mod[m] = col

    # 7: art (colorful abstract canvas)
    m = tex_code == 7
    if np.any(m):
        uu, vv = u[m], v[m]
        col = np.empty((int(np.sum(m)), 3), dtype=np.float64)
        col[:, 0] = 0.8 + 0.3 * np.sin(uu * 3.0 + vv * 2.0)
        col[:, 1] = 0.8 + 0.3 * np.cos(uu * 2.3 - vv * 3.2)
        col[:, 2] = 0.8 + 0.3 * np.sin(uu * 1.7 + vv * 4.1)
        mod[m] = col

    # 8: foliage
    m = tex_code == 8
    if np.any(m):
        uu, vv = u[m], v[m]
        val = 0.82 + 0.25 * np.sin(uu * 7.1 + vv * 5.3) * np.cos(uu * 11.3 - vv * 9.7)
        mod[m] = val[:, None]

    # 9: window (mullion grid)
    m = tex_code == 9
    if np.any(m):
        uu, vv = u[m] * 1.1, v[m] * 1.1
        frame = (np.abs(uu % 1.0 - 0.5) > 0.44) | (np.abs(vv % 1.0 - 0.5) > 0.44)
        mod[m] = np.where(frame[:, None], 0.28, 1.0)

    # 10: metal (brushed / facade windows)
    m = tex_code == 10
    if np.any(m):
        uu, vv = u[m], v[m]
        win = (np.abs((uu * 0.8) % 1.0 - 0.5) < 0.30) & (np.abs((vv * 0.7) % 1.0 - 0.5) < 0.30)
        val = np.where(win, 1.18, 0.86 + 0.06 * np.sin(vv * 18.0))
        mod[m] = val[:, None]

    # 11: stone
    m = tex_code == 11
    if np.any(m):
        uu, vv = u[m], v[m]
        val = 0.90 + 0.10 * np.sin(uu * 4.2) * np.cos(vv * 3.8) + 0.05 * np.sin(uu * 13.0 + vv * 11.0)
        mod[m] = val[:, None]

    return np.clip(base_col * mod, 0.0, 1.0)


def raycast_scene(
    scene: Scene3D,
    cam_pos: np.ndarray,
    dirs_world: np.ndarray,
    chunk_size: int = 8192,
    sky_depth: float = 80.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact vectorized slab-intersection ray-caster for axis-aligned Scene3D boxes.
    dirs_world: (..., 3) unit vectors in world frame.
    Returns (rgb [...,3], depth [...], normal [...,3], hit_mask [...] bool).
    """
    orig_shape = dirs_world.shape[:-1]
    dirs = dirs_world.reshape(-1, 3).astype(np.float64)
    N = len(dirs)
    out_rgb = np.empty((N, 3), dtype=np.float32)
    out_dep = np.empty(N, dtype=np.float32)
    out_nrm = np.empty((N, 3), dtype=np.float32)
    out_hit = np.empty(N, dtype=bool)

    bmin = scene._bmin_arr  # (B, 3)
    bmax = scene._bmax_arr  # (B, 3)
    B = len(bmin)
    o = cam_pos.astype(np.float64)

    # Precompute box offsets relative to ray origin (constant for all rays!)
    rel_min = bmin - o[None, :]  # (B, 3)
    rel_max = bmax - o[None, :]  # (B, 3)

    for start in range(0, N, chunk_size):
        end = min(N, start + chunk_size)
        d = dirs[start:end]  # (C, 3)
        C = len(d)
        inv_d = np.where(np.abs(d) > 1e-12, 1.0 / np.where(np.abs(d) > 1e-12, d, 1.0), 1e12)

        t1 = rel_min[None, :, :] * inv_d[:, None, :]  # (C, B, 3)
        t2 = rel_max[None, :, :] * inv_d[:, None, :]
        tmin_axis = np.minimum(t1, t2)
        tmax_axis = np.maximum(t1, t2)
        t_enter = np.max(tmin_axis, axis=2)  # (C, B)
        t_exit = np.min(tmax_axis, axis=2)   # (C, B)
        hit = (t_exit >= np.maximum(t_enter, 1e-4)) & (t_enter > 1e-4)
        t_cand = np.where(hit, t_enter, np.inf)
        best_b = np.argmin(t_cand, axis=1)
        best_t = t_cand[np.arange(C), best_b]
        is_hit = np.isfinite(best_t)

        # Sky gradient for missed rays
        sky_mix = np.clip(d[:, 1], 0.0, 1.0)[:, None]
        sky_col = scene.sky_color_horizon[None, :] * (1.0 - sky_mix) + scene.sky_color_zenith[None, :] * sky_mix
        rgb_c = sky_col.copy()
        dep_c = np.full(C, sky_depth, dtype=np.float64)
        nrm_c = -d.copy()

        if np.any(is_hit):
            hi = np.where(is_hit)[0]
            hb = best_b[hi]
            ht = best_t[hi]
            hd = d[hi]
            hp = o[None, :] + ht[:, None] * hd

            # Exact outward face normal from nearest box face
            hmin = bmin[hb]
            hmax = bmax[hb]
            d_min = np.abs(hp - hmin)
            d_max = np.abs(hp - hmax)
            d_all = np.concatenate([d_min, d_max], axis=1)  # (H, 6)
            face = np.argmin(d_all, axis=1)
            hn = np.zeros((len(hi), 3), dtype=np.float64)
            hn[face == 0, 0] = -1.0
            hn[face == 1, 1] = -1.0
            hn[face == 2, 2] = -1.0
            hn[face == 3, 0] = 1.0
            hn[face == 4, 1] = 1.0
            hn[face == 5, 2] = 1.0

            albedo = _eval_texture(hp, hn, scene._col_arr[hb], scene._tex_codes[hb], scene._scale_arr[hb])

            # Lighting: ambient + hemisphere + inverse-square point lights (no shadow rays for speed)
            hemi = 0.5 + 0.5 * hn[:, 1]
            shade = np.full((len(hi), 3), scene.ambient * (0.72 + 0.36 * hemi)[:, None], dtype=np.float64)
            for lpos, lcol, lpow in scene.lights:
                lv = lpos[None, :] - hp
                ld2 = np.sum(lv * lv, axis=1)
                ld = np.sqrt(np.maximum(ld2, 1e-6))
                ldir = lv / ld[:, None]
                ndotl = np.maximum(0.0, np.sum(hn * ldir, axis=1))
                atten = lpow / (1.0 + 0.045 * ld2)
                shade += (ndotl * atten)[:, None] * lcol[None, :]

            emi = scene._emi_arr[hb][:, None]
            col_lit = albedo * (shade + emi) + emi * albedo * 0.4
            # Soft filmic tone mapping
            col_lit = np.clip(col_lit / (1.0 + 0.35 * col_lit) * 1.15, 0.0, 1.0)

            rgb_c[hi] = col_lit
            dep_c[hi] = ht
            nrm_c[hi] = hn

        out_rgb[start:end] = rgb_c.astype(np.float32)
        out_dep[start:end] = dep_c.astype(np.float32)
        out_nrm[start:end] = nrm_c.astype(np.float32)
        out_hit[start:end] = is_hit

    return (
        out_rgb.reshape(orig_shape + (3,)),
        out_dep.reshape(orig_shape),
        out_nrm.reshape(orig_shape + (3,)),
        out_hit.reshape(orig_shape),
    )


def render_erp(scene: Scene3D, R: np.ndarray, t: np.ndarray, H: int = 128, W: int = 256):
    ldirs = erp_directions(H, W)
    wdirs = ldirs @ R.T
    return raycast_scene(scene, t, wdirs)


def render_perspective(scene: Scene3D, R: np.ndarray, t: np.ndarray, H: int = 160, W: int = 160, hfov_deg: float = 90.0):
    ldirs = perspective_directions(H, W, hfov_deg=hfov_deg)
    wdirs = ldirs @ R.T
    return raycast_scene(scene, t, wdirs)


# ---------------------------------------------------------------------------
# Build Sparse-View Multi-View Point Cloud (matching Surround / MapAnything)
# ---------------------------------------------------------------------------

def build_sparse_view_point_cloud(
    scene: Scene3D,
    views: List[Tuple[np.ndarray, np.ndarray]],
    img_size: int = 144,
    hfov_deg: float = 90.0,
    noise_level: float = 0.0,
    outlier_frac: float = 0.0,
    seed: int = 0,
    max_depth: float = 60.0,
) -> dict:
    """
    Back-project sparse unordered perspective views into a realistic multi-view point cloud
    with exact camera-frustum clumping, grazing-angle foreshortening, multi-view overlap,
    optional heteroscedastic MVS depth noise (sigma_z ~ noise_level * z^2 / 10),
    outlier spikes, and per-point confidence scores w_i in (0, 1].
    """
    rng = np.random.default_rng(seed)
    pdirs = perspective_directions(img_size, img_size, hfov_deg=hfov_deg)

    all_xyz = []
    all_rgb = []
    all_conf = []
    all_src = []
    all_nrm = []

    for v_idx, (pos, tgt) in enumerate(views):
        R = look_at_rotation(pos, tgt)
        wdirs = pdirs @ R.T
        rgb, dep, nrm, hit = raycast_scene(scene, pos, wdirs)
        valid = hit & (dep > 0.15) & (dep < max_depth)
        if not np.any(valid):
            continue
        d_gt = dep[valid].astype(np.float64)
        wd = wdirs[valid].astype(np.float64)
        wn = nrm[valid].astype(np.float64)
        cc = rgb[valid].astype(np.float64)

        # Grazing angle cos(alpha) = |wdir . normal|
        cos_inc = np.clip(np.abs(np.sum(wd * wn, axis=1)), 0.05, 1.0)

        # Intrinsic reliability model: decays with distance and grazing angle (realistic MVS/MapAnything)
        base_conf = np.clip((cos_inc ** 0.5) * np.exp(-d_gt / (30.0 if scene.is_outdoor else 14.0)), 0.05, 1.0)

        # Optional heteroscedastic depth noise (sigma proportional to z^2 / cos_inc)
        d_obs = d_gt.copy()
        if noise_level > 0.0:
            sigma = noise_level * (d_gt ** 1.6) / (cos_inc ** 0.4 + 0.2) * (0.22 if scene.is_outdoor else 0.35)
            d_obs = np.maximum(0.15, d_gt + rng.normal(0.0, sigma))
            # Confidence negatively correlates with actual error magnitude
            rel_err = np.abs(d_obs - d_gt) / np.maximum(d_gt, 0.5)
            base_conf = np.clip(base_conf * np.exp(-3.5 * rel_err), 0.02, 1.0)

        # Optional random outlier depth corruptions (flying pixels / wrong matches)
        if outlier_frac > 0.0:
            out_m = rng.random(len(d_obs)) < outlier_frac
            if np.any(out_m):
                factors = np.where(rng.random(np.sum(out_m)) < 0.5,
                                   rng.uniform(0.3, 0.65, np.sum(out_m)),
                                   rng.uniform(1.6, 3.0, np.sum(out_m)))
                d_obs[out_m] *= factors
                base_conf[out_m] *= rng.uniform(0.05, 0.35, np.sum(out_m))

        xyz = pos[None, :] + d_obs[:, None] * wd
        all_xyz.append(xyz)
        all_rgb.append(cc)
        all_conf.append(base_conf)
        all_src.append(np.full(len(xyz), v_idx, dtype=np.int32))
        all_nrm.append(wn)

    return {
        "xyz": np.concatenate(all_xyz, axis=0),
        "rgb": np.concatenate(all_rgb, axis=0),
        "conf": np.concatenate(all_conf, axis=0),
        "src_view": np.concatenate(all_src, axis=0),
        "normal": np.concatenate(all_nrm, axis=0),
    }


def build_test_paths(scene: Scene3D, n_frames: int = 13) -> dict:
    """
    Build Surround-exact test camera trajectories (matching Supp D & Table S2):
    - linear: interpolate position and heading between paired input views (theta=0)
    - turn90: add theta * sin(pi * u) yaw offset (theta=90 deg)
    - turn135: add theta * sin(pi * u) yaw offset (theta=135 deg)
    - offpath: elevation loop NOT passing through the input views (Table 2/3 & Fig S4)
    """
    p0, t0 = scene.input_views[0]
    p1, t1 = scene.input_views[1]
    R0 = look_at_rotation(p0, t0)
    R1 = look_at_rotation(p1, t1)
    y0, pi0 = rotation_to_yaw_pitch(R0)
    y1, pi1 = rotation_to_yaw_pitch(R1)
    # Shortest yaw delta
    dy = (y1 - y0 + math.pi) % (2.0 * math.pi) - math.pi

    def make_path(theta_deg: float):
        poses = []
        theta = math.radians(theta_deg)
        for u in np.linspace(0.0, 1.0, n_frames):
            pos = (1.0 - u) * p0 + u * p1
            yaw = y0 + dy * u + theta * math.sin(math.pi * u)
            pitch = (1.0 - u) * pi0 + u * pi1
            poses.append((yaw_pitch_to_rotation(yaw, pitch), pos))
        return poses

    # Off-path elevation loop: look toward scene anchor
    off_poses = []
    idxs = np.linspace(0, len(scene.offpath_centers) - 1, n_frames).astype(int)
    for k, idx in enumerate(idxs):
        pos = scene.offpath_centers[idx]
        yaw = 2.0 * math.pi * (k / max(1, n_frames - 1))
        R = look_at_rotation(pos, scene.anchor_pos)
        off_poses.append((R, pos))

    return {
        "linear": make_path(0.0),
        "turn90": make_path(90.0),
        "turn135": make_path(135.0),
        "offpath": off_poses,
    }
