# Flowers-
Flowers 🌹
from __future__ import annotations

import argparse
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 1080, 1920
VIDEO_SCALE = 4 / 3
FPS = 30
VIDEO_FOLDER = "video"
LOOP_SECONDS = 11.0
START_ANGLE = 30.0
BACKGROUND = (5, 5, 5)
SEED = 4

INTRO_SECONDS = 4.0
INTRO_FLIGHT = 0.22
INTRO_DOTS = 40000
INTRO_DOT_SIZE = 2.6
INTRO_TURNS = 1.3
INTRO_GLOW = 0.14
BLOOM_START, BLOOM_END = 0.52, 1.0

LILY_RINGS = ((3, 27.0, 30.0), (6, 70.0, 0.0))
LILY_LENGTH = 1.22
PETAL_WIDTH = 0.33
SEPAL_WIDTH = 0.22
DEW_PER_PETAL = 4
ROSE_SIZE = 0.43
ROSE_CREAM_RATIO = 0.40
LEAF_COUNT = 26
BREATH = 0.05

BUTTERFLY = True
BUTTERFLY_SPAN = 1.35
BUTTERFLY_FLAPS = 30

CLOSEUP_LILY = 1
CLOSEUP_ZOOM = 2.3
CLOSEUP_TIMES = (0.16, 0.42, 0.62, 0.88)
CLOSEUP_SLOWDOWN = 0.62

CAMERA_TILT = 30.0
CAMERA_DISTANCE = 17.0
VIEW_WIDTH = 6.7
CENTER_HEIGHT = 1.05

CHAR_SIZE = 10
LINE_HEIGHT = 0.95
BOLD = True
CELL_FILL = 0.56
BRIGHTNESS = 1.22
OUTLINE = 0.55
PREVIEW_DETAIL = 0.45

LILY_WHITE, LILY_PINK, LILY_DEEP = (255, 242, 248), (250, 98, 168), (214, 14, 100)
LILY_SPOT, LILY_THROAT = (122, 0, 44), (190, 216, 84)
PETAL_SHADOW = (236, 128, 184)
FILAMENT_COLOR, ANTHER_COLOR, STIGMA_COLOR = (224, 226, 172), (164, 60, 16), (150, 70, 110)
ROSE_PINK, ROSE_PINK_DARK = (244, 150, 150), (128, 34, 52)
ROSE_CREAM, ROSE_CREAM_DARK = (250, 230, 188), (146, 98, 56)
LEAF_LIGHT, LEAF_DARK = (104, 158, 74), (16, 46, 26)
PAPER_LIGHT, PAPER_DARK = (246, 164, 184), (150, 62, 92)
RIBBON_LIGHT, RIBBON_DARK = (255, 236, 226), (176, 120, 124)
MORPHO_LIGHT, MORPHO_BLUE, MORPHO_EDGE = (120, 222, 255), (26, 120, 246), (22, 34, 84)
DUST_COLOR = (150, 226, 255)

USERNAME = "halilcolak.dev"
HUD_SIZE = 25
HUD_MARGIN = 56
HUD_COLOR = (190, 190, 190)
HUD_DIM = (130, 130, 130)
FONT_NAMES = "consolas,jetbrainsmono,couriernew,dejavusansmono,menlo,monospace"


EMPTY_M, LILY_M, STAMEN_M, ROSE_M, LEAF_M, PAPER_M, RIBBON_M, WING_M, DEW_M = range(9)
TOKENS = (
    (" ", " ", " "),
    ("~;", "lily()", "bloom{}lily()"),
    ("i;", "ij", "01"),
    ("(;)", "rose()", "rose(){}"),
    (";,", "leaf;", "leaf()"),
    (":;", "wrap=", "paper[]="),
    ("=-", "bow()", "ribbon[]"),
    ("\\/", "fly()", "morpho{}"),
    ("o", "o", "@"),
)

TAU = math.tau
WORKERS = min(5, os.cpu_count() or 1)
POINTS_PER_WORKER = 30000
PAPER_GRAIN = 1.5
GOLDEN = math.pi * (3.0 - math.sqrt(5.0))
DOME_CENTER = np.array([0.0, -0.45, 0.0])
KEY_LIGHT = np.array([-0.50, 0.68, 0.54]) / np.linalg.norm([-0.50, 0.68, 0.54])
RIM_LIGHT = np.array([0.80, 0.35, 0.10]) / np.linalg.norm([0.80, 0.35, 0.10])


def rgb(color) -> np.ndarray:
    return np.array(color, dtype=np.float32)


def normalize(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def smoothstep(lo, hi, x):
    x = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def mix(a, b, t):
    return a + (b - a) * np.asarray(t)[..., None]


def direction(polar: float, azimuth: float) -> np.ndarray:
    return np.array([math.sin(polar) * math.sin(azimuth), math.cos(polar), math.sin(polar) * math.cos(azimuth)])


def flower_frame(axis: np.ndarray, spin: float) -> np.ndarray:
    ref = np.array([0.0, 0.0, 1.0]) if abs(axis[1]) > 0.9 else np.array([0.0, 1.0, 0.0])
    side = normalize(np.cross(ref, axis))
    other = np.cross(side, axis)
    c, s = math.cos(spin), math.sin(spin)
    return np.stack([c * side + s * other, axis, c * other - s * side])


def bezier(points, n: int) -> np.ndarray:
    p = np.asarray(points, float)
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 3 * p[0] + 3 * t * (1 - t) ** 2 * p[1]
            + 3 * t ** 2 * (1 - t) * p[2] + t ** 3 * p[3])


def resample(path: np.ndarray, n: int) -> np.ndarray:
    old = np.linspace(0, 1, len(path))
    return np.stack([np.interp(np.linspace(0, 1, n), old, path[:, k]) for k in range(3)], axis=1)


def path_length(path: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def sheet_normals(grid: np.ndarray) -> np.ndarray:
    return normalize(np.cross(np.gradient(grid, axis=0), np.gradient(grid, axis=1)))


def spread_order(rows: int, cols: int) -> np.ndarray:
    return (np.arange(rows)[:, None] * 0.7548776662 + np.arange(cols)[None] * 0.5698402910) % 1.0


class Points:
    def __init__(self):
        self.parts: list[tuple[np.ndarray, ...]] = []
        self.done: list[tuple[np.ndarray, ...]] = []
        self.chunks: list[tuple] = []
        self.raw: list[np.ndarray] = []
        self.total = 0

    def add(self, pos, nrm, color, material, order=None):
        pos = np.asarray(pos, np.float32)
        if order is None:
            order = spread_order(*pos.shape[:2]) if pos.ndim == 3 else np.arange(len(pos)) * 0.6180339887 % 1.0
        pos = pos.reshape(-1, 3)
        nrm = np.asarray(nrm, np.float32).reshape(-1, 3)
        color = np.broadcast_to(np.asarray(color, np.float32).reshape(-1, 3), pos.shape)
        self.parts.append((pos, nrm, color, np.full(len(pos), material, np.int8), order.ravel()))

    def close(self, axis=(0.0, 0.0, 0.0), hidden: float = -1.0) -> None:
        self.raw = [part[0] for part in self.parts]
        pos, nrm, color, material, order = (np.concatenate(c) for c in zip(*self.parts))
        self.parts = []
        rank = np.argsort(order, kind="stable")
        center = 0.5 * (pos.min(axis=0) + pos.max(axis=0))
        radius = float(np.linalg.norm(pos - center, axis=1).max())
        self.done.append((pos[rank], nrm[rank], color[rank], material[rank]))
        self.chunks.append((self.total, len(pos), center, radius, axis, hidden))
        self.total += len(pos)

    def build(self):
        return (*(np.concatenate(c) for c in zip(*self.done)), self.chunks)


def tube(path: np.ndarray, radius, spacing: float):
    n = max(3, int(path_length(path) / spacing))
    center = resample(path, n)
    profile = np.atleast_1d(radius)
    r = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(profile)), profile)
    m = max(6, int(TAU * r.max() / spacing))
    tangent = normalize(np.gradient(center, axis=0))
    side = normalize(np.cross(tangent, [0.31, 0.22, 0.92]))
    up = np.cross(side, tangent)
    a = np.linspace(0, TAU, m, endpoint=False)[None, :, None]
    nrm = side[:, None] * np.cos(a) + up[:, None] * np.sin(a)
    return center[:, None] + nrm * r[:, None, None], nrm


def arrange() -> tuple[list[np.ndarray], list[np.ndarray]]:
    rng = np.random.default_rng(SEED)
    lilies = []
    for count, polar, turn in LILY_RINGS:
        for k in range(count):
            lilies.append(direction(math.radians(polar + rng.uniform(-3, 3)),
                                    TAU * k / count + math.radians(turn + rng.uniform(-4, 4))))
    spots = normalize(rng.normal(0, 1, (9000, 3)))
    spots = spots[spots[:, 1] > math.cos(math.radians(93.0))]
    clear = (spots @ np.array(lilies).T).max(axis=1) < math.cos(0.30)
    roses: list[np.ndarray] = []
    for spot in spots[clear]:
        if all(spot @ other < math.cos(0.42) for other in roses):
            roses.append(spot)
    return lilies, roses


def visible_from_outside(pos: np.ndarray, size: float) -> np.ndarray:
    seen = np.zeros(len(pos), bool)
    views = [(0.0, 0.0)] + [(polar, TAU * k / 10) for polar in (0.45, 0.90, 1.35) for k in range(10)]
    for polar, azimuth in views:
        axis = direction(polar, azimuth)
        frame = flower_frame(axis, 0.0)
        x, depth, y = (pos @ frame.T).T
        col = np.floor((x - x.min()) / size).astype(np.int64)
        row = np.floor((y - y.min()) / size).astype(np.int64)
        cell = row * (col.max() + 1) + col
        top = np.full(cell.max() + 1, -np.inf)
        np.maximum.at(top, cell, depth)
        seen |= depth >= top[cell] - 0.04
    return seen


def build_rose(points: Points, axis, light, dark, spin, spacing, lily_dirs, kept: list[np.ndarray]) -> None:
    frame = flower_frame(axis, spin)
    origin = DOME_CENTER + axis * 1.60
    petals = 17
    for k in range(petals):
        q = k / (petals - 1)
        reach = ROSE_SIZE * (0.95 + 0.22 * q)
        span = 1.35 - 0.50 * q
        ns = max(6, int(0.75 * reach / spacing))
        nu = max(6, int(2 * span * ROSE_SIZE * (0.25 + 0.75 * q) / spacing))
        s = np.linspace(0.25, 1.0, ns)[:, None]
        u = np.linspace(-1, 1, nu)[None]
        lean = math.radians(3 + 62 * q ** 1.15)
        curl = 0.55 * q * smoothstep(0.62, 1.0, s)
        edge = 1.0 - 0.20 * np.abs(u) ** 2.6
        radius = 0.035 + 0.11 * q + reach * s * edge * math.sin(lean) * 0.80 + 0.11 * curl
        radius = radius + 0.03 * u * (1 - 0.4 * q)
        height = reach * s * edge * math.cos(lean) * (1.0 - 0.12 * q) - 0.09 * curl + 0.06 * (1 - q)
        angle = GOLDEN * k + u * span
        local = np.stack([radius * np.cos(angle), height, radius * np.sin(angle)], axis=-1)
        pos = origin + local @ frame
        tone = smoothstep(0.62, 1.0, s) * (0.85 + 0.15 * q) + 0.08 * math.sin(k * 2.1)
        color = mix(rgb(dark), rgb(light), np.clip(tone, 0, 1))
        cover = (normalize(pos - DOME_CENTER) @ lily_dirs.T).max(axis=-1)
        color = color * (1.0 - 0.28 * smoothstep(math.cos(0.50), math.cos(0.18), cover))[..., None]
        color = color * (1.0 - 0.45 * smoothstep(0.70, 1.22, radius / ROSE_SIZE))[..., None]
        keep = kept[k].reshape(pos.shape[:2]) if kept else np.ones(pos.shape[:2], bool)
        points.add(pos[keep], sheet_normals(pos)[keep], color[keep], ROSE_M, spread_order(*pos.shape[:2])[keep])
    points.close(axis, -0.60)


def rose_visibility(spacing: float) -> list[np.ndarray]:
    sample = Points()
    up = np.array([0.0, 1.0, 0.0])
    build_rose(sample, up, ROSE_PINK, ROSE_PINK_DARK, 0.0, spacing, up[None], [])
    seen = visible_from_outside(np.concatenate(sample.raw), spacing * 2.0)
    return np.split(seen, np.cumsum([len(part) for part in sample.raw])[:-1])


def build_leaves(points: Points, rng, spacing: float, rose_dirs: np.ndarray, lily_dirs: np.ndarray) -> None:
    count = int(TAU * 2 * 1.56 ** 2 / (1.3 * spacing) ** 2)
    index = np.arange(count)
    height = 1.0 - 2.0 * (index + 0.5) / count
    turn, ring = GOLDEN * index, np.sqrt(1.0 - height ** 2)
    d = np.stack([ring * np.sin(turn), height, ring * np.cos(turn)], axis=1)
    d, turn = d[height > -0.37], np.arctan2(d[:, 0], d[:, 2])[height > -0.37]
    polar = np.arccos(d[:, 1])
    tone = 0.28 + 0.22 * np.sin(9 * turn + 14 * polar) * np.sin(17 * polar - 4 * turn)
    color = mix(rgb(LEAF_DARK), rgb(LEAF_LIGHT), tone) * 0.6
    nearest = (d @ rose_dirs.T).argmax(axis=1)
    for k, axis in enumerate(rose_dirs):
        mine = (nearest == k) & (d @ axis < math.cos(0.20))
        points.add(DOME_CENTER + d[mine] * 1.56, d[mine], color[mine], LEAF_M)
        points.close(axis, -0.45)
    for k in range(LEAF_COUNT):
        azimuth = TAU * (k + rng.uniform(-0.3, 0.3)) / LEAF_COUNT
        axis = direction(math.radians(rng.uniform(58, 86)), azimuth)
        if (lily_dirs @ axis).max() > math.cos(0.36):
            continue
        side = normalize(np.cross(axis, [0.0, 1.0, 0.0]))
        side = normalize(side + rng.uniform(-0.5, 0.5) * np.cross(axis, side))
        back = np.cross(side, axis)
        length, width = rng.uniform(0.95, 1.25), rng.uniform(0.13, 0.19)
        s = np.linspace(0, 1, max(8, int(length / spacing)))[:, None]
        v = np.linspace(-1, 1, max(5, int(2 * width / spacing)))[None]
        w = width * np.sin(math.pi * s ** 0.8) ** 0.8
        grid = (DOME_CENTER + axis * (1.45 + length * s)[..., None] + side * (w * v)[..., None]
                + back * (0.22 * s ** 2 + 0.05 * np.abs(v))[..., None])
        tone = np.clip(0.35 + 0.45 * s - 0.35 * np.exp(-(v / 0.22) ** 2) + rng.uniform(-0.1, 0.1), 0, 1)
        points.add(grid, sheet_normals(grid), mix(rgb(LEAF_DARK), rgb(LEAF_LIGHT), tone), LEAF_M)
        points.close()


def build_paper(points: Points, spacing: float) -> None:
    stops = (0.0, 0.10, 0.16, 0.50, 0.78, 1.0, 1.2)
    radii = (0.95, 0.42, 0.36, 1.34, 2.16, 2.76, 3.18)
    heights = (-5.15, -4.42, -4.10, -2.10, -0.80, 0.02, 0.52)
    for layer, (corners, turn, gap) in enumerate(((5, 0.2, 0.0), (6, 0.75, 0.09))):
        a = np.linspace(0, TAU, int(TAU * 2.5 / spacing), endpoint=False)[None]
        s = np.linspace(0, 1, int(6.4 / spacing))[:, None]
        wedge = np.abs(((a / TAU * corners + turn) % 1.0) * 2 - 1)
        q = s * (0.84 + (0.25 - 0.05 * layer) * wedge ** 1.2)
        fold = np.sin(a * corners * 3 + 1.4 * layer) + 0.5 * np.sin(a * corners * 5 + 2.0)
        r = np.interp(q, stops, radii) + gap * smoothstep(0.2, 0.8, q)
        r = r * (1 + 0.040 * fold * smoothstep(0.02, 0.35, q) * (1 - 0.45 * q) + 0.05 * fold * smoothstep(0.12, 0.0, q))
        y = np.interp(q, stops, heights) - 0.10 * layer * smoothstep(0.3, 0.9, q)
        grid = np.stack([r * np.sin(a), y, r * np.cos(a)], axis=-1)
        tone = 0.62 + 0.10 * fold + 0.22 * smoothstep(0.35, 1.0, s) - 0.45 * np.exp(-((q - 0.14) / 0.06) ** 2)
        color = mix(rgb(PAPER_DARK), rgb(PAPER_LIGHT), np.clip(tone, 0, 1))
        color = mix(color, rgb((255, 226, 232)), 0.75 * smoothstep(0.975, 0.99, s))
        nrm = sheet_normals(grid)
        order = spread_order(*grid.shape[:2])
        keep = (order * 7.0) % 1.0 < 1.15 * r / 2.9
        for rows in np.array_split(np.arange(grid.shape[0]), 14):
            for cols in np.array_split(np.arange(grid.shape[1]), 24):
                part = np.ix_(rows, cols)
                mask = keep[part]
                points.add(grid[part][mask], nrm[part][mask], color[part][mask], PAPER_M, order[part][mask])
                middle = a[0, cols].mean()
                inner = q[part].mean() < 0.70
                points.close((math.sin(middle), 0.0, math.cos(middle)) if inner else (0.0, 0.0, 0.0), -0.15)


def build_ribbon(points: Points, spacing: float) -> None:
    a = np.linspace(0, TAU, int(TAU * 0.5 / spacing), endpoint=False)[None]
    h = np.linspace(-1, 1, max(6, int(0.34 / spacing)))[:, None]
    r = 0.44 + 0.03 * np.cos(h * 2.5)
    band = np.stack([r * np.sin(a), -4.22 + 0.17 * h * np.ones_like(a), r * np.cos(a)], axis=-1)
    tone = 0.80 + 0.2 * np.sin(h * 9) * np.ones_like(a)
    points.add(band, sheet_normals(band), mix(rgb(RIBBON_DARK), rgb(RIBBON_LIGHT), tone), RIBBON_M)

    front = np.array([0.0, -4.20, 0.52])
    for sign in (-1, 1):
        loop = bezier([(0, 0, 0), (sign * 0.85, 0.80, 0.16), (sign * 1.45, -0.25, 0.20), (0, 0, 0.10)], 60)
        tail = bezier([(0, 0, 0.05), (sign * 0.20, -0.35, 0.22), (sign * 0.28, -0.75, 0.20),
                       (sign * 0.62, -1.22, 0.30)], 40)
        for path, width, is_loop in ((loop, 0.17, True), (tail, 0.13, False)):
            n = int(path_length(path) / spacing)
            t = np.linspace(0, 1, n)
            center = resample(path, n)
            flat = normalize(np.cross(np.gradient(center, axis=0), [0.0, 0.0, 1.0]))
            across = normalize(0.75 * flat + [0.0, 0.0, 0.66])
            v = np.linspace(-1, 1, max(6, int(2 * width / spacing)))
            pinch = smoothstep(1.0, 0.7, t) if is_loop else 1.0
            w = width * (0.35 + 0.65 * smoothstep(0, 0.3, t) * pinch)
            grid = front + center[:, None] + across[:, None] * (w[:, None] * v[None])[..., None]
            tone = np.clip(0.55 + 0.45 * np.abs(v)[None] + 0.2 * np.sin(5 * t)[:, None], 0, 1)
            points.add(grid, sheet_normals(grid), mix(rgb(RIBBON_DARK), rgb(RIBBON_LIGHT), tone), RIBBON_M)
    ball = normalize(np.random.default_rng(1).normal(0, 1, (900, 3)))
    points.add(front + (0, 0, 0.08) + ball * (0.13, 0.15, 0.11), ball, rgb(RIBBON_LIGHT), RIBBON_M)
    points.close()


class Lilies:
    STEPS = 320

    def __init__(self, axes: list[np.ndarray], spacing: float):
        rng = np.random.default_rng(SEED + 2)
        self.count = len(axes)
        self.frames = np.stack([flower_frame(a, rng.uniform(0, TAU)) for a in axes]).astype(np.float32)
        self.origins = np.stack([DOME_CENTER + a * 1.80 for a in axes]).astype(np.float32)
        self.size = rng.uniform(0.95, 1.06, self.count).astype(np.float32)
        self.offset = rng.uniform(0, TAU, self.count)
        fields, self.chunks = [], []
        start = 0
        for lily, axis in enumerate(axes):
            parts = []
            for k in range(6):
                petal = self._petal(lily, k, rng, spacing)
                parts += [petal, self._dew(lily, k, rng, spacing)]
            joined = [np.concatenate(f) for f in zip(*parts)]
            rank = np.argsort(joined[-1], kind="stable")
            fields.append([f[rank] for f in joined[:-1]])
            self.chunks.append((start, len(rank), self.origins[lily] + axis * 0.45, 1.30, axis, -0.75))
            start += len(rank)
        (self.lily, self.row, self.step, phi, self.across, self.lift,
         self.tilt_v, self.tilt_s, color, material) = (np.concatenate(f) for f in zip(*fields))
        self.petals = start
        self.cos_phi, self.sin_phi = np.cos(phi), np.sin(phi)

        stamen_pos, stamen_nrm, stamen_color, stamen_material, _ = self._stamens(spacing * 1.35)
        self.stamen_pos, self.stamen_nrm = stamen_pos, stamen_nrm
        for lily, axis in enumerate(axes):
            self.chunks.append((start, len(stamen_pos), self.origins[lily] + axis * 0.45, 0.70, axis, -0.75))
            start += len(stamen_pos)
        self.color = np.concatenate([color, np.tile(stamen_color, (self.count, 1))]).astype(np.float32)
        self.material = np.concatenate([material, np.tile(stamen_material, self.count)])
        self.owner = np.concatenate([self.lily, np.repeat(np.arange(self.count), len(stamen_pos))])

    def _surface(self, s, v, width, wave_phase):
        shape = np.maximum(np.sin(math.pi * (0.07 + 0.93 * s) ** 0.95), 0.0) ** 0.80
        wave = 17 * s + wave_phase + 1.2 * np.sign(v)
        lift = (0.17 * v ** 2 - 0.055 * np.exp(-(v / 0.16) ** 2)) * shape * width / 0.29
        lift = lift + 0.050 * np.sin(wave) * np.abs(v) ** 2.5 * shape
        tilt_v = -(0.80 * v + 0.55 * np.sign(v) * np.exp(-((np.abs(v) - 0.12) / 0.14) ** 2)
                   + 0.10 * np.sin(v * 30.0) * (1 - v ** 2))
        tilt_s = -0.48 * np.cos(wave) * np.abs(v) ** 2.5
        return shape, lift, tilt_v, tilt_s

    def _petal_color(self, s, v):
        edge = 0.80 + 0.06 * np.sin(23 * s + 2.0 * np.sign(v)) - 0.22 * smoothstep(0.55, 1.0, s)
        blush = smoothstep(edge + 0.14, edge - 0.40, np.abs(v)) * (0.25 + 0.75 * smoothstep(1.04, 0.62, s))
        color = mix(rgb(LILY_WHITE), rgb(LILY_PINK), blush)
        heart = np.exp(-(v / (0.46 - 0.22 * s)) ** 2) * smoothstep(1.02, 0.50, s)
        color = mix(color, rgb(LILY_DEEP), 0.80 * heart)
        vein = 0.5 + 0.5 * np.cos(v * 30.0 * (1.0 - 0.15 * s))
        color = mix(color, rgb(LILY_DEEP), 0.20 * vein ** 3 * blush)
        rib = np.exp(-(v / 0.055) ** 2) * smoothstep(0.95, 0.60, s)
        color = mix(color, rgb(LILY_WHITE), 0.28 * rib)
        nectar = smoothstep(0.30, 0.12, s) * np.exp(-(v / 0.30) ** 2)
        color = mix(color, rgb(LILY_WHITE), 0.55 * smoothstep(0.26, 0.10, s))
        color = mix(color, rgb(LILY_THROAT), nectar)
        return color * (0.60 + 0.40 * smoothstep(0.0, 0.20, s))[..., None]

    def _petal(self, lily: int, k: int, rng, spacing: float):
        kind = k % 2
        width = SEPAL_WIDTH if kind else PETAL_WIDTH
        self.wave_phase = rng.uniform(0, TAU)
        ns, nv = int(LILY_LENGTH / spacing), max(7, int(2 * width / spacing))
        grids = np.meshgrid(np.linspace(0, 1, ns), np.linspace(-1, 1, nv), indexing="ij")
        order = spread_order(ns, nv).ravel()
        s, v = (g.ravel() for g in grids)
        shape, lift, tilt_v, tilt_s = self._surface(s, v, width, self.wave_phase)
        color = self._petal_color(s, v)
        freckles = 30 if kind else 46
        fs = 0.16 + 0.48 * rng.random(freckles) ** 0.9
        fv = rng.uniform(-0.70, 0.70, freck
