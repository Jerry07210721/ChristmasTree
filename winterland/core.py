"""Shared math, scene constants and procedural noise helpers."""
from __future__ import annotations

import math
import numpy as np

# ---------------------------------------------------------------------------
# Scene layout
# ---------------------------------------------------------------------------
TREE_BASE_Y = 0.62
TREE_HEIGHT = 10.25
TREE_RADIUS = 3.12
TREE_TAPER = 0.85
TREE_TOP_Y = TREE_BASE_Y + TREE_HEIGHT

STAR_RADIUS = 0.56
STAR_POS = np.array([0.0, TREE_TOP_Y + 0.43, 0.02], dtype=np.float64)

# Lake ellipse in world XZ (centre x, z) and radii along x / z.
LAKE_CENTER = (0.0, 5.0)
LAKE_RADII = (20.0, 22.5)
LAKE_LEVEL = 0.012

# Snowy island that carries the hero tree.
ISLAND = dict(cx=0.0, cz=0.0, rx=3.92, rz=3.78, rot=0.22, height=0.68, edge_y=-0.38, seed=3.7)

# Small snowy islets framing the composition (x, z, rx, rz, rot, height, seed).
SNOWBANKS = [
    dict(cx=-9.4, cz=-2.2, rx=3.3, rz=2.25, rot=0.35, height=0.76, edge_y=-0.38, seed=11.0),
    dict(cx=9.8, cz=1.0, rx=3.0, rz=2.05, rot=-0.30, height=0.72, edge_y=-0.38, seed=23.0),
]

# Interactive camera: the focus may roam the frozen lake basin, while the eye
# stays inside the lake shoreline so the camera never leaves the scene.
CAMERA_HOME_TARGET = np.array([0.0, 4.8, 0.0], dtype=np.float64)
CAMERA_TARGET_BOUNDS = dict(cx=0.0, cz=2.0, rx=11.5, rz=13.5, ymin=1.0, ymax=8.2)
CAMERA_EYE_BOUNDS = dict(cx=LAKE_CENTER[0], cz=LAKE_CENTER[1],
                         rx=LAKE_RADII[0] * 0.96, rz=LAKE_RADII[1] * 0.96)


def clamp_camera_target(target):
    """Clamp the orbit focus inside a bounded region over the ice lake."""
    b = CAMERA_TARGET_BOUNDS
    x = float(target[0])
    y = min(max(float(target[1]), b["ymin"]), b["ymax"])
    z = float(target[2])
    dx = (x - b["cx"]) / b["rx"]
    dz = (z - b["cz"]) / b["rz"]
    r = math.hypot(dx, dz)
    if r > 1.0:
        x = b["cx"] + dx / r * b["rx"]
        z = b["cz"] + dz / r * b["rz"]
    return np.array([x, y, z], dtype=np.float64)


def camera_effective_distance(target, yaw, pitch, distance):
    """Shorten the orbit distance when the eye would leave the lake boundary."""
    b = CAMERA_EYE_BOUNDS
    hx = math.sin(yaw) * math.cos(pitch)
    hz = math.cos(yaw) * math.cos(pitch)
    ox = (float(target[0]) - b["cx"]) / b["rx"]
    oz = (float(target[2]) - b["cz"]) / b["rz"]
    vx = hx * distance / b["rx"]
    vz = hz * distance / b["rz"]
    a = vx * vx + vz * vz
    bb = 2.0 * (ox * vx + oz * vz)
    c = ox * ox + oz * oz - 1.0
    if a <= 1e-12 or c >= 0.0:
        return distance
    disc = bb * bb - 4.0 * a * c
    if disc <= 0.0:
        return distance
    s_max = (-bb + math.sqrt(disc)) / (2.0 * a)
    return distance * min(1.0, max(0.0, s_max))


# Direction from the scene towards the moon (also used as the key light).
MOON_DIR = np.array([0.36, 0.30, -0.88], dtype=np.float64)
MOON_DIR = MOON_DIR / np.linalg.norm(MOON_DIR)

FOG_COLOR = (0.030, 0.060, 0.125)
FOG_DENSITY = 0.0072

# Point lights that make the tree glow (positions shared with GLSL).
LIGHTS = {
    "warm": (np.array([0.0, 5.2, 4.2]), np.array([1.0, 0.52, 0.18]) * 2.2),
    "base": (np.array([-1.2, 1.8, 2.8]), np.array([1.0, 0.62, 0.28]) * 1.8),
    "cool": (np.array([-2.6, 7.8, 2.6]), np.array([0.22, 0.58, 1.0]) * 1.6),
}

# Colours (linear RGB)
FROST_COLOR = np.array([0.58, 0.72, 0.90], dtype=np.float64)
PALETTE_MAIN = {
    "base": np.array([0.014, 0.070, 0.038]),
    "tip_dark": np.array([0.030, 0.140, 0.062]),
    "tip_light": np.array([0.085, 0.285, 0.105]),
}
PALETTE_PINE = {
    "base": np.array([0.010, 0.052, 0.046]),
    "tip_dark": np.array([0.028, 0.125, 0.090]),
    "tip_light": np.array([0.070, 0.235, 0.145]),
}

BULB_COLORS = {
    "gold": np.array([1.00, 0.64, 0.26]),
    "champagne": np.array([1.00, 0.84, 0.58]),
    "cyan": np.array([0.36, 0.78, 1.00]),
    "white": np.array([0.88, 0.93, 1.00]),
}


def tree_radius_t(t):
    """Canopy radius (including needle tips) at normalised height t in [0, 1]."""
    t = np.asarray(t, dtype=np.float64)
    return TREE_RADIUS * np.maximum(1.0 - t, 0.0) ** TREE_TAPER + 0.08


# ---------------------------------------------------------------------------
# 4x4 matrix helpers (row-major maths, uploaded transposed to GLSL)
# ---------------------------------------------------------------------------
def normalize(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def perspective(fovy_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float64)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def look_at(eye, target, up=(0.0, 1.0, 0.0)) -> np.ndarray:
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    f = normalize(target - eye)
    s = normalize(np.cross(f, np.asarray(up, dtype=np.float64)))
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float64)
    m[0, :3] = s
    m[0, 3] = -float(np.dot(s, eye))
    m[1, :3] = u
    m[1, 3] = -float(np.dot(u, eye))
    m[2, :3] = -f
    m[2, 3] = float(np.dot(f, eye))
    return m


def mat_bytes(m: np.ndarray) -> bytes:
    """Convert a row-major matrix to the column-major byte layout GLSL expects."""
    return np.ascontiguousarray(np.asarray(m, dtype=np.float32).T).tobytes()


# ---------------------------------------------------------------------------
# Scalar helpers & noise
# ---------------------------------------------------------------------------
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def smoothstep(edge0, edge1, x):
    x = np.asarray(x, dtype=np.float64)
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mix(a, b, t):
    return a + (b - a) * t


def _hash2(ix, iy, seed=0):
    h = (ix.astype(np.int64) * np.int64(374761393)
         + iy.astype(np.int64) * np.int64(668265263)
         + np.int64(seed) * np.int64(1442695041)) & np.int64(0xFFFFFFFF)
    h = ((h ^ (h >> 13)) * np.int64(1274126177)) & np.int64(0xFFFFFFFF)
    h = h ^ (h >> 16)
    return (h & np.int64(0xFFFFFF)).astype(np.float64) / float(0xFFFFFF)


def value_noise2(x, y, seed=0):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ix = np.floor(x).astype(np.int64)
    iy = np.floor(y).astype(np.int64)
    fx = x - ix
    fy = y - iy
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    a = _hash2(ix, iy, seed)
    b = _hash2(ix + 1, iy, seed)
    c = _hash2(ix, iy + 1, seed)
    d = _hash2(ix + 1, iy + 1, seed)
    return (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uy


def fbm2(x, y, seed=0, octaves=4, lacunarity=2.0, gain=0.5):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    total = np.zeros_like(x + y, dtype=np.float64)
    amp = 1.0
    norm = 0.0
    for o in range(octaves):
        total = total + amp * value_noise2(x, y, seed + o * 17)
        norm += amp
        x = x * lacunarity + 13.7
        y = y * lacunarity - 7.3
        amp *= gain
    return total / norm


def _hash3(ix, iy, iz, seed=0):
    h = (ix.astype(np.int64) * np.int64(374761393)
         + iy.astype(np.int64) * np.int64(668265263)
         + iz.astype(np.int64) * np.int64(2147483647)
         + np.int64(seed) * np.int64(1442695041)) & np.int64(0xFFFFFFFF)
    h = ((h ^ (h >> 13)) * np.int64(1274126177)) & np.int64(0xFFFFFFFF)
    h = h ^ (h >> 16)
    return (h & np.int64(0xFFFFFF)).astype(np.float64) / float(0xFFFFFF)


def value_noise3(x, y, z, seed=0):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    ix = np.floor(x).astype(np.int64)
    iy = np.floor(y).astype(np.int64)
    iz = np.floor(z).astype(np.int64)
    fx = x - ix
    fy = y - iy
    fz = z - iz
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    uz = fz * fz * (3.0 - 2.0 * fz)

    def lerp(a, b, t):
        return a + (b - a) * t

    c000 = _hash3(ix, iy, iz, seed)
    c100 = _hash3(ix + 1, iy, iz, seed)
    c010 = _hash3(ix, iy + 1, iz, seed)
    c110 = _hash3(ix + 1, iy + 1, iz, seed)
    c001 = _hash3(ix, iy, iz + 1, seed)
    c101 = _hash3(ix + 1, iy, iz + 1, seed)
    c011 = _hash3(ix, iy + 1, iz + 1, seed)
    c111 = _hash3(ix + 1, iy + 1, iz + 1, seed)
    x00 = lerp(c000, c100, ux)
    x10 = lerp(c010, c110, ux)
    x01 = lerp(c001, c101, ux)
    x11 = lerp(c011, c111, ux)
    return lerp(lerp(x00, x10, uy), lerp(x01, x11, uy), uz)


def fbm3(x, y, z, seed=0, octaves=3):
    total = 0.0
    amp = 1.0
    norm = 0.0
    for o in range(octaves):
        total = total + amp * value_noise3(x, y, z, seed + o * 19)
        norm += amp
        x = x * 2.03 + 5.1
        y = y * 2.03 - 3.4
        z = z * 2.03 + 1.7
        amp *= 0.5
    return total / norm


def normalize_rows(v, eps=1e-12):
    n = np.sqrt((v * v).sum(axis=-1, keepdims=True))
    return v / np.maximum(n, eps)


# ---------------------------------------------------------------------------
# Terrain / lake shape (mirrored in GLSL where needed)
# ---------------------------------------------------------------------------
def lake_sdf(x, z):
    """Approximate signed distance to the lake shoreline (metres, negative inside)."""
    x = np.asarray(x, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    dx = (x - LAKE_CENTER[0]) / LAKE_RADII[0]
    dz = (z - LAKE_CENTER[1]) / LAKE_RADII[1]
    ang = np.arctan2(z - LAKE_CENTER[1], x - LAKE_CENTER[0])
    q = np.sqrt(dx * dx + dz * dz) - 1.0
    d = q * min(LAKE_RADII)
    wobble = 1.6 * np.sin(3.0 * ang + 0.6) + 0.9 * np.sin(5.0 * ang - 1.1) + 0.5 * np.sin(9.0 * ang + 0.3)
    return d + wobble


def terrain_height(x, z):
    """Snow field height with the lake basin carved below the ice sheet."""
    x = np.asarray(x, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    d = lake_sdf(x, z)
    shore = smoothstep(-0.25, 2.0, d)
    bumps = (0.72
             + 0.34 * fbm2(x * 0.18 + 11.3, z * 0.18 - 4.7, seed=3, octaves=4)
             + 0.22 * fbm2(x * 0.50 - 2.0, z * 0.50 + 8.0, seed=5, octaves=3))
    h = -0.55 + shore * bumps
    far = smoothstep(7.0, 55.0, d)
    hills = (1.8 * fbm2(x * 0.040 + 3.1, z * 0.040 + 7.7, seed=7, octaves=4)
             + 1.1 * fbm2(x * 0.085 - 4.0, z * 0.085 + 1.5, seed=9, octaves=3))
    return h + far * hills


def mound_height(wx, wz, cx, cz, rx, rz, rot, height, edge_y=-0.38):
    """Height of a rounded elliptical snow mound (island / islet)."""
    c, s = math.cos(rot), math.sin(rot)
    dx, dz = wx - cx, wz - cz
    lx = dx * c + dz * s
    lz = -dx * s + dz * c
    rho = np.sqrt((lx / rx) ** 2 + (lz / rz) ** 2)
    rho = np.minimum(rho, 1.0)
    prof = np.cos(rho * math.pi * 0.5) ** 0.80
    return edge_y + (height - edge_y) * prof


def island_height(x, z):
    p = ISLAND
    return mound_height(x, z, p["cx"], p["cz"], p["rx"], p["rz"], p["rot"], p["height"], p["edge_y"])


def bank_height(bank, x, z):
    return mound_height(x, z, bank["cx"], bank["cz"], bank["rx"], bank["rz"], bank["rot"], bank["height"], bank["edge_y"])
