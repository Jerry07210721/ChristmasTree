"""Procedural geometry for the whole winter scene.

Everything in this project is generated in code: fir needles, baubles, ribbons,
the extruded star, the snow terrain, mountains, the frozen lake, gifts, and all
GPU particle systems.  No external models or textures are loaded.
"""
from __future__ import annotations

import math
import numpy as np

from .core import (
    BULB_COLORS,
    SNOWBANKS,
    FROST_COLOR,
    ISLAND,
    LAKE_CENTER,
    LAKE_LEVEL,
    LAKE_RADII,
    PALETTE_MAIN,
    PALETTE_PINE,
    STAR_POS,
    STAR_RADIUS,
    TREE_BASE_Y,
    TREE_HEIGHT,
    TREE_RADIUS,
    TREE_TAPER,
    bank_height,
    fbm2,
    fbm3,
    island_height,
    lake_sdf,
    mound_height,
    normalize_rows,
    terrain_height,
    tree_radius_t,
)

TWO_PI = math.tau
QUAD6 = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0],
                  [-1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]], dtype=np.float64)


def _cross(a, b):
    """Fast 3-vector cross product for scattered (..., 3) arrays."""
    return np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
                     a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], axis=-1)


# ---------------------------------------------------------------------------
# Accumulators / small mesh helpers
# ---------------------------------------------------------------------------
class FoliageAccum:
    """Collects (pos, normal, colour, frost) vertex chunks for the foliage pass."""

    def __init__(self):
        self.chunks = []

    def add(self, P, N, C, F):
        if len(P) == 0:
            return
        chunk = np.column_stack([P, N, C, np.asarray(F).reshape(-1, 1)]).astype(np.float32)
        self.chunks.append(chunk)

    def array(self) -> np.ndarray:
        return np.vstack(self.chunks).astype(np.float32)


def _grid_normals(P, ref=None):
    """Smooth normals for a polar-like grid (columns wrap around)."""
    d_r = np.gradient(P, axis=0)
    d_c = np.roll(P, -1, axis=1) - np.roll(P, 1, axis=1)
    N = normalize_rows(_cross(d_r, d_c))
    if ref is not None:
        ref = np.broadcast_to(ref, N.shape)
        flip = np.sum(N * ref, axis=-1, keepdims=True) < 0.0
        N = np.where(flip, -N, N)
    return N


def _grid_quads_tris(P, N, wrap_cols=True):
    """Expand an (R, C) grid into triangles (both P and N flattened)."""
    R, C, _ = P.shape
    if wrap_cols:
        jp = (np.arange(C) + 1) % C
    else:
        jp = np.arange(1, C)
        P = P[:, :-1]
        N = N[:, :-1]
    a = P[:-1]
    b = P[1:]
    a2 = P[:-1, jp]
    b2 = P[1:, jp]
    an, bn, an2, bn2 = N[:-1], N[1:], N[:-1, jp], N[1:, jp]
    Pt = np.stack([np.stack([a, b, b2], axis=-2),
                   np.stack([a, b2, a2], axis=-2)], axis=-3)
    Nt = np.stack([np.stack([an, bn, bn2], axis=-2),
                   np.stack([an, bn2, an2], axis=-2)], axis=-3)
    return Pt.reshape(-1, 3), Nt.reshape(-1, 3)


def _sphere_tris(slices=18, stacks=12):
    """Unit UV sphere as non-indexed triangles with analytic normals."""
    alpha = np.linspace(-math.pi * 0.5, math.pi * 0.5, stacks + 1)
    theta = np.linspace(0.0, TWO_PI, slices, endpoint=False)
    ca = np.cos(alpha)[:, None]
    sa = np.sin(alpha)[:, None]
    ct = np.cos(theta)[None, :]
    st = np.sin(theta)[None, :]
    P = np.stack([ca * ct, sa * np.ones_like(ct), ca * st], axis=-1)
    Pt, Nt = _grid_quads_tris(P, P, wrap_cols=True)
    return Pt, Nt


def _lathe_cap(profile, slices, part=1.0):
    """Lathe of an upper-facing profile [(radius, y), ...]."""
    prof = np.asarray(profile, dtype=np.float64)
    rows = len(prof)
    theta = np.linspace(0.0, TWO_PI, slices, endpoint=False)
    ct, st = np.cos(theta)[None, :], np.sin(theta)[None, :]
    P = np.stack([prof[:, 0:1] * ct, prof[:, 1:2] + 0.0 * ct, prof[:, 0:1] * st], axis=-1)
    ref = np.stack([ct + 0.0 * prof[:, 0:1], 0.45 + 0.0 * prof[:, 0:1] + 0.0 * ct, st + 0.0 * prof[:, 0:1]], axis=-1)
    N = _grid_normals(P, ref)
    Pt, Nt = _grid_quads_tris(P, N, wrap_cols=True)
    return Pt, Nt


_SNOW_DOME_CACHE = None
SNOW_LOW = np.array([0.50, 0.62, 0.82])
SNOW_HI = np.array([0.88, 0.94, 1.0])


def _snow_dome_tris():
    global _SNOW_DOME_CACHE
    if _SNOW_DOME_CACHE is None:
        _SNOW_DOME_CACHE = _lathe_cap([(1.0, 0.0), (0.92, 0.24), (0.68, 0.60), (0.36, 0.88), (0.0, 1.0)], 9)
    return _SNOW_DOME_CACHE


def _rot_y_pts(v, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([v[:, 0] * c + v[:, 2] * s, v[:, 1], -v[:, 0] * s + v[:, 2] * c], axis=-1)


def _add_snow_clumps(acc, clumps, rng):
    """Batch-transform soft snow pillows resting on top of the boughs."""
    if not clumps:
        return
    P0, N0 = _snow_dome_tris()
    count = len(clumps)
    centers = np.array([c[0] for c in clumps], dtype=np.float64)
    radii = np.array([c[1] for c in clumps], dtype=np.float64)
    thetas = np.array([c[2] for c in clumps], dtype=np.float64)
    stretches = np.array([c[3] for c in clumps], dtype=np.float64)
    sc = np.column_stack([radii * stretches, radii * 0.62, radii * 1.1])
    Pl = P0[None, :, :] * sc[:, None, :]
    Nl = normalize_rows(N0[None, :, :] / sc[:, None, :])
    ct = np.cos(thetas)[:, None]
    st = np.sin(thetas)[:, None]
    Pw = np.stack([Pl[..., 0] * ct - Pl[..., 2] * st, Pl[..., 1],
                   Pl[..., 0] * st + Pl[..., 2] * ct], axis=-1) + centers[:, None, :]
    Nw = np.stack([Nl[..., 0] * ct - Nl[..., 2] * st, Nl[..., 1],
                   Nl[..., 0] * st + Nl[..., 2] * ct], axis=-1)
    hgt = np.clip(P0[:, 1], 0.0, 1.0) ** 0.75
    shade = rng.uniform(0.86, 1.04, count)[:, None, None]
    Cw = (SNOW_LOW[None, None, :] * (1.0 - hgt[None, :, None])
          + SNOW_HI[None, None, :] * hgt[None, :, None]) * shade
    acc.add(Pw.reshape(-1, 3), Nw.reshape(-1, 3), Cw.reshape(-1, 3), np.ones(count * len(P0)))


# ---------------------------------------------------------------------------
# Conifer foliage (hero tree + pines)
# ---------------------------------------------------------------------------
def _twig_needles_batch(twigs, origin, rng, palette, up_bias=0.09):
    """Vectorised needle blades for every twig of one tree at once."""
    if not twigs:
        return None
    counts = np.fromiter((len(t[0]) for t in twigs), dtype=np.int64, count=len(twigs))
    total = int(counts.sum())
    pts = np.concatenate([t[0] for t in twigs], axis=0)
    tangents = np.concatenate([t[1] for t in twigs], axis=0)
    nlen = np.repeat(np.array([t[2] for t in twigs], dtype=np.float64), counts)
    nwid = np.repeat(np.array([t[3] for t in twigs], dtype=np.float64), counts)
    clus = np.repeat(np.array([t[4] for t in twigs], dtype=np.int64), counts)
    frost = np.repeat(np.array([t[5] for t in twigs], dtype=np.float64), counts)

    T = normalize_rows(tangents)
    up = np.array([0.0, 1.0, 0.0])
    N1 = _cross(T, up)
    bad = (N1 * N1).sum(axis=1) < 1e-8
    if np.any(bad):
        N1[bad] = _cross(T[bad], np.array([1.0, 0.0, 0.0]))
    N1 = normalize_rows(N1)
    N2 = normalize_rows(_cross(T, N1))

    M = int(clus.sum())
    idx = np.repeat(np.arange(total), clus)
    tang = T[idx]
    n1 = N1[idx]
    n2 = N2[idx]
    base = pts[idx]

    phi = rng.uniform(0.0, TWO_PI, M) + rng.normal(0.0, 0.42, M)
    U = np.cos(phi)[:, None] * n1 + np.sin(phi)[:, None] * n2

    D = 0.46 * tang + 0.92 * U
    D[:, 1] += up_bias
    D += rng.normal(0.0, 0.11, (M, 3))
    D = normalize_rows(D)

    R = normalize_rows(rng.normal(size=(M, 3)))
    S = normalize_rows(_cross(D, R))
    NB = normalize_rows(_cross(S, D) + np.array([0.0, 0.22, 0.0]))

    ln = nlen[idx] * rng.uniform(0.72, 1.10, M)
    wd = nwid[idx] * rng.uniform(0.78, 1.22, M)
    b = base + U * 0.010 + tang * rng.uniform(-0.016, 0.016, (M, 1))
    mid = b + D * (ln * 0.58)[:, None]
    tip = b + D * ln[:, None]
    tip[:, 1] -= 0.030 * (ln / 0.26)

    bL = b - S * (wd * 0.45)[:, None]
    bR = b + S * (wd * 0.45)[:, None]
    mL = mid - S * (wd * 0.58)[:, None]
    mR = mid + S * (wd * 0.58)[:, None]

    V = np.empty((M, 9, 3), dtype=np.float64)
    V[:, 0] = bL
    V[:, 1] = bR
    V[:, 2] = mR
    V[:, 3] = bL
    V[:, 4] = mR
    V[:, 5] = mL
    V[:, 6] = mL
    V[:, 7] = mR
    V[:, 8] = tip
    V += origin

    pb = palette["base"][None, :] * rng.uniform(0.70, 1.12, (M, 1))
    tmix = (rng.random(M) ** 1.55)[:, None]
    pt = palette["tip_dark"][None, :] * (1.0 - tmix) + palette["tip_light"][None, :] * tmix
    pt *= rng.uniform(0.84, 1.20, (M, 1))
    pm = pb * 0.42 + pt * 0.58

    fa = (rng.random(M) < frost[idx]) * rng.uniform(0.55, 0.95, M)
    if np.any(fa > 0.0):
        a_tip = (fa * 0.88)[:, None]
        pt = pt * (1.0 - a_tip) + FROST_COLOR[None, :] * a_tip
        a_base = (fa * 0.30)[:, None]
        pb = pb * (1.0 - a_base) + (FROST_COLOR * 0.55)[None, :] * a_base
        pm = pb * 0.42 + pt * 0.58

    C = np.empty((M, 9, 3), dtype=np.float64)
    for k in (0, 1, 3):
        C[:, k] = pb
    for k in (2, 4, 5, 6, 7):
        C[:, k] = pm
    C[:, 8] = pt
    N_flat = np.repeat(NB, 9, axis=0)
    Fz = np.empty((M, 9), dtype=np.float64)
    Fz[:, 0] = Fz[:, 1] = Fz[:, 3] = fa * 0.25
    Fz[:, 2] = Fz[:, 4] = Fz[:, 5] = Fz[:, 6] = Fz[:, 7] = fa * 0.65
    Fz[:, 8] = fa
    return V.reshape(-1, 3), N_flat, C.reshape(-1, 3), Fz.reshape(-1)


def _add_core(acc, origin, height, radius, taper, rng, seed, core_factor, palette, cols=40, rows=16):
    t = np.linspace(0.0, 1.0, rows)[:, None]
    th = np.linspace(0.0, TWO_PI, cols, endpoint=False)[None, :]
    R = radius * np.maximum(1.0 - t, 0.0) ** taper + 0.08
    rad = R * core_factor * (1.0 + 0.075 * np.sin(7.0 * th + 26.0 * t + seed)
                             + 0.045 * np.sin(13.0 * th - 41.0 * t + seed * 2.3))
    P = np.stack([rad * np.cos(th), t * height + 0.0 * th, rad * np.sin(th)], axis=-1)
    ref = np.stack([np.cos(th) + 0.0 * t, 0.55 + 0.0 * t + 0.0 * th, np.sin(th) + 0.0 * t], axis=-1)
    N = _grid_normals(P, ref)
    Pt, Nt = _grid_quads_tris(P, N, wrap_cols=True)
    Pt = Pt + origin
    tw = np.clip((Pt[:, 1] - origin[1]) / max(height, 1e-6), 0.0, 1.0)
    thw = np.arctan2(Pt[:, 2] - origin[2], Pt[:, 0] - origin[0])
    shade = 0.78 + 0.28 * np.sin(thw * 2.0 + tw * 15.0 + seed) + 0.12 * np.sin(thw * 5.0 - tw * 9.0)
    Ct = palette["base"][None, :] * (0.78 * shade[:, None]) + palette["tip_dark"][None, :] * (0.22 * tw ** 2)[:, None]
    acc.add(Pt, Nt, Ct, np.zeros(len(Pt), dtype=np.float64))


def _add_trunk(acc, origin, height, r_base, seed=0.0):
    rows, cols = 14, 20
    s = np.linspace(0.0, 1.0, rows)[:, None]
    th = np.linspace(0.0, TWO_PI, cols, endpoint=False)[None, :]
    y = -0.36 + s * (height + 0.24)
    r = r_base * (1.0 - s) ** 0.85 + 0.028 + r_base * 0.92 * np.exp(-s * 13.0)
    P = np.stack([r * np.cos(th), y + 0.0 * th, r * np.sin(th)], axis=-1)
    ref = np.stack([np.cos(th) + 0.0 * s, 0.25 + 0.0 * s + 0.0 * th, np.sin(th) + 0.0 * s], axis=-1)
    N = _grid_normals(P, ref)
    Pt, Nt = _grid_quads_tris(P, N, wrap_cols=True)
    Pt = Pt + origin
    bark = np.array([0.060, 0.036, 0.021])
    sw = np.clip((Pt[:, 1] - origin[1] + 0.36) / (height + 0.24), 0.0, 1.0)
    thw = np.arctan2(Pt[:, 2] - origin[2], Pt[:, 0] - origin[0])
    shade = 0.72 + 0.28 * np.sin(thw * 3.0 + sw * 18.0 + seed) * np.sin(sw * 37.0 + seed)
    Ct = bark[None, :] * shade[:, None]
    acc.add(Pt, Nt, Ct, np.zeros(len(Pt), dtype=np.float64))


def _conifer(acc, origin, height, radius, rng, *, tiers, branches_min, branches_max,
             needle_len, needle_width, spacing, cluster, sub_positions, sub_prob, sub_cluster,
             palette=PALETTE_PINE, frost_prob=0.20, taper=0.86, core_factor=0.68,
             phase_seed=0.0, ornaments=None, add_core=True, add_trunk=False,
             trunk_radius=0.12, needle_scale_top=0.82, needle_scale_base=1.06,
             sub_spacing_factor=0.86, core_cols=26, core_rows=12, r0_scale=1.0, irregular=0.0,
             tertiary_prob=0.0, tertiary_positions=(0.40, 0.72), tertiary_cluster=2,
             snow_prob=0.0, snow_tip_prob=0.0, snow_clump_size=0.070, snow_stretch=1.9):
    origin = np.asarray(origin, dtype=np.float64)
    twigs = []
    clumps = []
    for k in range(tiers):
        t = (k + 0.30) / tiers
        if t >= 0.995:
            continue
        y0 = t * height
        Rk = radius * (1.0 - t) ** taper + 0.06
        if irregular > 0.0:
            Rk *= 1.0 + irregular * 0.24 * math.sin(k * 1.63 + phase_seed * 0.9)
        bcount = int(round(branches_max - (branches_max - branches_min) * t))
        bcount = max(branches_min, bcount)
        phase = k * 2.39996323 + phase_seed * 1.93
        for j in range(bcount):
            if irregular > 0.0 and rng.random() < 0.055:
                continue
            theta = phase + j * (TWO_PI / bcount) + rng.normal(0.0, 0.065 + 0.05 * irregular)
            L = Rk * rng.uniform(0.86, 1.08) * (1.0 + irregular * rng.uniform(-0.26, 0.26))
            r0 = (0.09 + 0.05 * radius / 3.12) * r0_scale
            rise = (0.16 + 0.10 * t) * rng.uniform(0.85, 1.22)
            droop = (0.27 - 0.09 * t) * rng.uniform(0.82, 1.20)
            side_amp = rng.uniform(-1.0, 1.0) * 0.085 * L
            cth, sth = math.cos(theta), math.sin(theta)

            def main_fn(s, r0=r0, L=L, y0=y0, rise=rise, droop=droop, side_amp=side_amp, cth=cth, sth=sth):
                s = np.asarray(s, dtype=np.float64)
                radial = r0 + (L - r0) * s
                dy = L * (rise * s - droop * s * s) + 0.045 * L * np.sin(np.pi * s)
                tang = side_amp * np.sin(np.pi * s)
                return np.stack([cth * radial - sth * tang, y0 + dy, sth * radial + cth * tang], axis=-1)

            K = max(2, int(round(L / spacing)))
            s_arr = np.linspace(0.07, 1.0, K)
            p_s = math.pi * s_arr
            sin_s = np.sin(p_s)
            radial = r0 + (L - r0) * s_arr
            tang = side_amp * sin_s
            pts = np.empty((K, 3), dtype=np.float64)
            pts[:, 0] = cth * radial - sth * tang
            pts[:, 1] = y0 + L * (rise * s_arr - droop * s_arr * s_arr) + 0.045 * L * sin_s
            pts[:, 2] = sth * radial + cth * tang
            cos_s = np.cos(p_s)
            dr = L - r0
            dt = side_amp * math.pi * cos_s
            tans = np.empty((K, 3), dtype=np.float64)
            tans[:, 0] = cth * dr - sth * dt
            tans[:, 1] = L * (rise - 2.0 * droop * s_arr) + 0.045 * L * math.pi * cos_s
            tans[:, 2] = sth * dr + cth * dt
            nscale = needle_scale_base + (needle_scale_top - needle_scale_base) * t
            twigs.append((pts, tans, needle_len * nscale, needle_width, cluster, frost_prob))

            for sb in sub_positions:
                for side in (-1.0, 1.0):
                    if rng.random() > sub_prob:
                        continue
                    sb_j = min(max(sb + rng.uniform(-0.04, 0.04), 0.18), 0.88)
                    p_start = main_fn(sb_j)
                    th2 = theta + side * math.radians(rng.uniform(34.0, 56.0))
                    c2, s2 = math.cos(th2), math.sin(th2)
                    Ls = L * rng.uniform(0.28, 0.44) * (1.0 - 0.35 * sb_j)
                    rise_s = 0.10 * rng.uniform(0.75, 1.30)
                    droop_s = rng.uniform(0.16, 0.26)
                    curve2 = rng.uniform(-1.0, 1.0) * 0.05 * Ls

                    Ks = max(2, int(round(Ls / (spacing * sub_spacing_factor))))
                    u_arr = np.linspace(0.09, 1.0, Ks)
                    p_u = math.pi * u_arr
                    sin_u = np.sin(p_u)
                    radial2 = Ls * u_arr
                    tang2 = curve2 * sin_u
                    pts2 = np.empty((Ks, 3), dtype=np.float64)
                    pts2[:, 0] = p_start[0] + c2 * radial2 - s2 * tang2
                    pts2[:, 1] = p_start[1] + Ls * (rise_s * u_arr - droop_s * u_arr * u_arr) + 0.04 * Ls * sin_u
                    pts2[:, 2] = p_start[2] + s2 * radial2 + c2 * tang2
                    cos_u = np.cos(p_u)
                    dt2 = curve2 * math.pi * cos_u
                    tans2 = np.empty((Ks, 3), dtype=np.float64)
                    tans2[:, 0] = c2 * Ls - s2 * dt2
                    tans2[:, 1] = Ls * (rise_s - 2.0 * droop_s * u_arr) + 0.04 * Ls * math.pi * cos_u
                    tans2[:, 2] = s2 * Ls + c2 * dt2
                    twigs.append((pts2, tans2, needle_len * 0.86 * nscale, needle_width * 0.92,
                                  sub_cluster, frost_prob * 1.15))

                    # tertiary sprays fan out from secondary twigs for feathery, layered boughs
                    if tertiary_prob > 0.0:
                        for us in tertiary_positions:
                            if rng.random() > tertiary_prob:
                                continue
                            side3 = 1.0 if rng.random() < 0.5 else -1.0
                            th3 = th2 + side3 * math.radians(rng.uniform(32.0, 48.0))
                            c3, s3 = math.cos(th3), math.sin(th3)
                            us = min(max(us + rng.uniform(-0.05, 0.05), 0.22), 0.90)
                            radial3 = Ls * us
                            tang3v = curve2 * math.sin(math.pi * us)
                            p3 = np.array([p_start[0] + c2 * radial3 - s2 * tang3v,
                                           p_start[1] + Ls * (rise_s * us - droop_s * us * us)
                                           + 0.04 * Ls * math.sin(math.pi * us),
                                           p_start[2] + s2 * radial3 + c2 * tang3v])
                            L3 = Ls * rng.uniform(0.38, 0.58) * (1.0 - 0.26 * us)
                            rise3 = rise_s * rng.uniform(0.75, 1.25)
                            droop3 = droop_s * rng.uniform(0.85, 1.25)
                            curve3 = rng.uniform(-1.0, 1.0) * 0.055 * L3
                            K3 = max(2, int(round(L3 / (spacing * sub_spacing_factor * 1.02))))
                            u3 = np.linspace(0.14, 1.0, K3)
                            pu3 = math.pi * u3
                            sin3 = np.sin(pu3)
                            pts3 = np.empty((K3, 3), dtype=np.float64)
                            pts3[:, 0] = p3[0] + c3 * L3 * u3 - s3 * curve3 * sin3
                            pts3[:, 1] = p3[1] + L3 * (rise3 * u3 - droop3 * u3 * u3) + 0.04 * L3 * sin3
                            pts3[:, 2] = p3[2] + s3 * L3 * u3 + c3 * curve3 * sin3
                            cos3 = np.cos(pu3)
                            dt3 = curve3 * math.pi * cos3
                            tans3 = np.empty((K3, 3), dtype=np.float64)
                            tans3[:, 0] = c3 * L3 - s3 * dt3
                            tans3[:, 1] = L3 * (rise3 - 2.0 * droop3 * u3) + 0.04 * L3 * math.pi * cos3
                            tans3[:, 2] = s3 * L3 + c3 * dt3
                            twigs.append((pts3, tans3, needle_len * 0.78 * nscale, needle_width * 0.86,
                                          tertiary_cluster, frost_prob * 1.22))

            if snow_prob > 0.0 and rng.random() < snow_prob:
                ncl = 1 + (1 if rng.random() < 0.38 else 0)
                for _ in range(ncl):
                    s_pos = rng.uniform(0.30, 0.90)
                    pc = main_fn(s_pos)
                    r_c = float(np.clip(L * snow_clump_size, 0.030, 0.22)) * rng.uniform(0.72, 1.25)
                    out_off = 0.055 + 0.12 * rng.random()
                    center = origin + pc + np.array([cth * out_off, 0.075 + r_c * 0.22, sth * out_off])
                    clumps.append((center, r_c, theta, snow_stretch))
            if snow_tip_prob > 0.0 and rng.random() < snow_tip_prob:
                pc = main_fn(0.985)
                r_c = float(np.clip(L * snow_clump_size * 0.95, 0.028, 0.16)) * rng.uniform(0.80, 1.2)
                center = origin + pc + np.array([cth * 0.06, 0.085 + r_c * 0.22, sth * 0.06])
                clumps.append((center, r_c, theta, 1.35))

            if ornaments is not None and rng.random() < 0.74:
                os_ = rng.uniform(0.76, 0.95)
                p = main_fn(os_) + origin
                osize = rng.uniform(0.108, 0.170) * (0.90 + 0.22 * (1.0 - t))
                center = p + np.array([0.0, -osize * 0.92 - 0.055, 0.0])
                ornaments.append((center, osize, t))

    if twigs:
        acc.add(*_twig_needles_batch(twigs, origin, rng, palette))
    if clumps:
        _add_snow_clumps(acc, clumps, rng)

    if add_core:
        _add_core(acc, origin, height, radius, taper, rng, phase_seed + 0.37, core_factor, palette,
                  cols=core_cols, rows=core_rows)
    if add_trunk:
        _add_trunk(acc, origin, height, trunk_radius, seed=phase_seed)


def _select_ornaments(candidates, rng, max_count=145):
    """Greedy blue-noise selection from all hanging candidates."""
    idx = np.arange(len(candidates))
    rng.shuffle(idx)
    selected = []
    for min_d in (0.34, 0.25, 0.16):
        for i in idx:
            c, r, t = candidates[i]
            if len(selected) >= max_count:
                break
            if all(np.linalg.norm(c - s[0]) > min_d for s in selected):
                selected.append((c, r, t))
        if len(selected) >= max_count:
            break
    # colour palette: r, g, b, style (0 lacquer, 1 metallic, 2 frosted)
    palette = np.array([
        [0.62, 0.022, 0.040, 0.0],
        [0.88, 0.045, 0.060, 0.0],
        [0.96, 0.60, 0.16, 1.0],
        [0.99, 0.78, 0.34, 1.0],
        [0.018, 0.36, 0.24, 0.0],
        [0.035, 0.24, 0.55, 0.0],
        [0.08, 0.52, 0.95, 0.0],
        [0.80, 0.83, 0.88, 1.0],
        [0.72, 0.22, 0.40, 2.0],
        [0.08, 0.42, 0.40, 2.0],
    ])
    weights = np.array([0.16, 0.11, 0.14, 0.09, 0.10, 0.10, 0.10, 0.07, 0.07, 0.06])
    out = []
    for c, r, t in selected:
        p = palette[rng.choice(len(palette), p=weights)]
        out.append(dict(center=c, radius=r, color=p[:3].copy(), style=float(p[3]), seed=rng.random()))
    return out


def _build_ornaments_buffer(ornaments, rng):
    bodyP, bodyN = _sphere_tris(18, 12)
    capP, capN = _lathe_cap([(0.245, 0.90), (0.235, 1.02), (0.205, 1.10), (0.13, 1.14), (0.0, 1.145)], 10)
    P = np.vstack([bodyP, capP])
    N = np.vstack([bodyN, capN])
    part = np.concatenate([np.zeros(len(bodyP)), np.ones(len(capP))])
    chunks = []
    for o in ornaments:
        c = np.asarray(o["center"])
        r = o["radius"]
        n = len(P)
        Pw = c[None, :] + P * r
        color = np.broadcast_to(o["color"][None, :], (n, 3))
        chunks.append(np.column_stack([
            Pw, N, part, np.broadcast_to(c[None, :], (n, 3)), np.full(n, r),
            color, np.full(n, o["seed"]), np.full(n, o["style"]),
        ]))
    return np.vstack(chunks).astype(np.float32)


# ---------------------------------------------------------------------------
# Fairy lights, ribbons, star
# ---------------------------------------------------------------------------
def _make_fairy_lights(rng):
    bulbs = []   # (center, color, size, phase)
    glows = []   # (center, color, size, phase, kind)
    strands, per = 5, 64
    for s in range(strands):
        phase = s * TWO_PI / strands + 0.35
        turns = 4.5 + 0.35 * (s % 2)
        for i in range(per):
            u = (i + rng.uniform(0.15, 0.85)) / per
            t = 0.022 + 0.952 * u
            theta = phase + u * turns * TWO_PI + 0.13 * np.sin(u * 37.0 + s * 1.7)
            rt = float(tree_radius_t(t))
            rad = rt * (1.02 + 0.055 * rng.random()) + 0.045 + 0.035 * np.sin(u * 80.0 + s)
            y = TREE_BASE_Y + t * TREE_HEIGHT + 0.11 + 0.055 * np.sin(u * 55.0 + s * 2.0) + rng.normal(0.0, 0.035)
            center = np.array([np.cos(theta) * rad, y, np.sin(theta) * rad])
            pick = rng.random()
            if pick < 0.72:
                base = BULB_COLORS["gold"] * rng.uniform(0.92, 1.06)
            elif pick < 0.90:
                base = BULB_COLORS["champagne"]
            else:
                base = BULB_COLORS["cyan"]
            size = float(rng.uniform(0.038, 0.056))
            ph = float(rng.random())
            bulbs.append((center, base, size, ph))
            glows.append((center, base * 1.0, float(rng.uniform(0.22, 0.30)), ph, 0.0))
    return bulbs, glows


def _build_bulbs_buffer(bulbs):
    P, N = _sphere_tris(8, 5)
    n = len(P)
    chunks = []
    for center, color, size, ph in bulbs:
        Pw = center[None, :] + P * size
        chunks.append(np.column_stack([Pw, N, np.broadcast_to(color[None, :], (n, 3)), np.full(n, ph)]))
    return np.vstack(chunks).astype(np.float32)


def _build_ribbon_buffer():
    chunks = []
    for strand, (phase, turns, width, t0, t1) in enumerate([
        (0.7, 2.65, 0.155, 0.040, 0.935),
        (math.pi + 0.35, 2.35, 0.135, 0.055, 0.925),
    ]):
        N = 560
        t = np.linspace(t0, t1, N)
        theta = phase + turns * TWO_PI * t + 0.22 * np.sin(t * 17.0 + phase)
        rad = tree_radius_t(t) * 1.035 + 0.04 * np.sin(t * 40.0 + phase)
        y = TREE_BASE_Y + t * TREE_HEIGHT + 0.115 + 0.055 * np.sin(t * 26.0 + phase)
        C = np.stack([np.cos(theta) * rad, y, np.sin(theta) * rad], axis=-1)
        T = normalize_rows(np.gradient(C, axis=0))
        N_s = normalize_rows(np.stack([np.cos(theta) * 0.94, np.full_like(theta, 0.34), np.sin(theta) * 0.94], axis=-1))
        W = normalize_rows(np.cross(T, N_s))
        w = width * (1.0 - 0.42 * (t - t0) / (t1 - t0))
        L = C - W * (w * 0.5)[:, None] + N_s * 0.012
        R = C + W * (w * 0.5)[:, None] + N_s * 0.012
        u = t * 115.0
        # two triangles per segment
        Pt = np.stack([
            np.stack([L[:-1], L[1:], R[1:]], axis=1),
            np.stack([L[:-1], R[1:], R[:-1]], axis=1),
        ], axis=1)                                   # (N-1, 2, 3, 3)
        Nt = np.stack([
            np.stack([N_s[:-1], N_s[1:], N_s[1:]], axis=1),
            np.stack([N_s[:-1], N_s[1:], N_s[:-1]], axis=1),
        ], axis=1)
        Ut = np.stack([
            np.stack([np.column_stack([u[:-1], np.zeros(N - 1)]),
                      np.column_stack([u[1:], np.zeros(N - 1)]),
                      np.column_stack([u[1:], np.ones(N - 1)])], axis=1),
            np.stack([np.column_stack([u[:-1], np.zeros(N - 1)]),
                      np.column_stack([u[1:], np.ones(N - 1)]),
                      np.column_stack([u[:-1], np.ones(N - 1)])], axis=1),
        ], axis=1)                                   # (N-1, 2, 3, 2)
        chunks.append(np.column_stack([Pt.reshape(-1, 3), Nt.reshape(-1, 3), Ut.reshape(-1, 2)]).astype(np.float32))
    return np.vstack(chunks)


def _build_star_buffer():
    """Faceted 3D five-pointed star (local space)."""
    R_out, R_in = STAR_RADIUS, STAR_RADIUS * 0.42
    outline = []
    for i in range(10):
        ang = math.pi * 0.5 + i * math.pi / 5.0
        rad = R_out if i % 2 == 0 else R_in
        outline.append((math.cos(ang) * rad, math.sin(ang) * rad))
    mid = np.array([[x, y, 0.0] for x, y in outline])
    front = np.array([[x * 0.80, y * 0.80, 0.095] for x, y in outline])
    back = np.array([[x * 0.80, y * 0.80, -0.095] for x, y in outline])
    cf = np.array([0.0, 0.0, 0.158])
    cb = np.array([0.0, 0.0, -0.158])

    verts = []

    def add_tri(a, b, c):
        n = np.cross(b - a, c - a)
        n = n / max(np.linalg.norm(n), 1e-12)
        # orient the normal away from star centre (front/back handled by cross product order)
        verts.append((a, n))
        verts.append((b, n))
        verts.append((c, n))

    for i in range(10):
        j = (i + 1) % 10
        # front fan
        add_tri(cf, front[i], front[j])
        # front bevel
        add_tri(front[i], mid[i], mid[j])
        add_tri(front[i], mid[j], front[j])
        # back fan (reverse order so normals point to -Z)
        add_tri(cb, back[j], back[i])
        # back bevel
        add_tri(back[i], mid[j], mid[i])
        add_tri(back[i], back[j], mid[j])
    arr = np.empty((len(verts), 6), dtype=np.float32)
    for i, (p, n) in enumerate(verts):
        arr[i, :3] = p
        arr[i, 3:] = n
    return arr


# ---------------------------------------------------------------------------
# Snow terrain, mountains, mounds, rocks
# ---------------------------------------------------------------------------
def _build_terrain():
    nx, nz = 401, 401
    xs = np.linspace(-75.0, 75.0, nx)
    zs = np.linspace(-92.0, 58.0, nz)
    X, Z = np.meshgrid(xs, zs)
    H = terrain_height(X, Z)
    dH_dz, dH_dx = np.gradient(H, zs, xs)
    N = normalize_rows(np.stack([-dH_dx, np.ones_like(H), -dH_dz], axis=-1))
    P = np.stack([X, H, Z], axis=-1).reshape(-1, 3)
    Nf = N.reshape(-1, 3)
    pos = np.column_stack([P, Nf]).astype(np.float32)

    j = np.arange(nx - 1)
    i = np.arange(nz - 1)
    J, I = np.meshgrid(j, i)
    v00 = (I * nx + J).ravel()
    v10 = v00 + 1
    v01 = v00 + nx
    v11 = v01 + 1
    idx = np.stack([v00, v01, v10, v10, v01, v11], axis=1).reshape(-1).astype(np.int32)
    return pos, idx


def _build_mountains():
    n_theta, n_rings = 720, 128
    theta = np.linspace(0.0, TWO_PI, n_theta, endpoint=False)
    u = np.linspace(0.0, 1.0, n_rings)
    rr = 56.0 + 112.0 * u ** 1.28
    TH, RR = np.meshgrid(theta, rr)  # rows = rings, cols = theta
    X = RR * np.cos(TH)
    Z = RR * np.sin(TH)
    ridge1 = 1.0 - np.abs(2.0 * fbm2(X * 0.015 + 3.7, Z * 0.015 - 1.9, seed=31, octaves=5) - 1.0)
    ridge2 = 1.0 - np.abs(2.0 * fbm2(X * 0.040 - 8.0, Z * 0.040 + 5.0, seed=37, octaves=4) - 1.0)
    env = smoothstep_np(60.0, 108.0, RR) * (1.0 - 0.42 * smoothstep_np(126.0, 168.0, RR))
    peaks = 7.0 + 34.0 * ridge1 ** 2.1 + 11.0 * ridge2 ** 1.7
    # A few taller accents behind the tree / to the sides.
    peaks += 7.0 * np.exp(-((TH - 4.72) / 0.34) ** 2) + 6.0 * np.exp(-((TH - 3.55) / 0.30) ** 2)
    peaks += 5.0 * np.exp(-((TH - 0.55) / 0.32) ** 2) + 5.0 * np.exp(-((TH - 5.75) / 0.30) ** 2)
    detail = fbm2(X * 0.16 + 2.4, Z * 0.16 - 4.1, seed=41, octaves=4)
    gullies = 1.0 - np.abs(2.0 * fbm2(X * 0.075, Z * 0.075, seed=43, octaves=4) - 1.0)
    H = -3.2 + env * (peaks * 0.45 + 2.4 * (detail - 0.5) + 1.5 * (gullies - 0.5))
    P = np.stack([X, H, Z], axis=-1)
    N = _grid_normals(P, ref=np.array([0.0, 1.0, 0.0]))
    Pt, Nt = _grid_quads_tris(P, N, wrap_cols=True)
    return np.column_stack([Pt, Nt]).astype(np.float32)


def smoothstep_np(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _mound_mesh(spec, rings=44, seg=176):
    """High-resolution sculpted snow mound with wind ripples and lee drifts."""
    u = np.linspace(0.0, 1.0, rings)[:, None]
    th = np.linspace(0.0, TWO_PI, seg, endpoint=False)[None, :]
    seed = spec["seed"]
    wob = (1.0 + 0.060 * np.sin(3.0 * th + seed) + 0.036 * np.sin(5.0 * th + seed * 2.1)
           + 0.018 * np.sin(8.0 * th - seed * 0.7) + 0.010 * np.sin(13.0 * th + seed * 3.1))
    lx = spec["rx"] * u * wob * np.cos(th)
    lz = spec["rz"] * u * wob * np.sin(th)
    c, s = math.cos(spec["rot"]), math.sin(spec["rot"])
    wx = spec["cx"] + lx * c - lz * s
    wz = spec["cz"] + lx * s + lz * c
    prof = np.cos(u * math.pi * 0.5) ** 0.80
    h = spec["edge_y"] + (spec["height"] - spec["edge_y"]) * prof
    inner = (1.0 - u) ** 1.35
    # Broad, soft undulations
    bumps = inner * (0.050 * np.sin(wx * 2.1 + seed) + 0.036 * np.cos(wz * 2.4 - seed * 1.3)
                     + 0.024 * np.sin((wx + wz) * 3.6 + seed * 2.0)
                     + 0.018 * np.sin(wx * 5.3 - wz * 2.7 + seed))
    # Wind-blown sastrugi: warped directional ripples, strongest along the rim
    warp = 1.9 * np.sin(wx * 0.55 + wz * 0.35 + seed * 1.7) + 1.1 * np.cos(wz * 0.8 - seed)
    rip = np.sin((wx * 1.9 + wz * 0.85 + warp) * 2.05)
    rip2 = np.sin((wx * 3.7 - wz * 1.3 + warp * 0.6) * 2.3 + seed)
    ripples = (0.014 + 0.016 * np.sin(u * math.pi)) * rip + 0.008 * rip2
    h = h + bumps + ripples * np.clip(1.0 - u ** 2.6, 0.0, 1.0)
    # fine granular sparkle-relief
    h = h + 0.009 * inner * np.sin(wx * 11.0 + seed) * np.cos(wz * 12.0 - seed * 0.5)
    P = np.stack([wx + 0.0 * th, h + 0.0 * th, wz + 0.0 * th], axis=-1)
    N = _grid_normals(P, ref=np.array([0.0, 1.0, 0.0]))
    Pt, Nt = _grid_quads_tris(P, N, wrap_cols=True)
    return np.column_stack([Pt, Nt]).astype(np.float32)


def _dome_mesh(center, scale, yaw=0.0, slices=10):
    """A low snow dome used for caps and drifts (snow material, pos+normal)."""
    P0, N0 = _lathe_cap([(1.0, 0.0), (0.94, 0.20), (0.76, 0.52), (0.46, 0.82), (0.0, 1.0)], slices)
    sc = np.asarray(scale, dtype=np.float64)[None, :]
    Pl = P0 * sc
    Nl = normalize_rows(N0 / sc)
    Pw = _rot_y_pts(Pl, yaw) + np.asarray(center, dtype=np.float64)[None, :]
    Nw = _rot_y_pts(Nl, yaw)
    return np.column_stack([Pw, Nw]).astype(np.float32)


def _rock_mesh(center, scale, seed, slices=18, stacks=10):
    alpha = np.linspace(-math.pi * 0.5, math.pi * 0.5, stacks + 1)
    theta = np.linspace(0.0, TWO_PI, slices, endpoint=False)
    ca, sa = np.cos(alpha)[:, None], np.sin(alpha)[:, None]
    ct, st = np.cos(theta)[None, :], np.sin(theta)[None, :]
    Pu = np.stack([ca * ct, sa * np.ones_like(ct), ca * st], axis=-1)  # rows, cols, 3
    n1 = fbm3(Pu[..., 0] * 1.7 + seed, Pu[..., 1] * 1.7 - seed * 0.3, Pu[..., 2] * 1.7 + 2.1, seed=5, octaves=3)
    n2 = fbm3(Pu[..., 0] * 4.2 - 1.2, Pu[..., 1] * 4.2 + seed, Pu[..., 2] * 4.2, seed=9, octaves=2)
    bump = 1.0 + 0.42 * (n1 - 0.5) + 0.14 * (n2 - 0.5)
    Pl = Pu * bump[..., None]
    Pw = Pl * np.asarray(scale)[None, None, :] + np.asarray(center)[None, None, :]
    N = _grid_normals(Pw, ref=Pu)
    Pt, Nt = _grid_quads_tris(Pw, N, wrap_cols=True)
    return np.column_stack([Pt, Nt]).astype(np.float32)


# ---------------------------------------------------------------------------
# Gift boxes
# ---------------------------------------------------------------------------
_BOX_FACES = [
    ((1, 0, 0), [(1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)]),
    ((-1, 0, 0), [(-1, -1, 1), (-1, 1, 1), (-1, 1, -1), (-1, -1, -1)]),
    ((0, 1, 0), [(-1, 1, -1), (-1, 1, 1), (1, 1, 1), (1, 1, -1)]),
    ((0, -1, 0), [(-1, -1, 1), (-1, -1, -1), (1, -1, -1), (1, -1, 1)]),
    ((0, 0, 1), [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]),
    ((0, 0, -1), [(-1, 1, -1), (1, 1, -1), (1, -1, -1), (-1, -1, -1)]),
]


def _rot_y(p, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([p[..., 0] * c + p[..., 2] * s, p[..., 1], -p[..., 0] * s + p[..., 2] * c], axis=-1)


def _rot_y_vec(v, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([v[..., 0] * c + v[..., 2] * s, v[..., 1], -v[..., 0] * s + v[..., 2] * c], axis=-1)


def _rot_z_vec(v, ang):
    c, s = math.cos(ang), math.sin(ang)
    return np.stack([v[..., 0] * c - v[..., 1] * s, v[..., 0] * s + v[..., 1] * c, v[..., 2]], axis=-1)


def _gift_append(chunks, P, N, C, K):
    C3 = np.broadcast_to(np.asarray(C, dtype=np.float64)[None, :], (len(P), 3))
    K1 = np.full(len(P), float(K), dtype=np.float64)
    chunks.append(np.column_stack([P, N, C3, K1]))


def _box_chunk(center, size, yaw, color, kind=0.0):
    cx, cy, cz = center
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    Ps, Ns = [], []
    for nrm, quad in _BOX_FACES:
        q = np.asarray(quad, dtype=np.float64) * np.array([hx, hy, hz])
        q = _rot_y(q, yaw) + np.array([cx, cy, cz])
        n = _rot_y_vec(np.asarray(nrm, dtype=np.float64), yaw)
        for a, b, c in ((0, 1, 2), (0, 2, 3)):
            Ps += [q[a], q[b], q[c]]
            Ns += [n, n, n]
    return np.asarray(Ps), np.asarray(Ns)


def _build_gifts_buffer():
    rng = np.random.default_rng(4242)
    specs = [
        (68.0, 2.52, (0.62, 0.50, 0.58), 0.24, (0.62, 0.028, 0.045), (0.95, 0.66, 0.22)),
        (97.0, 2.84, (0.46, 0.38, 0.44), -0.32, (0.022, 0.26, 0.17), (0.92, 0.86, 0.70)),
        (119.0, 2.32, (0.36, 0.32, 0.34), 0.55, (0.035, 0.11, 0.34), (0.82, 0.88, 0.96)),
        (45.0, 2.70, (0.45, 0.41, 0.47), -0.18, (0.80, 0.74, 0.63), (0.68, 0.035, 0.06)),
        (266.0, 2.72, (0.54, 0.46, 0.50), 0.15, (0.24, 0.07, 0.29), (0.95, 0.66, 0.22)),
        (198.0, 2.62, (0.52, 0.44, 0.48), -0.42, (0.045, 0.30, 0.48), (0.95, 0.68, 0.26)),
    ]
    chunks = []
    for theta_deg, r, (sx, sy, sz), yaw, col, rib in specs:
        th = math.radians(theta_deg)
        x, z = math.cos(th) * r + rng.uniform(-0.08, 0.08), math.sin(th) * r + rng.uniform(-0.08, 0.08)
        base_y = float(island_height(x, z)) - 0.035
        cx, cz = x, z
        cy = base_y + sy * 0.5
        col = np.asarray(col, dtype=np.float64)
        rib = np.asarray(rib, dtype=np.float64)
        P, N = _box_chunk((cx, cy, cz), (sx, sy, sz), yaw, col, 0.0)
        _gift_append(chunks, P, N, col, 0.0)
        # ribbons (two bands wrapping the box)
        P, N = _box_chunk((cx, cy, cz), (sx + 0.032, sy + 0.030, 0.115), yaw, rib, 1.0)
        _gift_append(chunks, P, N, rib, 1.0)
        P, N = _box_chunk((cx, cy, cz), (0.115, sy + 0.036, sz + 0.032), yaw, rib, 1.0)
        _gift_append(chunks, P, N, rib, 1.0)
        # bow: two satin lobes + knot, built from low-poly spheres
        Rl = 0.10 + 0.14 * max(sx, sz)
        top = base_y + sy + 0.035
        lobP, lobN = _sphere_tris(12, 8)
        for sgn in (-1.0, 1.0):
            sc = np.array([Rl, Rl * 0.60, Rl * 0.50])
            local = lobP * sc[None, :]
            nl = lobN / sc[None, :]
            nl = normalize_rows(nl)
            ang = sgn * 0.34
            local = _rot_z_vec(local, ang)
            nl = _rot_z_vec(nl, ang)
            local[:, 0] += sgn * Rl * 0.76
            local[:, 1] += Rl * 0.42
            local = _rot_y(local, yaw) + np.array([cx, top, cz])
            nl = _rot_y_vec(nl, yaw)
            _gift_append(chunks, local, nl, rib, 2.0)
        # knot
        kp, kn = _sphere_tris(10, 6)
        ks = np.array([Rl * 0.36, Rl * 0.34, Rl * 0.36])
        kp = kp * ks[None, :] + np.array([cx, top + Rl * 0.14, cz])
        _gift_append(chunks, kp, kn, rib, 2.0)
    return np.vstack(chunks).astype(np.float32)


# ---------------------------------------------------------------------------
# Rocks / islets / pines placement
# ---------------------------------------------------------------------------
def _bank_world(bank, lx, lz):
    c, s = math.cos(bank["rot"]), math.sin(bank["rot"])
    return bank["cx"] + lx * c - lz * s, bank["cz"] + lx * s + lz * c


CAT_DRIFT = dict(center=(-2.10, 0.012, 2.70), scale=(1.52, 0.46, 1.28), yaw=0.35)


def _cat_drift_height(x, z):
    dx, dz = x - CAT_DRIFT["center"][0], z - CAT_DRIFT["center"][2]
    c, s = math.cos(CAT_DRIFT["yaw"]), math.sin(CAT_DRIFT["yaw"])
    lx = dx * c - dz * s
    lz = dx * s + dz * c
    sx, sy, sz = CAT_DRIFT["scale"]
    r = math.sqrt((lx / sx) ** 2 + (lz / sz) ** 2)
    if r >= 1.0:
        return CAT_DRIFT["center"][1]
    h = float(np.interp(r, [0.0, 0.46, 0.76, 0.94, 1.0], [1.0, 0.82, 0.52, 0.20, 0.0]))
    return CAT_DRIFT["center"][1] + sy * h


def _build_snow_near(rng):
    near_chunks = [_mound_mesh(ISLAND, rings=62, seg=232)]
    for bank in SNOWBANKS:
        near_chunks.append(_mound_mesh(bank, rings=46, seg=184))
    # wind-drift shelf spilling toward the lake, where the two cats play
    near_chunks.append(_dome_mesh(CAT_DRIFT["center"], CAT_DRIFT["scale"],
                                  yaw=CAT_DRIFT["yaw"], slices=40))

    rock_specs = [
        # (x, z, sx, sy, sz, surface)
        (-3.02, 1.42, 0.56, 0.42, 0.50, "island"),
        (3.08, 1.02, 0.52, 0.40, 0.46, "island"),
        (2.35, -1.95, 0.46, 0.34, 0.40, "island"),
        (-2.25, -2.30, 0.50, 0.38, 0.44, "island"),
        (-3.52, 0.12, 0.42, 0.32, 0.40, "island"),
        (3.48, -0.28, 0.44, 0.34, 0.40, "island"),
        (0.95, 2.98, 0.34, 0.24, 0.30, "island"),
        (-0.82, 3.22, 0.30, 0.22, 0.28, "island"),
        (-11.65, -1.18, 0.56, 0.42, 0.50, "bank0"),
        (11.42, 0.62, 0.50, 0.38, 0.46, "bank1"),
        (-7.35, -3.55, 0.36, 0.26, 0.34, "bank0"),
        (7.45, 1.85, 0.34, 0.25, 0.32, "bank1"),
    ]

    def surf_height(surf, x, z):
        if surf == "island":
            return float(island_height(x, z))
        return float(bank_height(SNOWBANKS[0 if surf == "bank0" else 1], x, z))

    for k, (x, z, sx, sy, sz, surf) in enumerate(rock_specs):
        sy0 = surf_height(surf, x, z)
        cy = sy0 + 0.42 * sy
        near_chunks.append(_rock_mesh((x, cy, z), (sx, sy, sz), seed=3.1 + k * 1.7))
        # thick powder cap resting on the boulder
        near_chunks.append(_dome_mesh((x - 0.03 * sx, cy + sy * 0.80, z + 0.02 * sz),
                                      (sx * 0.96, sy * 0.46, sz * 0.96), yaw=0.4 * k, slices=12))
        # windblown drift skirt curling around the base
        for j in range(2):
            ang = 0.9 * k + j * 2.4
            dx, dz = math.cos(ang) * sx * 1.05, math.sin(ang) * sz * 1.05
            px, pz = x + dx, z + dz
            base = surf_height(surf, px, pz) + cy - sy0 - 0.42 * sy - 0.015
            near_chunks.append(_dome_mesh((px, base, pz), (sx * (1.25 + 0.25 * j), 0.12 + 0.05 * j, sz * 1.05),
                                          yaw=ang + 0.5, slices=10))

    # Larger sculpted drifts on the islets for readable wind-sculpted shapes.
    for bank, specs in zip(SNOWBANKS, [
        [(-1.3, 1.1, 1.05, 0.17, 0.65, 0.45), (1.15, -1.15, 0.95, 0.15, 0.55, -0.6)],
        [(-1.05, 1.05, 0.95, 0.16, 0.58, 0.3), (1.30, -0.95, 0.88, 0.14, 0.52, -0.5)],
    ]):
        for k, (lx, lz, sx, sy, sz, yaw) in enumerate(specs):
            x, z = _bank_world(bank, lx, lz)
            base = float(bank_height(bank, x, z)) - 0.025
            near_chunks.append(_dome_mesh((x, base, z), (sx, sy, sz), yaw=yaw, slices=16))
    return np.vstack(near_chunks)


# ---------------------------------------------------------------------------
# Procedural cats: an orange tabby batting a bauble and a mackerel tabby
# (狸花猫) caught in a play bow beside the Christmas tree.
# ---------------------------------------------------------------------------
def _cat_smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _cat_catmull(ctrl, n):
    ctrl = np.asarray(ctrl, dtype=np.float64)
    if ctrl.ndim == 1:
        ctrl = ctrl[:, None]
    ext = np.vstack([2.0 * ctrl[0] - ctrl[1], ctrl, 2.0 * ctrl[-1] - ctrl[-2]])
    segs = len(ctrl) - 1
    out = np.empty((n, ctrl.shape[1]), dtype=np.float64)
    for k, t in enumerate(np.linspace(0.0, segs, n)):
        i = min(int(t), segs - 1)
        f = t - i
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        out[k] = 0.5 * (2.0 * p1 + (-p0 + p2) * f + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * f * f
                        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * f ** 3)
    return out if ctrl.shape[1] > 1 else out[:, 0]


def _cat_rot(p, rx=0.0, ry=0.0, rz=0.0):
    p = np.asarray(p, dtype=np.float64)
    if rx:
        c, s = math.cos(rx), math.sin(rx)
        p = np.stack([p[..., 0], p[..., 1] * c - p[..., 2] * s, p[..., 1] * s + p[..., 2] * c], axis=-1)
    if rz:
        c, s = math.cos(rz), math.sin(rz)
        p = np.stack([p[..., 0] * c - p[..., 1] * s, p[..., 0] * s + p[..., 1] * c, p[..., 2]], axis=-1)
    if ry:
        p = _rot_y(p, ry)
    return p


def _cat_frames(centers):
    t = normalize_rows(np.gradient(centers, axis=0))
    n = np.empty_like(centers)
    ref = np.array([0.0, 1.0, 0.0])
    if abs(t[0, 1]) > 0.82:
        ref = np.array([1.0, 0.0, 0.0])
    n[0] = normalize_rows(ref - t[0] * np.dot(ref, t[0]))
    for i in range(1, len(centers)):
        v = n[i - 1] - t[i] * np.dot(n[i - 1], t[i])
        ln = np.linalg.norm(v)
        n[i] = v / ln if ln > 1e-8 else n[i - 1]
    b = _cross(t, n)
    return t, n, b


def _cat_expand_grid(arr):
    jp = (np.arange(arr.shape[1]) + 1) % arr.shape[1]
    a, b = arr[:-1], arr[1:]
    a2, b2 = arr[:-1, jp], arr[1:, jp]
    return np.stack([np.stack([a, b, b2], axis=-2),
                     np.stack([a, b2, a2], axis=-2)], axis=-3).reshape(-1, arr.shape[2])


def _cat_chunk(P, N, C, K):
    K1 = np.full((len(P), 1), float(K), dtype=np.float64)
    return np.column_stack([P, N, C, K1])


def _cat_emit_tube(chunks, ctrl, radii_ctrl, kind, *, slices=22, rings=26, color=None,
                   white_fn=None, u_offset=0.0, v_offset=0.0):
    centers = _cat_catmull(ctrl, rings)
    rad = np.asarray(_cat_catmull(radii_ctrl, rings), dtype=np.float64)
    if rad.ndim == 1:
        rad = np.column_stack([rad, rad])
    r_up = np.maximum(rad[:, 0], 0.0012)
    r_side = np.maximum(rad[:, 1], 0.0012)
    _, nrm, bnm = _cat_frames(centers)
    th = np.linspace(0.0, TWO_PI, slices, endpoint=False)
    ct, st = np.cos(th)[None, :], np.sin(th)[None, :]
    P = (centers[:, None, :]
         + nrm[:, None, :] * (ct * r_up[:, None])[..., None]
         + bnm[:, None, :] * (st * r_side[:, None])[..., None])
    N = normalize_rows(nrm[:, None, :] * (ct / r_up[:, None])[..., None]
                       + bnm[:, None, :] * (st / r_side[:, None])[..., None])
    u = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(centers, axis=0), axis=1))]) + u_offset
    theta = np.broadcast_to(th[None, :] + v_offset, (rings, slices))
    ug = np.broadcast_to(u[:, None], (rings, slices))
    if kind >= 2:
        col = np.broadcast_to(np.asarray(color, dtype=np.float64)[None, None, :], (rings, slices, 3))
        C = np.array(col, dtype=np.float64)
    else:
        w = white_fn(P, theta, ug) if white_fn is not None else np.zeros((rings, slices))
        C = np.stack([ug, theta, np.clip(w, 0.0, 1.0)], axis=-1)
    chunks.append(_cat_chunk(_cat_expand_grid(P), _cat_expand_grid(N), _cat_expand_grid(C), kind))


def _cat_emit_sphere(chunks, center, radii, kind, *, slices=24, stacks=16, color=None, rot=None,
                     u_axis=(1.0, 0.0, 0.0), u_offset=0.0, white_fn=None):
    P0, N0 = _sphere_tris(slices, stacks)
    radii = np.asarray(radii, dtype=np.float64)
    Pl = P0 * radii[None, :]
    if kind >= 2:
        C = np.broadcast_to(np.asarray(color, dtype=np.float64)[None, :], Pl.shape)
    else:
        ax = np.asarray(u_axis, dtype=np.float64)
        u = u_offset + Pl @ ax
        v = Pl[:, 2] * 13.0 + Pl[:, 1] * 7.0
        w = white_fn(Pl) if white_fn is not None else np.zeros(len(Pl))
        C = np.column_stack([u, v, np.clip(w, 0.0, 1.0)])
    Nl = normalize_rows(N0 / radii[None, :])
    if rot is not None:
        Pl = _cat_rot(Pl, *rot)
        Nl = _cat_rot(Nl, *rot)
    Pw = Pl + np.asarray(center, dtype=np.float64)[None, :]
    chunks.append(_cat_chunk(Pw, normalize_rows(Nl), C, kind))


def _cat_emit_torus(chunks, center, axis, major, tube_r, kind, color, maj_slices=28, min_slices=8):
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / np.linalg.norm(ax)
    ref = np.array([0.0, 0.0, 1.0]) if abs(ax[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(ax, ref)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(ax, e1)
    phi = np.linspace(0.0, TWO_PI, maj_slices, endpoint=False)
    psi = np.linspace(0.0, TWO_PI, min_slices, endpoint=False)
    R1, R2 = (major, major) if np.isscalar(major) else major
    cphi, sphi = np.cos(phi)[:, None], np.sin(phi)[:, None]
    cpsi, spsi = np.cos(psi)[None, :], np.sin(psi)[None, :]
    loop = np.asarray(center)[None, :] + e1[None, :] * (cphi * R1) + e2[None, :] * (sphi * R2)
    radial = e1[None, :] * cphi + e2[None, :] * sphi
    radial = radial / np.linalg.norm(radial, axis=1, keepdims=True)
    P = (loop[:, None, :] + radial[:, None, :] * (cpsi[..., None] * tube_r)
         + ax[None, None, :] * (spsi[..., None] * tube_r))
    N = normalize_rows(radial[:, None, :] * cpsi[..., None] + ax[None, None, :] * spsi[..., None])
    P = np.concatenate([P, P[:1]], axis=0)
    N = np.concatenate([N, N[:1]], axis=0)
    C = np.broadcast_to(np.asarray(color, dtype=np.float64)[None, None, :], (maj_slices + 1, min_slices, 3))
    chunks.append(_cat_chunk(_cat_expand_grid(P), _cat_expand_grid(N), _cat_expand_grid(C), kind))


def _cat_merge(dst, src, offset=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0), scale=1.0):
    off = np.asarray(offset, dtype=np.float64)
    for ch in src:
        arr = ch.copy()
        P = arr[:, 0:3] * scale
        N = arr[:, 3:6]
        if any(rot):
            P = _cat_rot(P, *rot)
            N = _cat_rot(N, *rot)
        arr[:, 0:3] = P + off[None, :]
        arr[:, 3:6] = normalize_rows(N)
        dst.append(arr)


def _cat_head(kind, eye_color, ear_out=0.26, ear_h=0.120, ear_w=0.050, ear_pitch=-0.10):
    ch = []
    ones = lambda P: np.ones(len(P))
    zeros = lambda P: np.zeros(len(P))

    def face_white(P):
        return _cat_smoothstep(0.018, 0.078, 0.55 * P[:, 0] + 0.80 * (-P[:, 1]) - 0.022)

    # skull
    _cat_emit_sphere(ch, (0.0, 0.0, 0.0), (0.120, 0.104, 0.124), kind, slices=36, stacks=24,
                     u_axis=(1.0, 0.55, 0.0), u_offset=0.13 if kind == 0 else 0.27, white_fn=face_white)
    # white whisker pads and chin
    for s in (-1.0, 1.0):
        _cat_emit_sphere(ch, (0.108, -0.036, s * 0.038), (0.056, 0.043, 0.046), kind,
                         slices=20, stacks=14, u_axis=(1.0, 0.3, 0.0), white_fn=ones)
    _cat_emit_sphere(ch, (0.094, -0.072, 0.0), (0.043, 0.024, 0.040), kind,
                     slices=18, stacks=12, white_fn=ones)
    # spline snout bridge gives a real felid profile instead of a bare sphere
    _cat_emit_tube(ch, [(0.030, 0.024, 0.0), (0.062, 0.014, 0.0), (0.095, 0.000, 0.0),
                        (0.124, -0.013, 0.0), (0.148, -0.022, 0.0)],
                   [(0.046, 0.044), (0.041, 0.036), (0.034, 0.031), (0.026, 0.025), (0.017, 0.019)],
                   kind, slices=22, rings=24, u_offset=0.2)
    # nose
    _cat_emit_sphere(ch, (0.152, -0.022, 0.0), (0.020, 0.015, 0.024), 3,
                     color=(0.80, 0.38, 0.36), slices=14, stacks=10)
    # eyes: bulging iris, vertical slit pupil, tiny catchlight
    for s in (-1.0, 1.0):
        _cat_emit_sphere(ch, (0.082, 0.026, s * 0.058), (0.029, 0.031, 0.026), 2,
                         color=eye_color, slices=20, stacks=14)
        _cat_emit_sphere(ch, (0.103, 0.026, s * 0.0605), (0.012, 0.022, 0.0095), 2,
                         color=(0.010, 0.008, 0.006), slices=14, stacks=10)
        _cat_emit_sphere(ch, (0.109, 0.041, s * 0.052), (0.006, 0.006, 0.006), 2,
                         color=(1.0, 1.0, 1.0), slices=8, stacks=6)
    # ears built from a five-point spline with a soft tip tuft and pink inner shell
    for s in (-1.0, 1.0):
        ear = []
        _cat_emit_tube(ear, [(0.0, 0.0, 0.0), (0.0, ear_h * 0.24, 0.0), (0.0, ear_h * 0.50, 0.0),
                             (0.0, ear_h * 0.78, 0.0), (0.0, ear_h, 0.0)],
                       [(0.031, ear_w), (0.029, ear_w * 0.98), (0.023, ear_w * 0.84),
                        (0.012, ear_w * 0.46), (0.003, 0.004)],
                       kind, slices=20, rings=16, u_offset=0.4)
        _cat_emit_sphere(ear, (0.025, ear_h * 0.45, 0.0), (0.008, ear_h * 0.44, ear_w * 0.52), 3,
                         color=(0.72, 0.39, 0.40), slices=14, stacks=10)
        _cat_emit_tube(ear, [(0.0, ear_h * 0.93, 0.0), (-0.004, ear_h * 1.03, 0.0),
                             (-0.008, ear_h * 1.10, 0.0)],
                       [0.006, 0.0035, 0.001], kind, slices=8, rings=8)
        _cat_merge(ch, ear, rot=(s * ear_out, 0.0, ear_pitch), offset=(-0.010, 0.078, s * 0.062))
    # whiskers following a five-point spline with a gentle droop
    for s in (-1.0, 1.0):
        for k in range(4):
            y0 = -0.026 + (k - 1.5) * 0.010
            start = np.array([0.128, y0, s * 0.060])
            end = np.array([0.208 + 0.03 * (k % 2), y0 + 0.048 - 0.032 * k, s * (0.158 + 0.024 * k)])
            d = end - start
            pts = [start, start + d * 0.28 + np.array([0.010, 0.012, s * 0.004]),
                   start + d * 0.55 + np.array([0.012, 0.004, s * 0.010]),
                   start + d * 0.80 + np.array([0.004, -0.012, s * 0.008]), end]
            _cat_emit_tube(ch, pts, [0.0025, 0.0022, 0.0018, 0.0013, 0.0007], 3,
                           slices=5, rings=10, color=(0.92, 0.92, 0.88))
    return ch


def _build_orange_cat():
    ch = []
    kind = 0
    ones = lambda P: np.ones(len(P))
    zeros = lambda P: np.zeros(len(P))

    def body_white(P, theta, u):
        vent = np.clip(-np.cos(theta), 0.0, 1.0)
        chest = _cat_smoothstep(-0.02, 0.14, P[..., 0])
        return _cat_smoothstep(0.42, 0.86, vent * (0.62 + 0.55 * chest))

    # chubby crouched torso and rump sculpted from a nine-point spine spline
    _cat_emit_tube(ch, [(-0.225, 0.165, 0.0), (-0.180, 0.195, 0.0), (-0.112, 0.236, 0.0),
                        (-0.030, 0.272, 0.0), (0.048, 0.298, 0.0), (0.112, 0.316, 0.006),
                        (0.162, 0.338, 0.010), (0.198, 0.360, 0.013), (0.222, 0.386, 0.016)],
                   [(0.132, 0.158), (0.148, 0.172), (0.155, 0.178), (0.157, 0.175),
                    (0.152, 0.167), (0.145, 0.157), (0.136, 0.146), (0.112, 0.120), (0.092, 0.096)],
                   kind, slices=36, rings=40, white_fn=body_white)
    _cat_emit_sphere(ch, (-0.195, 0.180, 0.0), (0.145, 0.145, 0.160), kind,
                     slices=28, stacks=18, u_axis=(1.0, 0.2, 0.0), u_offset=0.42, white_fn=body_white_sphere)
    # tucked hind legs and white paws
    def sock_low(P, theta, u):
        return _cat_smoothstep(0.170, 0.100, P[..., 1])

    for s in (-1.0, 1.0):
        _cat_emit_sphere(ch, (-0.150, 0.150, s * 0.132), (0.128, 0.128, 0.074), kind,
                         slices=28, stacks=18, u_axis=(1.0, 0.2, 0.0),
                         u_offset=0.35 + 0.05 * s, white_fn=zeros)
        _cat_emit_sphere(ch, (-0.030, 0.040, s * 0.145), (0.082, 0.036, 0.050), kind,
                         slices=24, stacks=14, white_fn=ones)
        for t in (-1.5, -0.5, 0.5, 1.5):
            _cat_emit_sphere(ch, (0.042, 0.032, s * 0.145 + t * 0.023), (0.018, 0.020, 0.015), kind,
                             slices=10, stacks=7, white_fn=ones)
    # neck
    def neck_white(P, theta, u):
        vent = np.clip(-np.cos(theta), 0.0, 1.0)
        return _cat_smoothstep(0.15, 0.65, vent + 0.10 * _cat_smoothstep(0.20, 0.27, P[..., 0]))

    _cat_emit_tube(ch, [(0.182, 0.345, 0.012), (0.204, 0.374, 0.016), (0.224, 0.404, 0.020),
                        (0.242, 0.428, 0.024), (0.254, 0.450, 0.027)],
                   [0.098, 0.096, 0.093, 0.090, 0.087], kind, slices=26, rings=18, white_fn=neck_white)
    # left front leg planted in the snow, six-point spline through shoulder/elbow/wrist
    _cat_emit_tube(ch, [(0.160, 0.310, 0.085), (0.163, 0.262, 0.088), (0.173, 0.198, 0.095),
                        (0.182, 0.138, 0.092), (0.192, 0.080, 0.087), (0.202, 0.040, 0.085)],
                   [0.062, 0.058, 0.052, 0.046, 0.041, 0.036], kind, slices=22, rings=24, white_fn=sock_low)
    _cat_emit_sphere(ch, (0.228, 0.032, 0.085), (0.064, 0.033, 0.052), kind,
                     slices=24, stacks=14, white_fn=ones)
    for t in (-1.5, -0.5, 0.5, 1.5):
        _cat_emit_sphere(ch, (0.274, 0.026, 0.085 + t * 0.022), (0.019, 0.021, 0.015), kind,
                         slices=10, stacks=7, white_fn=ones)
    # right front leg raised to bat the bauble, seven-point reaching spline
    def sock_high(P, theta, u):
        return _cat_smoothstep(0.31, 0.37, P[..., 0])

    _cat_emit_tube(ch, [(0.158, 0.315, -0.072), (0.200, 0.282, -0.080), (0.245, 0.238, -0.088),
                        (0.288, 0.216, -0.076), (0.335, 0.205, -0.060), (0.375, 0.196, -0.045),
                        (0.408, 0.190, -0.035)],
                   [0.062, 0.058, 0.052, 0.047, 0.043, 0.040, 0.037],
                   kind, slices=22, rings=26, white_fn=sock_high)
    _cat_emit_sphere(ch, (0.450, 0.182, -0.028), (0.064, 0.034, 0.050), kind,
                     slices=24, stacks=14, white_fn=ones, rot=(0.0, -0.08, 0.10))
    for t in (-1.5, -0.5, 0.5, 1.5):
        _cat_emit_sphere(ch, (0.500, 0.170 + abs(t) * 0.003, -0.028 + t * 0.021),
                         (0.019, 0.020, 0.015), kind, slices=10, stacks=7, white_fn=ones)
    # long tail curled toward the viewer, eleven control points, white tip
    def tail_white(P, theta, u):
        return _cat_smoothstep(0.63, 0.75, u)

    _cat_emit_tube(ch, [(-0.265, 0.185, 0.020), (-0.310, 0.172, 0.055), (-0.355, 0.150, 0.105),
                        (-0.378, 0.122, 0.168), (-0.365, 0.095, 0.232), (-0.322, 0.079, 0.285),
                        (-0.262, 0.070, 0.320), (-0.192, 0.073, 0.342), (-0.120, 0.083, 0.346),
                        (-0.052, 0.108, 0.332), (0.012, 0.148, 0.308), (0.042, 0.190, 0.282)],
                   [(0.048, 0.048), (0.053, 0.053), (0.056, 0.056), (0.055, 0.055),
                    (0.052, 0.052), (0.049, 0.049), (0.046, 0.046), (0.043, 0.043),
                    (0.039, 0.039), (0.034, 0.034), (0.026, 0.026), (0.015, 0.015)],
                   kind, slices=22, rings=54, white_fn=tail_white)
    # white chest ruff tufts and fluffy haunch/tail-base tufts
    ones_tube = lambda P, theta, u: np.ones(P.shape[:2])
    ruff = [
        ((0.238, 0.360, 0.020), (0.268, 0.320, 0.024), (0.278, 0.268, 0.026), 0.025),
        ((0.236, 0.345, 0.060), (0.262, 0.302, 0.066), (0.270, 0.248, 0.068), 0.024),
        ((0.228, 0.330, 0.092), (0.250, 0.286, 0.098), (0.254, 0.234, 0.094), 0.022),
        ((0.236, 0.340, -0.030), (0.258, 0.298, -0.034), (0.264, 0.246, -0.034), 0.024),
        ((0.224, 0.322, -0.070), (0.242, 0.280, -0.076), (0.246, 0.230, -0.072), 0.021),
    ]
    for a, b, c, rr in ruff:
        pa, pb, pc_ = np.array(a), np.array(b), np.array(c)
        _cat_emit_tube(ch, [pa, (pa + pb) * 0.5 + np.array([0.008, 0.0, 0.0]), pb, pc_,
                            pc_ + np.array([0.002, -0.018, 0.0])],
                       [rr, rr * 0.92, rr * 0.72, rr * 0.42, 0.0025], kind,
                       slices=10, rings=14, white_fn=ones_tube)
    # festive red collar and golden bell
    _cat_emit_torus(ch, (0.222, 0.405, 0.020), (0.596, 0.795, 0.119), 0.102, 0.016, 3,
                    (0.58, 0.025, 0.035), maj_slices=30, min_slices=8)
    _cat_emit_sphere(ch, (0.278, 0.332, 0.070), (0.030, 0.033, 0.028), 2,
                     color=(0.96, 0.70, 0.22), slices=16, stacks=10)
    # head looking down at the bauble, tilted slightly toward camera
    head = _cat_head(0, eye_color=(0.95, 0.55, 0.08), ear_out=0.30, ear_h=0.106, ear_w=0.055, ear_pitch=-0.10)
    _cat_merge(ch, head, offset=(0.292, 0.492, 0.030), rot=(0.08, -0.10, -0.20), scale=1.06)
    return ch


def _build_tabby_cat():
    ch = []
    kind = 1
    ones = lambda P: np.ones(len(P))
    zeros = lambda P: np.zeros(len(P))

    def body_white(P, theta, u):
        vent = np.clip(-np.cos(theta), 0.0, 1.0)
        front = _cat_smoothstep(-0.08, 0.18, P[..., 0])
        return _cat_smoothstep(0.44, 0.86, vent * (0.58 + 0.58 * front))

    # play-bow torso built from an eleven-point S-curve spine spline
    _cat_emit_tube(ch, [(0.262, 0.190, 0.0), (0.215, 0.170, 0.0), (0.155, 0.155, 0.0),
                        (0.085, 0.150, 0.0), (0.015, 0.165, 0.0), (-0.055, 0.200, 0.0),
                        (-0.110, 0.246, 0.0), (-0.160, 0.290, 0.0), (-0.205, 0.326, 0.0),
                        (-0.255, 0.334, 0.0), (-0.288, 0.314, 0.0)],
                   [(0.086, 0.104), (0.100, 0.114), (0.124, 0.130), (0.130, 0.126),
                    (0.130, 0.123), (0.136, 0.124), (0.141, 0.126), (0.146, 0.131),
                    (0.148, 0.136), (0.132, 0.124), (0.104, 0.098)],
                   kind, slices=34, rings=42, white_fn=body_white)
    _cat_emit_sphere(ch, (0.245, 0.185, 0.0), (0.094, 0.092, 0.098), kind,
                     slices=26, stacks=16, u_axis=(1.0, 0.3, 0.0), u_offset=0.2,
                     white_fn=lambda P: _cat_smoothstep(0.03, -0.045, P[:, 1]))

    def sock_low(P, theta, u):
        return _cat_smoothstep(0.145, 0.085, P[..., 1])

    # haunches, braced hind legs and white four-toed feet
    for s in (-1.0, 1.0):
        _cat_emit_sphere(ch, (-0.195, 0.260, s * 0.128), (0.135, 0.148, 0.078), kind,
                         slices=28, stacks=18, u_axis=(1.0, 0.25, 0.0),
                         u_offset=0.37 + 0.05 * s, white_fn=zeros)
        _cat_emit_tube(ch, [(-0.205, 0.190, s * 0.130), (-0.200, 0.145, s * 0.136),
                            (-0.182, 0.098, s * 0.142), (-0.155, 0.062, s * 0.144),
                            (-0.125, 0.045, s * 0.145)],
                       [0.055, 0.051, 0.046, 0.040, 0.036], kind, slices=22, rings=18, white_fn=sock_low)
        _cat_emit_sphere(ch, (-0.080, 0.033, s * 0.145), (0.080, 0.034, 0.050), kind,
                         slices=24, stacks=14, white_fn=ones)
        for t in (-1.5, -0.5, 0.5, 1.5):
            _cat_emit_sphere(ch, (-0.012, 0.027, s * 0.145 + t * 0.022), (0.018, 0.020, 0.015), kind,
                             slices=10, stacks=7, white_fn=ones)
    # outstretched front legs, seven-point splines with elbows and white paws
    def sock_arm(P, theta, u):
        return _cat_smoothstep(0.35, 0.44, P[..., 0])

    for s in (-1.0, 1.0):
        _cat_emit_tube(ch, [(0.205, 0.165, s * 0.085), (0.248, 0.132, s * 0.090),
                            (0.292, 0.096, s * 0.095), (0.345, 0.068, s * 0.098),
                            (0.405, 0.050, s * 0.100), (0.450, 0.042, s * 0.098),
                            (0.478, 0.036, s * 0.096)],
                       [0.060, 0.056, 0.050, 0.045, 0.041, 0.038, 0.036], kind,
                       slices=22, rings=28, white_fn=sock_arm)
        _cat_emit_sphere(ch, (0.515, 0.031, s * 0.095), (0.068, 0.031, 0.049), kind,
                         slices=24, stacks=14, white_fn=ones, rot=(0.0, -s * 0.10, 0.0))
        for t in (-1.5, -0.5, 0.5, 1.5):
            _cat_emit_sphere(ch, (0.565, 0.026, s * 0.095 + t * 0.020), (0.018, 0.019, 0.015), kind,
                             slices=10, stacks=7, white_fn=ones)
    # neck
    def neck_white(P, theta, u):
        vent = np.clip(-np.cos(theta), 0.0, 1.0)
        return _cat_smoothstep(0.12, 0.62, vent)

    _cat_emit_tube(ch, [(0.232, 0.202, 0.008), (0.250, 0.214, 0.010), (0.270, 0.228, 0.012),
                        (0.292, 0.243, 0.014), (0.312, 0.258, 0.015)],
                   [0.086, 0.084, 0.083, 0.081, 0.078], kind, slices=24, rings=16, white_fn=neck_white)
    # tall ringed tail rising behind the raised hips, ten-point curling spline
    ts = -1.0
    _cat_emit_tube(ch, [(-0.268, 0.340, ts * 0.015), (-0.320, 0.395, ts * 0.055),
                        (-0.365, 0.465, ts * 0.090), (-0.405, 0.545, ts * 0.105),
                        (-0.425, 0.630, ts * 0.095), (-0.415, 0.705, ts * 0.070),
                        (-0.375, 0.762, ts * 0.040), (-0.320, 0.795, ts * 0.010),
                        (-0.268, 0.806, ts * -0.020), (-0.230, 0.790, ts * -0.045)],
                   [(0.042, 0.042), (0.046, 0.046), (0.048, 0.048), (0.047, 0.047),
                    (0.044, 0.044), (0.040, 0.040), (0.036, 0.036), (0.031, 0.031),
                    (0.025, 0.025), (0.015, 0.015)],
                   kind, slices=22, rings=48)
    # white chest ruff and fluffy hip/tail-base tufts
    ones_tube = lambda P, theta, u: np.ones(P.shape[:2])
    ruff = [
        ((0.270, 0.198, 0.020), (0.305, 0.160, 0.024), (0.322, 0.112, 0.026), 0.022),
        ((0.265, 0.186, 0.055), (0.296, 0.150, 0.060), (0.310, 0.104, 0.062), 0.021),
        ((0.252, 0.178, 0.086), (0.280, 0.144, 0.090), (0.292, 0.102, 0.090), 0.020),
        ((0.268, 0.190, -0.028), (0.300, 0.154, -0.032), (0.315, 0.108, -0.032), 0.021),
        ((0.250, 0.176, -0.064), (0.276, 0.142, -0.070), (0.286, 0.100, -0.070), 0.019),
    ]
    for a, b, c, rr in ruff:
        pa, pb, pc_ = np.array(a), np.array(b), np.array(c)
        _cat_emit_tube(ch, [pa, (pa + pb) * 0.5 + np.array([0.008, 0.0, 0.0]), pb, pc_,
                            pc_ + np.array([0.002, -0.016, 0.0])],
                       [rr, rr * 0.92, rr * 0.72, rr * 0.42, 0.0025], kind,
                       slices=10, rings=14, white_fn=ones_tube)
    # deep-blue collar and silver bell
    _cat_emit_torus(ch, (0.270, 0.228, 0.012), (0.810, 0.570, 0.085), 0.088, 0.014, 3,
                    (0.030, 0.120, 0.250), maj_slices=28, min_slices=8)
    _cat_emit_sphere(ch, (0.336, 0.180, 0.062), (0.026, 0.029, 0.025), 2,
                     color=(0.88, 0.86, 0.74), slices=16, stacks=10)
    # head watching the bauble, turned slightly toward the viewer
    head = _cat_head(1, eye_color=(0.48, 0.72, 0.18), ear_out=0.32, ear_h=0.112, ear_w=0.056, ear_pitch=-0.06)
    _cat_merge(ch, head, offset=(0.338, 0.270, 0.012), rot=(0.04, 0.16, -0.10), scale=0.98)
    return ch


def body_white_sphere(P):
    """White chest/belly mask for the orange cat's separate rump ellipsoid."""
    vent = np.clip(P[:, 1] / 0.145, -1.0, 1.0)
    return _cat_smoothstep(0.15, 0.75, -vent)


def _build_cats_buffers():
    # pair of cats play on the wind-blown snow shelf at the front-left edge of
    # the island, clear of the drooping boughs and framed beside the gifts
    orange_chunks = []
    ox, oz = -2.52, 2.42
    oy = _cat_drift_height(ox, oz) - 0.015
    _cat_merge(orange_chunks, _build_orange_cat(), offset=(ox, oy, oz), rot=(0.0, -0.478, 0.0), scale=1.42)
    tabby_chunks = []
    tx, tz = -1.42, 2.98
    ty = _cat_drift_height(tx, tz) - 0.015
    _cat_merge(tabby_chunks, _build_tabby_cat(), offset=(tx, ty, tz), rot=(0.0, 2.678, 0.0), scale=1.34)
    # little red-and-gold bauble both cats are batting at
    toy_chunks = []
    bx, bz = -1.98, 2.70
    by = _cat_drift_height(bx, bz) + 0.058
    _cat_emit_sphere(toy_chunks, (bx, by, bz), (0.066, 0.066, 0.066), 2,
                     color=(0.80, 0.045, 0.050), slices=22, stacks=14)
    _cat_emit_torus(toy_chunks, (bx, by, bz), (0.30, 0.90, 0.32), 0.065, 0.008, 3,
                    (0.95, 0.70, 0.24), maj_slices=26, min_slices=8)
    _cat_emit_sphere(toy_chunks, (bx + 0.020, by + 0.066, bz + 0.020), (0.015, 0.013, 0.015), 2,
                     color=(0.95, 0.72, 0.26), slices=12, stacks=8)
    return {
        "cat_orange": np.vstack(orange_chunks).astype(np.float32),
        "cat_tabby": np.vstack(tabby_chunks).astype(np.float32),
        "cat_toy": np.vstack(toy_chunks).astype(np.float32),
    }


def _add_pines(foliage, rng, snow_extra=None, progress=None):
    if snow_extra is None:
        snow_extra = []
    mid_specs = []
    bank_placements = [
        # (local x, local z, height)
        [(-0.95, -0.20, 5.0), (0.80, 0.28, 3.55), (0.02, -1.02, 2.75), (-1.95, 0.35, 2.25)],
        [(-0.62, 0.08, 4.45), (0.88, -0.18, 3.25), (-0.18, -0.92, 2.45), (1.62, 0.52, 2.05)],
    ]
    for bank, placements in zip(SNOWBANKS, bank_placements):
        for lx, lz, h in placements:
            x, z = _bank_world(bank, lx, lz)
            y = float(bank_height(bank, x, z)) - 0.12
            mid_specs.append((x, y, z, h, h * rng.uniform(0.30, 0.35)))

    far_specs = []
    placed = []
    tries = 0
    while len(placed) < 24 and tries < 5000:
        tries += 1
        x = rng.uniform(-38.0, 38.0)
        z = rng.uniform(-49.0, -21.5)
        if lake_sdf(x, z) < 3.2:
            continue
        if any((x - px) ** 2 + (z - pz) ** 2 < 2.6 ** 2 for px, pz in placed):
            continue
        placed.append((x, z))
    for x, z in placed:
        h = rng.uniform(4.2, 9.6)
        far_specs.append((x, float(terrain_height(x, z)) - 0.22, z, h, h * rng.uniform(0.28, 0.33)))

    # pines on the side shores (for orbiting camera)
    placed_side = []
    tries = 0
    while len(placed_side) < 10 and tries < 3000:
        tries += 1
        x = rng.uniform(22.0, 42.0) * rng.choice([-1.0, 1.0])
        z = rng.uniform(-18.0, 14.0)
        if lake_sdf(x, z) < 4.0:
            continue
        if any((x - px) ** 2 + (z - pz) ** 2 < 3.0 ** 2 for px, pz in placed_side):
            continue
        placed_side.append((x, z))
    for x, z in placed_side:
        h = rng.uniform(4.5, 8.8)
        far_specs.append((x, float(terrain_height(x, z)) - 0.22, z, h, h * rng.uniform(0.28, 0.33)))

    # Young snow-laden saplings fill the understory around the islets and shore.
    sap_specs = []
    for bank, placements in zip(SNOWBANKS, [
        [(-1.55, -0.55, 1.80), (1.55, 0.85, 1.35), (0.55, 0.95, 1.15)],
        [(1.25, 0.55, 1.55), (-1.45, -0.35, 1.30), (0.35, 1.10, 1.10)],
    ]):
        for lx, lz, h in placements:
            x, z = _bank_world(bank, lx, lz)
            y = float(bank_height(bank, x, z)) - 0.08
            sap_specs.append((x, y, z, h, h * rng.uniform(0.32, 0.36)))
    placed_sap = []
    tries = 0
    while len(placed_sap) < 9 and tries < 2500:
        tries += 1
        x = rng.uniform(-33.0, 33.0)
        z = rng.uniform(-34.0, -20.5)
        if lake_sdf(x, z) < 2.2:
            continue
        if any((x - px) ** 2 + (z - pz) ** 2 < 2.2 ** 2 for px, pz in placed_sap):
            continue
        placed_sap.append((x, z))
    for x, z in placed_sap:
        h = rng.uniform(1.6, 2.7)
        sap_specs.append((x, float(terrain_height(x, z)) - 0.10, z, h, h * 0.33))

    for i, (x, y, z, h, r) in enumerate(mid_specs):
        if progress is not None:
            progress(0.02 + 0.24 * (i + 1) / len(mid_specs), f"培育湖岸雪松 {i + 1}/{len(mid_specs)}")
        _conifer(foliage, (x, y, z), h, r, rng,
                 tiers=16, branches_min=7, branches_max=12, needle_len=0.205, needle_width=0.021,
                 spacing=0.050, cluster=4, sub_positions=(0.18, 0.38, 0.58, 0.78, 0.92),
                 sub_prob=0.88, sub_cluster=3,
                 palette=PALETTE_PINE, frost_prob=0.38, taper=0.86, core_factor=0.50,
                 phase_seed=5.0 + i * 1.3, irregular=0.24,
                 add_core=True, add_trunk=True, trunk_radius=max(0.06, 0.032 * h),
                 needle_scale_top=0.76, needle_scale_base=1.06, sub_spacing_factor=0.86,
                 core_cols=24, core_rows=12, r0_scale=0.8,
                 tertiary_prob=0.50, tertiary_positions=(0.42, 0.74), tertiary_cluster=2,
                 snow_prob=0.68, snow_tip_prob=0.50, snow_clump_size=0.070, snow_stretch=1.95)
        # powder piled around the trunk
        for j in range(2):
            ang = 0.6 + i * 1.7 + j * 2.6
            off = 0.40 * r
            snow_extra.append(_dome_mesh((x + math.cos(ang) * off, y - 0.02, z + math.sin(ang) * off),
                                         (0.74 * r, 0.22 + 0.05 * j, 0.58 * r), yaw=ang + 0.4, slices=14))

    for i, (x, y, z, h, r) in enumerate(sap_specs):
        if progress is not None:
            progress(0.27 + 0.09 * (i + 1) / len(sap_specs), f"点缀雪洲云杉 {i + 1}/{len(sap_specs)}")
        sap_tiers = max(7, min(11, int(round(h * 4.0))))
        sap_bmin = 5 if h > 1.8 else 4
        sap_bmax = 8 if h > 1.8 else 6
        sap_needle = min(0.155, max(0.095, 0.062 * h))
        sap_spacing = min(0.060, max(0.042, 0.026 * h))
        sap_sub = (0.26, 0.50, 0.74, 0.90) if h > 1.8 else (0.30, 0.58, 0.84)
        _conifer(foliage, (x, y, z), h, r, rng,
                 tiers=sap_tiers, branches_min=sap_bmin, branches_max=sap_bmax,
                 needle_len=sap_needle, needle_width=0.022,
                 spacing=sap_spacing, cluster=2, sub_positions=sap_sub, sub_prob=0.68, sub_cluster=2,
                 palette=PALETTE_PINE, frost_prob=0.58, taper=0.78, irregular=0.36, phase_seed=71.0 + i * 1.9,
                 add_core=False, add_trunk=True, trunk_radius=max(0.030, 0.024 * h),
                 needle_scale_top=0.80, needle_scale_base=1.05, sub_spacing_factor=0.90,
                 r0_scale=0.8,
                 snow_prob=0.82, snow_tip_prob=0.66, snow_clump_size=0.050, snow_stretch=2.30)
        snow_extra.append(_dome_mesh((x + 0.12 * r, y + 0.01, z - 0.08 * r),
                                     (0.72 * r, 0.15, 0.58 * r), yaw=i * 0.9, slices=10))

    for i, (x, y, z, h, r) in enumerate(far_specs):
        if progress is not None:
            progress(0.36 + 0.61 * (i + 1) / len(far_specs), f"塑造远景针叶林 {i + 1}/{len(far_specs)}")
        _conifer(foliage, (x, y, z), h, r, rng,
                 tiers=16, branches_min=8, branches_max=11, needle_len=0.228, needle_width=0.030,
                 spacing=0.088, cluster=3, sub_positions=(0.22, 0.42, 0.62, 0.82), sub_prob=0.64, sub_cluster=2,
                 palette=PALETTE_PINE, frost_prob=0.60, taper=0.80, irregular=0.34, phase_seed=21.0 + i * 1.7,
                 add_core=False, add_trunk=True, trunk_radius=max(0.05, 0.024 * h),
                 needle_scale_top=0.78, needle_scale_base=1.10,
                 sub_spacing_factor=0.94, core_cols=16, core_rows=8, r0_scale=0.8,
                 snow_prob=0.86, snow_tip_prob=0.74, snow_clump_size=0.060, snow_stretch=2.55)

    return len(mid_specs), len(sap_specs), len(far_specs)


# ---------------------------------------------------------------------------
# Billboards & particle buffers
# ---------------------------------------------------------------------------
def _repeat6(arr):
    return np.repeat(np.asarray(arr), 6, axis=0)


def _tile_corners(n):
    return np.tile(QUAD6, (n, 1))


def _build_glows(entries):
    if not entries:
        return np.zeros((0, 13), dtype=np.float32)
    E = len(entries)
    corners = _tile_corners(E)
    centers = _repeat6([e[0] for e in entries])
    colors = _repeat6([e[1] for e in entries])
    sizes = _repeat6([e[2] for e in entries])
    phases = _repeat6([e[3] for e in entries])
    kinds = _repeat6([e[4] for e in entries])
    return np.column_stack([corners, centers, colors, sizes, phases, kinds]).astype(np.float32)


def _build_magic_buffer(rng, n=1400):
    phase = rng.random(n)
    rise = rng.uniform(0.030, 0.073, n)
    swirl = rng.uniform(0.22, 0.52, n) * rng.choice([-1.0, 1.0], n, p=[0.16, 0.84])
    rad_factor = rng.uniform(1.04, 1.30, n)
    spread = rng.uniform(0.12, 1.45, n) ** 1.25
    wide = rng.random(n) < 0.20
    spread[wide] = rng.uniform(1.2, 2.7, int(wide.sum()))
    size = rng.uniform(0.038, 0.086, n)
    big = rng.random(n) < 0.07
    size[big] = rng.uniform(0.10, 0.155, int(big.sum()))
    seed = rng.random(n)
    palette = np.array([
        [0.16, 1.00, 0.60],
        [0.65, 1.00, 0.82],
        [1.00, 0.68, 0.26],
        [0.34, 0.80, 1.00],
        [0.62, 0.42, 1.00],
        [1.00, 0.44, 0.60],
    ])
    weights = np.array([0.29, 0.08, 0.27, 0.20, 0.08, 0.08])
    col = palette[rng.choice(len(palette), n, p=weights)]

    p0 = np.column_stack([phase, rise, swirl, rad_factor])
    p1 = np.column_stack([spread, size, seed, np.zeros(n)])
    corners = _tile_corners(n)
    return np.column_stack([corners, _repeat6(p0), _repeat6(p1), _repeat6(col)]).astype(np.float32)


def _build_snowfall_buffer(rng, n=2400):
    corners = _tile_corners(n)
    base = np.column_stack([
        rng.uniform(0.0, 56.0, n),
        rng.uniform(0.0, 18.0, n),
        rng.uniform(0.0, 52.0, n),
        rng.uniform(0.32, 0.78, n),
    ])
    sizes = rng.uniform(0.014, 0.038, n)
    big = rng.random(n) < 0.12
    sizes = np.where(big, rng.uniform(0.050, 0.082, n), sizes)
    misc = np.column_stack([
        rng.uniform(0.55, 1.45, n),
        rng.uniform(0.25, 0.95, n),
        rng.random(n),
        sizes,
    ])
    return np.column_stack([corners, _repeat6(base), _repeat6(misc)]).astype(np.float32)


FIREWORK_SPECS = [
    dict(center=(-11.0, 12.8, -23.0), colA=(1.0, 0.68, 0.26), colB=(1.0, 0.32, 0.42),
         offset=0.0, period=9.6, life=2.9, speed=5.9, count=150),
    dict(center=(10.2, 13.4, -25.0), colA=(0.32, 0.72, 1.0), colB=(0.74, 0.35, 1.0),
         offset=3.2, period=10.6, life=2.9, speed=6.2, count=150),
    dict(center=(17.0, 15.6, -42.0), colA=(1.0, 0.52, 0.26), colB=(1.0, 0.88, 0.58),
         offset=6.4, period=12.2, life=3.0, speed=6.8, count=140),
    dict(center=(-18.5, 14.6, -44.0), colA=(0.32, 1.0, 0.64), colB=(0.30, 0.66, 1.0),
         offset=1.8, period=11.8, life=3.0, speed=7.0, count=140),
    dict(center=(2.6, 16.2, -35.0), colA=(1.0, 0.80, 0.50), colB=(1.0, 0.36, 0.52),
         offset=8.2, period=13.6, life=3.0, speed=6.4, count=150),
    dict(center=(-6.2, 15.0, -37.0), colA=(0.55, 0.55, 1.0), colB=(0.42, 0.95, 1.0),
         offset=10.6, period=14.2, life=3.0, speed=6.1, count=140),
    dict(center=(21.0, 12.4, -31.0), colA=(1.0, 0.60, 0.28), colB=(1.0, 0.84, 0.48),
         offset=4.8, period=12.6, life=2.7, speed=5.4, count=130),
    dict(center=(-22.0, 13.0, -33.0), colA=(0.45, 0.85, 1.0), colB=(1.0, 0.62, 0.78),
         offset=7.3, period=15.0, life=2.8, speed=5.2, count=130),
]


def _build_fireworks_buffer(rng):
    chunks = []
    for spec in FIREWORK_SPECS:
        count = spec["count"]
        i = np.arange(count, dtype=np.float64) + 0.5
        phi = np.arccos(1.0 - 2.0 * i / count)
        theta = math.pi * (1.0 + math.sqrt(5.0)) * i
        dirs = np.column_stack([np.cos(theta) * np.sin(phi), np.cos(phi), np.sin(theta) * np.sin(phi)])
        dirs = normalize_rows(dirs + rng.normal(0.0, 0.035, dirs.shape))
        # A small inner pistil of slower sparks for depth.
        inner = rng.random(count) < 0.16
        speed_mul = 0.62 + 0.40 * rng.random(count)
        speed_mul[inner] *= 0.55
        speeds = spec["speed"] * speed_mul
        seeds = rng.random(count)
        d4 = np.column_stack([dirs, speeds])
        timing = np.tile(np.array([spec["offset"], spec["period"], spec["life"]]), (count, 1))
        center = np.tile(np.array(spec["center"]), (count, 1))
        colA = np.tile(np.array(spec["colA"]), (count, 1))
        colB = np.tile(np.array(spec["colB"]), (count, 1))
        corners = _tile_corners(count)
        chunks.append(np.column_stack([
            corners, _repeat6(center), _repeat6(colA), _repeat6(colB),
            _repeat6(timing), _repeat6(d4), _repeat6(seeds),
        ]))
    return np.vstack(chunks).astype(np.float32)


LASER_SPECS = [
    # (origin, colour, az0, azAmp, el0, elAmp, speed, phase, length, width, intensity)
    ((-4.6, 0.9, -10.5), (0.14, 0.72, 1.00), 28.0, 14.0, 60.0, 8.0, 0.42, 0.0, 36.0, 0.16, 0.95),
    ((4.3, 0.9, -11.5), (0.72, 0.32, 1.00), -27.0, 15.0, 63.0, 7.0, 0.38, 1.7, 36.0, 0.15, 0.95),
    ((-8.8, 1.1, -14.0), (1.00, 0.62, 0.20), 47.0, 12.0, 53.0, 9.0, 0.47, 2.4, 38.0, 0.14, 0.90),
    ((8.3, 1.0, -15.0), (0.20, 1.00, 0.62), -45.0, 14.0, 55.0, 8.0, 0.44, 3.1, 38.0, 0.14, 0.90),
    ((-1.8, 6.8, -5.2), (0.14, 0.78, 1.00), 18.0, 22.0, 67.0, 8.0, 0.52, 4.0, 32.0, 0.12, 0.95),
    ((1.8, 6.8, -5.2), (1.00, 0.36, 0.52), -18.0, 22.0, 67.0, 8.0, 0.48, 5.1, 32.0, 0.12, 0.95),
    ((-14.0, 2.0, -20.0), (0.14, 0.72, 1.00), 58.0, 16.0, 46.0, 10.0, 0.36, 2.0, 44.0, 0.15, 0.85),
    ((14.0, 2.0, -20.0), (1.00, 0.36, 0.52), -58.0, 16.0, 46.0, 10.0, 0.36, 3.7, 44.0, 0.15, 0.85),
    ((-6.2, 1.0, -9.0), (0.42, 0.68, 1.00), 22.0, 20.0, 76.0, 6.0, 0.60, 1.2, 28.0, 0.11, 0.85),
    ((6.2, 1.0, -9.0), (1.00, 0.64, 0.22), -22.0, 20.0, 76.0, 6.0, 0.56, 4.6, 28.0, 0.11, 0.85),
    ((0.0, 1.2, -17.5), (0.72, 0.32, 1.00), 0.0, 76.0, 32.0, 18.0, 0.30, 0.9, 44.0, 0.14, 0.80),
    ((0.0, 8.3, -6.5), (1.00, 0.64, 0.22), 0.0, 68.0, 38.0, 10.0, 0.30, 1.5, 32.0, 0.11, 0.70),
]


def _build_lasers_buffer():
    chunks = []
    for (origin, color, az0, azAmp, el0, elAmp, speed, phase, length, width, intensity) in LASER_SPECS:
        corners = _tile_corners(1)
        n = 6
        mot = np.tile(np.radians([az0, azAmp, el0, elAmp]), (n, 1))
        tim = np.tile(np.array([speed, phase, length, width]), (n, 1))
        chunks.append(np.column_stack([
            corners,
            np.tile(np.array(origin), (n, 1)),
            np.tile(np.array(color), (n, 1)),
            mot, tim, np.full((n, 1), intensity),
        ]))
    return np.vstack(chunks).astype(np.float32)


# ---------------------------------------------------------------------------
# Reeds, ice fractures and snow floes (high-detail foreground / midground)
# ---------------------------------------------------------------------------
def _norm3(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _add_reeds(acc, rng):
    """Frozen golden reeds poking through the snow around the islets."""
    clusters = []
    for ang in (0.20, 0.95, 1.65, 2.55, 3.25, 3.95, 4.75, 5.45, 5.95):
        rr = rng.uniform(3.55, 3.92)
        x, z = math.cos(ang) * rr, math.sin(ang) * rr
        ax, az = rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6)
        clusters.append((x, float(island_height(x, z)) - 0.045, z, 0.0, 0.0, 8 + int(rng.integers(0, 4)), 1.0))
    for bank, angles in zip(SNOWBANKS, [[0.25, 1.45, 2.72, 3.95, 5.15], [0.65, 1.90, 3.20, 4.55, 5.70]]):
        for a in angles:
            lx, lz = bank["rx"] * 0.88 * math.cos(a), bank["rz"] * 0.88 * math.sin(a)
            x, z = _bank_world(bank, lx, lz)
            clusters.append((x, float(bank_height(bank, x, z)) - 0.03, z,
                             bank["cx"], bank["cz"], 6 + int(rng.integers(0, 4)), 0.90))

    c_base = np.array([0.045, 0.032, 0.016])
    c_mid = np.array([0.25, 0.175, 0.075])
    c_tip = np.array([0.50, 0.375, 0.155])
    cat_col = np.array([0.16, 0.085, 0.040])
    for (cx, cy, cz, mx, mz, nb, hscale) in clusters:
        out = _norm3([cx - mx, 0.0, cz - mz]) if (mx or mz or abs(cx) + abs(cz) > 0) else np.array([0.0, 0.0, 1.0])
        for _ in range(nb):
            ox, oz = rng.normal(0.0, 0.15), rng.normal(0.0, 0.15)
            base = np.array([cx + ox, cy - 0.05, cz + oz])
            a = rng.uniform(0.0, TWO_PI)
            rnd_h = np.array([math.cos(a), 0.0, math.sin(a)])
            d = _norm3(rnd_h + 0.38 * out)
            side = np.array([-d[2], 0.0, d[0]])
            length = rng.uniform(0.55, 1.28) * hscale
            lean = rng.uniform(0.16, 0.55)
            droop = rng.uniform(0.10, 0.30)
            seg = 4
            tt = np.linspace(0.0, 1.0, seg + 1)
            C = base[None, :] + d[None, :] * (length * lean * tt ** 1.35)[:, None]
            C[:, 1] += length * (0.96 * tt + 0.10 * tt * tt - droop * 1.8 * tt * tt * 0.5)
            T = normalize_rows(np.gradient(C, axis=0))
            W = 0.021 * (1.0 - 0.86 * tt) + 0.0025
            Nrm = normalize_rows(np.cross(side[None, :] + 0.0 * C, T))
            Nrm = normalize_rows(Nrm + np.array([0.0, 0.45, 0.0])[None, :])
            Lft = C - side[None, :] * (W * 0.5)[:, None]
            Rgt = C + side[None, :] * (W * 0.5)[:, None]

            frosty = rng.random() < 0.62
            amt = rng.uniform(0.45, 0.86) if frosty else 0.0
            cols = []
            for tv in tt:
                if tv < 0.55:
                    c = c_base + (c_mid - c_base) * (tv / 0.55)
                else:
                    c = c_mid + (c_tip - c_mid) * ((tv - 0.55) / 0.45)
                c = c * rng.uniform(0.86, 1.06)
                fv = amt * (tv ** 1.6)
                c = c * (1.0 - 0.78 * fv) + FROST_COLOR * (0.78 * fv)
                cols.append((c, fv))
            P_out, N_out, C_out, F_out = [], [], [], []
            for i in range(seg):
                aP, bP = Lft[i], Rgt[i]
                aP2, bP2 = Lft[i + 1], Rgt[i + 1]
                n0, n1 = Nrm[i], Nrm[i + 1]
                c0, f0 = cols[i]
                c1, f1 = cols[i + 1]
                for (p, n, c, f) in ((aP, n0, c0, f0), (aP2, n1, c1, f1), (bP2, n1, c1, f1),
                                     (aP, n0, c0, f0), (bP2, n1, c1, f1), (bP, n0, c0, f0)):
                    P_out.append(p); N_out.append(n); C_out.append(c); F_out.append(f)
            acc.add(np.asarray(P_out), np.asarray(N_out), np.asarray(C_out), np.asarray(F_out))

            if rng.random() < 0.26:
                # fluffy cattail near the top of the stem
                t_c = 0.77
                idx = int(t_c * seg)
                fr = t_c * seg - idx
                cpos = C[idx] * (1.0 - fr) + C[idx + 1] * fr
                tdir = T[idx]
                nrm_c = _norm3(np.cross(side, tdir))
                sp, sn = _sphere_tris(7, 5)
                sc = np.array([0.030, 0.105, 0.030])
                lp = sp * sc[None, :]
                ln = normalize_rows(sn / sc[None, :])
                nsc = np.array([0.86, 1.0, 0.86])
                lp = lp * nsc[None, :]
                ln = normalize_rows(ln / nsc[None, :])
                pw = cpos[None, :] + lp[:, 0:1] * side[None, :] + lp[:, 1:2] * tdir[None, :] + lp[:, 2:3] * nrm_c[None, :]
                nw = ln[:, 0:1] * side[None, :] + ln[:, 1:2] * tdir[None, :] + ln[:, 2:3] * nrm_c[None, :]
                cw = np.broadcast_to(cat_col[None, :] * rng.uniform(0.85, 1.12), (len(pw), 3))
                acc.add(pw, normalize_rows(nw), cw, np.full(len(pw), 0.22))


def _ice_shard_local(rng, height, radius, sides=6):
    """Irregular faceted ice crystal (flat-shaded), base near y=0, tip near height."""
    angles = np.linspace(0.0, TWO_PI, sides, endpoint=False) + rng.uniform(0.0, TWO_PI)
    rj = rng.uniform(0.82, 1.16, sides)
    rings = [(-0.16, 0.86), (height * 0.40, 1.0), (height * 0.80, 0.60), (height, 0.035)]
    R = np.empty((len(rings), sides, 3))
    for i, (y, rf) in enumerate(rings):
        rr = radius * rj * rf
        ang = angles + i * 0.12
        R[i, :, 0] = rr * np.cos(ang) + rng.normal(0.0, radius * 0.04, sides)
        R[i, :, 1] = y
        R[i, :, 2] = rr * np.sin(ang) + rng.normal(0.0, radius * 0.04, sides)
    P_list, N_list = [], []
    for i in range(len(rings) - 1):
        for j in range(sides):
            jp = (j + 1) % sides
            a, b, c, d = R[i, j], R[i + 1, j], R[i + 1, jp], R[i, jp]
            for tri in ((a, b, c), (a, c, d)):
                v0, v1, v2 = tri
                n = np.cross(v1 - v0, v2 - v0)
                ln = np.linalg.norm(n)
                if ln < 1e-11:
                    continue
                n = n / ln
                mid = (v0 + v1 + v2) / 3.0
                outward = np.array([mid[0], mid[1] - height * 0.45, mid[2]])
                if np.dot(n, outward) < 0.0:
                    n = -n
                P_list += [v0, v1, v2]
                N_list += [n, n, n]
    return np.asarray(P_list, dtype=np.float64), np.asarray(N_list, dtype=np.float64)


def _tilt_pts(P, yaw, tilt_x, tilt_z):
    P = _rot_y_pts(P, yaw)
    cx, sx = math.cos(tilt_x), math.sin(tilt_x)
    P = np.stack([P[:, 0], P[:, 1] * cx - P[:, 2] * sx, P[:, 1] * sx + P[:, 2] * cx], axis=-1)
    cz, sz = math.cos(tilt_z), math.sin(tilt_z)
    return np.stack([P[:, 0] * cz - P[:, 1] * sz, P[:, 0] * sz + P[:, 1] * cz, P[:, 2]], axis=-1)


def _build_ice_solids(rng):
    """Pressure ridges and crystal shards frozen into the lake."""
    clusters = [
        # cx, cz, axis angle, ridge length, scale, number of big slabs
        (-6.6, 10.8, 0.35, 1.45, 1.15, 6),
        (7.4, 12.6, -0.50, 1.35, 1.05, 5),
        (4.55, 3.75, 0.30, 1.00, 0.86, 4),
        (-5.25, 0.75, -0.35, 1.05, 0.90, 4),
        (6.25, 4.55, 0.62, 0.95, 0.84, 4),
        (-10.3, 6.9, 0.15, 1.15, 0.96, 4),
        (2.3, 14.6, -0.22, 0.98, 0.86, 4),
        (-9.0, -6.2, 0.55, 1.22, 0.92, 4),
        (10.8, -5.0, -0.40, 1.18, 0.92, 4),
    ]
    ice_a = np.array([0.52, 0.75, 0.95])
    ice_b = np.array([0.86, 0.94, 1.00])
    chunks = []

    def emit(P, N, pos, tint, rough):
        Pw = _tilt_pts(P, 0.0, 0.0, 0.0) + pos
        n = len(Pw)
        chunks.append(np.column_stack([Pw, N, np.broadcast_to(tint[None, :], (n, 3)), np.full(n, rough)]))

    for (cx, cz, ang, length, scale, nslabs) in clusters:
        ux, uz = math.cos(ang), math.sin(ang)
        vx, vz = -math.sin(ang), math.cos(ang)
        for k in range(nslabs):
            u = (k - (nslabs - 1) * 0.5) * (length / nslabs) * 1.06 + rng.normal(0.0, 0.07)
            v = rng.normal(0.0, 0.13)
            edge = 0.72 + 0.42 * math.cos((k - (nslabs - 1) * 0.5) / max(nslabs, 1) * math.pi)
            height = rng.uniform(0.38, 0.64) * scale * edge
            radius = rng.uniform(0.112, 0.165) * (0.82 + 0.35 * scale)
            P, N = _ice_shard_local(rng, height, radius, sides=int(rng.integers(5, 8)))
            # flatten into an up-ended plate
            sc = np.array([1.72, 1.0, 0.52])
            P = P * sc[None, :]
            N = normalize_rows(N / sc[None, :])
            yaw = rng.normal(0.0, 0.38)
            tx = rng.choice([-1.0, 1.0]) * rng.uniform(0.38, 0.98)
            tz = rng.normal(0.0, 0.28)
            P = _tilt_pts(P, yaw, tx, tz)
            N = _tilt_pts(N, yaw, tx, tz)
            pos = np.array([cx + ux * u + vx * v, -0.025, cz + uz * u + vz * v])
            tint = ice_a + (ice_b - ice_a) * rng.uniform(0.25, 0.8)
            tint = tint * rng.uniform(0.88, 1.04)
            emit(P, N, pos, tint, rng.uniform(0.10, 0.30))

        for j in range(int(rng.integers(14, 21))):
            along = rng.uniform(-0.85, 0.85) * length * 1.18
            perp = rng.normal(0.0, 0.34 + 0.10 * length)
            hgt = (rng.uniform(0.10, 0.36) ** 1.15) * scale * 1.35
            rad = rng.uniform(0.028, 0.062) * (0.82 + 0.28 * hgt / max(scale, 0.1))
            P, N = _ice_shard_local(rng, hgt, rad, sides=int(rng.integers(5, 8)))
            yaw = rng.uniform(0.0, TWO_PI)
            tx = rng.normal(0.0, 0.42)
            tz = rng.normal(0.0, 0.42)
            P = _tilt_pts(P, yaw, tx, tz)
            N = _tilt_pts(N, yaw, tx, tz)
            pos = np.array([cx + ux * along + vx * perp, -0.02, cz + uz * along + vz * perp])
            tint = ice_a + (ice_b - ice_a) * rng.uniform(0.25, 0.95)
            tint = tint * rng.uniform(0.86, 1.05)
            emit(P, N, pos, tint, rng.uniform(0.08, 0.36))
    return np.vstack(chunks).astype(np.float32)


def _snow_patch_mesh(cx, cz, rx, rz, rot, height, seed, rings=12, seg=56):
    u = np.linspace(0.0, 1.0, rings + 1)[:, None]
    th = np.linspace(0.0, TWO_PI, seg, endpoint=False)[None, :]
    wob = (1.0 + 0.20 * np.sin(3.0 * th + seed) + 0.11 * np.sin(5.0 * th + seed * 2.1)
           + 0.06 * np.sin(8.0 * th - seed * 0.7))
    lx = rx * u * wob * np.cos(th)
    lz = rz * u * wob * np.sin(th)
    c, s = math.cos(rot), math.sin(rot)
    wx = cx + lx * c - lz * s
    wz = cz + lx * s + lz * c
    prof = np.cos(u * math.pi * 0.5) ** 0.58
    inner = (1.0 - u) ** 1.2
    h = 0.006 + height * prof * (0.84 + 0.16 * np.sin(wx * 1.7 + seed) * np.cos(wz * 1.3 - seed))
    h = h + inner * (0.016 * np.sin(wx * 5.1 + seed) + 0.012 * np.cos(wz * 6.3 - seed * 1.5)
                     + 0.009 * np.sin((wx + wz) * 9.0 + seed))
    P = np.stack([wx + 0.0 * th, h + 0.0 * th, wz + 0.0 * th], axis=-1)
    N = _grid_normals(P, ref=np.array([0.0, 1.0, 0.0]))
    Pt, Nt = _grid_quads_tris(P, N, wrap_cols=True)
    return np.column_stack([Pt, Nt]).astype(np.float32)


def _build_snow_patches(rng):
    patches = [
        (-4.55, 3.05, 1.55, 0.74, 0.30, 0.080, 1.3),
        (5.45, 2.25, 1.30, 0.66, -0.42, 0.072, 2.7),
        (-7.55, -0.25, 1.85, 0.88, -0.26, 0.088, 3.9),
        (8.65, 5.45, 1.65, 0.80, 0.50, 0.080, 5.2),
        (-5.75, 8.95, 1.10, 0.55, 0.80, 0.064, 6.8),
        (9.65, 9.85, 1.45, 0.72, -0.60, 0.072, 8.1),
        (-11.75, 4.05, 1.75, 0.88, 0.20, 0.084, 9.4),
        (12.25, 2.65, 1.50, 0.84, -0.30, 0.080, 10.6),
        (-2.15, 6.85, 0.92, 0.50, 0.60, 0.060, 12.2),
        (2.85, 9.45, 0.86, 0.46, -0.20, 0.060, 13.7),
        (-15.6, 9.3, 2.1, 0.95, 0.4, 0.085, 15.1),
        (16.2, 9.9, 1.9, 0.9, -0.35, 0.08, 16.6),
    ]
    chunks = []
    for (cx, cz, rx, rz, rot, h, seed) in patches:
        # keep floes clear of the snow islets: shrink or skip if they collide heavily
        if lake_sdf(cx, cz) > -0.8:
            rx *= 0.65; rz *= 0.65
        chunks.append(_snow_patch_mesh(cx, cz, rx, rz, rot, h, seed))
    return np.vstack(chunks)


# ---------------------------------------------------------------------------
# World assembly
# ---------------------------------------------------------------------------
def build_world(seed: int = 20261225, verbose: bool = False, progress=None) -> dict:
    def tick(fraction, message):
        if progress is not None:
            progress(fraction, message)

    rng = np.random.default_rng(seed)
    foliage = FoliageAccum()

    # ---- Hero Christmas tree ------------------------------------------------
    tick(0.0, "生长主圣诞树")
    ornament_candidates = []
    _conifer(
        foliage, (0.0, TREE_BASE_Y, 0.0), TREE_HEIGHT, TREE_RADIUS, rng,
        tiers=27, branches_min=8, branches_max=16, needle_len=0.238, needle_width=0.023,
        spacing=0.046, cluster=5, sub_positions=(0.14, 0.30, 0.46, 0.62, 0.78, 0.92),
        sub_prob=0.88, sub_cluster=3,
        palette=PALETTE_MAIN, frost_prob=0.13, taper=TREE_TAPER, core_factor=0.58,
        phase_seed=1.0, ornaments=ornament_candidates, add_core=True, add_trunk=True,
        trunk_radius=0.265, needle_scale_top=0.78, needle_scale_base=1.08,
        sub_spacing_factor=0.88, core_cols=44, core_rows=18, r0_scale=1.0, irregular=0.12,
        tertiary_prob=0.55, tertiary_positions=(0.40, 0.72), tertiary_cluster=2,
        snow_prob=0.26, snow_tip_prob=0.18, snow_clump_size=0.050, snow_stretch=1.72,
    )
    ornaments = _select_ornaments(ornament_candidates, rng, max_count=145)

    # ---- Pines, saplings and reeds -----------------------------------------
    snow_extra = []
    tick(0.26, "培育湖岸雪松")
    n_mid, n_sap, n_far = _add_pines(
        foliage, rng, snow_extra,
        progress=(lambda f, msg: tick(0.27 + 0.49 * f, msg)) if progress is not None else None)
    tick(0.78, "编织冰缘芦苇")
    _add_reeds(foliage, rng)
    foliage_arr = foliage.array()
    if verbose:
        print(f"[geometry] foliage verts={len(foliage_arr):,}  ornaments={len(ornaments)}  "
              f"pines mid={n_mid} sap={n_sap} far={n_far}  candidates={len(ornament_candidates)}")

    # ---- Lights & glows ------------------------------------------------------
    bulbs, fairy_glows = _make_fairy_lights(rng)
    glows = list(fairy_glows)
    glows.append((STAR_POS.copy(), np.array([1.0, 0.78, 0.42]) * 1.0, 1.75, 0.0, 1.0))
    glows.append((STAR_POS.copy(), np.array([1.0, 0.90, 0.72]) * 0.95, 0.62, 0.0, 2.0))
    laser_glows = []
    for i, spec in enumerate(LASER_SPECS):
        if i in (0, 1, 2, 3, 6, 7, 8, 9):
            origin, color = spec[0], spec[1]
            laser_glows.append((np.array(origin), np.array(color) * 1.1, 0.5, 0.21 * i, 2.0))
    # distant lanterns / fairy lights on the far shore
    extra_specs = [
        (-12.5, -22.0, 1.0, 0.62, 0.28, 0.55), (-15.5, -25.0, 1.0, 0.72, 0.36, 0.45),
        (-9.5, -30.0, 1.0, 0.58, 0.26, 0.65), (12.0, -24.0, 1.0, 0.65, 0.30, 0.60),
        (15.5, -28.0, 1.0, 0.75, 0.40, 0.50), (9.0, -34.0, 1.0, 0.60, 0.28, 0.70),
        (-20.0, -18.0, 0.4, 0.80, 1.00, 0.55), (21.0, -16.0, 1.0, 0.66, 0.30, 0.50),
        (-6.0, -27.0, 1.0, 0.70, 0.35, 0.45), (6.5, -28.0, 1.0, 0.62, 0.30, 0.50),
    ]
    for k, (x, z, cr, cg, cb, size) in enumerate(extra_specs):
        y = float(terrain_height(x, z)) + 1.25 + 0.35 * math.sin(k * 2.4)
        glows.append((np.array([x, y, z]), np.array([cr, cg, cb]) * 1.5, size, 0.137 * k, 0.0))

    tick(0.80, "雕刻雪原风纹")
    terrain_pos, terrain_idx = _build_terrain()
    tick(0.83, "擦拭彩球与礼物")
    ornaments_buf = _build_ornaments_buffer(ornaments, rng)
    bulbs_buf = _build_bulbs_buffer(bulbs)
    glows_buf = _build_glows(glows)
    laser_glows_buf = _build_glows(laser_glows)
    ribbons_buf = _build_ribbon_buffer()
    star_buf = _build_star_buffer()
    gifts_buf = _build_gifts_buffer()
    tick(0.845, "唤醒雪地上的橘猫与狸花猫")
    cat_bufs = _build_cats_buffers()
    tick(0.86, "堆叠雪岸与雪帽岩石")
    snow_near_buf = _build_snow_near(rng)
    snow_patches_buf = np.vstack(snow_extra + [_build_snow_patches(rng)]).astype(np.float32)
    tick(0.89, "冻结冰湖压力脊")
    ice_solids_buf = _build_ice_solids(rng)
    tick(0.92, "隆起远方雪山")
    mountains_buf = _build_mountains()
    tick(0.95, "播撒星光与飘雪")
    magic_buf = _build_magic_buffer(rng)
    snowfall_buf = _build_snowfall_buffer(rng)
    fireworks_buf = _build_fireworks_buffer(rng)
    lasers_buf = _build_lasers_buffer()
    tick(0.98, "场景几何完成")
    world = {
        "foliage": foliage_arr,
        "ornaments": ornaments_buf,
        "bulbs": bulbs_buf,
        "glows": glows_buf,
        "laser_glows": laser_glows_buf,
        "ribbons": ribbons_buf,
        "star": star_buf,
        "gifts": gifts_buf,
        "cat_orange": cat_bufs["cat_orange"],
        "cat_tabby": cat_bufs["cat_tabby"],
        "cat_toy": cat_bufs["cat_toy"],
        "snow_near": snow_near_buf,
        "snow_patches": snow_patches_buf,
        "ice_solids": ice_solids_buf,
        "mountains": mountains_buf,
        "terrain_pos": terrain_pos,
        "terrain_idx": terrain_idx,
        "magic": magic_buf,
        "snowfall": snowfall_buf,
        "fireworks": fireworks_buf,
        "lasers": lasers_buf,
    }
    if verbose:
        for k, v in world.items():
            if isinstance(v, np.ndarray):
                print(f"[geometry] {k:12s} {str(v.shape):16s} {v.nbytes / 1e6:6.2f} MB")
    return world
