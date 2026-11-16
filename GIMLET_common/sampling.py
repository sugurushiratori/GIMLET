"""Collocation (residual) points and residual-based adaptive distribution (RAD) — NumPy only."""
from __future__ import annotations

import numpy as np


def domain_box(cfg):
    d = cfg.domain
    if cfg.problem in ("burgers1d", "ks"):
        return np.array([d.x, d.t], dtype=np.float64)          # [[xmin,xmax],[tmin,tmax]]
    return np.array([d.x, d.y], dtype=np.float64)


def rotation_angles(cfg):
    n = cfg.residual.num_coordinate if cfg.problem == "ns2d" else 1
    return [2.0 * np.pi * i / n for i in range(n)]


def uniform_points(box, n, rng, exclude=None):
    """Uniform points in the box. With exclude=(center, radius), rejection-sample outside that circle."""
    lo, hi = box[:, 0], box[:, 1]
    if exclude is None:
        return lo + (hi - lo) * rng.random((n, box.shape[0]))
    c, r = np.asarray(exclude[0], dtype=np.float64), float(exclude[1])
    out, guard = [], 0
    got = 0
    while got < n:
        m = int(max(16, (n - got) * 2))
        X = lo + (hi - lo) * rng.random((m, box.shape[0]))
        keep = np.sum((X[:, :c.size] - c) ** 2, axis=1) > r * r
        X = X[keep]
        out.append(X); got += X.shape[0]
        guard += 1
        if guard > 1000:
            raise RuntimeError("exclude_circle covers almost the whole domain")
    return np.vstack(out)[:n]


def exclusion(cfg):
    e = cfg.domain.get("exclude_circle", None) if hasattr(cfg.domain, "get") else None
    return None if e is None else (list(e.center), float(e.radius))


def rotate(X, rot):
    """Coordinates of the points in a frame rotated by `rot` (ns2d, as in the JAX code)."""
    c, s = np.cos(rot), np.sin(rot)
    x, y = X[:, 0:1], X[:, 1:2]
    return np.hstack([c * x + s * y, -s * x + c * y])


def frame_coords(cfg, X, rot):
    """Map physical coordinates X into the frame rot.

    With per_frame (the structure of the paper's 56_train_rotation72) the rotation is about the
    centre of the box:  x' = cx + (x-cx) cos q + (y-cy) sin q   (original Domain.py / readData.py).
    Without per_frame the rotation is about the origin; the PINN undoes it, so the result is the same.
    """
    if rot == 0.0:
        return X
    if cfg.problem == "ns2d" and cfg.model.pinn.per_frame:
        c = domain_box(cfg).mean(axis=1)
        return c + rotate(X - c, rot)
    return rotate(X, rot)


def residual_points(cfg, rng):
    """Returns array (n_frames, N, 3): columns [x', y' (or t), rot]."""
    box = domain_box(cfg)
    out = []
    for rot in rotation_angles(cfg):
        X = uniform_points(box, cfg.residual.n_points, rng, exclusion(cfg))
        X = frame_coords(cfg, X, rot)
        out.append(np.hstack([X, np.full((X.shape[0], 1), rot)]))
    return np.stack(out)


def rad_select(candidates, abs_residual, n, k1, k2, rng):
    """RAD (Wu et al. 2023): p ~ |r|^k1 / mean(|r|^k1) + k2."""
    e = np.power(abs_residual, k1)
    e = e / e.mean() + k2
    p = e / e.sum()
    idx = rng.choice(candidates.shape[0], size=n, replace=False, p=p)
    return candidates[idx]


def rad_points(cfg, rng, residual_fn):
    """residual_fn(points (N,3), frame) -> sum_k |R_k| (N,)  (backend-specific, returns NumPy).

    frame runs over 0..n_frames-1. It is needed with per_frame because each frame has its own PINN.
    """
    box = domain_box(cfg)
    r = cfg.residual
    out = []
    for j, rot in enumerate(rotation_angles(cfg)):
        X = uniform_points(box, r.n_points * r.rad.candidates_factor, rng, exclusion(cfg))
        X = frame_coords(cfg, X, rot)
        C = np.hstack([X, np.full((X.shape[0], 1), rot)])
        out.append(rad_select(C, residual_fn(C, j), r.n_points, r.rad.k1, r.rad.k2, rng))
    return np.stack(out)


def eval_grid(cfg):
    box = domain_box(cfg)
    ev = cfg.evaluation
    a = np.linspace(box[0, 0], box[0, 1], ev.nx)
    b = np.linspace(box[1, 0], box[1, 1], ev.ny)
    A, B = np.meshgrid(a, b)
    return np.hstack([A.reshape(-1, 1), B.reshape(-1, 1)])
