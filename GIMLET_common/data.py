"""Observation data: reading, noise, train/test split (NumPy only, shared by all backends).

All randomness goes through ``numpy.random.Generator`` seeded from the config, so that the
JAX / PyTorch / TensorFlow implementations see *identical* data sets.
"""
from __future__ import annotations

import numpy as np
from scipy.io import loadmat

# Contents of the .mat files (the same convention for all four cases; every array is (N, 1))
#   burgers1d / ks : x, t, u
#   ns2d           : x, y, u, v, p (, nu)
FIELDS = {"burgers1d": (("x", "t"), ("u",)), "ns2d": (("x", "y"), ("u", "v")),
          "ks": (("x", "t"), ("u",))}

# Lookup table so that an old, pre-unification file produces instructions instead of a long KeyError
_OLD_FORMATS = {
    "usol": "KS grid format (x, t, usol)",
    "xx": "old Burgers keys (xx, tt, uu)",
}
GRAD_KEYS = {"burgers1d": ("ux_minmax",), "ns2d": ("ux_minmax", "uy_minmax", "vx_minmax", "vy_minmax"),
             "ks": ()}


def _estimate_grad_range_grid(coords, fields):
    """Min/max of velocity gradients from data lying on a tensor-product grid (ns2d)."""
    x, y = coords[:, 0], coords[:, 1]
    xu, yu = np.unique(x), np.unique(y)
    if xu.size * yu.size != x.size:
        raise ValueError("grad_range: 'auto' needs *_minmax keys in the .mat file or data on a grid; "
                         "set model.dissipation.grad_range explicitly")
    order = np.lexsort((x, y))                # y-major, x-minor
    out = []
    for f in fields.T:
        F = f[order].reshape(yu.size, xu.size)
        Fy, Fx = np.gradient(F, yu, xu)
        out += [[Fx.min(), Fx.max()], [Fy.min(), Fy.max()]]
    return np.array(out)                       # rows: ux, uy, vx, vy


def read_data(cfg, rng: np.random.Generator):
    prob = cfg.problem
    mat = loadmat(cfg.data.file)
    ckeys, fkeys = FIELDS[prob]
    for old, what in _OLD_FORMATS.items():
        if old in mat:
            raise ValueError(
                f"{cfg.data.file} is in the pre-unification format ({what}).\n"
                "  python3 tools/unify_data_mat.py <data_root>\n"
                "to rewrite it as x, t, u (or x, y, u, v, p in 2D). The values do not change.")
    missing = [k for k in ckeys + fkeys if k not in mat]
    if missing:
        raise ValueError(f"{cfg.data.file} has no {missing} (contents: "
                         f"{sorted(k for k in mat if not k.startswith('__'))}）")
    coords = np.hstack([mat[k] for k in ckeys]).astype(np.float64)
    clean = np.hstack([mat[k] for k in fkeys]).astype(np.float64)

    # ks: restrict observations to a time window (t0 <= t <= t1 in the original readData)
    tw = cfg.data.t_window
    if tw is not None:
        eps = 1e-3
        keep = (coords[:, 1] >= tw[0] - eps) & (coords[:, 1] <= tw[1] + eps)
        if not keep.any():
            raise ValueError(f"no observation falls inside data.t_window={list(tw)}")
        coords, clean = coords[keep], clean[keep]

    bx = cfg.data.box
    if bx is not None:
        b = np.array([list(r) for r in bx], dtype=np.float64)
        keep = np.ones(coords.shape[0], dtype=bool)
        for d in range(b.shape[0]):
            keep &= (coords[:, d] >= b[d, 0]) & (coords[:, d] <= b[d, 1])
        if not keep.any():
            raise ValueError(f"no observation falls inside data.box={bx}")
        coords, clean = coords[keep], clean[keep]

    # noise (relative to the std of each field), added before sub-sampling as in the original code
    noisy = clean + cfg.data.noise * clean.std(axis=0, keepdims=True) * rng.standard_normal(clean.shape)

    # gradient ranges for the scaling of the dissipation network
    gr = cfg.model.dissipation.grad_range
    if prob == "ks":
        grad_minmax = np.array([[-1.0, 1.0]])          # unused (ks uses the free-energy input ranges)
    elif isinstance(gr, str) and gr == "auto":
        if all(k in mat for k in GRAD_KEYS[prob]):
            grad_minmax = np.vstack([mat[k] for k in GRAD_KEYS[prob]]).astype(np.float64)
        elif prob == "ns2d":
            grad_minmax = _estimate_grad_range_grid(coords, clean)
        else:
            raise ValueError("grad_range: auto not available for this data; set it in the YAML")
    else:
        grad_minmax = np.array(list(gr), dtype=np.float64).reshape(-1, 2)

    # sampling weights
    N = coords.shape[0]
    if cfg.data.weighting == "y_linear":
        w = 1.0 + 4.0 * (1.0 - coords[:, 1])
        p = w / w.sum()
    else:
        p = None

    split = cfg.data.split_ratio
    n_all = int(cfg.data.n_data / split)
    idx = rng.choice(N, size=n_all, replace=False, p=p)
    perm = rng.permutation(n_all)
    n_train = int(n_all * split)
    i_tr, i_te = idx[perm[:n_train]], idx[perm[n_train:]]   # O(N) split (original was O(N^2))

    train = np.hstack([coords[i_tr], noisy[i_tr]])
    test = np.hstack([coords[i_te], noisy[i_te]])
    train_clean = np.hstack([coords[i_tr], clean[i_tr]])

    # Rotated frames (per_frame): rotate the observations for each frame, coordinates and velocities alike,
    #   about the centre of the box. Original readData.py: xx = cx+(x-cx)cos q+(y-cy)sin q, uu = u cos q + v sin q
    if prob == "ns2d" and cfg.model.pinn.per_frame and cfg.residual.num_coordinate > 1:
        from .sampling import domain_box, rotate, rotation_angles
        c = domain_box(cfg).mean(axis=1)

        def to_frames(a):
            out = []
            for rot in rotation_angles(cfg):
                if rot == 0.0:
                    out.append(a)
                    continue
                XY = c + rotate(a[:, :2] - c, rot)
                UV = rotate(a[:, 2:4], rot)
                out.append(np.hstack([XY, UV]))
            return np.stack(out)

        train, test, train_clean = to_frames(train), to_frames(test), to_frames(train_clean)

    return {"train": train, "test": test, "train_clean": train_clean, "grad_minmax": grad_minmax}


def data_weight(cfg, train):
    """'auto' reproduces the JAX Burgers weighting  w_d = N_d / N_f / std(u_train)^2."""
    dw = cfg.loss.data_weight
    if isinstance(dw, str) and dw == "auto":
        sd = (train[0] if train.ndim == 3 else train)[:, -1].std()
        return cfg.data.n_data / cfg.residual.n_points / sd ** 2
    return float(dw)


def dissipation_bounds(cfg, grad_minmax):
    """Input scaling bounds (lb, ub) of the dissipation ICNN (only a linear rescaling of the input).

    * none/even            : q = grad u components, range +- max|grad|   (as in the JAX code)
    * deviatoric/objective : d1, d2 (, omega), each bounded by max|grad|
    * isotropic (ns2d)     : gamma_dot = sqrt((u_x-v_y)^2 + (u_y+v_x)^2) <= 2 sqrt(2) max|grad|
    """
    from .problem import dissipation_structure, diss_input_dim
    g = float(np.abs(grad_minmax).max())
    kind, _ = dissipation_structure(cfg)
    if cfg.model.dissipation.bounds == "explicit" and kind in ("shift", "even"):
        gm = np.asarray(grad_minmax, dtype=np.float64).reshape(-1, 2)
        n = diss_input_dim(cfg)
        if gm.shape[0] != n:
            raise ValueError(f"bounds=explicit needs a grad_range with {n} components (got {gm.shape[0]})")
        return [float(x) for x in gm[:, 0]], [float(x) for x in gm[:, 1]]
    if kind == "radial" and cfg.problem == "ns2d":
        r = 2.0 * np.sqrt(2.0) * g
        return [-r], [r]
    n = diss_input_dim(cfg)
    return [-g] * n, [g] * n
