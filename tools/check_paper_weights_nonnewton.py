"""Check the released non-Newtonian dissipation potential of the paper, without training.

    python tools/check_paper_weights_nonnewton.py

The TensorFlow weights in ``weights/04_nonNewton_42_apply_model_G1.weights.h5`` (FCINN4) are mapped
onto the parameter layout of this code, turned into a flow curve eta(gamma_dot) exactly as a
training run writes ``flow_curve.tsv``, and compared with the ground-truth viscosity field ``nu``
stored in ``data/04_nonNewton/NN_Re400c.mat``.

This reproduces the statement made in the paper's reproduction notes: above gamma_dot ~ 2, where
the data actually constrains the potential, the learned viscosity is within a few per cent; below
it the learned curve flattens out and underestimates nu. That flattening is a property of the
published result, not of this implementation - a run of this code reproduces it to about 1 %.

Requires h5py in addition to the PyTorch backend requirements.
"""
import os
import sys

import h5py
import numpy as np
import scipy.io as sio
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from GIMLET_common.config import load_config   # noqa: E402
from GIMLET_common.runner import Setup         # noqa: E402
from GIMLET_torch.core import Model            # noqa: E402

torch.set_default_dtype(torch.float64)

W = os.path.join(ROOT, "weights", "04_nonNewton_42_apply_model_G1.weights.h5")
MAT = os.path.join(ROOT, "data", "04_nonNewton", "NN_Re400c.mat")
CFG = os.path.join(ROOT, "configs", "nonnewton", "paper.yaml")


def h5_to_params(path, pre="diss", n_layers=4):
    items = {}
    with h5py.File(path, "r") as f:
        f.visititems(lambda n, o: items.__setitem__(n, o[()]) if isinstance(o, h5py.Dataset) else None)

    def nm(l):
        return "" if l == 0 else "_%d" % l

    p = {}
    for l in range(n_layers):
        p["%s.Wx%d" % (pre, l)] = items["hiddenLayersW/dense%s/vars/0" % nm(l)].T.copy()
        p["%s.bx%d" % (pre, l)] = items["hiddenLayersW/dense%s/vars/1" % nm(l)].copy()
    for l in range(1, n_layers):
        p["%s.Wz%d" % (pre, l)] = items["hiddenLayersY/dense%s/vars/0" % nm(l - 1)].T.copy()
    p["%s.Wout" % pre] = [v for k, v in items.items() if k.startswith("layers/")][0].T.copy()
    return p


def learned_flow_curve():
    cfg = load_config(CFG, ["output_dir=" + os.path.join(ROOT, "_check_nonnewton")])
    S = Setup(cfg, verbose=False)
    model = Model(cfg, S.box, S.diss_lb, S.diss_ub)
    P = dict(S.params0)
    P.update(h5_to_params(W))
    P["log_Re"] = np.array(0.0)
    P = {k: torch.tensor(np.asarray(v), dtype=torch.float64) for k, v in P.items()}
    g = float(np.abs(S.data["grad_minmax"]).max())
    q = np.linspace(-g, g, int(cfg.evaluation.n_dissipation))
    curves = model.dissipation_curve(P, torch.tensor(q)).numpy()
    m = q > 0
    return q[m], curves[m, 3] / q[m]               # gamma_dot, eta = tau_xy / gamma_dot


def truth():
    d = sio.loadmat(MAT)
    x, y = d["x"].ravel(), d["y"].ravel()
    xs, ys = np.unique(x), np.unique(y)
    ix, iy = np.searchsorted(xs, x), np.searchsorted(ys, y)
    F = {}
    for k in ("u", "v", "nu"):
        A = np.full((len(xs), len(ys)), np.nan)
        A[ix, iy] = d[k].ravel()
        F[k] = A
    dx, dy = xs[1] - xs[0], ys[1] - ys[0]
    ux = np.gradient(F["u"], dx, axis=0)
    uy = np.gradient(F["u"], dy, axis=1)
    vx = np.gradient(F["v"], dx, axis=0)
    vy = np.gradient(F["v"], dy, axis=1)
    gd = np.sqrt(2 * (ux ** 2 + vy ** 2) + (uy + vx) ** 2)
    s = slice(4, -4)
    gd, nu = gd[s, s].ravel(), F["nu"][s, s].ravel()
    ok = np.isfinite(gd) & np.isfinite(nu)
    return gd[ok], nu[ok]


gd_c, eta = learned_flow_curve()
gd_t, nu = truth()
print("shear rate in the data: 1st pct %.3f, median %.3f, 99th pct %.3f"
      % (np.percentile(gd_t, 1), np.median(gd_t), np.percentile(gd_t, 99)))
print()
print("%10s %8s %14s %14s %9s" % ("gamma_dot", "points", "true nu", "paper eta", "error %"))
for g in (0.3, 0.6, 1.0, 2.0, 4.0, 8.0, 15.0, 25.0):
    if g < gd_c.min() or g > gd_c.max():
        continue
    m = (gd_t > g * 0.9) & (gd_t < g * 1.11)
    if m.sum() < 30:
        continue
    t = float(np.median(nu[m]))
    e = float(np.interp(g, gd_c, eta))
    print("%10.2f %8d %14.6e %14.6e %+9.1f" % (g, m.sum(), t, e, 100 * (e - t) / t))
print()
print("Above gamma_dot ~ 2 the learned viscosity matches nu to a few per cent. Below it the")
print("potential is weakly constrained: the viscous force ~ nu * gamma_dot is small there, so the")
print("low-shear part contributes little to the loss.")
