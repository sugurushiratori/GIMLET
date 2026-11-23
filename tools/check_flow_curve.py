"""Check the flow curve of a non-Newtonian run against the viscosity stored in the data.

    python tools/check_flow_curve.py <output_dir>

Reads `<output_dir>/flow_curve.tsv` (gamma_dot, tau_xy, eta) and `<output_dir>/config_used.yaml`,
and compares the learned eta with the ground-truth `nu` field of the dataset, binned by the shear
rate of that field. `tools/check_paper_weights_nonnewton.py` prints the same table for the
published weights, so the two can be read side by side.

Above gamma_dot of about 2 the learned viscosity is within a few per cent of the truth. Below it
the curve flattens and underestimates nu, which is a property of the published result as well: the
viscous force ~ nu * gamma_dot is small there, so the low-shear region barely constrains the loss.
"""
import os
import sys

import numpy as np
import scipy.io as sio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from GIMLET_common.config import load_config   # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else "paper_nonnewton"
cfg = load_config(os.path.join(out, "config_used.yaml"), ["output_dir=" + out])

C = np.loadtxt(os.path.join(out, "flow_curve.tsv"))
gd_c, eta = C[:, 0], C[:, 2]

d = sio.loadmat(os.path.join(cfg.data_root, cfg.data.name))
x, y = d["x"].ravel(), d["y"].ravel()
xs, ys = np.unique(x), np.unique(y)
ix, iy = np.searchsorted(xs, x), np.searchsorted(ys, y)
F = {}
for k in ("u", "v", "nu"):
    if k not in d:
        sys.exit(f"{cfg.data.name} has no '{k}' field: this check needs the ground-truth viscosity")
    A = np.full((len(xs), len(ys)), np.nan)
    A[ix, iy] = d[k].ravel()
    F[k] = A
dx, dy = xs[1] - xs[0], ys[1] - ys[0]
ux = np.gradient(F["u"], dx, axis=0)
uy = np.gradient(F["u"], dy, axis=1)
vx = np.gradient(F["v"], dx, axis=0)
vy = np.gradient(F["v"], dy, axis=1)
gd_t = np.sqrt(2 * (ux ** 2 + vy ** 2) + (uy + vx) ** 2)
s = slice(4, -4)
gd_t, nu = gd_t[s, s].ravel(), F["nu"][s, s].ravel()
ok = np.isfinite(gd_t) & np.isfinite(nu)
gd_t, nu = gd_t[ok], nu[ok]

print("output: %s   (%s)" % (out, cfg.data.name))
print("shear rate in the data: 1st pct %.3f, median %.3f, 99th pct %.3f"
      % (np.percentile(gd_t, 1), np.median(gd_t), np.percentile(gd_t, 99)))
print()
print("%10s %8s %14s %14s %9s" % ("gamma_dot", "points", "true nu", "learned eta", "error %"))
for g in (0.3, 0.6, 1.0, 2.0, 4.0, 8.0, 15.0, 25.0):
    if g < gd_c.min() or g > gd_c.max():
        continue
    m = (gd_t > g * 0.9) & (gd_t < g * 1.11)
    if m.sum() < 30:
        continue
    t = float(np.median(nu[m]))
    e = float(np.interp(g, gd_c, eta))
    print("%10.2f %8d %14.6e %14.6e %+9.1f" % (g, m.sum(), t, e, 100 * (e - t) / t))
