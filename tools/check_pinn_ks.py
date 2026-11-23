"""Check the PINN of a KS run against its data, from a checkpoint.

    python tools/check_pinn_ks.py <output_dir>

Works on a run that is still going: it reads `<output_dir>/checkpoints/params.npz` and
`<output_dir>/config_used.yaml`, so a long job can be watched in the quantity the paper quotes
rather than in the loss.

The whole stored field inside `data.t_window` is used, not the sampled observations, so this is
the error on the time slab as a whole. The paper quotes the maximum absolute error:

    3e-4   model discovery    (dataset A, t in [0.40, 0.45])
    2e-3   model application  (dataset B, t in [0.70, 0.80])

`tools/check_paper_weights_ks.py` prints the same number for the published weights (2.3023e-03).
"""
import os
import sys

import numpy as np
import scipy.io as sio
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from GIMLET_common.config import load_config   # noqa: E402
from GIMLET_torch.core import pinn_batch       # noqa: E402

torch.set_default_dtype(torch.float64)

out = sys.argv[1] if len(sys.argv) > 1 else "paper_ks_apply"
cfg = load_config(os.path.join(out, "config_used.yaml"), ["output_dir=" + out])
d = np.load(os.path.join(out, "checkpoints", "params.npz"))
P = {k: torch.tensor(d[k]) for k in d.files}

mat = os.path.join(cfg.data_root, cfg.data.name)
m = sio.loadmat(mat)
if "usol" in m:                                    # original grid format
    x, t, U = m["x"].ravel(), m["t"].ravel(), m["usol"]
else:                                              # unified x / t / u format
    xa, ta, ua = (m[k].ravel() for k in ("x", "t", "u"))
    x, t = np.unique(xa), np.unique(ta)
    U = ua.reshape(len(x), len(t))

t0, t1 = (float(v) for v in cfg.data.t_window)
msk = (t >= t0 - 1e-12) & (t <= t1 + 1e-12)
Tg, Xg = np.meshgrid(t[msk], x)
X = torch.tensor(np.stack([Xg.ravel(), Tg.ravel()], axis=1))
lb = torch.tensor([float(cfg.domain.x[0]), float(cfg.domain.t[0])])
ub = torch.tensor([float(cfg.domain.x[1]), float(cfg.domain.t[1])])
act = torch.tanh if cfg.model.pinn.activation == "tanh" else torch.nn.functional.silu

with torch.no_grad():
    u_pred = pinn_batch(P, X, int(cfg.model.pinn.layers), lb, ub, act)[:, 0].numpy()
u_ref = U[:, msk].ravel()
err = np.abs(u_pred - u_ref)

print("output      : %s" % out)
print("window      : t in [%.2f, %.2f]  (%d of %d time levels, %d points)"
      % (t0, t1, int(msk.sum()), len(t), u_ref.size))
print("max |u_PINN - u_data| = %.4e" % err.max())
print("rms |u_PINN - u_data| = %.4e" % np.sqrt((err ** 2).mean()))
print("relative L2 error     = %.4e" % (np.linalg.norm(u_pred - u_ref) / np.linalg.norm(u_ref)))
print()
E = err.reshape(len(x), -1)
per_t, rms_t = E.max(axis=0), np.sqrt((E ** 2).mean(axis=0))
print("worst time level: t = %.4f, max |err| = %.4e" % (t[msk][per_t.argmax()], per_t.max()))
print("best  time level: t = %.4f, max |err| = %.4e" % (t[msk][per_t.argmin()], per_t.min()))
print()
print("per time level. A PINN fitted to data with no initial condition is least constrained at the")
print("edges of its window, so a U shape is expected. A profile that climbs steadily with t instead")
print("is error accumulating in time, which is what an inaccurate frozen constitutive law gives.")
print("%10s %14s %14s" % ("t", "max |err|", "rms |err|"))
for i, tt in enumerate(t[msk]):
    print("%10.4f %14.4e %14.4e" % (tt, per_t[i], rms_t[i]))
