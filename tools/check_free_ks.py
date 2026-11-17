"""Check the free energies of a KS run against the reference, from a checkpoint.

    python tools/check_free_ks.py <output_dir>

Works on a run that is still going: it reads `<output_dir>/checkpoints/params.npz` and
`<output_dir>/config_used.yaml`, so it can be used to see whether a long job is on course.

The gauge G -> lambda G, M -> M / lambda is fixed only once M is multiplied in, so the slopes are
compared after multiplying by the mobility of the checkpoint:

    M phi0'' = -A,   A = 100/16^2        (phi0 concave: KS has a positive u_xx coefficient)
    M phi1'' = +B,   B = 100/16^4        (phi1 convex)

A converged run gives ratios close to 1 that do not drift with q.
"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from GIMLET_common.config import load_config   # noqa: E402
from GIMLET_torch.core import icnn_batch       # noqa: E402

torch.set_default_dtype(torch.float64)

A = 100.0 / 16.0 ** 2
B = 100.0 / 16.0 ** 4

out = sys.argv[1] if len(sys.argv) > 1 else "paper_ks"
cfg = load_config(os.path.join(out, "config_used.yaml"), ["output_dir=" + out])
d = np.load(os.path.join(out, "checkpoints", "params.npz"))
P = {k: torch.tensor(d[k]) for k in d.files}
n_free = int(cfg.model.free.layers)
convex = bool(cfg.model.free.convex)
m = float(d["mobility"])
M = float(np.log1p(np.exp(-abs(m))) + max(m, 0.0))          # softplus

print("output   : %s" % out)
print("convex   : %s   (the paper's KS needs False)" % convex)
print("mobility : raw %+.6e  ->  M = %.6f" % (m, M))
print()


def dphi(j, q, lo, hi):
    z = torch.as_tensor(np.asarray(q, dtype=float)).reshape(-1, 1).requires_grad_(True)
    phi = icnn_batch(P, z, n_free, torch.tensor([lo]), torch.tensor([hi]),
                     pre="free%d" % j, convex=convex)
    g, = torch.autograd.grad(phi.sum(), z)
    return g[:, 0].detach().numpy()


for j, (rng, ref, label) in enumerate(((cfg.model.free.u_range, -A / M, "phi0' (u)  "),
                                       (cfg.model.free.ux_range, B / M, "phi1' (u_x)"))):
    lo, hi = float(rng[0][0]), float(rng[0][1])
    q = np.linspace(0.8 * lo, 0.8 * hi, 17)
    g = dphi(j, q, lo, hi) - dphi(j, [0.0], lo, hi)[0]
    slope = np.polyfit(q, g, 1)[0]
    use = np.abs(q) > 0.3 * abs(hi)
    ratio = g[use] / (ref * q[use])
    print("%s  slope %+.6e   reference %+.6e   ratio %+.4f" % (label, slope, ref, slope / ref))
    print("              per-point ratio: mean %+.4f   spread %.2f %%   (1.00 and flat when converged)"
          % (ratio.mean(), 100 * ratio.std() / max(abs(ratio.mean()), 1e-30)))
print()
print("M * phi0'' = %+.6e  (target %+.6e)" % (M * np.polyfit(
    np.linspace(-2.4, 2.4, 17),
    dphi(0, np.linspace(-2.4, 2.4, 17), float(cfg.model.free.u_range[0][0]),
         float(cfg.model.free.u_range[0][1])), 1)[0], -A))
