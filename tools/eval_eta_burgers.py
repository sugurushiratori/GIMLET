"""Evaluate the effective viscosity eta(u_x) = theta'(u_x)/u_x of a learned dissipation potential (1D Burgers).

    python tools/eval_eta_burgers.py <output_dir> [umin] [umax]      # run from the repository root

Any backend may have produced the run: checkpoints/params.npz has a common format. The evaluation
uses PyTorch when it is installed and JAX otherwise, so the PyTorch-only environment of
install/README.md is enough.
"""
import os
import sys

os.environ.setdefault("JAX_ENABLE_X64", "True")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from GIMLET_common.config import load_config
from GIMLET_common.runner import Setup

out = sys.argv[1]
umin = float(sys.argv[2]) if len(sys.argv) > 2 else -150.0
umax = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0

cfg = load_config(f"{out}/config_used.yaml", ["output_dir=" + out])
S = Setup(cfg, verbose=False)                  # reads checkpoints/params.npz

q = np.linspace(umin, umax, 400)
q = q[np.abs(q) > 1e-3]                        # drop u_x = 0, which would be 0/0

try:
    import torch

    from GIMLET_torch.core import Model
    torch.set_default_dtype(torch.float64)
    m = Model(cfg, S.box, S.diss_lb, S.diss_ub)
    p = {k: torch.as_tensor(np.asarray(v), dtype=torch.float64) for k, v in S.params0.items()}
    c = m.phi_consts(p)
    tau = torch.func.vmap(lambda s: m.stress(p, s.reshape(1), c)[0])(torch.as_tensor(q))
    tau = tau.detach().cpu().numpy()
    Re = float(np.exp(float(p["log_Re"]))) if "log_Re" in p else 1.0
    backend = "torch"
except ImportError:
    import jax
    import jax.numpy as jnp

    from GIMLET_jax.core import Model
    m = Model(cfg, S.box, S.diss_lb, S.diss_ub)
    p = {k: jnp.asarray(v) for k, v in S.params0.items()}
    c = m.phi_consts(p)
    tau = np.asarray(jax.vmap(lambda s: m.stress(p, jnp.array([s]), c)[0])(jnp.asarray(q)))
    Re = float(np.exp(p["log_Re"])) if "log_Re" in p else 1.0
    backend = "jax"

eta = Re * tau / q
np.savetxt(f"{out}/eta_ux.tsv", np.stack([q, eta], 1), header="u_x\teta", delimiter="\t")
print(f"[{backend}] eta: min {eta.min():.4e}, max {eta.max():.4e}  "
      f"(true 0.01/pi = {0.01 / np.pi:.4e})")
