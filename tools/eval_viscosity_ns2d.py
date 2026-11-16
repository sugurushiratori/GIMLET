"""Gauge-invariant check of a learned ns2d dissipation potential.

    python tools/eval_viscosity_ns2d.py <output_dir> [<output_dir> ...]   (uses <dir>/config_used.yaml)

Only div(dPhi/d grad u) enters the momentum equation, and on divergence-free fields the potential
is determined only up to "null" parts (terms in tr D, the null Lagrangian det grad u, spin).
Comparing Phi or dPhi/dq directly is therefore gauge dependent (symmetry=none). Instead the viscous
force F = div(dPhi/d grad u) is fitted to nu * Laplacian(u) on the PINN flow field:
    nu_fit = <F, Lap u> / <Lap u, Lap u>,   residual = |F - nu_fit Lap u| / |F|
(residual ~ 0 for a Newtonian fluid).
"""
import os
import sys

os.environ["JAX_ENABLE_X64"] = "True"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp
import numpy as np

from GIMLET_common.config import load_config
from GIMLET_common.runner import Setup
from GIMLET_jax.core import Model

for d in sys.argv[1:]:
    cfg = load_config(f"{d}/config_used.yaml", ["output_dir=" + d])
    S = Setup(cfg, verbose=False)
    m = Model(cfg, S.box, S.diss_lb, S.diss_ub)
    p = {k: jnp.asarray(v) for k, v in S.params0.items()}
    c = m.phi_consts(p)
    lo, hi = S.box[:, 0], S.box[:, 1]
    X = lo + (hi - lo) * np.random.default_rng(0).uniform(0.02, 0.98, (4000, 2))

    def one(Xp):
        f = lambda X_: m.fields(p, X_, 0.0)
        e0, e1 = jnp.array([1.0, 0.0]), jnp.array([0.0, 1.0])
        d0 = lambda X_: jax.jvp(f, (X_,), (e0,))
        d1 = lambda X_: jax.jvp(f, (X_,), (e1,))
        (Y, Yx), (_, Yxx) = jax.jvp(d0, (Xp,), (e0,))
        _, (_, Yxy) = jax.jvp(d0, (Xp,), (e1,))
        (_, Yy), (_, Yyy) = jax.jvp(d1, (Xp,), (e1,))
        q = jnp.stack([Yx[0], Yy[0], Yx[1], Yy[1]])
        qx = jnp.stack([Yxx[0], Yxy[0], Yxx[1], Yxy[1]])
        qy = jnp.stack([Yxy[0], Yyy[0], Yxy[1], Yyy[1]])
        H = jax.hessian(lambda q_: m.phi(p, q_, c))(q)
        F = jnp.stack([H[0] @ qx + H[1] @ qy, H[2] @ qx + H[3] @ qy]) * jnp.exp(p["log_Re"])
        L = jnp.stack([Yxx[0] + Yyy[0], Yxx[1] + Yyy[1]])
        return F, L

    F, L = jax.vmap(one)(jnp.asarray(X))
    F, L = np.asarray(F).ravel(), np.asarray(L).ravel()
    nu = F @ L / (L @ L)
    print(f"{os.path.basename(os.path.normpath(d))}: symmetry={cfg.model.dissipation.symmetry}  "
          f"nu_fit = {nu:.6f}   non-Newtonian residual = {np.linalg.norm(F - nu * L) / np.linalg.norm(F):.3f}")
