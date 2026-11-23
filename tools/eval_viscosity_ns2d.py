"""Gauge-invariant check of a learned ns2d dissipation potential.

    python tools/eval_viscosity_ns2d.py <output_dir> [<output_dir> ...]   (uses <dir>/config_used.yaml)

Only div(dPhi/d grad u) enters the momentum equation, and on divergence-free fields the potential
is determined only up to "null" parts (terms in tr D, the null Lagrangian det grad u, spin).
Comparing Phi or dPhi/dq directly is therefore gauge dependent (symmetry=none). Instead the viscous
force F = div(dPhi/d grad u) is fitted to nu * Laplacian(u) on the PINN flow field:
    nu_fit = <F, Lap u> / <Lap u, Lap u>,   residual = |F - nu_fit Lap u| / |F|

The residual does NOT go to zero for a Newtonian fluid: on an only approximately divergence-free
field the null parts above survive in F. What a Newtonian fluid gives is a nu that does not drift
with the shear rate, which is why nu is also reported per shear-rate quartile.

Points inside `domain.exclude_circle` (the cylinder) and near the walls are left out, because the
PINN is not meaningful there.

PyTorch is used when it is installed and JAX otherwise, so the PyTorch-only environment of
install/README.md is enough.
"""
import os
import sys

os.environ.setdefault("JAX_ENABLE_X64", "True")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from GIMLET_common.config import load_config
from GIMLET_common.runner import Setup
from GIMLET_common.sampling import exclusion

try:
    import torch
    BACKEND = "torch"
except ImportError:
    BACKEND = "jax"


N_POINTS = int(os.environ.get("EVAL_N", "6000"))   # EVAL_N=1500 for a quick look on a busy node


def sample(cfg, box, n=N_POINTS, margin=0.08, seed=0):
    """Interior points, outside the cylinder when there is one."""
    lo, hi = box[:, 0], box[:, 1]
    exc = exclusion(cfg)
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        Z = lo + (hi - lo) * rng.uniform(margin, 1.0 - margin, (4 * n, 2))
        if exc is not None:
            ctr, r = np.array(exc[0]), float(exc[1])
            Z = Z[np.linalg.norm(Z - ctr, axis=1) > 1.3 * r]
        out.extend(Z[: n - len(out)])
    return np.array(out[:n])


def force_and_laplacian_torch(cfg, S, X):
    """F = Re * div(dPhi/d grad u) and the Laplacian of (u, v), on the PINN field."""
    from GIMLET_torch.core import Model
    torch.set_default_dtype(torch.float64)
    m = Model(cfg, S.box, S.diss_lb, S.diss_ub)
    p = {k: torch.as_tensor(np.asarray(v), dtype=torch.float64) for k, v in S.params0.items()}
    c = m.phi_consts(p)
    Xt = torch.as_tensor(X, dtype=torch.float64).requires_grad_(True)
    rot = torch.zeros((), dtype=torch.float64)
    Y = m.fields_batch(p, Xt, rot)

    def d(y):
        return torch.autograd.grad(y.sum(), Xt, create_graph=True)[0]

    du, dv = d(Y[:, 0]), d(Y[:, 1])
    ux, uy, vx, vy = du[:, 0], du[:, 1], dv[:, 0], dv[:, 1]
    q = torch.stack([ux, uy, vx, vy], dim=1)
    g = torch.autograd.grad(m.phi_batch(p, q, c).sum(), q, create_graph=True)[0]
    Fu = torch.autograd.grad(g[:, 0].sum(), Xt, create_graph=True)[0][:, 0] \
        + torch.autograd.grad(g[:, 1].sum(), Xt, create_graph=True)[0][:, 1]
    Fv = torch.autograd.grad(g[:, 2].sum(), Xt, create_graph=True)[0][:, 0] \
        + torch.autograd.grad(g[:, 3].sum(), Xt, create_graph=True)[0][:, 1]
    Re = torch.exp(p["log_Re"])
    Lu = d(ux)[:, 0] + d(uy)[:, 1]
    Lv = d(vx)[:, 0] + d(vy)[:, 1]
    gd = torch.sqrt(2.0 * (ux ** 2 + vy ** 2) + (uy + vx) ** 2)
    F = torch.stack([Fu, Fv], dim=1) * Re
    L = torch.stack([Lu, Lv], dim=1)
    return (F.detach().cpu().numpy(), L.detach().cpu().numpy(), gd.detach().cpu().numpy())


def force_and_laplacian_jax(cfg, S, X):
    import jax
    import jax.numpy as jnp

    from GIMLET_jax.core import Model
    m = Model(cfg, S.box, S.diss_lb, S.diss_ub)
    p = {k: jnp.asarray(v) for k, v in S.params0.items()}
    c = m.phi_consts(p)

    def one(Xp):
        f = lambda X_: m.fields(p, X_, 0.0)                      # noqa: E731
        e0, e1 = jnp.array([1.0, 0.0]), jnp.array([0.0, 1.0])
        d0 = lambda X_: jax.jvp(f, (X_,), (e0,))                 # noqa: E731
        d1 = lambda X_: jax.jvp(f, (X_,), (e1,))                 # noqa: E731
        (Y, Yx), (_, Yxx) = jax.jvp(d0, (Xp,), (e0,))
        _, (_, Yxy) = jax.jvp(d0, (Xp,), (e1,))
        (_, Yy), (_, Yyy) = jax.jvp(d1, (Xp,), (e1,))
        q = jnp.stack([Yx[0], Yy[0], Yx[1], Yy[1]])
        qx = jnp.stack([Yxx[0], Yxy[0], Yxx[1], Yxy[1]])
        qy = jnp.stack([Yxy[0], Yyy[0], Yxy[1], Yyy[1]])
        H = jax.hessian(lambda q_: m.phi(p, q_, c))(q)
        F = jnp.stack([H[0] @ qx + H[1] @ qy, H[2] @ qx + H[3] @ qy]) * jnp.exp(p["log_Re"])
        L = jnp.stack([Yxx[0] + Yyy[0], Yxx[1] + Yyy[1]])
        gd = jnp.sqrt(2.0 * (Yx[0] ** 2 + Yy[1] ** 2) + (Yy[0] + Yx[1]) ** 2)
        return F, L, gd

    F, L, gd = jax.vmap(one)(jnp.asarray(X))
    return np.asarray(F), np.asarray(L), np.asarray(gd)


for d_ in sys.argv[1:]:
    cfg = load_config(f"{d_}/config_used.yaml", ["output_dir=" + d_])
    S = Setup(cfg, verbose=False)
    X = sample(cfg, S.box)
    if BACKEND == "torch":
        F, L, gd = force_and_laplacian_torch(cfg, S, X)
    else:
        F, L, gd = force_and_laplacian_jax(cfg, S, X)
    f, l = F.reshape(-1), L.reshape(-1)
    nu = float(f @ l / (l @ l))
    res = float(np.linalg.norm(f - nu * l) / np.linalg.norm(f))
    Re = float(np.exp(np.asarray(S.params0["log_Re"], dtype=float)))
    name = os.path.basename(os.path.normpath(d_))
    print("%-26s [%s] symmetry=%-9s Re_ratio=%8.4f  nu_fit=%10.6f  residual=%.3f"
          % (name, BACKEND, cfg.model.dissipation.symmetry, Re, nu, res))
    qs = np.quantile(gd, [0.0, 0.25, 0.5, 0.75, 1.0])
    for i in range(4):
        msk = (gd >= qs[i]) & (gd <= qs[i + 1])
        a, b = F[msk].reshape(-1), L[msk].reshape(-1)
        print("      gamma_dot %8.3f .. %8.3f   nu = %10.6f" % (qs[i], qs[i + 1], a @ b / (b @ b)))
