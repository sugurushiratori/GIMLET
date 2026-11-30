"""Property tests of the dissipation potential Phi for every symmetry option (JAX).

    python tests/test_dissipation_jax.py
Checks: Phi(0)=0, grad Phi(0)=0, Phi>=0, q.dPhi/dq>=0, convexity (Hessian PSD),
parity (even/isotropic), frame invariance Phi(Q L Q^T)=Phi(L), spin independence
Phi(L+W)=Phi(L) and symmetric stress (isotropic).
"""
import os
import sys

os.environ["JAX_ENABLE_X64"] = "True"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp
import numpy as np

from GIMLET_common.config import load_config
from GIMLET_common.params import init_params
from GIMLET_common.problem import diss_input_dim
from GIMLET_jax.core import Model

V2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")


def L_to_q(L):   # velocity gradient L_ij = d u_i / d x_j  ->  q = (ux, uy, vx, vy)
    return jnp.array([L[0, 0], L[0, 1], L[1, 0], L[1, 1]])


rng = np.random.default_rng(0)
for prob, cfgfile in [("burgers1d", "burgers1d/base.yaml"), ("ns2d", "ns2d/base.yaml")]:
    for sym in (["none", "even", "isotropic"] if prob == "burgers1d" else ["none", "even", "deviatoric", "objective", "isotropic"]):
        cfg = load_config(f"{V2}/configs/{cfgfile}", [f"model.dissipation.symmetry={sym}"])
        d = diss_input_dim(cfg)
        g = 1.0 if prob == "burgers1d" else 60.0
        lb, ub = [-g] * d, [g] * d
        box = np.array([[0.0, 1.0], [0.0, 1.0]])
        m = Model(cfg, box, lb, ub)
        p = {k: jnp.asarray(v) for k, v in init_params(cfg, np.random.default_rng(1)).items()}
        # make the ICNN less trivial than the initialisation
        p = {k: (v + 0.8 * jnp.asarray(rng.standard_normal(v.shape)) if k.startswith("diss.") else v) for k, v in p.items()}
        c = m.phi_consts(p)
        nq = 1 if prob == "burgers1d" else 4
        phi = lambda q: m.phi(p, q, c)
        Q = jnp.asarray(rng.uniform(-g, g, (200, nq)))
        vals = jax.vmap(phi)(Q)
        grads = jax.vmap(jax.grad(phi))(Q)
        hess = jax.vmap(jax.hessian(phi))(Q)
        eig = jnp.linalg.eigvalsh(hess)
        print(f"{prob} / {sym}")
        check("Phi(0) = 0", abs(float(phi(jnp.zeros(nq)))) < 1e-12)
        check("grad Phi(0) = 0", float(jnp.max(jnp.abs(jax.grad(phi)(jnp.zeros(nq))))) < 1e-10)
        check("Phi >= 0", float(vals.min()) >= -1e-12)
        check("dissipation q.dPhi/dq >= 0", float(jnp.min(jnp.sum(Q * grads, 1))) >= -1e-10)
        check("convex (Hessian PSD)", float(eig.min()) >= -1e-8 * float(jnp.abs(eig).max()))
        if sym in ("even", "isotropic"):
            check("parity Phi(-q) = Phi(q)", float(jnp.max(jnp.abs(jax.vmap(phi)(-Q) - vals))) < 1e-10)
        if prob == "ns2d":
            th = 0.7
            R = jnp.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            Ls = Q.reshape(-1, 2, 2)
            rot = jax.vmap(lambda L: phi(L_to_q(R @ L @ R.T)))(Ls)
            W = jnp.array([[0.0, 3.0], [-3.0, 0.0]])
            spin = jax.vmap(lambda L: phi(L_to_q(L + W)))(Ls)
            base = jax.vmap(lambda L: phi(L_to_q(L)))(Ls)
            inv = float(jnp.max(jnp.abs(rot - base)) / jnp.max(jnp.abs(base)))
            spn = float(jnp.max(jnp.abs(spin - base)) / jnp.max(jnp.abs(base)))
            I2 = jnp.eye(2)
            dil = jax.vmap(lambda L: phi(L_to_q(L + 1.7 * I2)))(Ls)
            dl = float(jnp.max(jnp.abs(dil - base)) / jnp.max(jnp.abs(base)))
            print(f"     rotation invariance err = {inv:.2e}, spin independence err = {spn:.2e}, dilatation independence err = {dl:.2e}")
            if sym in ("deviatoric", "objective", "isotropic"):
                check("independent of dilatation (pressure gauge removed)", dl < 1e-10)
            if sym in ("objective", "isotropic"):
                check("independent of spin W", spn < 1e-10)
                S = jax.vmap(lambda L: jax.grad(phi)(L_to_q(L)).reshape(2, 2))(Ls)
                check("symmetric stress", float(jnp.max(jnp.abs(S - jnp.transpose(S, (0, 2, 1))))) < 1e-10)
            if sym == "isotropic":
                check("frame invariance", inv < 1e-10)
print("ALL PASSED" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
