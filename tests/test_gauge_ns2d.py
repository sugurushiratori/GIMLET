"""Numerical check of the gauge freedoms of the 2D incompressible dissipation potential
(docs/symmetry.md).

    python tests/test_gauge_ns2d.py

For an exactly divergence-free analytic field u = (psi_y, -psi_x) the viscous force
    F[Phi]_i(x) = d_j dPhi/dL_ij (L(x)),   L_ij = d u_i / d x_j,
is computed by automatic differentiation, and
  1. F[Phi + c det L]          == F[Phi]                    (null Lagrangian: invisible)
  2. F[Phi + tr L * h(L)] - F[Phi] == grad( h(L(x)) )       (absorbed by the pressure: invisible)
  3. F[Phi + omega^2]          == F[Phi + |d|^2]            (omega^2 = det L + |d|^2 - theta^2/4)
  4. F[Phi + omega^4] - F[Phi] has a non-zero curl          (spin dependence IS observable)
"""
import os
import sys

os.environ["JAX_ENABLE_X64"] = "True"
import jax
import jax.numpy as jnp
import numpy as np

ok = True


def check(name, cond, val):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name:60s} ({val:.2e})")


def psi(X):
    x, y = X
    return jnp.sin(np.pi * x) * jnp.sin(np.pi * y) + 0.3 * jnp.cos(2.0 * x + y) + 0.2 * x ** 2 * y ** 3


def vel(X):
    g = jax.grad(psi)(X)
    return jnp.stack([g[1], -g[0]])


def Lfield(X):
    return jax.jacfwd(vel)(X)                     # L[i, j] = d u_i / d x_j


def feats(L):
    ux, uy, vx, vy = L[0, 0], L[0, 1], L[1, 0], L[1, 1]
    return dict(theta=ux + vy, d1=0.5 * (ux - vy), d2=0.5 * (uy + vx), om=0.5 * (vx - uy),
                det=ux * vy - uy * vx)


b = jnp.array([[0.7, -0.2], [0.4, 1.1]])


def phi0(L):                                      # a generic, non-isotropic, non-quadratic potential
    return 0.5 * jnp.sum(L ** 2) + 0.05 * jnp.sum(b * L) ** 4 + 0.1 * jnp.log(jnp.cosh(L[0, 1] - 0.3 * L[1, 1]))


def force(phi):
    def S(X):
        return jax.grad(phi)(Lfield(X))           # S_ij = dPhi/dL_ij
    def F(X):
        dS = jax.jacfwd(S)(X)                     # dS[i, j, k] = d S_ij / d x_k
        return jnp.einsum("ijj->i", dS)
    return jax.vmap(F)


rng = np.random.default_rng(0)
X = jnp.asarray(rng.uniform(-1.0, 1.0, (500, 2)))
F0 = force(phi0)(X)
scale = float(jnp.max(jnp.abs(F0)))
print("divergence of the test field:", float(jnp.max(jnp.abs(jax.vmap(lambda x: jnp.trace(Lfield(x)))(X)))))

# 1. null Lagrangian
F1 = force(lambda L: phi0(L) + 0.8 * feats(L)["det"])(X)
check("1. c det L is invisible", float(jnp.max(jnp.abs(F1 - F0))) / scale < 1e-10, float(jnp.max(jnp.abs(F1 - F0))) / scale)

# 2. pressure gauge
h = lambda L: jnp.sin(L[0, 0]) + L[0, 1] * L[1, 0] + 0.3 * L[1, 1] ** 3
F2 = force(lambda L: phi0(L) + feats(L)["theta"] * h(L))(X)
grad_h = jax.vmap(jax.grad(lambda x: h(Lfield(x))))(X)
e2 = float(jnp.max(jnp.abs((F2 - F0) - grad_h))) / scale
check("2. tr L * h(L) changes F only by grad h  (-> pressure)", e2 < 1e-10, e2)

# 3. omega^2 ~ |d|^2
F3a = force(lambda L: phi0(L) + feats(L)["om"] ** 2)(X)
F3b = force(lambda L: phi0(L) + feats(L)["d1"] ** 2 + feats(L)["d2"] ** 2)(X)
e3 = float(jnp.max(jnp.abs(F3a - F3b))) / scale
check("3. omega^2 and |d|^2 give the same force", e3 < 1e-10, e3)


# 4. omega^4 is visible: curl of the force change is non-zero


def force_point(phi):
    def F(x):
        dS = jax.jacfwd(lambda Y: jax.grad(phi)(Lfield(Y)))(x)
        return jnp.einsum("ijj->i", dS)
    return F


dF = lambda x: force_point(lambda L: phi0(L) + feats(L)["om"] ** 4)(x) - force_point(phi0)(x)
curl = jax.vmap(lambda x: (lambda J: J[1, 0] - J[0, 1])(jax.jacfwd(dF)(x)))(X[:100])
curl_h = jax.vmap(lambda x: (lambda J: J[1, 0] - J[0, 1])(jax.jacfwd(
    lambda y: force_point(lambda L: phi0(L) + feats(L)["theta"] * h(L))(y) - force_point(phi0)(y))(x)))(X[:100])
c4 = float(jnp.max(jnp.abs(curl)))
check("4. omega^4: curl of the force change != 0 (observable)", c4 > 1e-3, c4)
check("   (control) tr L * h: curl of the force change == 0", float(jnp.max(jnp.abs(curl_h))) < 1e-8,
      float(jnp.max(jnp.abs(curl_h))))

print("ALL PASSED" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
