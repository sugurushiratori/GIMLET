"""JAX implementation: networks, dissipation potential, PDE residuals and loss.

Parameters are a flat ``dict[str, jax.Array]`` (see GIMLET_common/params.py for the layout),
so they can be flattened with ``jax.flatten_util.ravel_pytree`` and exchanged with the other
backends through .npz files.

Efficiency notes (vs. the original code)
  * all first derivatives of the PINN come from ONE forward-mode Jacobian (``jax.jacfwd``),
    second derivatives / divergence of the stress from ONE more ``jacfwd`` (forward-over-forward);
    the original re-evaluated the network for every scalar derivative (2D: >20 network passes/point).
  * constants of the dissipation potential (h(0), grad h(0)) are computed once per loss
    evaluation instead of once per collocation point.
"""
from __future__ import annotations

import os

os.environ.setdefault("JAX_ENABLE_X64", "True")

import jax
import jax.numpy as jnp

from GIMLET_common.problem import dissipation_structure, effective_symmetry


# --------------------------------------------------------------------------- building blocks
def adaptive_silu(z, a):
    return jax.nn.silu(a * z)


def scale(x, lb, ub):
    return 2.0 * (x - lb) / (ub - lb) - 1.0


def pinn_raw(p, X, n_layers, lb, ub, act="silu"):
    """MLP. act="silu" uses an adaptive SiLU with a per-layer a_l; "tanh" is plain tanh (the paper's TF version)."""
    h = scale(X, lb, ub)
    for l in range(n_layers):
        z = p[f"pinn.W{l}"] @ h + p[f"pinn.b{l}"]
        if act == "tanh":
            h = jnp.tanh(z)
        else:
            h = adaptive_silu(z, p[f"pinn.a{l}"])
    return p["pinn.Wout"] @ h + p["pinn.bout"]


def icnn(p, z, n_layers, lb, ub, pre="diss", convex=True):
    """Fully input-convex NN h(z) (FCINN of the original code). z: (d,) -> scalar.
    Convex in z: softplus activations (convex, non-decreasing) and softplus-reparametrised
    non-negative weights on the z-path and the output.
    convex=False drops that reparametrisation (INN1 of the original KS code): the network is
    then a plain skip-connected MLP, which is what the KS free energies need because phi0
    has to be *concave* (the u_xx coefficient of KS is positive, i.e. anti-diffusive)."""
    nn = jax.nn.softplus if convex else (lambda w: w)
    x0 = scale(z, lb, ub)
    A = None
    for l in range(n_layers):
        Z = p[f"{pre}.Wx{l}"] @ x0 + p[f"{pre}.bx{l}"]
        if l > 0:
            Z = Z + nn(p[f"{pre}.Wz{l}"]) @ A
        A = jax.nn.softplus(Z)
    return (nn(p[f"{pre}.Wout"]) @ A)[0]


# --------------------------------------------------------------------------- model
class Model:
    """Static description (sizes, bounds, options); all arrays live in the params dict."""

    def __init__(self, cfg, box, diss_lb, diss_ub):
        self.problem = cfg.problem
        self.l2_scope = cfg.loss.l2_scope
        self.act = cfg.model.pinn.activation
        if cfg.model.pinn.per_frame:
            raise NotImplementedError(
                "The JAX backend does not support model.pinn.per_frame. "
                "Use PyTorch for the rotated frames of Fig. 9.")
        self.gauge_w = float(cfg.loss.gauge_weight)
        self.log_total = bool(cfg.loss.log_total)
        if cfg.problem == "ks":
            self.n_free = cfg.model.free.layers
            import numpy as _np
            r0 = _np.array([list(r) for r in cfg.model.free.u_range], dtype=_np.float64)
            r1 = _np.array([list(r) for r in cfg.model.free.ux_range], dtype=_np.float64)
            self.flb = (jnp.asarray(r0[:, 0]), jnp.asarray(r1[:, 0]))
            self.fub = (jnp.asarray(r0[:, 1]), jnp.asarray(r1[:, 1]))
            self.conv_a = float(cfg.physics.conv_coeff)
            self.free_convex = bool(cfg.model.free.convex)
        self.n_pinn = cfg.model.pinn.layers
        self.n_diss = cfg.model.dissipation.layers
        self.symmetry = effective_symmetry(cfg)
        self.kind, A = dissipation_structure(cfg)
        self.A = None if A is None else jnp.asarray(A)
        self.lb = jnp.asarray(box[:, 0])
        self.ub = jnp.asarray(box[:, 1])
        self.dlb = jnp.asarray(diss_lb, dtype=jnp.float64)
        self.dub = jnp.asarray(diss_ub, dtype=jnp.float64)
        self.eps = float(cfg.model.dissipation.eps) * float(abs(diss_ub[0]))
        self.p_ref = None if cfg.loss.p_ref is None else jnp.asarray(list(cfg.loss.p_ref), dtype=jnp.float64)

    # ---- PINN ---------------------------------------------------------------------------
    def fields(self, p, X, rot):
        """burgers1d: [u](x,t) ; ns2d: [u, v, p](x', y') in a frame rotated by `rot`."""
        if self.problem == "burgers1d":
            return pinn_raw(p, X, self.n_pinn, self.lb, self.ub, self.act)
        c, s = jnp.cos(rot), jnp.sin(rot)
        Xo = jnp.stack([c * X[0] - s * X[1], s * X[0] + c * X[1]])      # back to the data frame
        Y = pinn_raw(p, Xo, self.n_pinn, self.lb, self.ub, self.act)
        u, v = c * Y[0] + s * Y[1], -s * Y[0] + c * Y[1]               # velocity in the rotated frame
        return jnp.stack([u, v, Y[2]])

    # ---- dissipation potential -----------------------------------------------------------
    def h(self, p, z):
        return icnn(p, z, self.n_diss, self.dlb, self.dub)

    def phi_consts(self, p):
        """Quantities that do not depend on the collocation point (hoisted out of vmap)."""
        d = self.dlb.shape[0]
        z0 = jnp.zeros((d,))
        if self.kind == "shift":
            return {"h0": self.h(p, z0), "g0": jax.grad(self.h, argnums=1)(p, z0)}
        if self.kind == "even":
            return {"h0": self.h(p, z0)}
        e = jnp.full((1,), self.eps)
        return {"chi_eps": 0.5 * (self.h(p, e) + self.h(p, -e))}

    def phi(self, p, q, c):
        """Dissipation potential Phi(q), q = velocity-gradient components (u_x[, u_y, v_x, v_y]).

        none       : Phi = h(q) - h(0) - grad h(0).q              (original)
        even       : Phi = [h(q) + h(-q)]/2 - h(0)                 (+ parity)
        deviatoric : z = (d1, d2, omega)  Phi = h(z) - h(0) - grad h(0).z   (pressure gauge removed)
        objective  : z = (d1, d2)         idem                              (+ no spin: symmetric stress)
        isotropic  : Phi = chi(gd_eps) - chi(eps), chi(r) = [h(r)+h(-r)]/2,
                     gd_eps = sqrt(gamma_dot^2 + eps^2), gamma_dot = sqrt(2 D':D')
        All are convex, Phi(0)=0, grad Phi(0)=0  ->  Phi >= 0 and q.dPhi/dq >= 0.
        """
        if self.kind == "shift":
            z = q if self.A is None else self.A @ q
            return self.h(p, z) - c["h0"] - c["g0"] @ z
        if self.kind == "even":
            return 0.5 * (self.h(p, q) + self.h(p, -q)) - c["h0"]
        ux, uy, vx, vy = q[0], q[1], q[2], q[3]
        g = jnp.sqrt((ux - vy) ** 2 + (uy + vx) ** 2 + self.eps ** 2)
        gg = jnp.reshape(g, (1,))
        return 0.5 * (self.h(p, gg) + self.h(p, -gg)) - c["chi_eps"]

    def stress(self, p, q, c):
        return jax.grad(self.phi, argnums=1)(p, q, c)

    # ---- residuals ---------------------------------------------------------------------
    def residual(self, p, pt, c):
        """pt = [x, y|t, rot]. Returns tuple of equation residuals at one point.

        The viscous term uses the chain rule  d_j dPhi/dq_k (q(X)) = sum_l H_kl d_j q_l,
        H = Hessian of Phi (tiny ICNN), d_j q = second derivatives of the PINN obtained by
        nested forward-mode JVPs (fastest variant in tests/bench: ~2-3x vs reverse-mode).
        """
        if self.problem == "ks":
            R, _ = self.ks_point(p, pt)
            return (R,)
        X, rot = pt[:2], pt[2]
        f = lambda X_: self.fields(p, X_, rot)
        e0 = jnp.array([1.0, 0.0], dtype=X.dtype)
        e1 = jnp.array([0.0, 1.0], dtype=X.dtype)
        d0 = lambda X_: jax.jvp(f, (X_,), (e0,))                  # (Y, dY/dX0)
        Re = jnp.exp(p["log_Re"])
        H = lambda q: jax.hessian(lambda q_: self.phi(p, q_, c))(q)
        if self.problem == "burgers1d":
            (Y, Yx), (_, Yxx) = jax.jvp(d0, (X,), (e0,))
            _, Yt = jax.jvp(f, (X,), (e1,))
            u, ux, ut, uxx = Y[0], Yx[0], Yt[0], Yxx[0]
            Hq = H(jnp.reshape(ux, (1,)))
            return (ut + u * ux - Re * Hq[0, 0] * uxx,)
        d1 = lambda X_: jax.jvp(f, (X_,), (e1,))
        (Y, Yx), (_, Yxx) = jax.jvp(d0, (X,), (e0,))
        (_, Yx_), (_, Yxy) = jax.jvp(d0, (X,), (e1,))
        (_, Yy), (_, Yyy) = jax.jvp(d1, (X,), (e1,))
        u, v = Y[0], Y[1]
        ux, vx, px = Yx[0], Yx[1], Yx[2]
        uy, vy, py = Yy[0], Yy[1], Yy[2]
        q = jnp.stack([ux, uy, vx, vy])
        qx = jnp.stack([Yxx[0], Yxy[0], Yxx[1], Yxy[1]])          # d q / dx
        qy = jnp.stack([Yxy[0], Yyy[0], Yxy[1], Yyy[1]])          # d q / dy
        Hq = H(q)
        cont = ux + vy
        ueq = u * ux + v * uy + px - Re * (Hq[0] @ qx + Hq[1] @ qy)
        veq = u * vx + v * vy + py - Re * (Hq[2] @ qx + Hq[3] @ qy)
        return (cont, ueq, veq)

    # ---- free energy (ks) ------------------------------------------------------------------
    def free_phi(self, p, z, j):
        """phi_j(z): scalar -> scalar."""
        return icnn(p, jnp.reshape(z, (1,)), self.n_free, self.flb[j], self.fub[j],
                    pre=f"free{j}", convex=self.free_convex)

    def free_dphi(self, p, z, j):
        return jax.grad(lambda zz: self.free_phi(p, zz, j))(z)

    def ks_mu_fn(self, p, rot):
        """Return mu(x, t) as a scalar function (it is differentiated twice in x)."""
        def mu(x, t):
            X = jnp.stack([x, t])
            u = self.fields(p, X, rot)[0]
            ux = jax.grad(lambda xx: self.fields(p, jnp.stack([xx, t]), rot)[0])(x)
            g1 = self.free_dphi(p, ux, 1) - self.free_dphi(p, jnp.zeros_like(ux), 1)
            # d g1 / dx = phi1''(u_x) * u_xx
            uxx = jax.grad(jax.grad(lambda xx: self.fields(p, jnp.stack([xx, t]), rot)[0]))(x)
            d2 = jax.grad(lambda zz: self.free_dphi(p, zz, 1))(ux)
            return self.free_dphi(p, u, 0) - d2 * uxx
        return mu

    def ks_point(self, p, pt):
        """(residual, mu) at a single point."""
        x, t, rot = pt[0], pt[1], pt[2]
        f = lambda xx, tt: self.fields(p, jnp.stack([xx, tt]), rot)[0]
        u = f(x, t)
        ux = jax.grad(f, argnums=0)(x, t)
        ut = jax.grad(f, argnums=1)(x, t)
        mu_fn = self.ks_mu_fn(p, rot)
        mu = mu_fn(x, t)
        mu_xx = jax.grad(jax.grad(mu_fn, argnums=0), argnums=0)(x, t)
        M = jax.nn.softplus(p["mobility"])
        return ut + self.conv_a * u * ux - M * mu_xx, mu

    def residuals(self, p, pts):
        if self.problem == "ks":
            R, _ = jax.vmap(lambda pt: self.ks_point(p, pt))(pts)
            return (R,)
        c = self.phi_consts(p)
        return jax.vmap(lambda pt: self.residual(p, pt, c))(pts)

    # ---- losses ------------------------------------------------------------------------
    def predict(self, p, X):
        return jax.vmap(lambda x: self.fields(p, x, 0.0))(X)

    def loss_data(self, p, D):
        Y = self.predict(p, D[:, :2])
        n = 1 if self.problem in ("burgers1d", "ks") else 2
        return sum(jnp.mean((Y[:, i] - D[:, 2 + i]) ** 2) for i in range(n))


    def _l2_key(self, k):
        """Whether this weight enters the L2 penalty. With l2_scope=pinn, PINN weights only (the paper's TF implementation)."""
        if ".W" not in k:
            return False
        return k.startswith("pinn.") if self.l2_scope == "pinn" else True

    def _loss_ks(self, p, data, sw_l2, l2, dw):
        R, MU = jax.vmap(lambda pts: jax.vmap(lambda pt: self.ks_point(p, pt))(pts))(data["ge"])
        loss_ge = jnp.sum(jnp.mean(R ** 2, axis=1))
        gauge = jnp.sum((jnp.mean(jnp.abs(MU), axis=1) - 1.0) ** 2) if self.gauge_w else 0.0
        loss_obs = dw * self.loss_data(p, data["obs"])
        loss_test = dw * self.loss_data(p, data["test"])
        loss_l2 = l2 * sum(jnp.sum(v ** 2) for k, v in p.items() if self._l2_key(k))
        total = loss_ge + loss_obs + self.gauge_w * gauge + jnp.where(sw_l2, loss_l2, 0.0)
        total = jnp.where(self.log_total, jnp.log(total), total)
        M = jax.nn.softplus(p["mobility"])
        return total, [loss_ge, loss_obs, gauge, loss_test, loss_l2, M]

    def loss(self, p, data, sw_l2, l2, dw):
        """data = {'ge': (n_frames, N, 3), 'obs': (N_d, .), 'test': (N_t, .)}"""
        if self.problem == "ks":
            return self._loss_ks(p, data, sw_l2, l2, dw)
        R = jax.vmap(lambda pts: self.residuals(p, pts))(data["ge"])     # tuple of (n_frames, N)
        loss_ge = sum(jnp.sum(jnp.mean(r ** 2, axis=1)) for r in R)
        loss_obs = dw * self.loss_data(p, data["obs"])
        loss_test = dw * self.loss_data(p, data["test"])
        loss_l2 = l2 * sum(jnp.sum(v ** 2) for k, v in p.items() if self._l2_key(k))
        total = loss_ge + loss_obs + jnp.where(sw_l2, loss_l2, 0.0)
        Re = jnp.exp(p["log_Re"])
        if self.problem == "burgers1d":
            return total, [loss_ge, loss_obs, loss_test, loss_l2, Re]
        pr = self.fields(p, self.p_ref, 0.0)[2] ** 2
        total = total + pr
        return total, [loss_ge, loss_obs, pr, loss_test, loss_l2, Re]

    # ---- per-sample losses (landscape PCA) ----------------------------------------------
    def sample_loss_ge(self, p, pt):
        return sum(r ** 2 for r in self.residual(p, pt, self.phi_consts(p)))

    def sample_loss_data(self, p, row, dw):
        Y = self.fields(p, row[:2], 0.0)
        n = 1 if self.problem in ("burgers1d", "ks") else 2
        return dw * sum((Y[i] - row[2 + i]) ** 2 for i in range(n))

    # ---- post-processing ----------------------------------------------------------------
    def free_curve(self, p, zgrid, j):
        """ks: return phi_j(z) and phi_j'(z) - phi_j'(0) as an (N, 2) array (see the torch version)."""
        phi = jax.vmap(lambda z: self.free_phi(p, z, j))(zgrid)
        d = jax.vmap(lambda z: self.free_dphi(p, z, j))(zgrid)
        d = d - self.free_dphi(p, jnp.zeros((), dtype=zgrid.dtype), j)
        return jnp.stack([phi, d], axis=1)

    def dissipation_curve(self, p, qgrid):
        """Phi and dPhi/dq along each gradient axis (others = 0). qgrid: (n,)"""
        c = self.phi_consts(p)
        d = 1 if self.problem == "burgers1d" else 4
        out = []
        for k in range(d):
            Q = jnp.zeros((qgrid.shape[0], d)).at[:, k].set(qgrid)
            out.append(jax.vmap(lambda q: self.phi(p, q, c))(Q))
            out.append(jax.vmap(lambda q: self.stress(p, q, c)[k])(Q))
        return jnp.stack(out, axis=1)
