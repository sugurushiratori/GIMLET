"""TensorFlow implementation (same model / loss as GIMLET_jax and GIMLET_torch).

Parameters: ``dict[str, tf.Variable]`` with the canonical names (GIMLET_common/params.py).
Spatial derivatives: whole-batch nested ``tf.GradientTape``s (as in the original TF code),
with the settings aligned to the JAX version (adaptive SiLU PINN, shifted/symmetrised ICNN,
Re ratio, pressure reference point, data weight, L2 coefficient).
"""
from __future__ import annotations

import tensorflow as tf

from GIMLET_common.problem import dissipation_structure, effective_symmetry


def scale(x, lb, ub):
    return 2.0 * (x - lb) / (ub - lb) - 1.0


def pinn_batch(p, X, n_layers, lb, ub, act='silu'):
    h = scale(X, lb, ub)
    for l in range(n_layers):
        z = tf.matmul(h, p[f"pinn.W{l}"], transpose_b=True) + p[f"pinn.b{l}"]
        if act == "tanh":
            h = tf.tanh(z)
        else:
            z = p[f"pinn.a{l}"] * z
            h = z * tf.sigmoid(z)
    return tf.matmul(h, p["pinn.Wout"], transpose_b=True) + p["pinn.bout"]


def icnn_batch(p, z, n_layers, lb, ub, pre='diss'):
    x0 = scale(z, lb, ub)
    A = None
    for l in range(n_layers):
        Z = tf.matmul(x0, p[f"{pre}.Wx{l}"], transpose_b=True) + p[f"{pre}.bx{l}"]
        if l > 0:
            Z = Z + tf.matmul(A, tf.nn.softplus(p[f"{pre}.Wz{l}"]), transpose_b=True)
        A = tf.nn.softplus(Z)
    return tf.matmul(A, tf.nn.softplus(p[f"{pre}.Wout"]), transpose_b=True)[:, 0]


class Model:
    def __init__(self, cfg, box, diss_lb, diss_ub, dtype=tf.float64):
        c = lambda a: tf.constant(a, dtype=dtype)
        self.dt = dtype
        self.problem = cfg.problem
        self.l2_scope = cfg.loss.l2_scope
        self.act = cfg.model.pinn.activation
        if cfg.model.pinn.per_frame:
            raise NotImplementedError(
                "The TensorFlow backend does not support model.pinn.per_frame. "
                "Use PyTorch for the rotated frames of Fig. 9.")
        if cfg.problem == "ks":
            raise NotImplementedError(
                "The TensorFlow backend does not support problem: ks. "
                "Use PyTorch (verified) or JAX for KS.")
        self.n_pinn = cfg.model.pinn.layers
        self.n_diss = cfg.model.dissipation.layers
        self.symmetry = effective_symmetry(cfg)
        self.kind, A = dissipation_structure(cfg)
        self.A = None if A is None else tf.constant(A, dtype=dtype)
        self.lb, self.ub = c(box[:, 0]), c(box[:, 1])
        self.dlb, self.dub = c(diss_lb), c(diss_ub)
        self.eps = float(cfg.model.dissipation.eps) * float(abs(diss_ub[0]))
        self.p_ref = None if cfg.loss.p_ref is None else c([list(cfg.loss.p_ref)])

    def fields(self, p, X, rot):
        if self.problem == "burgers1d":
            return pinn_batch(p, X, self.n_pinn, self.lb, self.ub, self.act)
        cs, sn = tf.cos(rot), tf.sin(rot)
        Xo = tf.stack([cs * X[:, 0] - sn * X[:, 1], sn * X[:, 0] + cs * X[:, 1]], axis=1)
        Y = pinn_batch(p, Xo, self.n_pinn, self.lb, self.ub, self.act)
        return tf.stack([cs * Y[:, 0] + sn * Y[:, 1], -sn * Y[:, 0] + cs * Y[:, 1], Y[:, 2]], axis=1)

    def h(self, p, z):
        return icnn_batch(p, z, self.n_diss, self.dlb, self.dub)

    def phi_consts(self, p):
        d = self.dlb.shape[0]
        z0 = tf.zeros((1, d), self.dt)
        if self.kind == "shift":
            with tf.GradientTape() as t:
                t.watch(z0)
                h0 = self.h(p, z0)
            return {"h0": h0[0], "g0": t.gradient(h0, z0)[0]}
        if self.kind == "even":
            return {"h0": self.h(p, z0)[0]}
        e = tf.fill((1, 1), tf.constant(self.eps, self.dt))
        return {"chi_eps": 0.5 * (self.h(p, e) + self.h(p, -e))[0]}

    def phi(self, p, Q, c):
        """batched; see GIMLET_jax/core.py Model.phi"""
        if self.kind == "shift":
            Z = Q if self.A is None else tf.matmul(Q, self.A, transpose_b=True)
            return self.h(p, Z) - c["h0"] - tf.linalg.matvec(Z, c["g0"])
        if self.kind == "even":
            return 0.5 * (self.h(p, Q) + self.h(p, -Q)) - c["h0"]
        g = tf.sqrt((Q[:, 0] - Q[:, 3]) ** 2 + (Q[:, 1] + Q[:, 2]) ** 2 + self.eps ** 2)[:, None]
        return 0.5 * (self.h(p, g) + self.h(p, -g)) - c["chi_eps"]

    def residuals(self, p, pts, c=None):
        c = self.phi_consts(p) if c is None else c
        X = pts[:, :2]
        Re = tf.exp(p["log_Re"])
        with tf.GradientTape(persistent=True, watch_accessed_variables=False) as t2:
            t2.watch(X)
            with tf.GradientTape(persistent=True, watch_accessed_variables=False) as t1:
                t1.watch(X)
                Y = self.fields(p, X, pts[:, 2])
                cols = [Y[:, i] for i in range(Y.shape[1])]
            dY = [t1.gradient(ci, X) for ci in cols]
            if self.problem == "burgers1d":
                Q = dY[0][:, 0:1]
            else:
                Q = tf.stack([dY[0][:, 0], dY[0][:, 1], dY[1][:, 0], dY[1][:, 1]], axis=1)
            with tf.GradientTape(watch_accessed_variables=False) as tq:
                tq.watch(Q)
                ph = self.phi(p, Q, c)
            g = tq.gradient(ph, Q)
            gs = [g[:, k] for k in range(g.shape[1])]
        if self.problem == "burgers1d":
            u, ux, ut = cols[0], dY[0][:, 0], dY[0][:, 1]
            gx = t2.gradient(gs[0], X)[:, 0]
            return (ut + u * ux - Re * gx,)
        u, v = cols[0], cols[1]
        ux, uy, vx, vy = dY[0][:, 0], dY[0][:, 1], dY[1][:, 0], dY[1][:, 1]
        px, py = dY[2][:, 0], dY[2][:, 1]
        div_u = t2.gradient(gs[0], X)[:, 0] + t2.gradient(gs[1], X)[:, 1]
        div_v = t2.gradient(gs[2], X)[:, 0] + t2.gradient(gs[3], X)[:, 1]
        return (ux + vy, u * ux + v * uy + px - Re * div_u, u * vx + v * vy + py - Re * div_v)

    def predict(self, p, X):
        return self.fields(p, X, tf.zeros_like(X[:, 0]))

    def loss_data(self, p, D):
        Y = self.predict(p, D[:, :2])
        n = 1 if self.problem == "burgers1d" else 2
        return tf.add_n([tf.reduce_mean((Y[:, i] - D[:, 2 + i]) ** 2) for i in range(n)])


    def _l2_key(self, k):
        """Whether this weight enters the L2 penalty. With l2_scope=pinn, PINN weights only (the paper's TF implementation)."""
        if ".W" not in k:
            return False
        return k.startswith("pinn.") if self.l2_scope == "pinn" else True

    def loss(self, p, data, sw_l2, l2, dw):
        c = self.phi_consts(p)
        loss_ge = tf.constant(0.0, self.dt)
        for fr in range(data["ge"].shape[0]):
            R = self.residuals(p, data["ge"][fr], c)
            loss_ge += tf.add_n([tf.reduce_mean(r ** 2) for r in R])
        loss_obs = dw * self.loss_data(p, data["obs"])
        loss_test = tf.stop_gradient(dw * self.loss_data(p, data["test"]))
        loss_l2 = l2 * tf.add_n([tf.reduce_sum(v ** 2) for k, v in p.items() if self._l2_key(k)])
        total = loss_ge + loss_obs + (loss_l2 if sw_l2 else 0.0)
        Re = tf.exp(p["log_Re"])
        if self.problem == "burgers1d":
            return total, [loss_ge, loss_obs, loss_test, loss_l2, Re]
        pr = self.fields(p, self.p_ref, tf.zeros((1,), self.dt))[0, 2] ** 2
        return total + pr, [loss_ge, loss_obs, pr, loss_test, loss_l2, Re]

    # per-sample losses for the landscape PCA (vectors over a batch of samples)
    def sample_losses_ge(self, p, pts):
        R = self.residuals(p, pts)
        return tf.add_n([r ** 2 for r in R])

    def sample_losses_data(self, p, D, dw):
        Y = self.predict(p, D[:, :2])
        n = 1 if self.problem == "burgers1d" else 2
        return dw * tf.add_n([(Y[:, i] - D[:, 2 + i]) ** 2 for i in range(n)])

    def dissipation_curve(self, p, qgrid):
        c = self.phi_consts(p)
        d = 1 if self.problem == "burgers1d" else 4
        out = []
        for k in range(d):
            Q = tf.stack([qgrid if j == k else tf.zeros_like(qgrid) for j in range(d)], axis=1)
            with tf.GradientTape() as t:
                t.watch(Q)
                ph = self.phi(p, Q, c)
            out += [ph, t.gradient(ph, Q)[:, k]]
        return tf.stack(out, axis=1)
