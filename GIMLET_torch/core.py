"""PyTorch implementation (mirror of GIMLET_jax/core.py).

Parameters: ``dict[str, torch.Tensor]`` with the canonical names of GIMLET_common/params.py.

Two equivalent code paths (checked against each other and against JAX in tools/compare_backends.py):
  * batch path  (``residuals_batch``, used for training): whole-batch reverse-mode
    ``torch.autograd.grad(create_graph=True)``  -- ~2x faster than torch.func on CPU;
  * point path  (``residual``, used for per-sample gradients / batched landscape evaluation):
    per-point pure functions + ``torch.func`` (vmap, nested JVPs, Hessian of Phi), as in JAX.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.func import hessian, jvp, vmap

from GIMLET_common.problem import dissipation_structure, effective_symmetry


def scale(x, lb, ub):
    return 2.0 * (x - lb) / (ub - lb) - 1.0


def silu(x):
    # explicit form: F.silu has no forward-AD rule for its backward (needed by grad-of-jvp)
    return x * torch.sigmoid(x)


def pinn_raw(p, X, n_layers, lb, ub, act=silu, pre="pinn"):
    h = scale(X, lb, ub)
    for l in range(n_layers):
        z = p[f"{pre}.W{l}"] @ h + p[f"{pre}.b{l}"]
        a = p.get(f"{pre}.a{l}")
        h = act(z if a is None else a * z)
    return p[f"{pre}.Wout"] @ h + p[f"{pre}.bout"]


def icnn(p, z, n_layers, lb, ub, pre="diss", convex=True):
    """convex=False leaves the Y-route and output weights unconstrained (INN1 of the paper's KS code)."""
    nn = F.softplus if convex else (lambda w: w)
    x0 = scale(z, lb, ub)
    A = None
    for l in range(n_layers):
        Z = p[f"{pre}.Wx{l}"] @ x0 + p[f"{pre}.bx{l}"]
        if l > 0:
            Z = Z + nn(p[f"{pre}.Wz{l}"]) @ A
        A = F.softplus(Z)
    return (nn(p[f"{pre}.Wout"]) @ A)[0]


# --------------------------------------------------------------------------- batched versions
def pinn_batch(p, X, n_layers, lb, ub, act=F.silu, pre="pinn"):
    h = scale(X, lb, ub)
    for l in range(n_layers):
        z = h @ p[f"{pre}.W{l}"].T + p[f"{pre}.b{l}"]
        a = p.get(f"{pre}.a{l}")
        h = act(z if a is None else a * z)
    return h @ p[f"{pre}.Wout"].T + p[f"{pre}.bout"]


def icnn_batch(p, z, n_layers, lb, ub, pre="diss", convex=True):
    nn = F.softplus if convex else (lambda w: w)
    x0 = scale(z, lb, ub)
    A = None
    for l in range(n_layers):
        Z = x0 @ p[f"{pre}.Wx{l}"].T + p[f"{pre}.bx{l}"]
        if l > 0:
            Z = Z + A @ nn(p[f"{pre}.Wz{l}"]).T
        A = F.softplus(Z)
    return (A @ nn(p[f"{pre}.Wout"]).T)[:, 0]


class Model:
    def __init__(self, cfg, box, diss_lb, diss_ub, dtype=torch.float64, device="cpu"):
        kw = dict(dtype=dtype, device=device)
        self.problem = cfg.problem
        self.l2_scope = cfg.loss.l2_scope
        self.n_pinn = cfg.model.pinn.layers
        self.act = torch.tanh if cfg.model.pinn.activation == "tanh" else silu
        self.act_b = torch.tanh if cfg.model.pinn.activation == "tanh" else F.silu
        self.n_diss = cfg.model.dissipation.layers
        self.symmetry = effective_symmetry(cfg)
        self.kind, A = dissipation_structure(cfg)
        self.A = None if A is None else torch.tensor(A, dtype=dtype, device=device)
        self.lb = torch.tensor(box[:, 0], **kw)
        self.ub = torch.tensor(box[:, 1], **kw)
        self.dlb = torch.tensor(diss_lb, **kw)
        self.dub = torch.tensor(diss_ub, **kw)
        self.eps = float(cfg.model.dissipation.eps) * float(abs(diss_ub[0]))
        self.p_ref = None if cfg.loss.p_ref is None else torch.tensor(list(cfg.loss.p_ref), **kw)
        # Rotated frames: one PINN per frame (the structure of the paper's 56_train_rotation72)
        from GIMLET_common.params import n_frames, pinn_prefixes
        _pre = pinn_prefixes(cfg)
        self.per_frame = len(_pre) > 1
        self.pinn_pre = _pre if self.per_frame else _pre * n_frames(cfg)
        self.kw = kw
        self.gauge_w = float(cfg.loss.gauge_weight)
        self.log_total = bool(cfg.loss.log_total)
        if self.problem == "ks":
            self.n_free = cfg.model.free.layers
            r0 = torch.tensor(list(map(list, cfg.model.free.u_range)), **kw)
            r1 = torch.tensor(list(map(list, cfg.model.free.ux_range)), **kw)
            self.flb = (r0[:, 0], r1[:, 0])
            self.fub = (r0[:, 1], r1[:, 1])
            self.conv_a = float(cfg.physics.conv_coeff)
            self.free_convex = bool(cfg.model.free.convex)

    # ---- PINN ----------------------------------------------------------------------------
    def fields(self, p, X, rot, pre=None):
        pre = self.pinn_pre[0] if pre is None else pre
        if self.problem in ("burgers1d", "ks"):
            return pinn_raw(p, X, self.n_pinn, self.lb, self.ub, self.act, pre)
        if self.per_frame:
            # X and the velocities are already in this frame, so nothing is rotated
            return pinn_raw(p, X, self.n_pinn, self.lb, self.ub, self.act, pre)
        c, s = torch.cos(rot), torch.sin(rot)
        Xo = torch.stack([c * X[0] - s * X[1], s * X[0] + c * X[1]])
        Y = pinn_raw(p, Xo, self.n_pinn, self.lb, self.ub, self.act, pre)
        return torch.stack([c * Y[0] + s * Y[1], -s * Y[0] + c * Y[1], Y[2]])

    # ---- dissipation potential -------------------------------------------------------------
    def h(self, p, z):
        return icnn(p, z, self.n_diss, self.dlb, self.dub)

    def phi_consts(self, p):
        d = self.dlb.shape[0]
        z0 = torch.zeros(d, **self.kw)
        if self.kind == "shift":
            g0 = torch.func.grad(lambda z: self.h(p, z))(z0)
            return {"h0": self.h(p, z0), "g0": g0}
        if self.kind == "even":
            return {"h0": self.h(p, z0)}
        e = torch.full((1,), self.eps, **self.kw)
        return {"chi_eps": 0.5 * (self.h(p, e) + self.h(p, -e))}

    def phi(self, p, q, c):
        """see GIMLET_jax/core.py Model.phi"""
        if self.kind == "shift":
            z = q if self.A is None else self.A @ q
            return self.h(p, z) - c["h0"] - c["g0"] @ z
        if self.kind == "even":
            return 0.5 * (self.h(p, q) + self.h(p, -q)) - c["h0"]
        ux, uy, vx, vy = q[0], q[1], q[2], q[3]
        g = torch.sqrt((ux - vy) ** 2 + (uy + vx) ** 2 + self.eps ** 2).reshape(1)
        return 0.5 * (self.h(p, g) + self.h(p, -g)) - c["chi_eps"]

    def stress(self, p, q, c):
        return torch.func.grad(lambda q_: self.phi(p, q_, c))(q)


    # ---- batch path (training) ----------------------------------------------------------
    def fields_batch(self, p, X, rot, pre=None):
        pre = self.pinn_pre[0] if pre is None else pre
        if self.problem in ("burgers1d", "ks"):
            return pinn_batch(p, X, self.n_pinn, self.lb, self.ub, self.act_b, pre)
        if self.per_frame:
            return pinn_batch(p, X, self.n_pinn, self.lb, self.ub, self.act_b, pre)
        c, s = torch.cos(rot), torch.sin(rot)
        Xo = torch.stack([c * X[:, 0] - s * X[:, 1], s * X[:, 0] + c * X[:, 1]], dim=1)
        Y = pinn_batch(p, Xo, self.n_pinn, self.lb, self.ub, self.act_b, pre)
        return torch.stack([c * Y[:, 0] + s * Y[:, 1], -s * Y[:, 0] + c * Y[:, 1], Y[:, 2]], dim=1)

    def phi_batch(self, p, Q, c):
        hb = lambda z: icnn_batch(p, z, self.n_diss, self.dlb, self.dub)
        if self.kind == "shift":
            Z = Q if self.A is None else Q @ self.A.T
            return hb(Z) - c["h0"] - Z @ c["g0"]
        if self.kind == "even":
            return 0.5 * (hb(Q) + hb(-Q)) - c["h0"]
        g = torch.sqrt((Q[:, 0] - Q[:, 3]) ** 2 + (Q[:, 1] + Q[:, 2]) ** 2 + self.eps ** 2)[:, None]
        return 0.5 * (hb(g) + hb(-g)) - c["chi_eps"]

    # ---- free energy (ks) ------------------------------------------------------------------
    def free_phi(self, p, z, j):
        """Evaluate phi_j on a batch. z has shape (N, 1)."""
        return icnn_batch(p, z, self.n_free, self.flb[j], self.fub[j], pre=f"free{j}",
                          convex=self.free_convex)

    def free_dphi(self, p, z, j, create_graph=True):
        """d phi_j / dz (z is (N, 1), the result is (N,)). z may already be on the autograd graph."""
        zz = z if z.requires_grad else z.detach().requires_grad_(True)
        phi = self.free_phi(p, zz, j)
        (g,) = torch.autograd.grad(phi.sum(), zz, create_graph=create_graph, retain_graph=True)
        return g[:, 0]

    def free_dphi0_at0(self, p, j):
        """phi_j'(0), the offset used by derivatives_shift."""
        z0 = torch.zeros(1, 1, **self.kw).requires_grad_(True)
        phi = self.free_phi(p, z0, j)
        (g,) = torch.autograd.grad(phi.sum(), z0, create_graph=True)
        return g[0, 0]

    def ks_mu(self, p, X, u, ux, grad):
        """Chemical potential mu = phi0'(u) - d/dx[ phi1'(u_x) - phi1'(0) ]."""
        g0 = self.free_dphi(p, u[:, None], 0)
        g1 = self.free_dphi(p, ux[:, None], 1) - self.free_dphi0_at0(p, 1)
        g1_x = grad(g1, X)[:, 0]
        return g0 - g1_x

    def ks_residual_and_mu(self, p, pts, create_graph=True):
        grad = lambda y, x: torch.autograd.grad(y.sum(), x, create_graph=create_graph, retain_graph=True)[0]
        X = pts[:, :2].detach().clone().requires_grad_(True)
        u = self.fields_batch(p, X, pts[:, 2])[:, 0]
        du = grad(u, X)
        ux, ut = du[:, 0], du[:, 1]
        mu = self.ks_mu(p, X, u, ux, grad)
        mu_x = grad(mu, X)[:, 0]
        mu_xx = grad(mu_x, X)[:, 0]
        M = F.softplus(p["mobility"])
        return (ut + self.conv_a * u * ux - M * mu_xx,), mu

    def residuals_batch(self, p, pts, c=None, create_graph=True, pre=None):
        pre = self.pinn_pre[0] if pre is None else pre
        if self.problem == "ks":
            return self.ks_residual_and_mu(p, pts, create_graph)[0]
        c = self.phi_consts(p) if c is None else c
        grad = lambda y, x: torch.autograd.grad(y.sum(), x, create_graph=create_graph, retain_graph=True)[0]
        X = pts[:, :2].detach().clone().requires_grad_(True)
        Y = self.fields_batch(p, X, pts[:, 2], pre)
        Re = torch.exp(p["log_Re"])
        if self.problem == "burgers1d":
            u = Y[:, 0]
            du = grad(u, X)
            ux, ut = du[:, 0], du[:, 1]
            Q = ux[:, None]
            g = grad(self.phi_batch(p, Q, c), Q)
            gx = grad(g[:, 0], X)[:, 0]
            return (ut + u * ux - Re * gx,)
        du, dv, dp = grad(Y[:, 0], X), grad(Y[:, 1], X), grad(Y[:, 2], X)
        u, v = Y[:, 0], Y[:, 1]
        ux, uy, vx, vy = du[:, 0], du[:, 1], dv[:, 0], dv[:, 1]
        Q = torch.stack([ux, uy, vx, vy], dim=1)
        g = grad(self.phi_batch(p, Q, c), Q)
        div_u = grad(g[:, 0], X)[:, 0] + grad(g[:, 1], X)[:, 1]
        div_v = grad(g[:, 2], X)[:, 0] + grad(g[:, 3], X)[:, 1]
        return (ux + vy, u * ux + v * uy + dp[:, 0] - Re * div_u, u * vx + v * vy + dp[:, 1] - Re * div_v)

    # ---- residuals (point path) ---------------------------------------------------------
    def residual(self, p, pt, c, pre=None):
        pre = self.pinn_pre[0] if pre is None else pre
        if self.problem == "ks":
            raise NotImplementedError("ks supports the batched path only (the landscape tool is not supported)")
        X, rot = pt[:2], pt[2]
        f = lambda X_: self.fields(p, X_, rot, pre)
        e0 = torch.tensor([1.0, 0.0], **self.kw)
        e1 = torch.tensor([0.0, 1.0], **self.kw)
        d0 = lambda X_: jvp(f, (X_,), (e0,))
        Re = torch.exp(p["log_Re"])
        H = lambda q: hessian(lambda q_: self.phi(p, q_, c))(q)
        if self.problem == "burgers1d":
            (Y, Yx), (_, Yxx) = jvp(d0, (X,), (e0,))
            _, Yt = jvp(f, (X,), (e1,))
            u, ux, ut, uxx = Y[0], Yx[0], Yt[0], Yxx[0]
            Hq = H(ux.reshape(1))
            return (ut + u * ux - Re * Hq[0, 0] * uxx,)
        d1 = lambda X_: jvp(f, (X_,), (e1,))
        (Y, Yx), (_, Yxx) = jvp(d0, (X,), (e0,))
        (_, _), (_, Yxy) = jvp(d0, (X,), (e1,))
        (_, Yy), (_, Yyy) = jvp(d1, (X,), (e1,))
        u, v = Y[0], Y[1]
        ux, vx, px = Yx[0], Yx[1], Yx[2]
        uy, vy, py = Yy[0], Yy[1], Yy[2]
        q = torch.stack([ux, uy, vx, vy])
        qx = torch.stack([Yxx[0], Yxy[0], Yxx[1], Yxy[1]])
        qy = torch.stack([Yxy[0], Yyy[0], Yxy[1], Yyy[1]])
        Hq = H(q)
        cont = ux + vy
        ueq = u * ux + v * uy + px - Re * (Hq[0] @ qx + Hq[1] @ qy)
        veq = u * vx + v * vy + py - Re * (Hq[2] @ qx + Hq[3] @ qy)
        return (cont, ueq, veq)

    def residuals(self, p, pts):
        c = self.phi_consts(p)
        return vmap(lambda pt: self.residual(p, pt, c))(pts)

    # ---- losses --------------------------------------------------------------------------
    def predict(self, p, X, pre=None):
        pre = self.pinn_pre[0] if pre is None else pre
        return self.fields_batch(p, X, torch.zeros(X.shape[0], **self.kw), pre)

    def loss_data(self, p, D, pre=None):
        pre = self.pinn_pre[0] if pre is None else pre
        Y = self.predict(p, D[:, :2], pre)
        n = 1 if self.problem in ("burgers1d", "ks") else 2
        return sum(torch.mean((Y[:, i] - D[:, 2 + i]) ** 2) for i in range(n))


    def _l2_key(self, k):
        """Whether this weight enters the L2 penalty. With l2_scope=pinn, PINN weights only (the paper's TF implementation)."""
        if ".W" not in k:
            return False
        return k.split(".")[0].startswith("pinn") if self.l2_scope == "pinn" else True

    def loss(self, p, data, sw_l2, l2, dw, with_test=True, path="batch"):
        if self.problem == "ks":
            return self._loss_ks(p, data, sw_l2, l2, dw, with_test)
        c = self.phi_consts(p)
        n_fr = data["ge"].shape[0]
        _obs = lambda D, fr: D[fr] if D.dim() == 3 else D      # per_frame arrays are (frame, N, 4)
        loss_ge, loss_obs, loss_test = 0.0, 0.0, torch.zeros((), **self.kw)
        for fr in range(n_fr):
            pre = self.pinn_pre[fr]
            if path == "batch":
                R = self.residuals_batch(p, data["ge"][fr], c, pre=pre)
            else:
                R = vmap(lambda pt: self.residual(p, pt, c, pre))(data["ge"][fr])
            loss_ge = loss_ge + sum(torch.mean(r ** 2) for r in R)
            loss_obs = loss_obs + dw * self.loss_data(p, _obs(data["obs"], fr), pre)
            if with_test:
                with torch.no_grad():
                    loss_test = loss_test + dw * self.loss_data(p, _obs(data["test"], fr), pre)
            if not self.per_frame:
                break          # with a single PINN the observations do not depend on the frame
        loss_l2 = l2 * sum(torch.sum(v ** 2) for k, v in p.items() if self._l2_key(k))
        total = loss_ge + loss_obs + (loss_l2 if sw_l2 else 0.0)
        Re = torch.exp(p["log_Re"])
        if self.problem == "burgers1d":
            return total, [loss_ge, loss_obs, loss_test, loss_l2, Re]
        if self.p_ref is None:
            pr = torch.zeros((), **self.kw)
        else:
            z = torch.zeros((), **self.kw)
            pres = self.pinn_pre if self.per_frame else ["pinn"]
            pr = sum(self.fields(p, self.p_ref, z, q)[2] ** 2 for q in pres)
        return total + pr, [loss_ge, loss_obs, pr, loss_test, loss_l2, Re]

    def _loss_ks(self, p, data, sw_l2, l2, dw, with_test):
        loss_ge, gauge = 0.0, torch.zeros((), **self.kw)
        for fr in range(data["ge"].shape[0]):
            R, mu = self.ks_residual_and_mu(p, data["ge"][fr])
            loss_ge = loss_ge + sum(torch.mean(r ** 2) for r in R)
            if self.gauge_w:
                gauge = gauge + (torch.mean(torch.abs(mu)) - 1.0) ** 2
        loss_obs = dw * self.loss_data(p, data["obs"])
        if with_test:
            with torch.no_grad():
                loss_test = dw * self.loss_data(p, data["test"])
        else:
            loss_test = torch.zeros((), **self.kw)
        loss_l2 = l2 * sum(torch.sum(v ** 2) for k, v in p.items() if self._l2_key(k))
        total = loss_ge + loss_obs + self.gauge_w * gauge + (loss_l2 if sw_l2 else 0.0)
        if self.log_total:
            total = torch.log(total)
        M = F.softplus(p["mobility"])
        return total, [loss_ge, loss_obs, gauge, loss_test, loss_l2, M]

    # ---- per-sample losses (landscape) ---------------------------------------------------
    def sample_loss_ge(self, p, pt):
        return sum(r ** 2 for r in self.residual(p, pt, self.phi_consts(p)))

    def sample_loss_data(self, p, row, dw):
        Y = self.fields(p, row[:2], torch.zeros((), **self.kw))
        n = 1 if self.problem in ("burgers1d", "ks") else 2
        return dw * sum((Y[i] - row[2 + i]) ** 2 for i in range(n))

    # ---- post-processing -----------------------------------------------------------------
    def free_curve(self, p, zgrid, j):
        """ks: return phi_j(z) and phi_j'(z) - phi_j'(0).

        The constant in phi' is removed for both free energies. It carries no physics - only
        mu_xx enters the equation, so adding a constant to mu changes nothing - and leaving it
        in would make the dphi_dq column of free{j}.tsv incomparable with the reference column
        beside it, which has no constant. The residual uses phi1' shifted and phi0' unshifted,
        exactly as the original code does; this affects the written curves only.
        """
        z = zgrid.reshape(-1, 1)
        phi = self.free_phi(p, z, j)
        d = self.free_dphi(p, z, j, create_graph=False) - self.free_dphi0_at0(p, j).detach()
        return torch.stack([phi.detach(), d.detach()], dim=1)

    def dissipation_curve(self, p, qgrid):
        c = self.phi_consts(p)
        d = 1 if self.problem == "burgers1d" else 4
        out = []
        for k in range(d):
            Q = torch.zeros(qgrid.shape[0], d, **self.kw)
            Q[:, k] = qgrid
            out.append(vmap(lambda q: self.phi(p, q, c))(Q))
            out.append(vmap(lambda q: self.stress(p, q, c)[k])(Q))
        return torch.stack(out, dim=1)
