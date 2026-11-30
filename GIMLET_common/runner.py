"""Backend-independent parts of the training / post-processing drivers."""
from __future__ import annotations

import os
import time

import numpy as np

from .data import data_weight, dissipation_bounds, read_data
from .params import (companion_scalars, init_params, is_frozen, load_npz, save_npz,
                     trainable_names)
from .sampling import domain_box, residual_points


class Setup:
    """Everything a backend needs before building its model (NumPy arrays only)."""

    def __init__(self, cfg, verbose=True):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.data = read_data(cfg, self.rng)
        self.box = domain_box(cfg)
        self.ge = residual_points(cfg, self.rng)
        self.dw = data_weight(cfg, self.data["train"])
        self.diss_lb, self.diss_ub = dissipation_bounds(cfg, self.data["grad_minmax"])
        self.params0 = init_params(cfg, self.rng)
        self.out_dir = cfg.output_dir
        self.ckpt_dir = cfg.checkpoint.dir
        os.makedirs(self.out_dir, exist_ok=True)
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.ckpt_file = os.path.join(self.ckpt_dir, "params.npz")
        self.frozen = []
        self.loaded = False
        if os.path.exists(self.ckpt_file):
            print("loading:", self.ckpt_file)
            p = load_npz(self.ckpt_file)
            if set(p) != set(self.params0) or any(p[k].shape != self.params0[k].shape for k in p):
                raise ValueError("checkpoint does not match the model defined in the config")
            self.params0 = p
            self.loaded = True
        self._load_frozen()
        if verbose:
            self.summary()

    def _load_frozen(self):
        """apply mode: load the parameters to be frozen from another checkpoint."""
        cfg = self.cfg
        if not cfg.apply.enabled:
            return
        src = cfg.apply.weights or self.ckpt_file
        if not os.path.exists(src):
            raise FileNotFoundError(f"apply.weights not found: {src}")
        w = load_npz(src)
        keys = [k for k in self.params0 if is_frozen(cfg, k)]
        if not keys:
            raise ValueError(f"no parameter matches apply.freeze={list(cfg.apply.freeze)}")
        # Carry over the scalars that belong to the frozen functions whether or not the config
        # lists them. Leaving one behind silently changes the equation the transfer solves.
        extra = [k for k in companion_scalars(cfg, cfg.apply.freeze) if k in self.params0]
        if extra:
            missing = [k for k in extra if k not in w]
            if missing:
                raise ValueError(
                    f"{src} has no {missing}, which must be inherited together with "
                    f"{list(cfg.apply.freeze)}")
            keys += [k for k in extra if k not in keys]
        miss = [k for k in keys if k not in w]
        if miss:
            raise ValueError(f"{src} does not contain the parameters to freeze: {miss[:5]}")
        bad = [k for k in keys if w[k].shape != self.params0[k].shape]
        if bad:
            raise ValueError(f"shape mismatch for the frozen parameters: {bad[:5]}")
        for k in keys:
            self.params0[k] = w[k]
        self.frozen = keys
        print(f"apply: loaded {len(keys)} frozen parameters from {src} "
              f"({', '.join(sorted(set(k.split('.')[0] for k in keys)))})")
        for k in extra:
            print(f"apply: {k} = {float(w[k]):+.9e} inherited from the training run "
                  f"(physics.{k}0 in the config is ignored)")

    def summary(self):
        c = self.cfg
        n = sum(v.size for v in self.params0.values())
        print(f"problem = {c.problem}   symmetry = {c.model.dissipation.symmetry}   out = {self.out_dir}")
        _n = lambda a: a.shape[-2] if a.ndim == 3 else a.shape[0]   # per_frame arrays are (frame, N, 4)
        _fr = f"{self.data['train'].shape[0]} x " if self.data['train'].ndim == 3 else ""
        print(f"N_data (train/test) = {_fr}{_n(self.data['train'])}/{_n(self.data['test'])}   "
              f"N_f = {self.ge.shape[0]} x {self.ge.shape[1]}   noise = {c.data.noise}   w_d = {self.dw:.4e}")
        print(f"dissipation input bounds = {self.diss_lb} .. {self.diss_ub}")
        tr = trainable_names(self.cfg, list(self.params0))
        nt = sum(self.params0[k].size for k in tr)
        extra = f"   trainable = {nt} (frozen {n - nt})" if self.frozen else ""
        print(f"total parameters = {n}{extra}")

    def save_inputs(self):
        o = self.out_dir
        _f0 = lambda a: a[0] if a.ndim == 3 else a      # with per_frame, frame 0 stands for all
        np.savetxt(f"{o}/dataTrain.tsv", _f0(self.data["train"]), fmt="%.6e", delimiter="\t")
        np.savetxt(f"{o}/dataTest.dat", _f0(self.data["test"]), fmt="%.6e", delimiter="\t")
        np.savetxt(f"{o}/dataTrain_nonNoise.tsv", _f0(self.data["train_clean"]), fmt="%.6e", delimiter="\t")
        np.savetxt(f"{o}/GE_points.dat", self.ge[0], fmt="%.6e", delimiter="\t")

    def save_params(self, params_np: dict, tag=""):
        save_npz(self.ckpt_file if not tag else os.path.join(self.ckpt_dir, f"params_{tag}.npz"), params_np)


def write_results(setup, X_eval, Y_eval, q, curves):
    """result_train.tsv : x, y|t, 0, fields ;  dissipation.tsv : q, [Phi_k, dPhi/dq_k]_k  (axis k only)."""
    o = setup.out_dir
    z = np.zeros((X_eval.shape[0], 1))
    np.savetxt(f"{o}/result_train.tsv", np.hstack([X_eval, z, Y_eval]), fmt="%.6e", delimiter="\t")
    comps = ["ux"] if setup.cfg.problem in ("burgers1d", "ks") else ["ux", "uy", "vx", "vy"]
    hdr = "q\t" + "\t".join(f"Phi_{c}\tdPhi_d{c}" for c in comps)
    np.savetxt(f"{o}/dissipation.tsv", np.hstack([q[:, None], curves]), fmt="%.6e", delimiter="\t", header=hdr)
    # file of the original code: G1.tsv = (q, Phi along the first axis)
    np.savetxt(f"{o}/G1.tsv", np.stack([q, curves[:, 0]], axis=1), fmt="%.6e", delimiter="\t")
    if setup.cfg.problem == "ns2d":
        # simple shear u = gamma_dot * y  ->  L = [[0, gd], [0, 0]],  tau_xy = dPhi/du_y
        # (gauge-free only for symmetry = objective / isotropic; see docs/symmetry.md)
        m = q > 0
        gd, tau = q[m], curves[m, 3]
        np.savetxt(f"{o}/flow_curve.tsv", np.stack([gd, tau, tau / gd], axis=1), fmt="%.6e", delimiter="\t",
                   header=f"gamma_dot\ttau_xy\teta   (symmetry={setup.cfg.model.dissipation.symmetry})")


def write_free_results(setup, X_eval, Y_eval, model, params, to_t):
    """ks: write out the learned free energies phi0(u), phi1(u_x) and their derivatives.

    KS is  u_t + a u u_x + A u_xx + B u_xxxx = 0  with  A = 100/16^2 > 0,  B = 100/16^4 > 0.
    Written in the GIMLET form u_t + a u u_x - M mu_xx = 0, mu = phi0'(u) - d/dx[phi1'(u_x)],
        M phi0'' = -A  (phi0 concave),   M phi1'' = +B  (phi1 convex)
    so the reference values, signs included, are phi0'' = -A/M and phi1'' = +B/M. The gauge
    G -> lambda G, M -> M/lambda is fixed once M is multiplied in, so the comparison is made on
    M times the learned slope (for the published weights both ratios come out as 1.0000).
    """
    import numpy as _np
    o = setup.out_dir
    z = _np.zeros((X_eval.shape[0], 1))
    _np.savetxt(f"{o}/result_train.tsv", _np.hstack([X_eval, z, Y_eval]), fmt="%.6e", delimiter="\t")
    cfg = setup.cfg
    n = cfg.evaluation.n_dissipation
    AA, BB = 100.0 / 16.0 ** 2, 100.0 / 16.0 ** 4
    mo = params["mobility"]
    if hasattr(mo, "detach"):                 # torch: may live on the GPU
        mo = mo.detach().cpu()
    m = float(_np.asarray(mo, dtype=float))
    M = float(_np.log1p(_np.exp(-abs(m))) + max(m, 0.0))          # softplus
    for j, (rng_, true_c) in enumerate(((cfg.model.free.u_range, -AA / M),
                                        (cfg.model.free.ux_range, BB / M))):
        lo, hi = float(rng_[0][0]), float(rng_[0][1])
        q = _np.linspace(lo, hi, n)
        cur = model.free_curve(params, to_t(q), j)
        cur = _np.asarray(cur.cpu().numpy() if hasattr(cur, "cpu") else cur)
        _np.savetxt(f"{o}/free{j}.tsv",
                    _np.stack([q, cur[:, 0], cur[:, 1], 0.5 * true_c * q ** 2, true_c * q], axis=1),
                    fmt="%.6e", delimiter="\t",
                    header=f"M = {M:.8e}\nq\tphi\tdphi_dq\tphi_true\tdphi_dq_true")


class Timer:
    def __init__(self):
        self.t = time.time()

    def lap(self, msg):
        t = time.time()
        print(f"Elapsed time for {msg}: {t - self.t:.2f} sec")
        self.t = t
        return t
