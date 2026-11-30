"""Loss-landscape visualisation (PyTorch) — same algorithm/outputs as GIMLET_jax/landscape.py.

    python -m GIMLET_torch.landscape --config <yaml> [key=value ...]
Per-sample gradients: torch.func.vmap(torch.func.grad(.)) over the point-wise loss.
Grid: loss evaluated for a chunk of parameter vectors at once with torch.func.vmap
      (option landscape_eval=loop evaluates one grid point at a time with the batch path).
"""
from __future__ import annotations

import argparse
import os
import sys


def main(argv=None):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from GIMLET_common.config import add_config_args, load_config

    args = add_config_args(argparse.ArgumentParser()).parse_args(argv)
    cfg = load_config(args.config, args.overrides)

    import numpy as np
    import torch
    from torch.func import grad, vmap

    from GIMLET_common import io_utils as io
    from GIMLET_common.params import save_npz
    from GIMLET_common.runner import Setup, Timer
    from GIMLET_torch.core import Model

    dt = torch.float64 if cfg.precision == "float64" else torch.float32
    torch.set_default_dtype(dt)
    dev = cfg.backend.torch.device
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if dev == "auto" else dev
    T_ = lambda a: torch.as_tensor(a, dtype=dt, device=dev)

    S = Setup(cfg)
    if not S.loaded:
        sys.exit("no checkpoint found: train first")
    lc = cfg.landscape
    model = Model(cfg, S.box, S.diss_lb, S.diss_ub, dtype=dt, device=dev)
    p_all = {k: T_(v) for k, v in S.params0.items()}
    fixed = {} if cfg.physics.train_Re else {"log_Re": p_all["log_Re"]}
    names = sorted(k for k in p_all if k not in fixed)            # same flattening order as JAX
    shapes = [p_all[k].shape for k in names]
    sizes = [int(np.prod(s)) for s in shapes]
    theta0 = torch.cat([p_all[k].reshape(-1) for k in names])

    def unravel(th):
        out, i = {}, 0
        for k, s, n in zip(names, shapes, sizes):
            out[k] = th[i:i + n].reshape(s)
            i += n
        return {**out, **fixed}

    data = {"ge": T_(S.ge), "obs": T_(S.data["train"]), "test": T_(S.data["test"])}
    l2, dw = float(cfg.loss.l2), float(S.dw)
    T = Timer()

    rng = np.random.default_rng(cfg.seed + 1)
    if lc.directions == "pca":
        ge = T_(io.subsample(S.ge[0], lc.max_ge_points, rng))
        da = T_(io.subsample(S.data["train"], lc.max_data_points, rng))
        g_ge = vmap(grad(lambda th, pt: model.sample_loss_ge(unravel(th), pt)), in_dims=(None, 0))(theta0, ge)
        g_da = vmap(grad(lambda th, r: model.sample_loss_data(unravel(th), r, dw)), in_dims=(None, 0))(theta0, da)
        G = torch.cat([g_ge, g_da]).cpu().numpy()
        print("G shape:", G.shape)
        v1, v2, Sv, s1, s2 = io.pca_directions(G)
        io.save_pca_info(S.out_dir, Sv, s1, s2)
    else:
        v1, v2 = io.random_directions({k: p_all[k].cpu().numpy() for k in names}, names, rng)
    v1, v2 = T_(v1), T_(v2)
    T.lap("directions")

    alphas = np.linspace(lc.range[0], lc.range[1], lc.n_grid)
    betas = np.linspace(lc.range[0], lc.range[1], lc.n_grid)
    AB = T_(np.stack(np.meshgrid(alphas, betas, indexing="ij"), -1).reshape(-1, 2))

    def loss_ab(ab):
        th = theta0 + lc.scale * (ab[0] * v1 + ab[1] * v2)
        return model.loss(unravel(th), data, lc.include_l2, l2, dw, with_test=False, path="point")[0]

    f = vmap(loss_ab)
    out = []
    with torch.no_grad():
        for i in range(0, AB.shape[0], lc.chunk):
            out.append(f(AB[i:i + lc.chunk]).cpu().numpy())
            if (i // lc.chunk) % 50 == 0:
                print(f"grid {i}/{AB.shape[0]}")
    Z = np.concatenate(out).reshape(alphas.size, betas.size)
    T.lap("loss grid")

    a, b, zmin = io.save_landscape(S.out_dir, alphas, betas, Z, lc.clip_q, lc.z_mode)
    print(f"minimum on grid: {zmin:.6e} at (alpha, beta) = ({a:.4f}, {b:.4f})")
    best = {k: v.cpu().numpy() for k, v in unravel(theta0 + lc.scale * (a * v1 + b * v2)).items()}
    os.makedirs(os.path.join(S.ckpt_dir, "landscape"), exist_ok=True)
    save_npz(os.path.join(S.ckpt_dir, "landscape", "params.npz"), best)


if __name__ == "__main__":
    main()
