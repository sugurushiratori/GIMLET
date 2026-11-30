"""Loss-landscape visualisation (JAX).

    python -m GIMLET_jax.landscape --config <yaml> [key=value ...]
Needs a trained checkpoint (<checkpoint.dir>/params.npz). Directions:
  * pca    : first two right-singular vectors of the centred per-sample gradient matrix
             (GE points + data points), as in the original loss_landscape_ravel_jax.py
  * random : filter-normalised random directions (Li et al. 2018)
Outputs: loss_landscape.{vts,tsv,png}, PCA_spectrum.dat, PCA_sample_projection.dat,
         <checkpoint.dir>/landscape/params.npz (grid minimum).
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
    os.environ["JAX_ENABLE_X64"] = "True" if cfg.precision == "float64" else "False"

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.flatten_util import ravel_pytree

    from GIMLET_common import io_utils as io
    from GIMLET_common.params import save_npz
    from GIMLET_common.runner import Setup, Timer
    from GIMLET_jax.core import Model

    S = Setup(cfg)
    if not S.loaded:
        sys.exit("no checkpoint found: train first")
    lc = cfg.landscape
    model = Model(cfg, S.box, S.diss_lb, S.diss_ub)
    p_all = {k: jnp.asarray(v) for k, v in S.params0.items()}
    fixed = {} if cfg.physics.train_Re else {"log_Re": p_all["log_Re"]}
    tp = {k: v for k, v in p_all.items() if k not in fixed}
    theta0, unravel = ravel_pytree(tp)
    names = list(tp.keys())                     # ravel_pytree uses sorted keys
    names = sorted(names)
    data = {"ge": jnp.asarray(S.ge), "obs": jnp.asarray(S.data["train"]), "test": jnp.asarray(S.data["test"])}
    l2, dw = float(cfg.loss.l2), float(S.dw)
    T = Timer()

    # ---------------------------------------------------------------- directions
    rng = np.random.default_rng(cfg.seed + 1)
    if lc.directions == "pca":
        ge = jnp.asarray(io.subsample(S.ge[0], lc.max_ge_points, rng))
        da = jnp.asarray(io.subsample(S.data["train"], lc.max_data_points, rng))
        gvec = lambda f: (lambda *a: ravel_pytree(jax.grad(f)(tp, *a))[0])
        g_ge = jax.jit(jax.vmap(gvec(lambda t, pt: model.sample_loss_ge({**t, **fixed}, pt))))(ge)
        g_da = jax.jit(jax.vmap(gvec(lambda t, row: model.sample_loss_data({**t, **fixed}, row, dw))))(da)
        G = np.asarray(jnp.concatenate([g_ge, g_da], axis=0))
        print("G shape:", G.shape)
        v1, v2, Sv, s1, s2 = io.pca_directions(G)
        io.save_pca_info(S.out_dir, Sv, s1, s2)
    else:
        pn = {k: np.asarray(tp[k]) for k in names}
        v1, v2 = io.random_directions(pn, names, rng)
    v1, v2 = jnp.asarray(v1), jnp.asarray(v2)
    T.lap("directions")

    # ---------------------------------------------------------------- grid
    alphas = np.linspace(lc.range[0], lc.range[1], lc.n_grid)
    betas = np.linspace(lc.range[0], lc.range[1], lc.n_grid)
    AB = np.stack(np.meshgrid(alphas, betas, indexing="ij"), -1).reshape(-1, 2)

    def loss_ab(ab):
        th = theta0 + lc.scale * (ab[0] * v1 + ab[1] * v2)
        return model.loss({**unravel(th), **fixed}, data, lc.include_l2, l2, dw)[0]

    f = jax.jit(jax.vmap(loss_ab))
    out = []
    for i in range(0, AB.shape[0], lc.chunk):
        blk = AB[i:i + lc.chunk]
        pad = lc.chunk - blk.shape[0]                  # fixed shape -> single compilation
        blk = np.pad(blk, ((0, pad), (0, 0))) if pad else blk
        out.append(np.asarray(f(jnp.asarray(blk)))[:lc.chunk - pad])
        if (i // lc.chunk) % 50 == 0:
            print(f"grid {i}/{AB.shape[0]}")
    Z = np.concatenate(out).reshape(alphas.size, betas.size)
    T.lap("loss grid")

    a, b, zmin = io.save_landscape(S.out_dir, alphas, betas, Z, lc.clip_q, lc.z_mode)
    print(f"minimum on grid: {zmin:.6e} at (alpha, beta) = ({a:.4f}, {b:.4f});  L(0,0) = {float(loss_ab(jnp.zeros(2))):.6e}")
    best = {k: np.asarray(v) for k, v in {**unravel(theta0 + lc.scale * (a * v1 + b * v2)), **fixed}.items()}
    os.makedirs(os.path.join(S.ckpt_dir, "landscape"), exist_ok=True)
    save_npz(os.path.join(S.ckpt_dir, "landscape", "params.npz"), best)


if __name__ == "__main__":
    main()
