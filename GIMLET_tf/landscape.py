"""Loss-landscape visualisation (TensorFlow) — same algorithm/outputs as GIMLET_jax/landscape.py.

    python -m GIMLET_tf.landscape --config <yaml> [key=value ...]
Per-sample gradients: GradientTape.jacobian (pfor; falls back to a while_loop if pfor fails).
Grid: the loss is evaluated point by point (tf.function); for large grids JAX/PyTorch
(which vectorise over parameter vectors) are faster.
"""
from __future__ import annotations

import argparse
import os
import sys


def main(argv=None):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    from GIMLET_common.config import add_config_args, load_config

    args = add_config_args(argparse.ArgumentParser()).parse_args(argv)
    cfg = load_config(args.config, args.overrides)

    import numpy as np
    import tensorflow as tf

    from GIMLET_common import io_utils as io
    from GIMLET_common.params import save_npz
    from GIMLET_common.runner import Setup, Timer
    from GIMLET_tf.core import Model

    dt = tf.float64 if cfg.precision == "float64" else tf.float32
    S = Setup(cfg)
    if not S.loaded:
        sys.exit("no checkpoint found: train first")
    lc = cfg.landscape
    model = Model(cfg, S.box, S.diss_lb, S.diss_ub, dtype=dt)
    fixed = [] if cfg.physics.train_Re else ["log_Re"]
    names = sorted(k for k in S.params0 if k not in fixed)          # same order as JAX / PyTorch
    params = {k: tf.Variable(v, dtype=dt) for k, v in S.params0.items()}
    tvars = [params[k] for k in names]
    shapes = [v.shape for v in tvars]
    sizes = [int(np.prod(s)) for s in shapes]
    theta0 = np.concatenate([S.params0[k].ravel() for k in names])

    def set_flat(x):
        i = 0
        for v, s, n in zip(tvars, shapes, sizes):
            v.assign(tf.reshape(tf.constant(x[i:i + n], dt), s))
            i += n

    data = {"ge": tf.constant(S.ge, dt), "obs": tf.constant(S.data["train"], dt),
            "test": tf.constant(S.data["test"], dt)}
    l2, dw = float(cfg.loss.l2), float(S.dw)
    T = Timer()

    rng = np.random.default_rng(cfg.seed + 1)
    if lc.directions == "pca":
        ge = tf.constant(io.subsample(S.ge[0], lc.max_ge_points, rng), dt)
        da = tf.constant(io.subsample(S.data["train"], lc.max_data_points, rng), dt)

        def jac(fn, X, pfor, chunk=16):
            """per-sample gradients in chunks (a single pfor over all samples exhausts memory)."""
            @tf.function(reduce_retracing=True)
            def f(Xc):
                with tf.GradientTape() as t:
                    y = fn(Xc)
                J = t.jacobian(y, tvars, experimental_use_pfor=pfor,
                               unconnected_gradients=tf.UnconnectedGradients.ZERO)
                return tf.concat([tf.reshape(j, (tf.shape(Xc)[0], -1)) for j in J], axis=1)
            n = int(X.shape[0])
            return np.concatenate([f(X[i:i + chunk]).numpy() for i in range(0, n, chunk)])

        blocks = []
        for fn, X in [(lambda X: model.sample_losses_ge(params, X), ge),
                      (lambda X: model.sample_losses_data(params, X, dw), da)]:
            try:
                blocks.append(jac(fn, X, True))
            except Exception as e:                              # pfor not available for some op
                print("pfor failed -> while_loop jacobian:", type(e).__name__)
                blocks.append(jac(fn, X, False))
        G = np.concatenate(blocks)
        print("G shape:", G.shape)
        v1, v2, Sv, s1, s2 = io.pca_directions(G)
        io.save_pca_info(S.out_dir, Sv, s1, s2)
    else:
        v1, v2 = io.random_directions({k: S.params0[k] for k in names}, names, rng)
    T.lap("directions")

    loss_tf = tf.function(lambda d: model.loss(params, d, lc.include_l2, l2, dw)[0], reduce_retracing=True)
    alphas = np.linspace(lc.range[0], lc.range[1], lc.n_grid)
    betas = np.linspace(lc.range[0], lc.range[1], lc.n_grid)
    Z = np.zeros((alphas.size, betas.size))
    for i, a in enumerate(alphas):
        for j, b in enumerate(betas):
            set_flat(theta0 + lc.scale * (a * v1 + b * v2))
            Z[i, j] = float(loss_tf(data))
        if i % 20 == 0:
            print(f"grid row {i}/{alphas.size}")
    T.lap("loss grid")

    a, b, zmin = io.save_landscape(S.out_dir, alphas, betas, Z, lc.clip_q, lc.z_mode)
    print(f"minimum on grid: {zmin:.6e} at (alpha, beta) = ({a:.4f}, {b:.4f})")
    set_flat(theta0 + lc.scale * (a * v1 + b * v2))
    os.makedirs(os.path.join(S.ckpt_dir, "landscape"), exist_ok=True)
    save_npz(os.path.join(S.ckpt_dir, "landscape", "params.npz"), {k: v.numpy() for k, v in params.items()})


if __name__ == "__main__":
    main()
