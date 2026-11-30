"""JAX training driver.

    python -m GIMLET_jax.train --config configs/burgers1d/base.yaml [key=value ...]
(run from the v2/ directory)
"""
from __future__ import annotations

import argparse
import os
import sys


def main(argv=None):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from GIMLET_common.config import add_config_args, load_config, save_config
    from GIMLET_common.params import trainable_names

    args = add_config_args(argparse.ArgumentParser()).parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    os.environ["JAX_ENABLE_X64"] = "True" if cfg.precision == "float64" else "False"
    if cfg.backend.jax.platform != "auto":
        os.environ["JAX_PLATFORMS"] = cfg.backend.jax.platform

    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax

    from GIMLET_common.io_utils import format_log, save_loss_history
    from GIMLET_common.problem import loss_labels
    from GIMLET_common.runner import Setup, Timer, write_free_results, write_results
    from GIMLET_common.sampling import eval_grid, rad_points
    from GIMLET_jax.core import Model
    from GIMLET_jax.optim import make_run_chunk, make_solver

    jax.config.update("jax_enable_x64", cfg.precision == "float64")
    print("JAX", jax.__version__, "devices:", jax.devices())

    S = Setup(cfg)
    save_config(cfg, S.out_dir)
    S.save_inputs()
    model = Model(cfg, S.box, S.diss_lb, S.diss_ub)
    labels = loss_labels(cfg)
    dt = jnp.float64 if cfg.precision == "float64" else jnp.float32

    params = {k: jnp.asarray(v, dtype=dt) for k, v in S.params0.items()}
    trainable = set(trainable_names(cfg, list(S.params0)))
    fixed_keys = [k for k in S.params0 if k not in trainable]
    train_p = {k: v for k, v in params.items() if k not in fixed_keys}
    fixed_p = {k: v for k, v in params.items() if k in fixed_keys}
    data = {"ge": jnp.asarray(S.ge, dt), "obs": jnp.asarray(S.data["train"], dt),
            "test": jnp.asarray(S.data["test"], dt)}
    l2, dw = float(cfg.loss.l2), float(S.dw)

    def loss_fn(tp, args):
        d, sw = args
        return model.loss({**tp, **fixed_p}, d, sw, l2, dw)

    T = Timer()
    # ------------------------------------------------------------------ Adam
    tc = cfg.train
    opt = optax.adamw(tc.adam.lr, eps=tc.adam.eps, weight_decay=tc.adam.weight_decay)
    opt_state = opt.init(train_p)

    @jax.jit
    def adam_step(tp, st, d):
        (loss, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(tp, (d, False))
        upd, st = opt.update(g, st, tp)
        return optax.apply_updates(tp, upd), st, loss, aux

    hist_dev = []                       # keep device arrays -> no host sync every epoch
    for ep in range(tc.adam.epochs):
        train_p, opt_state, loss, aux = adam_step(train_p, opt_state, data)
        hist_dev.append((loss, aux))
        if ep % tc.log_every == 0:
            print(format_log(ep, float(loss), labels, aux))
    hist = [[ep, float(l)] + [float(a) for a in ax] for ep, (l, ax) in enumerate(hist_dev)]
    T.lap("Adam")
    if hist:
        save_loss_history(f"{S.out_dir}/loss_Adam.dat", hist, labels)
    S.save_params({k: np.asarray(v) for k, v in {**train_p, **fixed_p}.items()})

    # ------------------------------------------------------------------ quasi-Newton
    qn = tc.quasi_newton
    rad = cfg.residual.rad
    res_jit = jax.jit(lambda p, pts: model.residuals(p, pts))

    def rad_residual(C, fr=0):
        R = res_jit({**train_p, **fixed_p}, jnp.asarray(C, dt))
        return np.asarray(sum(jnp.abs(r) for r in R))

    if S.loaded and rad.enabled:
        data["ge"] = jnp.asarray(rad_points(cfg, S.rng, rad_residual), dt)

    solver = make_solver(qn.method, qn.rtol, qn.atol)
    it, loop, hist = tc.adam.epochs, 0, []
    total = tc.adam.epochs + qn.epochs
    runs = {}
    while it < total:
        n = min(qn.chunk, total - it)
        if n not in runs:                                   # compiled once per chunk length
            runs[n] = make_run_chunk(loss_fn, solver, n, qn.return_best)
        train_p, fh, auxh = runs[n](train_p, (data, True))
        fh, auxh = np.asarray(fh), np.stack([np.asarray(a) for a in auxh], axis=1)
        for i in range(n):
            hist.append([it + i, fh[i]] + auxh[i].tolist())
        print(format_log(it + n - 1, float(fh[-1]), labels, auxh[-1]))
        it += n
        S.save_params({k: np.asarray(v) for k, v in {**train_p, **fixed_p}.items()})
        if loop >= rad.max_loops:
            print("Loop limit exceeded")
            break
        loop += 1
        if rad.enabled and it < total:
            data["ge"] = jnp.asarray(rad_points(cfg, S.rng, rad_residual), dt)
            np.savetxt(f"{S.out_dir}/GE_points_{it:06d}.dat", np.asarray(data["ge"][0]), fmt="%.6e", delimiter="\t")
    T.lap("quasi-Newton")
    if hist:
        save_loss_history(f"{S.out_dir}/loss_BFGS.dat", hist, labels)

    # ------------------------------------------------------------------ outputs
    p = {**train_p, **fixed_p}
    Xe = eval_grid(cfg)
    Ye = np.asarray(jax.jit(model.predict)(p, jnp.asarray(Xe, dt)))
    if cfg.problem == "ks":
        write_free_results(S, Xe, Ye, model, p, lambda a: jnp.asarray(a, dt))
        print("done:", S.out_dir)
        return
    g = float(np.abs(S.data["grad_minmax"]).max())
    q = np.linspace(-g, g, cfg.evaluation.n_dissipation)
    curves = np.asarray(model.dissipation_curve(p, jnp.asarray(q, dt)))
    write_results(S, Xe, Ye, q, curves)
    print("done:", S.out_dir)


if __name__ == "__main__":
    main()
