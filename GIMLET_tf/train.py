"""TensorFlow training driver (Adam(W) -> SS-Broyden / SS-BFGS / BFGS).

    python -m GIMLET_tf.train --config configs/burgers1d/base.yaml [key=value ...]
(run from the v2/ directory)

Quasi-Newton implementation (backend.tf.qn_impl):
  * scipy_patched : a SciPy whose BFGS accepts hess_inv0 / method_bfgs, as the paper's runs used;
                    see THIRD_PARTY.md. Not distributed with this repository.
  * numpy         : GIMLET_common/ssbroyden_np.py (same update formulas as Scimba's SSBroyden)
  * auto          : scipy_patched if available, else numpy
Changes vs. the original SolverSciPy: no second loss evaluation per iteration in the callback
(sub-losses are returned together with loss/gradient), data are tf.function *arguments*.
"""
from __future__ import annotations

import argparse
import inspect
import os
import sys


def _patched_scipy_available():
    try:
        from scipy.optimize import _optimize
        return "method_bfgs" in inspect.signature(_optimize._minimize_bfgs).parameters
    except Exception:
        return False


def main(argv=None):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    from GIMLET_common.config import add_config_args, load_config, save_config
    from GIMLET_common.params import trainable_names

    args = add_config_args(argparse.ArgumentParser()).parse_args(argv)
    cfg = load_config(args.config, args.overrides)

    import numpy as np
    import scipy.optimize
    import tensorflow as tf

    from GIMLET_common.io_utils import format_log, save_loss_history
    from GIMLET_common.problem import loss_labels
    from GIMLET_common.runner import Setup, Timer, write_results
    from GIMLET_common.sampling import eval_grid, rad_points
    from GIMLET_common.ssbroyden_np import ssbroyden_minimize
    from GIMLET_tf.core import Model

    dt = tf.float64 if cfg.precision == "float64" else tf.float32
    print("TensorFlow", tf.__version__, "GPUs:", len(tf.config.list_physical_devices("GPU")))

    S = Setup(cfg)
    save_config(cfg, S.out_dir)
    S.save_inputs()
    model = Model(cfg, S.box, S.diss_lb, S.diss_ub, dtype=dt)
    labels = loss_labels(cfg)
    trainable = set(trainable_names(cfg, list(S.params0)))
    params = {k: tf.Variable(v, dtype=dt, name=k.replace(".", "_"),
                             trainable=k in trainable) for k, v in S.params0.items()}
    tvars = [params[k] for k in S.params0 if k in trainable]
    data = {"ge": tf.constant(S.ge, dt), "obs": tf.constant(S.data["train"], dt),
            "test": tf.constant(S.data["test"], dt)}
    l2, dw = float(cfg.loss.l2), float(S.dw)
    to_np = lambda: {k: v.numpy() for k, v in params.items()}
    jit = bool(cfg.backend.tf.jit_compile)
    T = Timer()

    def make_vg(sw_l2):
        @tf.function(jit_compile=jit, reduce_retracing=True)
        def vg(d):
            with tf.GradientTape() as t:
                loss, aux = model.loss(params, d, sw_l2, l2, dw)
            return loss, t.gradient(loss, tvars), aux
        return vg

    # ------------------------------------------------------------------ Adam(W)
    tc = cfg.train
    # AdamW written out explicitly = optax.adamw / torch.optim.AdamW
    # (keras' Adam applies epsilon to the non-bias-corrected moments -> slightly different path)
    b1, b2, eps_a = 0.9, 0.999, float(tc.adam.eps)
    lr, wd = float(tc.adam.lr), float(tc.adam.weight_decay)
    ms = [tf.Variable(tf.zeros_like(v)) for v in tvars]
    vs = [tf.Variable(tf.zeros_like(v)) for v in tvars]
    step = tf.Variable(0, dtype=tf.int64)
    vg_adam = make_vg(False)

    @tf.function(reduce_retracing=True)
    def adam_step(d):
        loss, g, aux = vg_adam(d)
        step.assign_add(1)
        t = tf.cast(step, dt)
        for var, gi, m, v in zip(tvars, g, ms, vs):
            m.assign(b1 * m + (1.0 - b1) * gi)
            v.assign(b2 * v + (1.0 - b2) * gi * gi)
            upd = (m / (1.0 - b1 ** t)) / (tf.sqrt(v / (1.0 - b2 ** t)) + eps_a) + wd * var
            var.assign_sub(lr * upd)
        return loss, aux

    hist = []
    for ep in range(tc.adam.epochs):
        loss, aux = adam_step(data)
        hist.append([ep, float(loss)] + [float(a) for a in aux])
        if ep % tc.log_every == 0:
            print(format_log(ep, float(loss), labels, aux))
    T.lap("Adam")
    if hist:
        save_loss_history(f"{S.out_dir}/loss_Adam.dat", hist, labels)
    S.save_params(to_np())

    # ------------------------------------------------------------------ quasi-Newton
    qn, rad = tc.quasi_newton, cfg.residual.rad
    vg_qn = make_vg(True)
    shapes = [v.shape for v in tvars]
    sizes = [int(np.prod(s)) for s in shapes]

    def get_flat():
        return np.concatenate([v.numpy().ravel() for v in tvars])

    def set_flat(x):
        i = 0
        for v, s, n in zip(tvars, shapes, sizes):
            v.assign(tf.reshape(tf.constant(x[i:i + n], dt), s))
            i += n

    def fun(x):
        set_flat(x)
        loss, g, aux = vg_qn(data)
        return float(loss), np.concatenate([gi.numpy().ravel() for gi in g]), [float(a) for a in aux]

    res_fn = tf.function(lambda pts: model.residuals(params, pts), reduce_retracing=True)

    def rad_residual(C, fr=0):
        R = res_fn(tf.constant(C, dt))
        return sum(np.abs(r.numpy()) for r in R)

    if S.loaded and rad.enabled:
        data["ge"] = tf.constant(rad_points(cfg, S.rng, rad_residual), dt)

    impl = cfg.backend.tf.qn_impl
    if impl == "auto":
        impl = "scipy_patched" if _patched_scipy_available() else "numpy"
    if qn.method == "bfgs":
        impl = "scipy"
    print("quasi-Newton:", qn.method, "via", impl)

    it, loop, hist, H = tc.adam.epochs, 0, [], None
    total = tc.adam.epochs + qn.epochs
    best = {"f": np.inf, "x": None}

    def record(k, x, f, aux):
        hist.append([rec["it0"] + k, f] + list(aux))
        if qn.return_best and f < best["f"]:
            best["f"], best["x"] = f, x.copy()
        if (rec["it0"] + k) % tc.log_every == 0:
            print(format_log(rec["it0"] + k, f, labels, aux))

    rec = {}
    while it < total:
        n = min(qn.chunk, total - it)
        rec["it0"] = it
        x0 = get_flat()
        if impl == "numpy":
            x, H, _ = ssbroyden_minimize(fun, x0, n, method=qn.method, H0=H, callback=record)
        else:
            last = {}

            def fg(x):
                f, g, aux = fun(x)
                last["aux"] = aux
                return f, g

            def cb(intermediate_result):
                record(k_counter[0], intermediate_result.x, float(intermediate_result.fun), last["aux"])
                k_counter[0] += 1

            k_counter = [0]
            opts = {"maxiter": n, "gtol": 0.0, "xrtol": np.finfo(float).eps}
            if impl == "scipy_patched":
                opts.update({"hess_inv0": H if H is not None else np.eye(sum(sizes)),
                             "method_bfgs": {"ssbroyden": "SSBroyden2", "ssbfgs": "SSBFGS_AB"}[qn.method],
                             "initial_scale": False})
            r = scipy.optimize.minimize(fg, x0, jac=True, method="BFGS", callback=cb, options=opts)
            x = r.x
            H = 0.5 * (r.hess_inv + r.hess_inv.T)
            try:
                np.linalg.cholesky(H)
            except np.linalg.LinAlgError:
                H = None
        set_flat(x)
        it += n
        S.save_params(to_np())
        if loop >= rad.max_loops:
            print("Loop limit exceeded")
            break
        loop += 1
        if rad.enabled and it < total:
            data["ge"] = tf.constant(rad_points(cfg, S.rng, rad_residual), dt)
            np.savetxt(f"{S.out_dir}/GE_points_{it:06d}.dat", data["ge"][0].numpy(), fmt="%.6e", delimiter="\t")
    if qn.return_best and best["x"] is not None:
        set_flat(best["x"])
    T.lap("quasi-Newton")
    if hist:
        save_loss_history(f"{S.out_dir}/loss_BFGS.dat", hist, labels)
    S.save_params(to_np())

    # ------------------------------------------------------------------ outputs
    Xe = eval_grid(cfg)
    Ye = model.predict(params, tf.constant(Xe, dt)).numpy()
    g = float(np.abs(S.data["grad_minmax"]).max())
    q = np.linspace(-g, g, cfg.evaluation.n_dissipation)
    curves = model.dissipation_curve(params, tf.constant(q, dt)).numpy()
    write_results(S, Xe, Ye, q, curves)
    print("done:", S.out_dir)


if __name__ == "__main__":
    main()
