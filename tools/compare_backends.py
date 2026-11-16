"""Cross-backend consistency check (JAX / PyTorch / TensorFlow).

    python tools/compare_backends.py --config configs/ns2d/base.yaml [--params ckpt.npz] [key=value ...]

For identical data, collocation points and parameters it compares
  * total loss and all sub-losses,
  * the parameter gradient,
  * per-sample gradients used by the loss-landscape PCA (small subsample),
and reports the time of one loss+gradient evaluation per backend.
Backends that are not installed are skipped.
"""
import argparse
import os
import sys
import time

os.environ.setdefault("JAX_ENABLE_X64", "True")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
V2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, V2)

import numpy as np

from GIMLET_common.config import load_config
from GIMLET_common.params import load_npz
from GIMLET_common.runner import Setup


def run_jax(cfg, S, P, n_ps):
    import jax
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree
    from GIMLET_jax.core import Model
    m = Model(cfg, S.box, S.diss_lb, S.diss_ub)
    p = {k: jnp.asarray(v) for k, v in P.items()}
    d = {"ge": jnp.asarray(S.ge), "obs": jnp.asarray(S.data["train"]), "test": jnp.asarray(S.data["test"])}
    f = jax.jit(jax.value_and_grad(lambda q: m.loss(q, d, True, cfg.loss.l2, S.dw), has_aux=True))
    (L, aux), g = f(p)
    jax.block_until_ready(g)
    t = time.perf_counter()
    for _ in range(5):
        (L, aux), g = f(p)
    jax.block_until_ready(g)
    dtm = (time.perf_counter() - t) / 5
    if n_ps <= 0:
        return float(L), [float(x) for x in aux], {k: np.asarray(v) for k, v in g.items()}, np.zeros(0), dtm
    tp = {k: v for k, v in p.items() if k != "log_Re"}
    fx = {"log_Re": p["log_Re"]}
    gv = lambda fn: (lambda *a: ravel_pytree(jax.grad(fn)(tp, *a))[0])
    G1 = jax.vmap(gv(lambda t_, pt: m.sample_loss_ge({**t_, **fx}, pt)))(jnp.asarray(S.ge[0][:n_ps]))
    G2 = jax.vmap(gv(lambda t_, r: m.sample_loss_data({**t_, **fx}, r, S.dw)))(jnp.asarray(S.data["train"][:n_ps]))
    return float(L), [float(a) for a in aux], {k: np.asarray(v) for k, v in g.items()}, np.asarray(jnp.concatenate([G1, G2])), dtm


def run_torch(cfg, S, P, n_ps):
    import torch
    from torch.func import grad, vmap
    from GIMLET_torch.core import Model
    torch.set_default_dtype(torch.float64)
    m = Model(cfg, S.box, S.diss_lb, S.diss_ub)
    p = {k: torch.tensor(v, requires_grad=True) for k, v in P.items()}
    d = {"ge": torch.tensor(S.ge), "obs": torch.tensor(S.data["train"]), "test": torch.tensor(S.data["test"])}

    def vg():
        for v in p.values():
            v.grad = None
        L, aux = m.loss(p, d, True, cfg.loss.l2, S.dw)
        L.backward()
        return L, aux
    L, aux = vg()
    t = time.perf_counter()
    for _ in range(5):
        L, aux = vg()
    dtm = (time.perf_counter() - t) / 5
    g = {k: (v.grad.numpy() if v.grad is not None else np.zeros_like(P[k])) for k, v in p.items()}
    if n_ps <= 0:
        return float(L), [float(x.detach()) for x in aux], g, np.zeros(0), dtm
    names = sorted(k for k in P if k != "log_Re")
    th0 = torch.cat([torch.tensor(P[k]).reshape(-1) for k in names])
    shp = [P[k].shape for k in names]
    fx = {"log_Re": torch.tensor(P["log_Re"])}

    def unr(th):
        out, i = {}, 0
        for k, s in zip(names, shp):
            n = int(np.prod(s))
            out[k] = th[i:i + n].reshape(s)
            i += n
        return {**out, **fx}
    G1 = vmap(grad(lambda th, pt: m.sample_loss_ge(unr(th), pt)), in_dims=(None, 0))(th0, torch.tensor(S.ge[0][:n_ps]))
    G2 = vmap(grad(lambda th, r: m.sample_loss_data(unr(th), r, S.dw)), in_dims=(None, 0))(th0, torch.tensor(S.data["train"][:n_ps]))
    return float(L), [float(a.detach()) for a in aux], g, torch.cat([G1, G2]).detach().numpy(), dtm


def run_tf(cfg, S, P, n_ps):
    import tensorflow as tf
    from GIMLET_tf.core import Model
    m = Model(cfg, S.box, S.diss_lb, S.diss_ub)
    p = {k: tf.Variable(v) for k, v in P.items()}
    keys = list(p)
    d = {"ge": tf.constant(S.ge), "obs": tf.constant(S.data["train"]), "test": tf.constant(S.data["test"])}

    @tf.function
    def vg(d):
        with tf.GradientTape() as t:
            L, aux = m.loss(p, d, True, cfg.loss.l2, S.dw)
        return L, aux, t.gradient(L, [p[k] for k in keys], unconnected_gradients=tf.UnconnectedGradients.ZERO)
    L, aux, g = vg(d)
    t = time.perf_counter()
    for _ in range(5):
        L, aux, g = vg(d)
    dtm = (time.perf_counter() - t) / 5
    if n_ps <= 0:
        return float(L), [float(x) for x in aux], {k: gi.numpy() for k, gi in zip(keys, g)}, np.zeros(0), dtm
    names = sorted(k for k in P if k != "log_Re")
    tv = [p[k] for k in names]

    def jac(fn, X):
        with tf.GradientTape() as t:
            y = fn(X)
        J = t.jacobian(y, tv, unconnected_gradients=tf.UnconnectedGradients.ZERO)
        return tf.concat([tf.reshape(j, (X.shape[0], -1)) for j in J], axis=1).numpy()
    G1 = jac(lambda X: m.sample_losses_ge(p, X), tf.constant(S.ge[0][:n_ps]))
    G2 = jac(lambda X: m.sample_losses_data(p, X, S.dw), tf.constant(S.data["train"][:n_ps]))
    return float(L), [float(a) for a in aux], {k: gi.numpy() for k, gi in zip(keys, g)}, np.concatenate([G1, G2]), dtm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--params", default=None, help="npz with parameters (default: initialisation)")
    ap.add_argument("--n_per_sample", type=int, default=32)
    ap.add_argument("--no-per-sample", action="store_true",
                    help="do not compare per-point gradients for the loss landscape (e.g. unsupported for ks)")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, ["output_dir=/tmp/_compare_backends"] + a.overrides)
    n_ps = 0 if a.no_per_sample else a.n_per_sample
    S = Setup(cfg, verbose=False)
    P = load_npz(a.params) if a.params else S.params0
    res = {}
    for name, fn in [("jax", run_jax), ("torch", run_torch), ("tf", run_tf)]:
        try:
            res[name] = fn(cfg, S, P, n_ps)
        except ImportError as e:
            print(f"{name}: skipped ({e})")
        except NotImplementedError as e:
            print(f"{name}: skipped (unsupported: {e})")
        except Exception as e:                      # noqa: BLE001
            print(f"{name}: failed ({type(e).__name__}: {e})")
    if not res:
        print("no backend could be run")
        return 1
    ref = next(iter(res))
    L0, aux0, g0, G0, _ = res[ref]
    gscale = max(np.abs(v).max() for k, v in g0.items() if k != "log_Re")
    print(f"problem={cfg.problem} symmetry={cfg.model.dissipation.symmetry} frames={S.ge.shape[0]}  (reference: {ref})")
    print(f"{'backend':8s} {'loss':>22s} {'rel.dloss':>10s} {'max rel.dsub':>12s} {'rel.dgrad':>10s} {'rel.dG':>10s} {'t(v&g) ms':>10s}")
    worst = 0.0
    for name, (L, aux, g, G, dtm) in res.items():
        dl = abs(L - L0) / abs(L0)
        ds = max(abs(x - y) / max(abs(y), 1e-300) for x, y in zip(aux, aux0))
        dg = max(np.abs(g[k] - g0[k]).max() for k in g0 if k != "log_Re") / gscale
        dG = 0.0 if G0.size == 0 else np.abs(G - G0).max() / np.abs(G0).max()
        worst = max(worst, dl, ds, dg, dG)
        print(f"{name:8s} {L:22.15e} {dl:10.2e} {ds:12.2e} {dg:10.2e} {dG:10.2e} {dtm * 1e3:10.1f}")
    print("CONSISTENT" if worst < 1e-10 else f"INCONSISTENT (worst relative difference {worst:.2e})")
    return 0 if worst < 1e-10 else 1


if __name__ == "__main__":
    sys.exit(main())
