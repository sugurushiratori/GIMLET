"""Backend-neutral parameter layout, initialisation and (de)serialisation.

Every backend stores its trainable parameters under the *same names and shapes*
(weight matrices are (out, in) like ``equinox.nn.Linear`` / ``torch.nn.Linear``).
This makes it possible to
  * start the three implementations from bit-identical initial weights,
  * move a trained model from one backend to another (``.npz``),
  * check cross-backend consistency of the loss (tools/compare_backends.py).

PINN   (JAX-aligned: Linear + adaptive SiLU  silu(a * z), Glorot-normal weights, 0.1|b|)
    pinn.W{l} (N, n_in) / pinn.b{l} (N,) / pinn.a{l} (1,)     l = 0..L-1
    pinn.Wout (n_out, N) / pinn.bout (n_out,)
Dissipation ICNN (FCINN of the original code)
    diss.Wx{l} (N, d) / diss.bx{l} (N,)          l = 0..L-1   (unconstrained "W route")
    diss.Wz{l} (N, N)                             l = 1..L-1   (raw; softplus(.) >= 0, "Y route")
    diss.Wout  (1, N)                                           (raw; softplus(.) >= 0)
Scalars
    log_Re ()                                     Re_ratio = exp(log_Re)
"""
from __future__ import annotations

import numpy as np

_TRUNC_STD = 0.87962566103423978  # std of N(0,1) truncated to [-2, 2]  (as jax variance_scaling)


def _glorot_truncated(rng, n_out, n_in):
    std = np.sqrt(2.0 / (n_in + n_out)) / _TRUNC_STD
    w = rng.standard_normal((n_out, n_in))
    bad = np.abs(w) > 2.0
    while bad.any():
        w[bad] = rng.standard_normal(bad.sum())
        bad = np.abs(w) > 2.0
    return w * std


def _uniform_linear(rng, n_out, n_in, bias=True):
    lim = 1.0 / np.sqrt(n_in)
    W = rng.uniform(-lim, lim, (n_out, n_in))
    b = rng.uniform(-lim, lim, (n_out,)) if bias else None
    return W, b


def pinn_io(problem):
    return (2, 1) if problem in ("burgers1d", "ks") else (2, 3)


from .problem import diss_input_dim  # noqa: E402  (re-exported)


def n_frames(cfg):
    """Number of frames in which the residual is evaluated (> 1 only for ns2d rotated frames)."""
    return int(cfg.residual.num_coordinate) if cfg.problem == "ns2d" else 1


def pinn_prefixes(cfg):
    """PINN prefixes. With per_frame, one per frame (the structure of the paper's rotation run)."""
    if cfg.problem == "ns2d" and cfg.model.pinn.per_frame and n_frames(cfg) > 1:
        return [f"pinn{j}" for j in range(n_frames(cfg))]
    return ["pinn"]


def init_params(cfg, rng: np.random.Generator) -> dict:
    p = {}
    n_in, n_out = pinn_io(cfg.problem)
    L, N = cfg.model.pinn.layers, cfg.model.pinn.neurons
    sizes = [n_in] + [N] * L
    for pre in pinn_prefixes(cfg):
        for l in range(L):
            p[f"{pre}.W{l}"] = _glorot_truncated(rng, sizes[l + 1], sizes[l])
            _, b = _uniform_linear(rng, sizes[l + 1], sizes[l])
            p[f"{pre}.b{l}"] = 0.1 * np.abs(b)
            if cfg.model.pinn.adaptive:
                p[f"{pre}.a{l}"] = np.ones((1,))
        p[f"{pre}.Wout"] = _glorot_truncated(rng, n_out, N)
        _, b = _uniform_linear(rng, n_out, N)
        p[f"{pre}.bout"] = 0.1 * np.abs(b)

    if cfg.problem == "ks":
        L, N = cfg.model.free.layers, cfg.model.free.neurons
        for j in (0, 1):
            _init_icnn(p, rng, f"free{j}", 1, L, N, convex=bool(cfg.model.free.convex))
        p["mobility"] = np.array(float(cfg.physics.mobility0))
    else:
        _init_icnn(p, rng, "diss", diss_input_dim(cfg),
                   cfg.model.dissipation.layers, cfg.model.dissipation.neurons)

    p["log_Re"] = np.array(float(cfg.physics.log_Re))
    return p


def _glorot_uniform(rng, n_out, n_in):
    """Keras Dense default (glorot_uniform)."""
    lim = np.sqrt(6.0 / (n_in + n_out))
    return rng.uniform(-lim, lim, (n_out, n_in))


def _init_icnn(p, rng, pre, d, L, N, convex=True):
    """convex=True: Wz / Wout are passed through softplus (FCINN).
    convex=False: used raw (INN1 of the paper's KS code). Initialisation follows the Keras Dense defaults.
    """
    for l in range(L):
        if convex:
            W, b = _uniform_linear(rng, N, d)
        else:
            W, b = _glorot_uniform(rng, N, d), np.zeros(N)
        p[f"{pre}.Wx{l}"], p[f"{pre}.bx{l}"] = W, b
    for l in range(1, L):
        p[f"{pre}.Wz{l}"] = (rng.standard_normal((N, N)) * 0.5 - 3.0 if convex
                             else _glorot_uniform(rng, N, N))
    p[f"{pre}.Wout"] = (rng.standard_normal((1, N)) * 0.5 - 3.0 if convex
                        else _glorot_uniform(rng, 1, N))


# Scalars that are physically inseparable from a learned function: freezing the function while
# taking the scalar from somewhere else changes the equation. For ks the loss is invariant under
# G -> lambda G, M -> M/lambda, so the mobility a run settles on is a gauge choice and only the
# product M phi0'' is physical. The transfer therefore has to inherit it with the free energies.
COMPANION_SCALARS = {"ks": {"free0": ("mobility",), "free1": ("mobility",)}}


def companion_scalars(cfg, frozen):
    """Scalars that must be carried over together with the frozen prefixes."""
    table = COMPANION_SCALARS.get(cfg.problem, {})
    out = []
    for f in frozen:
        for k in table.get(f, ()):
            if k not in out:
                out.append(k)
    return out


def frozen_prefixes(cfg):
    """Prefixes frozen in apply mode (log_Re is a key, not a prefix)."""
    if not cfg.apply.enabled:
        return ()
    return tuple(cfg.apply.freeze)


def is_frozen(cfg, k):
    for f in frozen_prefixes(cfg):
        if k == f or k.startswith(f + "."):
            return True
        # with per_frame, "pinn" must also match pinn0, pinn1, ...
        if f == "pinn" and k.split(".")[0].startswith("pinn"):
            return True
    return False


def trainable_names(cfg, names):
    out = []
    for k in names:
        if k == "log_Re" and not cfg.physics.train_Re:
            continue
        if k == "mobility" and not cfg.physics.train_mobility:
            continue
        if is_frozen(cfg, k):
            continue
        out.append(k)
    return out


def l2_names(names):
    """Parameters entering the L2 penalty: matrices only (ndim >= 2), as in the original code."""
    return [k for k in names if (".W" in k)]


def save_npz(path, params: dict):
    np.savez(path, **{k: np.asarray(v) for k, v in params.items()})


def load_npz(path) -> dict:
    with np.load(path) as f:
        return {k: f[k].astype(np.float64) for k in f.files}
