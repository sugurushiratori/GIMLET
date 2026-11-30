"""Quasi-Newton solvers for the JAX backend.

* If the installed optimistix provides ``AbstractSSBroyden`` / ``AbstractSSBFGS``, those solver
  classes are used (SS-Broyden / SS-BFGS + Zoom line search), as in the original code.
* Otherwise falls back to ``optimistix.BFGS`` with a warning. A fork providing them is at
  https://github.com/sugurushiratori/optimistix/tree/ss-optimistix (see install/README.md).

``run_chunk`` replaces the original ``solve_with_history``:
  * the loss history is read from the solver state (f_info.f / aux of the accepted point)
    -> no extra loss evaluation per step (original: +1 forward pass per step);
  * the best-so-far point is tracked inside the scan and returned when ``return_best``
    (the original wrapped BestSoFarMinimiser but returned the last iterate of the scan);
  * the data are an *argument* of the jitted function, so RAD resampling or a new chunk
    does not trigger re-compilation and the arrays are not baked into the XLA program.
Note: one optimistix "step" = one line-search trial (function+gradient evaluation).
"""
from __future__ import annotations

import warnings
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import optimistix as optx


def make_solver(method: str, rtol: float, atol: float):
    if method in ("ssbroyden", "ssbfgs"):
        name = "AbstractSSBroyden" if method == "ssbroyden" else "AbstractSSBFGS"
        base = getattr(optx, name, None)
        if base is not None:
            class _SS(base):
                rtol: float
                atol: float
                norm: Callable = optx.max_norm
                use_inverse: bool = True
                search: optx.AbstractSearch = optx.Zoom(initial_guess_strategy="keep")
                descent: optx.AbstractDescent = optx.NewtonDescent()
                verbose: frozenset = frozenset()
            return _SS(rtol=rtol, atol=atol)
        warnings.warn(f"optimistix without SS-Broyden/SS-BFGS support: '{method}' falls back to optx.BFGS")
    return optx.BFGS(rtol=rtol, atol=atol)


def make_run_chunk(loss_fn, solver, n_steps: int, return_best: bool):
    """loss_fn(params_trainable, args) -> (loss, aux).  Returns jitted
    run(params, args) -> (params_out, f_hist (n_steps,), aux_hist)."""

    @eqx.filter_jit
    def run(y0, args):
        f_struct, aux_struct = jax.eval_shape(lambda: loss_fn(y0, args))
        state = solver.init(loss_fn, y0, args, {}, f_struct, aux_struct, frozenset())
        f0, aux0 = loss_fn(y0, args)

        def body(carry, _):
            y, st, best_y, best_f = carry
            y, st, _aux = solver.step(loss_fn, y, args, {}, st, frozenset())
            f, aux = st.f_info.f, st.aux
            better = f < best_f
            best_y = jax.tree.map(lambda a, b: jnp.where(better, a, b), y, best_y)
            best_f = jnp.where(better, f, best_f)
            return (y, st, best_y, best_f), (f, aux)

        (y, _, best_y, _), (fh, auxh) = jax.lax.scan(body, (y0, state, y0, f0), None, length=n_steps)
        return (best_y if return_best else y), fh, auxh

    return run
