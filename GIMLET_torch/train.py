"""PyTorch training driver (Adam(W) -> SS-Broyden / SS-BFGS from Scimba).

    python -m GIMLET_torch.train --config configs/burgers1d/base.yaml [key=value ...]
(run from the v2/ directory)

Quasi-Newton: ``scimba_torch.optimizers.ssbroyden.SSBroyden`` (method = ssbroyden | ssbfgs);
``method: bfgs`` uses torch.optim.LBFGS (strong Wolfe) as a generic fallback.
The dense inverse-Hessian approximation of SSBroyden lives in the optimizer state and is carried
over between checkpoint chunks (like hess_inv0 in the TF/SciPy version).
"""
from __future__ import annotations

import argparse
import os
import sys


def _new_batch(qopt):
    """Tell the quasi-Newton optimiser that the residual points have been replaced
    (new_batch of torch-ssbroyden).
    Right after the points change, the curvature pair built from s (a step at the old points)
    and y (a gradient difference across old and new) mixes two different objectives. RAD picks
    points with large residuals, so the loss jumps by orders of magnitude and that spurious pair
    corrupts the inverse Hessian, stalling the line search. new_batch() suppresses just that one
    pair while keeping the accumulated curvature.
    """
    fn = getattr(qopt, "new_batch", None)
    if fn is None:
        return False
    fn()
    return True


def _reset_hessian(qopt):
    """Reset the inverse Hessian to the identity and treat the next step as a restart.

    For recovery when the line search keeps returning a zero step length and the loss stops
    moving at all. RAD resampling makes the loss jump by orders of magnitude while the dense
    inverse Hessian still carries the scale of the previous objective, so the step length can
    become so small that nothing is accepted.
    """
    import torch as _t
    st = qopt.state.get(qopt._params[0], {}) if hasattr(qopt, "_params") else {}
    H = st.get("H", st.get("Hk"))
    if H is None or not _t.is_tensor(H) or H.ndim != 2:
        return False
    with _t.no_grad():
        H.copy_(_t.eye(H.shape[0], dtype=H.dtype, device=H.device))
    st["restart"] = True
    return True


def _guard_hessian(qopt):
    """At a chunk boundary, symmetrise the inverse Hessian and reset it to the identity if it is not positive definite.

    The paper's implementation (run_train_G.py) does this at every chunk:
        H0 = ret.hess_inv; H0 = (H0 + H0.T)/2
        try: cholesky(H0)
        except LinAlgError: H0 = np.eye(n)
    v2 does not rebuild the optimiser, so this safeguard was missing.
    Returns: True = reset to the identity / False = left as is / None = implementation has no dense matrix
    """
    import torch as _t
    st = qopt.state.get(qopt._params[0], {}) if hasattr(qopt, "_params") else {}
    H = st.get("H", st.get("Hk"))
    if H is None or not _t.is_tensor(H) or H.ndim != 2:
        return None                                   # L-BFGS and other implementations without a dense matrix
    with _t.no_grad():
        H.copy_((H + H.transpose(0, 1)) * 0.5)
        _, info = _t.linalg.cholesky_ex(H)
        if int(info) != 0:
            H.copy_(_t.eye(H.shape[0], dtype=H.dtype, device=H.device))
            return True
    return False


def _aux(aux):
    """Turn the loss breakdown into plain floats (requires_grad would warn on every call)."""
    import torch as _t
    return [float(a.detach()) if _t.is_tensor(a) else float(a) for a in aux]


def main(argv=None):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from GIMLET_common.config import add_config_args, load_config, save_config
    from GIMLET_common.params import trainable_names

    args = add_config_args(argparse.ArgumentParser()).parse_args(argv)
    cfg = load_config(args.config, args.overrides)

    import numpy as np
    import torch

    from GIMLET_common.io_utils import format_log, save_loss_history
    from GIMLET_common.problem import loss_labels
    from GIMLET_common.runner import Setup, Timer, write_free_results, write_results
    from GIMLET_common.sampling import eval_grid, rad_points
    from GIMLET_torch.core import Model

    dt = torch.float64 if cfg.precision == "float64" else torch.float32
    torch.set_default_dtype(dt)                  # SSBroyden allocates H_k with the default dtype
    dev = cfg.backend.torch.device
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if dev == "auto" else dev
    print("torch", torch.__version__, "device:", dev)

    S = Setup(cfg)
    save_config(cfg, S.out_dir)
    S.save_inputs()
    model = Model(cfg, S.box, S.diss_lb, S.diss_ub, dtype=dt, device=dev)
    labels = loss_labels(cfg)
    T_ = lambda a: torch.as_tensor(a, dtype=dt, device=dev)

    trainable = set(trainable_names(cfg, list(S.params0)))
    params = {k: T_(v).requires_grad_(k in trainable) for k, v in S.params0.items()}
    train_list = [params[k] for k in S.params0 if k in trainable]
    data = {"ge": T_(S.ge), "obs": T_(S.data["train"]), "test": T_(S.data["test"])}
    l2, dw = float(cfg.loss.l2), float(S.dw)
    to_np = lambda: {k: v.detach().cpu().numpy() for k, v in params.items()}
    T = Timer()

    # -------------------------------------------------- resume (for MIG walltimes)
    import json
    import time as _time
    prog_file = os.path.join(cfg.checkpoint.dir, "progress.json")
    prog = {"adam_done": 0, "qn_done": 0, "rad_loops": 0}
    if os.path.exists(prog_file):
        prog.update(json.load(open(prog_file)))
        print(f"resuming: Adam {prog['adam_done']}, quasi-Newton {prog['qn_done']} iterations done")
    budget = float(cfg.train.max_seconds)
    t_start = _time.time()
    out_of_time = lambda: budget > 0 and (_time.time() - t_start) > budget

    def save_progress():
        os.makedirs(cfg.checkpoint.dir, exist_ok=True)
        json.dump(prog, open(prog_file, "w"))

    def finish(done):
        S.save_params(to_np())
        save_progress()
        inc = os.path.join(S.out_dir, "INCOMPLETE")
        com = os.path.join(S.out_dir, "COMPLETE")
        for f in (inc, com):
            if os.path.exists(f):
                os.remove(f)
        open(com if done else inc, "w").write(
            f"adam={prog['adam_done']} qn={prog['qn_done']}\n")
        print(("finished" if done else "out of time: resubmit to continue")
              + f"  (Adam {prog['adam_done']}, quasi-Newton {prog['qn_done']})")

    # ------------------------------------------------------------------ Adam(W)
    tc = cfg.train
    opt = torch.optim.AdamW(train_list, lr=tc.adam.lr, eps=tc.adam.eps, weight_decay=tc.adam.weight_decay)
    hist = []
    for ep in range(prog["adam_done"], tc.adam.epochs):
        opt.zero_grad(set_to_none=True)
        loss, aux = model.loss(params, data, False, l2, dw)
        loss.backward()
        opt.step()
        hist.append([ep, loss.item()] + _aux(aux))
        prog["adam_done"] = ep + 1
        if ep % tc.log_every == 0:
            print(format_log(ep, loss.item(), labels, aux))
        if out_of_time():
            if hist:
                save_loss_history(f"{S.out_dir}/loss_Adam.dat", hist, labels)
            finish(False)
            return
    T.lap("Adam")
    if hist:
        save_loss_history(f"{S.out_dir}/loss_Adam.dat", hist, labels)
    S.save_params(to_np())

    # ------------------------------------------------------------------ quasi-Newton
    qn, rad = tc.quasi_newton, cfg.residual.rad

    def rad_residual(C, fr=0):
        # with per_frame, measure the residual with that frame's PINN
        R = model.residuals_batch(params, T_(C), pre=model.pinn_pre[fr])
        return sum(r.detach().abs() for r in R).cpu().numpy()

    if S.loaded and rad.enabled:
        data["ge"] = T_(rad_points(cfg, S.rng, rad_residual))

    blk = 1
    if qn.method in ("ssbroyden", "ssbfgs"):
        # train.quasi_newton.impl selects the implementation.
        #   auto (default)  : prefer torch-ssbroyden, fall back to scimba
        #   torch_ssbroyden : the lab's public torch-ssbroyden (the default in the public release)
        #   scimba         : scimba_torch.optimizers.ssbroyden
        # Both can be installed at once, so always print which one was used, for reproducibility.
        impl = str(qn.impl)
        assert impl in ("auto", "scimba", "torch_ssbroyden"), f"unknown qn.impl {impl}"
        use_lab = impl != "scimba"
        if use_lab:
            try:
                from torch_ssbroyden import SSBroyden
            except ModuleNotFoundError:
                if impl == "torch_ssbroyden":
                    raise
                use_lab = False
        if use_lab:                                        # lab package (public)
            blk = max(1, int(qn.block))
            # max_eval defaults to max_iter*5//4, which is 1 when blk=1: the first closure()
            # consumes it and no step is taken. Pass it explicitly, allowing for the line search.
            qopt = SSBroyden(train_list, lr=1.0, max_iter=blk, max_eval=(int(qn.max_eval) if int(getattr(qn, 'max_eval', 0) or 0) > 0 else max(8, blk * 5)),
                             tolerance_grad=float(qn.atol), tolerance_change=0.0,
                             update=qn.method)
            print(f"quasi-Newton = {qn.method} (torch-ssbroyden, block={blk})")
        else:
            from scimba_torch.optimizers.ssbroyden import SSBroyden
            qopt = SSBroyden(train_list, lr=1.0, tolerance_grad=float(qn.atol), method=qn.method)
            st = qopt.state[qopt._params[0]]
            st["Hk"] = st["Hk"].to(device=dev, dtype=dt)   # Scimba allocates H_k on the CPU
            print(f"quasi-Newton = {qn.method} (scimba_torch)")
    else:
        qopt = torch.optim.LBFGS(train_list, lr=1.0, max_iter=1, history_size=100,
                                 line_search_fn="strong_wolfe", tolerance_grad=float(qn.atol))
    last = {}

    def closure():
        qopt.zero_grad(set_to_none=True)
        loss, aux = model.loss(params, data, True, l2, dw)
        loss.backward()
        last["f"], last["aux"] = loss.item(), _aux(aux)
        return loss

    qn_state = os.path.join(cfg.checkpoint.dir, "qn_state.pt")
    if prog["qn_done"] > 0 and os.path.exists(qn_state):
        try:
            qopt.load_state_dict(torch.load(qn_state, map_location=dev, weights_only=False))
            print("loaded the quasi-Newton state (inverse Hessian)")
            if S.loaded and rad.enabled and not _new_batch(qopt):
                print("  note: this implementation has no new_batch(), so the curvature pair "
                      "straddling a resampling cannot be discarded")
        except Exception as e:                       # start from the identity if the shape changed
            print("could not load the quasi-Newton state:", e)

    stall = {"f": float("nan"), "n": 0, "reset": False}
    ckpt = {"t": _time.time(), "first_hist": True}
    ckpt_sec = float(cfg.checkpoint.interval_sec)

    def save_hist():
        """Overwrite loss_BFGS.dat, keeping a backup of an existing file once per run."""
        if not hist:
            return
        save_loss_history(f"{S.out_dir}/loss_BFGS.dat", hist, labels, backup=ckpt["first_hist"])
        ckpt["first_hist"] = False

    def save_ckpt():
        S.save_params(to_np())
        save_progress()
        torch.save(qopt.state_dict(), qn_state)
        save_hist()
        ckpt["t"] = _time.time()

    chunk_t0 = _time.time()
    it, loop, hist = tc.adam.epochs + prog["qn_done"], prog["rad_loops"], []
    total = tc.adam.epochs + qn.epochs
    best_f, best_p = np.inf, None

    # Divergence guard. One bad quasi-Newton step can send the loss to infinity, and the dense
    # inverse Hessian then keeps the run pinned at that point for the rest of the job. Keep the
    # best parameters seen so far and go back to them if that happens.
    guard_on = bool(getattr(qn, "blowup_guard", True))
    blow_tol = float(getattr(qn, "blowup_tol", 6.9))
    log_total = bool(cfg.loss.log_total)
    guard = {"f": None, "p": None, "n": 0}

    def how_much_worse(f):
        """How far above the best the loss is, in natural log. inf for a non-finite loss."""
        if not np.isfinite(f):
            return float("inf")
        if guard["f"] is None:
            return 0.0
        if log_total:
            return f - guard["f"]                      # the loss is already a log
        return np.log(max(f, 1e-300)) - np.log(max(guard["f"], 1e-300))

    while it < total:
        n = min(qn.chunk, total - it)
        done = 0
        early = False
        while done < n:
            qopt.step(closure)
            done = min(n, done + blk)
            prog["qn_done"] = it + done - tc.adam.epochs
            hist.append([it + done - 1, last["f"]] + last["aux"])
            # has the line search stalled? (consecutive iterations where the loss does not move at all)
            if last["f"] == stall["f"]:
                stall["n"] += 1
                if stall["n"] == 200 and not stall["reset"]:
                    stall["reset"] = True
                    ok = _reset_hessian(qopt)
                    print(f"  iter {it + done - 1}: the loss has not moved for 200 iterations, "
                          + ("so the inverse Hessian was reset to the identity" if ok else
                             "recovery was attempted but this implementation has no dense matrix"))
            else:
                stall["n"] = 0
            stall["f"] = last["f"]
            if guard_on:
                worse = how_much_worse(last["f"])
                if worse > blow_tol and guard["p"] is not None:
                    with torch.no_grad():
                        for v, b in zip(train_list, guard["p"]):
                            v.copy_(b)
                    _reset_hessian(qopt)
                    _new_batch(qopt)
                    guard["n"] += 1
                    print(f"  iter {it + done - 1}: the loss blew up ({last['f']:.6e} against a best of "
                          f"{guard['f']:.6e}); rolled back to the best parameters and reset the inverse "
                          f"Hessian (rollback {guard['n']} in this chunk)", flush=True)
                    last["f"] = guard["f"]
                    stall["f"] = float("nan")
                    stall["n"] = 0
                    if guard["n"] >= 3:
                        print("  three rollbacks in this chunk: resampling the residual points early",
                              flush=True)
                        n, early = done, True
                        break
                elif np.isfinite(last["f"]) and (guard["f"] is None or last["f"] < guard["f"]):
                    guard["f"] = last["f"]
                    guard["p"] = [v.detach().clone() for v in train_list]
            if qn.return_best and last["f"] < best_f:
                best_f, best_p = last["f"], [v.detach().clone() for v in train_list]
            if ((it + done - 1) // max(1, tc.log_every)) != ((it + done - 1 - blk) // max(1, tc.log_every)):
                print(format_log(it + done - 1, last["f"], labels, last["aux"]))
            if out_of_time():
                print(format_log(it + done - 1, last["f"], labels, last["aux"]))
                prog["rad_loops"] = loop
                save_ckpt()
                finish(False)
                return
        if stall["n"] > 200:
            print(f"  warning: the loss did not move until the end of the chunk "
                  f"({stall['n']} consecutive iterations, {stall['f']:.6e}). Treat the result with suspicion.")
        stall["reset"] = False          # attempt recovery once per chunk
        guard["n"] = 0                  # rollbacks are counted per chunk
        it += n
        if early:
            print(f"  chunk cut short at iteration {it} after the rollbacks", flush=True)
        _now = _time.time()
        print(f"### chunk {it}  {_time.strftime('%H:%M:%S')}  "
              f"this chunk {_now - chunk_t0:7.1f} s  total {(_now - t_start) / 3600:5.2f} h  "
              f"loss {last['f']:.6e}", flush=True)
        chunk_t0 = _now
        if qn.hess_guard:
            if _guard_hessian(qopt):
                print(f"  iter {it}: the inverse Hessian was not positive definite and was reset to the identity")
        prog["rad_loops"] = loop
        if it >= total or ckpt_sec <= 0 or (_now - ckpt["t"]) >= ckpt_sec:
            save_ckpt()
        if loop >= rad.max_loops:
            print("Loop limit exceeded")
            break
        loop += 1
        if rad.enabled and it < total:
            data["ge"] = T_(rad_points(cfg, S.rng, rad_residual))
            _new_batch(qopt)          # do not let a curvature pair straddle the old and new points
            # RAD picks the points with the largest residuals, so the loss legitimately jumps at a
            # resampling. Re-base the divergence guard on the new point set instead of treating
            # that jump as a blow-up; the next iteration sets the new reference.
            guard["f"] = None
            if rad.save_every and (loop - 1) % int(rad.save_every) == 0:
                np.savetxt(f"{S.out_dir}/GE_points_{it:06d}.dat", data["ge"][0].cpu().numpy(),
                           fmt="%.6e", delimiter="\t")
    if qn.return_best and best_p is not None:
        with torch.no_grad():
            for v, b in zip(train_list, best_p):
                v.copy_(b)
    T.lap("quasi-Newton")
    if hist:
        save_hist()
    S.save_params(to_np())
    prog["qn_done"] = qn.epochs
    finish(True)

    # ------------------------------------------------------------------ outputs
    with torch.no_grad():
        Xe = eval_grid(cfg)
        Ye = model.predict(params, T_(Xe)).cpu().numpy()
    pd = {k: v.detach() for k, v in params.items()}
    if cfg.problem == "ks":
        write_free_results(S, Xe, Ye, model, pd, T_)
    else:
        g = float(np.abs(S.data["grad_minmax"]).max())
        q = np.linspace(-g, g, cfg.evaluation.n_dissipation)
        curves = model.dissipation_curve(pd, T_(q)).cpu().numpy()
        write_results(S, Xe, Ye, q, curves)
    print("done:", S.out_dir)


if __name__ == "__main__":
    main()
