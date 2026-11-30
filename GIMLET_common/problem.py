"""Problem-level constants shared by all backends."""
import numpy as np

SYMMETRIES = ("none", "even", "deviatoric", "objective", "isotropic")


def loss_labels(cfg):
    if cfg.problem == "ks":
        return ["GE", "OBS", "Gave", "Test", "L2", "M"]
    if cfg.problem == "burgers1d":
        return ["GE", "OBS", "Test", "L2", "Re"]
    return ["GE", "OBS", "PR", "Test", "L2", "Re"]


def effective_symmetry(cfg):
    """In 1D, 'isotropic' carries no extra information beyond parity -> treated as 'even'."""
    sym = cfg.model.dissipation.symmetry
    if cfg.problem == "burgers1d" and sym == "isotropic":
        return "even"
    return sym


# Decomposition of the 2D velocity gradient  q = (u_x, u_y, v_x, v_y):
#   theta = u_x + v_y            (dilatation; pressure gauge -> never observable)
#   d1 = (u_x - v_y)/2, d2 = (u_y + v_x)/2   (deviatoric strain rate D')
#   omega = (v_x - u_y)/2        (spin)
#   gamma_dot = sqrt(2 D':D') = 2 sqrt(d1^2 + d2^2)
FEATURES_2D = {
    "d1": [0.5, 0.0, 0.0, -0.5],
    "d2": [0.0, 0.5, 0.5, 0.0],
    "omega": [0.0, -0.5, 0.5, 0.0],
}


def dissipation_structure(cfg):
    """How Phi is built from q.  Returns (kind, A):
      kind = 'shift'  : Phi = h(Aq) - h(0) - grad h(0).(Aq)          (A=None -> identity)
             'even'   : Phi = [h(q) + h(-q)]/2 - h(0)
             'radial' : Phi = chi(sqrt(gd^2+eps^2)) - chi(eps),  chi(r) = [h(r)+h(-r)]/2
    Stage 0 none (q) -> stage 1 deviatoric (d1,d2,omega) -> stage 2 objective (d1,d2)
    -> stage 3 isotropic (gamma_dot).  Every stage keeps Phi convex in q (linear features /
    radial composition), Phi(0)=0 and grad Phi(0)=0."""
    sym = effective_symmetry(cfg)
    if sym == "none":
        return "shift", None
    if sym == "even":
        return "even", None
    if sym == "isotropic":
        return "radial", None
    if cfg.problem != "ns2d":
        raise ValueError(f"symmetry '{sym}' is defined for ns2d only")
    rows = ["d1", "d2", "omega"] if sym == "deviatoric" else ["d1", "d2"]
    return "shift", np.array([FEATURES_2D[r] for r in rows])


def diss_input_dim(cfg):
    kind, A = dissipation_structure(cfg)
    if kind == "radial":
        return 1
    if A is not None:
        return A.shape[0]
    return 1 if cfg.problem in ("burgers1d", "ks") else 4
