"""Backend-independent configuration loader (YAML + OmegaConf).

Usage
-----
    cfg = load_config("configs/burgers1d/base.yaml", overrides=["train.adam.epochs=10"])

* A YAML file may inherit another one with the key ``_base_: <relative path>``
  (paths are relative to the file that contains ``_base_``). Several levels are allowed.
* Keys listed in ``PATH_KEYS`` (e.g. ``data.file``) are resolved relative to the
  YAML file that defines them, so a config works from any working directory.
* Command-line overrides use OmegaConf dot-list syntax: ``key.sub=value``.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

from omegaconf import DictConfig, OmegaConf

# keys whose (relative) values are file paths resolved w.r.t. the YAML file defining them
PATH_KEYS = ["data.file", "data_root"]

# ---------------------------------------------------------------------------
# defaults shared by all problems / backends. Problem YAMLs override these.
# ---------------------------------------------------------------------------
_DEFAULTS = """
problem: burgers1d          # burgers1d | ns2d | ks
output_dir: out
data_root: null             # where the data lives. data.name is relative to this.
                            #   A relative path written in a YAML is resolved against that YAML;
                            #   one passed on the command line is resolved against the cwd.
seed: 42
precision: float64

data:
  file: null                # absolute or relative path to the data (not needed if name is used)
  name: null                # path relative to data_root (e.g. 01_Burgers/Burgers_000.mat)
  n_data: 100               # number of training observations
  noise: 0.0                # relative noise (x std of the field)
  split_ratio: 0.9          # train / (train+test)
  t_window: null            # ks: [t0, t1], use only observations in this time window
  box: null                 # [[xmin,xmax],[ymin,ymax]], use only observations in this box (cylinder etc.)
  weighting: none           # none | y_linear  (ns2d: p ~ 1 + 4 (1-y))

domain: {}               # x / y / t, plus exclude_circle: {center: [cx, cy], radius: r} for ns2d

residual:
  n_points: 10000
  num_coordinate: 1         # ns2d only: number of rotated frames (soft isotropy)
  rad:
    enabled: false
    k1: 1.0
    k2: 1.0
    candidates_factor: 3
    max_loops: 100000       # no limit in the original code; 100 cuts a chunked run short
    save_every: 10          # write the resampled residual points to GE_points_*.dat every N loops (0 = never)

model:
  pinn:
    layers: 4
    neurons: 20
    activation: silu        # silu (JAX version) | tanh (the paper's TF version)
    adaptive: true          # true: learn a_l in silu(a_l * (W h + b)) (JAX version); the TF version uses false
    per_frame: false        # ns2d rotated frames: one PINN per frame (the structure of 56_train_rotation72).
                            #   false means a single PINN. Only meaningful when residual.num_coordinate > 1.
  free:                     # ks only: the two free energy functions
    layers: 4
    neurons: 10
    # Whether to impose convexity. The paper's KS uses INN1, which has no softplus constraint
    # and is therefore not convex. KS has a positive (anti-diffusive) u_xx coefficient, so phi0
    # must be concave; forcing convexity makes the published solution unrepresentable.
    convex: false
    u_range: [[-3.0, 3.0]]    # input range of phi0 (u)
    ux_range: [[-20.0, 20.0]] # input range of phi1 (u_x)
  dissipation:
    layers: 4
    neurons: 10
    symmetry: none          # none | even | deviatoric | objective | isotropic  (see docs/symmetry.md)
    grad_range: auto        # auto | [[min,max], ...]
    bounds: symmetric       # symmetric (+-max|grad|, JAX version) | explicit (grad_range as given, the paper's TF version)
    eps: 1.0e-6             # isotropic: gamma_dot_eps = sqrt(gamma_dot^2 + (eps*gd_max)^2)

physics:
  log_Re: 0.0               # Re_ratio = exp(log_Re)
  train_Re: false
  conv_coeff: 1.0           # ks: coefficient a of the convective term (100/16 in the original code)
  mobility0: 1.0            # ks: initial raw parameter of the mobility (M = softplus)
  train_mobility: true      # ks: whether M is learned

loss:
  data_weight: 1.0          # float | auto  (auto = N_data / N_f / std(u_train)^2)
  l2: 1.0e-13               # L2 on weight matrices (quasi-Newton phase only)
  l2_scope: all             # all | pinn   (the paper's TF implementation uses the PINN weights only)
  gauge_weight: 0.0         # ks: weight of (mean|mu| - 1)^2 (1e-5 in the original code)
  log_total: false          # ks: minimise the log of the total loss (as the original code does)
  p_ref: null               # ns2d: [x, y] where p = 0 is imposed

apply:
  enabled: false            # true: freeze a learned functional and apply it to other data (transfer)
  weights: null             # params.npz to freeze from; null means the default file in checkpoint.dir
  freeze: [diss]            # prefixes to freeze: diss | pinn | log_Re

train:
  log_every: 10
  max_seconds: 0            # >0: save at a chunk boundary and stop after this many seconds (for MIG walltimes)
  adam:
    epochs: 1000
    lr: 1.0e-2
    weight_decay: 1.0e-4    # optax.adamw default of the original JAX code
    eps: 1.0e-8
  quasi_newton:
    epochs: 9000
    chunk: 100000           # iterations between checkpoints / RAD
    method: ssbroyden       # ssbroyden | ssbfgs | bfgs
    impl: auto              # auto | torch_ssbroyden | scimba
                            #   auto prefers torch-ssbroyden and falls back to scimba.
                            #   Both can be installed at once, so set it explicitly to pin one.
    block: 1                # torch-ssbroyden: iterations per step() call (1 logs at the same granularity as the paper)
    hess_guard: true        # at each chunk boundary, symmetrise the inverse Hessian and reset it to the identity if not positive definite
                            #   (the same safeguard as the paper's run_train_G.py; false passes it through unchanged)
    blowup_guard: true      # roll back if a single step makes the loss explode: restore the best parameters seen
                            #   so far, reset the inverse Hessian and discard the curvature pair. Without this, one
                            #   bad step ends the run - the optimiser then sits at the diverged point for good.
    blowup_tol: 6.9         # how much worse than the best the loss may get before rolling back, in natural log
                            #   (6.9 = a factor of 1000). Non-finite values always roll back.
    max_eval: 0             # function evaluations the line search may spend per step. 0 means
                            #   max(8, block * 5). A near-singular inverse Hessian makes the first
                            #   trial step enormous, and with too few evaluations the backtracking
                            #   cannot get back to a sane point.
    rtol: 1.0e-14
    atol: 1.0e-14
    return_best: true

checkpoint:
  dir: ${output_dir}/checkpoints
  interval_sec: 1800        # minimum interval [s] between intermediate saves. At a chunk boundary,
                            #   save if this many seconds have passed. The last chunk and a timeout always save.
                            #   The inverse Hessian is dense and large (171 MB for KS, 361 MB for the KS transfer),
                            #   so writing it at every chunk=1000 boundary is wasteful. 0 saves every time.

landscape:
  directions: pca           # pca | random  (filter-normalised random directions)
  max_ge_points: 1000
  max_data_points: 1000
  n_grid: 401
  range: [-1.0, 1.0]
  scale: 1.0
  chunk: 64
  clip_q: 0.999
  z_mode: log               # raw | clip | log
  include_l2: true

evaluation:
  nx: 201
  ny: 201
  n_dissipation: 200

backend:
  jax:
    platform: auto          # auto | cpu | gpu
  torch:
    device: auto            # auto | cpu | cuda
  tf:
    jit_compile: false      # XLA for the TF loss/gradient
    qn_impl: auto           # auto | scipy_patched | numpy
"""


def _load_file(path: Path) -> DictConfig:
    path = Path(path).resolve()
    cfg = OmegaConf.load(path)
    base = cfg.pop("_base_", None)
    # resolve relative file paths w.r.t. this YAML file
    for key in PATH_KEYS:
        val = OmegaConf.select(cfg, key, default=None)
        if isinstance(val, str) and not os.path.isabs(val):
            OmegaConf.update(cfg, key, str((path.parent / val).resolve()), merge=False)
    if base is not None:
        parent = _load_file(path.parent / base)
        cfg = OmegaConf.merge(parent, cfg)
    return cfg


def load_config(path: str | os.PathLike, overrides: Iterable[str] | None = None) -> DictConfig:
    cfg = OmegaConf.merge(OmegaConf.create(_DEFAULTS), _load_file(Path(path)))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    # data_root + data.name -> data.file
    if cfg.data.name is not None:
        root = cfg.data_root
        if root is None:
            raise ValueError("data_root must also be given when data.name is used")
        root = Path(root)
        if not root.is_absolute():
            root = (Path.cwd() / root).resolve()      # relative path given on the command line
        cfg.data.file = str((root / cfg.data.name).resolve())
    _validate(cfg)
    return cfg


def _validate(cfg: DictConfig) -> None:
    assert cfg.problem in ("burgers1d", "ns2d", "ks"), f"unknown problem {cfg.problem}"
    sym = cfg.model.dissipation.symmetry
    from .problem import SYMMETRIES
    assert sym in SYMMETRIES, f"unknown symmetry {sym}"
    if cfg.problem == "burgers1d" and sym in ("deviatoric", "objective"):
        raise ValueError(f"symmetry '{sym}' is defined for ns2d only")
    assert cfg.train.quasi_newton.method in ("ssbroyden", "ssbfgs", "bfgs")
    assert cfg.loss.l2_scope in ("all", "pinn")
    assert cfg.model.dissipation.bounds in ("symmetric", "explicit")
    assert cfg.model.pinn.activation in ("silu", "tanh")
    assert cfg.problem in ("burgers1d", "ns2d", "ks")
    if cfg.problem == "ks":
        assert cfg.data.t_window is None or len(cfg.data.t_window) == 2
    if cfg.apply.enabled:
        bad = [f for f in cfg.apply.freeze
               if f not in ("diss", "pinn", "log_Re", "free0", "free1", "mobility")]
        assert not bad, f"unknown prefix in apply.freeze: {bad}"
        assert cfg.apply.freeze, "apply.enabled requires at least one freeze prefix"
    assert cfg.precision in ("float32", "float64")
    if cfg.data.file is None:
        raise ValueError("data.file must be given")


def add_config_args(parser):
    """Standard CLI: --config <yaml> [key=value ...]"""
    parser.add_argument("--config", required=True, help="YAML config file")
    parser.add_argument("overrides", nargs="*", help="OmegaConf dot-list overrides, e.g. train.adam.epochs=10")
    return parser


def save_config(cfg: DictConfig, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    OmegaConf.save(cfg, os.path.join(out_dir, "config_used.yaml"), resolve=True)
