# Reproducing the results of the paper

Reference numbers from the runs used for the published version, so that a new run can be checked
against something concrete. All runs below used the PyTorch backend in float64 on one NVIDIA
GH200 MIG slice (2g.24gb).

> **Status.** Everything below is from a completed run except the Kuramoto-Sivashinsky transfer
> (`paper_ks_apply`), which is still running.

## What to run

```bash
python3 GIMLET_torch/train.py --config configs/<case>/paper.yaml
```

Transfer runs read the potential learned by the corresponding training run:

```bash
python3 GIMLET_torch/train.py --config configs/ns2d/apply_cylinder.yaml \
    apply.weights=paper_ns/checkpoints/params.npz
```

Each run writes `loss_Adam.dat`, `loss_BFGS.dat`, `result_train.tsv`, the learned curves
(`dissipation.tsv`, `flow_curve.tsv`, or `free0.tsv` / `free1.tsv` for KS), `config_used.yaml`,
and `checkpoints/`. A `COMPLETE` file marks a finished run.

## Final losses

The `total` column of the last line of `loss_BFGS.dat`, after 100 000 quasi-Newton iterations
(200 000 for KS, 500 000 for the KS transfer).

| Run | Final total | Frozen steps |
|---|---|---|
| `paper_burgers` | 1.467456e-11 | 4.4 % |
| `paper_burgers_apply` | 6.603066e-12 | 0.01 % |
| `paper_ns` | 1.158503e-08 | 0.8 % |
| `paper_ns_apply_cylinder` | 3.185801e-07 | 2.0 % |
| `paper_nonnewton` | 1.448550e-07 | 1.2 % |
| `paper_nonnewton_apply` | 1.485468e-06 | 7.0 % |
| `paper_ks` | -1.373198e+01 (log) | 0 rollbacks |
| `paper_ks_apply` | *pending* | |
| `paper_ns_rotation` | 1.214931e-07 | 0.00 % |

"Frozen steps" is the fraction of quasi-Newton iterations in which `total` did not change at all.
It should stay below a few per cent. A large value means the line search is failing repeatedly,
which in this code was caused by not telling the quasi-Newton optimiser that the residual points
had been resampled (see *Pitfalls* below).

For 1D Burgers the published run reached 2.698e-11 and Table A.3 of the paper quotes 2.743e-11.

## Physical quantities

These are the numbers that matter: the loss only says the PINN fits, while the quantities below
say that what was learned is the physics.

### 1D Burgers — viscosity

```bash
python3 tools/eval_eta_burgers.py paper_burgers
```

| | `eta` over the full range of `u_x` | Exact `D = 0.01 / pi` | Relative difference |
|---|---|---|---|
| `paper_burgers` | 3.1829e-03 ... 3.1833e-03 | 3.18310e-03 | 1.3e-04 |
| `paper_burgers_apply` | the same (potential frozen) | | |

### Navier-Stokes — viscosity and transfer

```bash
python3 tools/eval_viscosity_ns2d.py paper_ns paper_ns_apply_cylinder
```

The viscous force `F = div(dPhi/d grad u)` is fitted to `nu * Laplacian(u)`. Evaluate away from the
walls, and outside the cylinder for the transfer case; binning by shear rate shows whether the
learned fluid is Newtonian.

| | Learned `Re` ratio | `nu` across shear-rate quartiles | Expected | Difference |
|---|---|---|---|---|
| `paper_ns` | 1 (fixed) | 0.002456 ... 0.002485 | 1/400 = 0.0025 | 0.6 ... 1.8 % |
| `paper_ns_apply_cylinder` | **19.8816** | 0.048895 ... 0.050534 | 1/20 = 0.05 | within 2.2 % |

The transfer run freezes the potential learned on the Re 400 cavity, applies it to flow past a
cylinder at Re 20, and recovers the ratio 20 to within 0.6 % on its own.

### Rotated frames sharpen the potential

Running the same cavity with `configs/ns2d/rotation.yaml` — five PINNs, one shared dissipation
potential, the data rotated into five frames 72 degrees apart — gives a visibly better potential
than the single-frame run:

| | `nu` overall | across shear-rate quartiles | difference from 1/400 | non-Newtonian residual |
|---|---|---|---|---|
| `paper_ns` (one frame) | 0.002466 | 0.002456 ... 0.002485 | 0.6 ... 1.8 % | 0.207 |
| `paper_ns_rotation` (five frames) | **0.002497** | **0.002496 ... 0.002498** | **0.12 %** | **0.016** |

The residual is the part of `F` that is not proportional to `Lap u`. With `symmetry: none` a single
frame leaves the null parts of the potential undetermined, and they survive in `F` at the 20 % level.
Requiring one potential to satisfy the equations in five rotated frames removes them: the residual
drops by a factor of 13 and `nu` becomes flat in the shear rate to 0.08 %. That is the quantitative
content of imposing isotropy weakly.

The tool also reports a "non-Newtonian residual" of 0.1 ... 0.2 which does **not** go to zero for a
Newtonian fluid: on an only approximately divergence-free PINN field the gauge parts of the
potential survive in `F`. See [`docs/symmetry.md`](docs/symmetry.md). Flatness of `nu` against the
shear rate is the meaningful test.

### Shear-thinning fluid — flow curve

The ground truth is the `nu` field stored in the data. Compare it with `flow_curve.tsv`:

```bash
python3 tools/check_paper_weights_nonnewton.py    # the published weights, for reference
```

| `gamma_dot` | True `nu` | Published run | A run of this code |
|---|---|---|---|
| 0.30 | 2.181e-03 | −21.6 % | −22.3 % |
| 0.60 | 1.952e-03 | −12.5 % | −12.9 % |
| 1.00 | 1.803e-03 | −5.9 % | −5.9 % |
| 2.00 | 1.643e-03 | +0.4 % | +1.1 % |
| 4.00 | 1.531e-03 | +2.2 % | +3.3 % |
| 8.00 | 1.447e-03 | +1.4 % | +2.3 % |
| 15.0 | 1.395e-03 | +0.4 % | +0.7 % |
| 25.0 | 1.363e-03 | +0.1 % | −0.1 % |

The two agree to 1.1 % at worst. Above `gamma_dot` of about 2 the learned viscosity is within a few
per cent of the truth; below it the curve flattens and underestimates `nu`. That is a property of
the published result, and it has a physical reason: the low-shear region is the core and the
corners of the cavity, where the viscous force `~ nu * gamma_dot` is small and therefore barely
constrains the loss. The median shear rate in the data is 1.30, the 1st percentile 0.054.

The transfer run learns a single number, the Reynolds-number ratio:

| | Learned | Expected | Difference |
|---|---|---|---|
| `paper_nonnewton_apply` | 3.997218 | 400 / 100 = 4 | −0.07 % |

Because the potential is frozen, the relative errors of the transfer run match those of the
training run exactly, which is the cleanest statement of what transfers: one scalar.

### Kuramoto-Sivashinsky — free energies

The check is in `free0.tsv` and `free1.tsv`: the ratio of the third column (`dphi_dq`) to the
fifth (`dphi_dq_true`) should be flat and close to 1. The reference column carries the sign and
the gauge factor, dividing by the mobility of the run, so a run that settles in a different gauge
still gives 1.

```bash
python3 tools/check_free_ks.py paper_ks     # works on a checkpoint of a running job too
```

Our run gives, at 6.7e4 iterations with `M = 5.102711`:

| | learned slope | reference | ratio | spread over q |
|---|---|---|---|---|
| `phi0'` | -7.654510e-02 | -A/M = -7.655244e-02 | +0.9999 | 0.01 % |
| `phi1'` | +2.990688e-04 | +B/M = +2.990330e-04 | +1.0001 | 0.01 % |

`M * phi0'' = -3.905876e-01` against `-A = -3.906250e-01`, a difference of **0.0096 %**.

**The run was stopped at 6.7e4 of the 2e5 iterations of the published schedule, because it had
converged.** Between iterations 59 359 and 64 359 the data term and the mobility were identical to
five digits and the residual rose slightly; the line search was by then spending its whole budget
per step without moving. The constitutive law had stopped improving too: 3e4 further iterations
took `M phi0''` from 0.0137 % to 0.0096 % of the reference. Running the remaining 1.4e5 iterations
costs about 2.5 days of GPU time and changes nothing. The configuration keeps `epochs: 200000`, so
a reader who runs it reaches the same answer, only later.

The gauge our run settles in is not the published one: `M = 5.10` against `M = 7.66`. The gauge is
fixed by `(mean|mu| - 1)^2`, and the mean is taken over residual points that RAD chooses afresh in
every run, so the value of `lambda` is not reproducible. What is reproducible is the gauge-invariant
statement, `M phi0''` against `-A`, which is why the reference column divides by the learned `M`.

Evaluating the published weights the same way gives, with the mobility `M = 7.66260615` that the
published transfer run hard-codes:

| | Learned slope | Reference | Ratio |
|---|---|---|---|
| `phi0'` | −5.097489e-02 | −A/M = −5.097809e-02 | +0.9999 |
| `phi1'` | +1.991220e-04 | +B/M = +1.991332e-04 | +0.9999 |

with `A = 100/16^2` and `B = 100/16^4`, i.e. the gauge is exactly `lambda = 1/M`.
`tools/check_paper_weights_ks.py` reproduces this and also evaluates the residual on the data.

## Settings that matter

Defaults in `base.yaml` are not the published settings. Always start from `paper.yaml`.

| Setting | Why it matters |
|---|---|
| `train.quasi_newton.chunk` | Residual points are resampled by RAD at each chunk boundary, so this is the resampling frequency. 10 000 for Burgers, **1 000** for everything else. |
| `residual.rad.max_loops` | Must exceed `quasi_newton.epochs / chunk`, otherwise resampling stops early. |
| `loss.log_total` | KS minimises `log(total)`, so its `total` column is negative. The other cases do not. |
| `loss.l2`, `loss.l2_scope` | The L2 penalty applies to the PINN weights only. |
| `model.free.convex` | KS only, and `false`. Forcing the free energies to be convex makes the published solution unrepresentable. |
| `physics.train_Re` | True only for the two transfer runs that learn a Reynolds-number ratio. |
| `physics.mobility0`, `train_mobility` | The KS transfer run fixes the mobility at 7.66260615. |

## Pitfalls

**Tell the optimiser when the residual points change.** After RAD resampling, a quasi-Newton
method would otherwise form a curvature pair from a step taken at the old points and a gradient
difference that mixes old and new ones. The loss jumps by orders of magnitude at resampling, so
that pair corrupts the inverse Hessian, the line search then restarts on every iteration, and the
loss can sit frozen for thousands of steps while each iteration costs up to eight function
evaluations instead of one. `torch-ssbroyden` exposes `new_batch()` for this; `GIMLET_torch/train.py`
calls it immediately after resampling. On the KS case this alone took the cost from 0.76 to
0.26 s per iteration.

**The transfer must inherit the mobility, not be told it.** The gauge `G -> lambda G`,
`M -> M/lambda` means a training run's mobility is not reproducible: ours settled at `M = 5.1027`
where the published run gives `7.6626`. Only `M phi0'' = -A` is physical. The original transfer
code hard-codes `7.66260615`, the value its own training produced, and a configuration that copies
that number while freezing free energies from a different run scales the diffusive terms by the
ratio of the two mobilities - a factor of 1.50 here - so the transfer solves a different equation.
Because a configuration should not be able to get this wrong, the mobility is not something the
transfer config has to list: `GIMLET_common/params.py` declares it a companion of `free0`/`free1`
(`COMPANION_SCALARS`), and the loader carries it over with them whichever way `apply.freeze` is
written, printing the inherited value. The symptom, if a setup ever does get this wrong, is
unmistakable: the observation term sits near 0.7 and never moves, where a healthy run reaches 1e-9.

Nothing has to be converted for this: `checkpoints/params.npz` already stores `mobility` alongside
the network weights, so any run of this code, old or new, carries its own gauge. The one case that
needs the number supplied by hand is the paper's own TensorFlow weights, where the mobility lives
in `Model_total` and not in the `.h5`; `tools/convert_tf_weights.py --mobility` exists for that.

**The gauge direction has to be stiff enough to optimise along.** The KS loss is invariant under
`G -> lambda G`, `M -> M / lambda`, and the term `loss.gauge_weight * (mean|mu| - 1)^2` is what
picks one `lambda`. The original code weights it 1e-5, which leaves that direction nearly flat:
the inverse Hessian becomes nearly singular, a quasi-Newton step along it overshoots by orders of
magnitude, and the line search cannot get back. In our runs this ended the training at
`log(total) = -8` every time. Raising the weight to **1e-2** and giving the line search
**`max_eval: 30`** instead of 8 takes the same run past that point with no rollback at all:

| setting | loss after an equal wall-clock budget | rollbacks |
|---|---|---|
| as published (1e-5, max_eval 8) | -7.98 | 1131 |
| mobility frozen instead | +54.97 (diverged) | 1141 |
| **1e-2 and max_eval 30** | **-11.07** | **0** |

The gauge term is zero at the solution, so this changes the path and not the answer: the learned
`M phi0''` moved from -3.885e-01 (0.54 % from the reference) to -3.9017e-01 (0.12 %). Both are
deviations from the published settings and are recorded as such. The transfer run sets
`gauge_weight: 0`, because the original transfer code leaves the gauge term out of its loss
entirely.

**Be able to come back from a blow-up.** With the KS free energies unconstrained (as they must
be), a single quasi-Newton step can send the residual to infinity: in one run the loss went from
`log(total) = -8.1` at iteration 7000 to `+71` at 7250, with `GE = 6.7e+30`, and then never moved
again, because the dense inverse Hessian kept the run pinned at the diverged point for the
remaining 190 000 iterations. Resetting the Hessian is not enough: the parameters themselves have
to be restored. `train.quasi_newton.blowup_guard` keeps the best parameters seen since the last
resampling and rolls back to them whenever the loss rises by more than `blowup_tol` in natural log
(default 6.9, a factor of 1000) or becomes non-finite, resetting the inverse Hessian and
discarding the curvature pair. The reference is re-based after every RAD resampling, because the
loss jumps there for a legitimate reason.

**Guard the inverse Hessian.** It is symmetrised and tested for positive definiteness at each
chunk boundary and reset to the identity if it fails (`train.quasi_newton.hess_guard`), and it is
also reset once per chunk if the loss has not moved for 200 iterations.

**`max_eval`.** Calling `torch-ssbroyden` with `max_iter=1` leaves `max_eval` at 1, which the first
closure evaluation consumes, so no step is ever taken. It is passed explicitly.

**RAD resampling needs room.** Each resampling evaluates `n_points * candidates_factor`
candidates in one batch - 150 000 points for KS - through the fourth-order automatic
differentiation of the residual. That is comfortable on a GPU but not on a CPU with a few GB of
memory, so post-processing or resuming a KS run belongs on a compute node, not on a login node.

**Data layout.** In the KS data, `x = 0` and `x = 2 pi` are the same point (512 samples spaced
`2 pi / 511`). Drop one of them before taking spectral derivatives.
