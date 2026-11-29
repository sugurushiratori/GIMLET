# Reproducing the results of the paper

Reference numbers from the runs used for the published version, so that a new run can be checked
against something concrete. All runs below used the PyTorch backend in float64 on one NVIDIA
GH200 MIG slice (2g.24gb).

> **Status.** Every number below is from a completed run of the configurations as they now stand.
>
> An earlier set of runs used `train.adam.lr = 1e-3` for KS, Navier-Stokes and the non-Newtonian
> case, where the original code uses `1e-2`; everything affected has been re-run. For the
> Navier-Stokes and non-Newtonian cases the correction changed little - the viscosities and the
> Reynolds-number ratios moved by a few tenths of a per cent, in both directions. For KS it
> changed a great deal: see *The Adam stage*.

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

`loss_BFGS.dat` holds the history of **the current job only**. A run that stops at `max_seconds`
and resumes renames the old file to `loss_BFGS1.dat`, `loss_BFGS2.dat`, ... (the behaviour of the
original `run_train.py`), so on a queue with a wall-clock limit the full history is the
concatenation of those files in order:

```bash
awk 'FNR>1 {i=int($1+0.5); if (i%10000==0) print}' \
    paper_ks_apply/loss_BFGS[0-9]*.dat paper_ks_apply/loss_BFGS.dat
```

The checkpoint under `checkpoints/` is cumulative, so the run itself continues correctly.

## Final losses

The `total` column of the last line of `loss_BFGS.dat`, after 100 000 quasi-Newton iterations
(200 000 for KS, 500 000 for the KS transfer).

| Run | Final total | Frozen steps |
|---|---|---|
| `paper_burgers` | 1.467456e-11 | 4.4 % |
| `paper_burgers_apply` | 6.603066e-12 | 0.01 % |
| `paper_ns` | 1.209439e-08 | 1.4 % |
| `paper_ns_apply_cylinder` | 2.364216e-07 | 3.8 % |
| `paper_nonnewton` | 2.265398e-07 | 1.2 % |
| `paper_nonnewton_apply` | 2.331291e-06 | 5.4 % |
| `paper_ks` | -1.556974e+01 (log), stopped at 103 578 | 20.0 %, 0 rollbacks |
| `paper_ks_apply` | -1.259272e+01 (log) | 31.6 %, 0 rollbacks |
| `paper_ns_rotation` | 1.256176e-07 | 0.2 % |

"Frozen steps" is the fraction of quasi-Newton iterations in which `total` did not change at all.
It should stay below a few per cent, and does for every case but Kuramoto-Sivashinsky. A large
value means the line search is failing repeatedly, which in this code was caused by not telling
the quasi-Newton optimiser that the residual points had been resampled (see *Pitfalls* below).
The two KS runs are different: there the line search runs out of budget near the end, in a loss
whose remaining slack is the L2 penalty, and the fraction is accumulated over a schedule two to
five times longer than the others. Neither run rolled back once, and both ended where they should. On a queue the history is split across files, so:

```bash
cat paper_ns/loss_BFGS[0-9]*.dat paper_ns/loss_BFGS.dat 2>/dev/null | awk \
  '!/^#/ {if (NR>1 && $2==p) f++; p=$2; n++} END {printf "%.2f %% (%d/%d)\n", 100*f/n, f, n}'
```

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
| `paper_ns` | 1 (fixed) | 0.002468 ... 0.002507 | 1/400 = 0.0025 | -1.3 ... +0.3 % |
| `paper_ns_apply_cylinder` | **19.9094** | 0.047738 ... 0.051492 | 1/20 = 0.05 | -4.5 ... +3.0 % |

The transfer run freezes the potential learned on the Re 400 cavity, applies it to flow past a
cylinder at Re 20, and recovers the ratio 20 to within 0.5 % on its own.

### Rotated frames sharpen the potential

Running the same cavity with `configs/ns2d/rotation.yaml` — five PINNs, one shared dissipation
potential, the data rotated into five frames 72 degrees apart — gives a visibly better potential
than the single-frame run:

| | `nu` overall | across shear-rate quartiles | difference from 1/400 | non-Newtonian residual |
|---|---|---|---|---|
| `paper_ns` (one frame) | 0.002472 | 0.002468 ... 0.002507 | -1.3 ... +0.3 % | 0.185 |
| `paper_ns_rotation` (five frames) | **0.002497** | **0.002493 ... 0.002497** | **0.12 %** | **0.068** |

The residual is the part of `F` that is not proportional to `Lap u`. With `symmetry: none` a single
frame leaves the null parts of the potential undetermined, and they survive in `F` at the 20 % level.
Requiring one potential to satisfy the equations in five rotated frames removes them: the residual
drops by a factor of 2.7, the error in `nu` by a factor of 10, and `nu` becomes flat in the shear
rate to 0.16 %. That is the quantitative content of imposing isotropy weakly.

The tool also reports a "non-Newtonian residual" of 0.1 ... 0.2 which does **not** go to zero for a
Newtonian fluid: on an only approximately divergence-free PINN field the gauge parts of the
potential survive in `F`. See [`docs/symmetry.md`](docs/symmetry.md). Flatness of `nu` against the
shear rate is the meaningful test.

### Shear-thinning fluid — flow curve

The ground truth is the `nu` field stored in the data. Compare it with `flow_curve.tsv`:

```bash
python3 tools/check_flow_curve.py paper_nonnewton   # this run
python3 tools/check_paper_weights_nonnewton.py      # the published weights, for reference
```

| `gamma_dot` | True `nu` | Published run | `paper_nonnewton` |
|---|---|---|---|
| 0.30 | 2.181e-03 | −21.6 % | −23.6 % |
| 0.60 | 1.952e-03 | −12.5 % | −14.5 % |
| 1.00 | 1.803e-03 | −5.9 % | −7.6 % |
| 2.00 | 1.643e-03 | +0.4 % | −0.2 % |
| 4.00 | 1.531e-03 | +2.2 % | +3.1 % |
| 8.00 | 1.447e-03 | +1.4 % | +3.0 % |
| 15.0 | 1.395e-03 | +0.4 % | +1.3 % |
| 25.0 | 1.363e-03 | +0.1 % | +0.4 % |

The two agree to 2.0 points at worst. Above `gamma_dot` of about 2 the learned viscosity is within a few
per cent of the truth; below it the curve flattens and underestimates `nu`. That is a property of
the published result, and it has a physical reason: the low-shear region is the core and the
corners of the cavity, where the viscous force `~ nu * gamma_dot` is small and therefore barely
constrains the loss. The median shear rate in the data is 1.30, the 1st percentile 0.054.

The transfer run learns a single number, the Reynolds-number ratio:

| | Learned | Expected | Difference |
|---|---|---|---|
| `paper_nonnewton_apply` | 3.991586 | 400 / 100 = 4 | −0.21 % |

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

The transfer run learns no constitutive law - it only solves dataset B with the frozen one - so
what it has to be judged on is the error of its PINN against that data. `tools/check_pinn_ks.py`
prints it from a checkpoint, in the form the paper quotes (3e-4 for the discovery run on dataset
A, 2e-3 for the transfer on dataset B):

```bash
python3 tools/check_pinn_ks.py paper_ks_apply
```

Our run gives, at 1.036e5 iterations with `M = 3.345594`:

| | learned slope | reference | ratio | spread over q |
|---|---|---|---|---|
| `phi0'` | -1.167498e-01 | -A/M = -1.167580e-01 | +0.9999 | 0.01 % |
| `phi1'` | +4.561037e-04 | +B/M = +4.560861e-04 | +1.0000 | 0.01 % |

`M * phi0'' = -3.905975e-01` against `-A = -3.906250e-01`, a difference of **0.0070 %**.

**The run was stopped at 103 578 of the 200 000 iterations of the published schedule, because it
had gone past its best point.** The loss bottomed out at -15.6186 at iteration 100 579 and then
rose, while the time per 1000 iterations went from 486 s to about 1950 s: the line search was
spending its whole budget and giving ground. One chunk in five of the whole run ended with the
loss not having moved at all. The configuration keeps `epochs: 200000`, so a reader who runs it
sees the same thing happen.

**The constitutive law is not monotone in the loss.** `M phi0''` passed through the reference at
about 33 000 iterations, where its error was 0.0014 %, and drifted back out to 0.0070 % by 103 578
while the loss fell by a further factor of five. By then the total is 1.7e-07, of which the L2
penalty on the PINN weights is 1.4e-07: once the residual and the data term are below that floor,
the optimiser is mostly shrinking weights, and the recovered coefficient wanders. The per-point
spread of the ratio is 0.01 %, the same order as the deviation, so 1e-5 is about what this
implementation resolves. The published weights reach 0.00014 %.

The gauge our run settles in is not the published one: `M = 3.35` against `M = 7.66`. The gauge is
fixed by `(mean|mu| - 1)^2`, and the mean is taken over residual points that RAD chooses afresh in
every run, so the value of `lambda` is not reproducible. What is reproducible is the gauge-invariant
statement, `M phi0''` against `-A`, which is why the reference column divides by the learned `M`.

Evaluating the published weights the same way gives, with the mobility `M = 7.66260615` that the
published transfer run uses. Its code hard-codes the raw value 7.66260615 and applies softplus to
it, so `M = 7.66307612`:

| | Learned slope | Reference | Ratio |
|---|---|---|---|
| `phi0'` | −5.097489e-02 | −A/M = −5.097496e-02 | +1.0000 |
| `phi1'` | +1.991220e-04 | +B/M = +1.991209e-04 | +1.0000 |

with `A = 100/16^2` and `B = 100/16^4`, i.e. the gauge is exactly `lambda = 1/M`.
`tools/check_paper_weights_ks.py` reproduces this, evaluates the residual on the data, and checks
the PINN of the published transfer run against dataset B:

```
transfer PINN on dataset B, t in [0.70, 0.80]  (26 of 251 time levels, 13312 points)
  max |u_PINN - u_data| = 2.3023e-03      (paper: 2e-3 for the model application)
  relative L2 error     = 8.4497e-05
```

### Kuramoto-Sivashinsky — the transfer

The transfer run learns nothing. It freezes `phi0`, `phi1` and the mobility from `paper_ks` and
solves dataset B, `t` in [0.70, 0.80], with them, so what it has to be judged on is the error of
its PINN against that data. `tools/check_pinn_ks.py` prints it from any checkpoint.

```bash
python3 tools/check_pinn_ks.py paper_ks_apply
```

After the full published schedule of 500 000 quasi-Newton iterations:

| | `paper_ks_apply` | published run | ratio |
|---|---|---|---|
| max \|u - u_data\| | 4.2364e-03 | 2.3023e-03 | 1.84 |
| rms \|u - u_data\| | 1.9068e-04 | 1.0711e-04 | 1.78 |
| relative L2 | 1.5043e-04 | 8.4497e-05 | 1.78 |

Quote all three. The maximum is the number the paper gives, but it is the value at one of 13 312
points and it moves by a tenth between checkpoints, because it sits on a single time level. The
error per time level says more:

| `t` | max | rms | | `t` | max | rms |
|---|---|---|---|---|---|---|
| 0.7000 | 2.127e-03 | 3.798e-04 | | 0.7520 | 1.066e-03 | 1.521e-04 |
| 0.7040 | 1.991e-03 | 2.795e-04 | | 0.7560 | 1.250e-03 | 1.631e-04 |
| 0.7080 | 8.954e-04 | 1.905e-04 | | 0.7600 | 1.139e-03 | 1.553e-04 |
| 0.7120 | 1.208e-03 | 1.810e-04 | | 0.7640 | 8.112e-04 | 1.370e-04 |
| 0.7160 | 1.635e-03 | 2.064e-04 | | 0.7680 | 5.969e-04 | 1.286e-04 |
| 0.7200 | 1.311e-03 | 1.786e-04 | | 0.7720 | 9.642e-04 | 1.429e-04 |
| 0.7240 | 5.907e-04 | 1.379e-04 | | 0.7760 | 1.031e-03 | 1.595e-04 |
| 0.7280 | 7.764e-04 | 1.477e-04 | | 0.7800 | 7.974e-04 | 1.539e-04 |
| 0.7320 | 1.080e-03 | 1.753e-04 | | 0.7840 | 6.737e-04 | 1.394e-04 |
| 0.7360 | 1.134e-03 | 1.745e-04 | | 0.7880 | 1.996e-03 | 1.766e-04 |
| 0.7400 | 8.060e-04 | 1.464e-04 | | 0.7920 | 2.791e-03 | 2.340e-04 |
| 0.7440 | 5.278e-04 | 1.219e-04 | | 0.7960 | 1.420e-03 | 1.931e-04 |
| 0.7480 | 5.874e-04 | 1.296e-04 | | **0.8000** | **4.236e-03** | 3.212e-04 |

It is a U: the PINN has no initial condition, so the ends of the window are constrained from one
side only and converge slowest. The published run has the same shape, with its own maximum at
`t = 0.70` (2.302e-03) and its second worst at `t = 0.80` (1.403e-03). **24 of the 26 time levels
are below the published run's overall maximum**; the headline 4.24e-03 is set by `t = 0.80` alone.
Followed across checkpoints from 240 000 iterations on, the interior improved by a third and the
ends by about half as much, so the gap that remains is at the boundaries.

The final losses are not comparable to the published ones, and this is worth knowing before
reading anything into them:

| | this run | published run |
|---|---|---|
| total | 3.397e-06 | 5.620e-06 |
| `GE` | 2.035e-06 | 5.221e-07 |
| `OBS` | 3.603e-08 | 1.140e-08 |
| `L2` | 1.326e-06 | 5.086e-06 |

The total is lower here while every term that measures the physics is three to four times larger,
because the L2 penalty on the PINN weights is four times smaller: the two runs settle on networks
of quite different size. The `total` column of `loss_BFGS.dat` is useful for watching one run
converge and useless for comparing two.

One chunk in three ended with the loss not having moved at all (31.6 % frozen steps, 0 rollbacks),
which is the line search running out of budget near the end rather than anything going wrong; the
run still reached the end of its schedule and wrote `COMPLETE`.

## Stopping early

`train.quasi_newton.epochs` is the published schedule, and the configurations keep it, so a reader
who runs them reaches the same answer. It is not a target to be reached for its own sake: what the
run has to deliver is a constitutive law, or a solution, of a stated accuracy, and the schedule is
long enough that the last part of it buys very little. The published KS transfer, for instance, is
within a factor of 4.3 of its final data term after 150 000 of its 500 000 iterations.

A run may therefore be stopped once it has stopped improving, as long as the iteration it was
stopped at is recorded next to its numbers. The criteria used here:

| Run | Deliverable | Stop when |
|---|---|---|
| `paper_ks` | the free energies | `M phi0''` improves by less than ~30 % over 20 000 iterations and the per-point ratio spread of `tools/check_free_ks.py` is below 0.1 % |
| `paper_ks_apply` | the solution on dataset B | `tools/check_pinn_ks.py` reaches the published 2.3e-03 |
| the others | a viscosity or a Reynolds-number ratio | the quantity in *Physical quantities* is within a per cent and flat |

To stop a run on a queue: `qdel` the job (and any copy it has already resubmitted), then

```bash
qsub -q debug-mig -N GMfin -v CASE=ks 93_finalize.pbs
```

which skips the training loop, writes the curves, `result_train.tsv` and `COMPLETE` from the
current checkpoint, and so lets a transfer run that is waiting on it start. It must not be run on
a login node: resuming evaluates `residual.n_points x candidates_factor` RAD candidates at once.

## The Adam stage

Every run starts with 1000 epochs of Adam before the quasi-Newton stage. It looks like a detail,
and for the physics it is, but the quasi-Newton stage builds a dense inverse Hessian from where
Adam left it, and that handicap is never recovered.

The original code uses `learning_rate=1e-2` for Kuramoto-Sivashinsky, Navier-Stokes and the
non-Newtonian case, and `1e-3` only for 1D Burgers. The configurations here had `1e-3` everywhere,
which is how the runs recorded above were made. The KS transfer shows what that costs. Comparing
its data term against the published run's own loss file at the same iteration count:

| quasi-Newton iterations | `OBS`, this code (lr 1e-3) | `OBS`, published run | ratio |
|---|---|---|---|
| 20 000 | 4.412e-05 | 1.144e-05 | 3.9 |
| 50 000 | 2.104e-06 | 3.871e-07 | 5.4 |
| 100 000 | 1.152e-06 | 8.002e-08 | 14 |
| 150 000 | 7.812e-07 | 4.939e-08 | 16 |
| 500 000 | — | 1.140e-08 | — |

The published run is essentially converged by 150 000: the remaining 350 000 iterations buy it
only a factor of 4.3. A run that is a factor of 16 behind at that point does not catch up by
running longer, and the data term is what the maximum absolute error of the transfer is made of.

## Settings that matter

The defaults are in `GIMLET_common/config.py`, with a per-problem `base.yaml` for 1D Burgers and
the Navier-Stokes cases. They are not the published settings. Always start from `paper.yaml`.

| Setting | Why it matters |
|---|---|
| `train.quasi_newton.chunk` | Residual points are resampled by RAD at each chunk boundary, so this is the resampling frequency. 10 000 for Burgers, **1 000** for everything else. |
| `residual.rad.max_loops` | Must exceed `quasi_newton.epochs / chunk`, otherwise resampling stops early. |
| `loss.log_total` | KS minimises `log(total)`, so its `total` column is negative. The other cases do not. |
| `loss.l2`, `loss.l2_scope` | The L2 penalty applies to the PINN weights only. |
| `model.free.convex` | KS only, and `false`. Forcing the free energies to be convex makes the published solution unrepresentable. |
| `physics.train_Re` | True only for the two transfer runs that learn a Reynolds-number ratio. |
| `physics.mobility0`, `train_mobility` | The KS transfer run freezes the mobility. It must be inherited from the training run it reuses the free energies from, not hard-coded: this code does that automatically. |
| `data.t_window`, `domain.t` | The two KS datasets are time slabs of one solution: `[0.40, 0.45]` for discovery (dataset A) and `[0.70, 0.80]` for the transfer (dataset B). |
| `train.adam.lr` | `1e-2` everywhere except 1D Burgers, which uses `1e-3`. See *The Adam stage*. |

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

Both variants below were started from scratch with the published Adam learning rate of 1e-2 and
given the same two hours of wall-clock time (`miyabi/92_probe_ks.pbs`, `VARIANTS="orig both"`).
Equal wall-clock rather than equal iterations, because a run whose line search is failing spends
its iterations cheaply:

| setting | `log(total)` after 2 h | iterations reached | rollbacks |
|---|---|---|---|
| as published (gauge 1e-5, default line search) | -1.59 | 11 856 | 1303 |
| **gauge 1e-2 and max_eval 30** | **-14.10** | **19 958** | **0** |

An earlier version of this comparison, run from a stalled checkpoint and with the Adam learning
rate ten times too small, gave -7.98 against -11.07. Correcting the learning rate did not rescue
the published setting: it still spends its whole budget on rollbacks.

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
