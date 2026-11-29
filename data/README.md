# The datasets

Seven MATLAB v5 files, 7.6 MB in all. Each holds flat column vectors of the same length, one per
field, so a file is a list of points rather than an array with a grid built into its shape. The
originals of the paper were in several different layouts; the values are unchanged, only the
layout. `tools/unify_data_mat.py` is the converter; the Kuramoto-Sivashinsky field is not
converted from anything but generated outright by `tools/make_ks_data.py`.

Which file a case uses is set by `data.name` in its configuration, and the region actually used is
set by `domain` there, which is not always the whole file (see the cylinder below).

**Nothing reads these files as a grid**, so the order of the points does not matter to a run: the
data loader samples point triples. It matters if you want to reshape one yourself, and the two 1D
families do not agree, because the Burgers files were only renamed from their original layout:

* `01_Burgers/*` — **t outer, x inner**: `u.reshape(n_t, n_x)`.
* `02_KS/KS_etdrk4.mat` — **x outer, t inner**: `u.reshape(n_x, n_t)`.
* the 2D files are unstructured lists; index them by coordinate (`np.searchsorted`), the way
  `tools/check_flow_curve.py` does.

| File | Fields | Points | Grid | Used by |
|---|---|---|---|---|
| `01_Burgers/Burgers_000.mat` | x, t, u | 51 712 | 512 x 101 | `burgers1d/paper.yaml` |
| `01_Burgers/Burgers_001.mat` | x, t, u | 51 712 | 512 x 101 | `burgers1d/apply.yaml` |
| `02_KS/KS_etdrk4.mat` | x, t, u | 128 512 | 512 x 251 | `ks/paper.yaml`, `ks/apply.yaml` |
| `03_NS/CFD_Re400.mat` | x, y, u, v, p | 40 401 | 201 x 201 | `ns2d/paper.yaml`, `ns2d/rotation.yaml` |
| `03_NS/Re20_cylinder.mat` | x, y, u, v, p | 53 700 | unstructured | `ns2d/apply_cylinder.yaml` |
| `04_nonNewton/NN_Re400c.mat` | x, y, u, v, p, nu | 160 801 | 401 x 401 | `nonnewton/paper.yaml` |
| `04_nonNewton/NN_Re100c.mat` | x, y, u, v, p, nu | 160 801 | 401 x 401 | `nonnewton/apply.yaml` |

`p` is the pressure. It is **not** used in the data loss of any case: only the velocity fields are
fitted (section 3.4 of the paper). `nu` is the ground-truth viscosity field of the shear-thinning
fluid; no run reads it, and it is included so that a learned flow curve can be checked against the
truth (`tools/check_flow_curve.py`).

## 1D Burgers

Our own calculation: Fourier spectral method with 512 modes, 4th-order Runge-Kutta with a time
step of 1e-5, stored every 1e-2 for 101 time levels. `x` is 512 uniform points on the periodic
domain [-1, 1), `dx = 1/256`; `t` runs over [0, 1].

The two files differ only in the initial condition, which is what makes the transfer run a
transfer:

* `Burgers_000.mat` — dataset A, `u(x, 0) = -sin(pi x)`, the usual shock-forming case.
* `Burgers_001.mat` — dataset B, `u(x, 0) = exp(-(x - 0.2)^2 / (2 * 0.1^2))`, a Gaussian bump,
  so `u` is non-negative throughout.

Fitting `u_t + a u u_x - D u_xx = 0` to the stored fields, with spectral `x` derivatives and an
8th-order `t` difference, returns `a = 1.000000` and `D = 3.183099e-03` on dataset A with
`R^2 = 1.00000000`, and `a = 0.999992`, `D = 3.183073e-03` on dataset B. The exact viscosity is
`0.01 / pi = 3.183099e-03`, which is what `tools/eval_eta_burgers.py` compares the learned
`eta(u_x)` against.

## Kuramoto-Sivashinsky

The paper took this field from the dataset of

> S. Wang, S. Sankaran and P. Perdikaris, *Respecting causality for training physics-informed
> neural networks*, Computer Methods in Applied Mechanics and Engineering **421** (2024) 116813,
> [doi:10.1016/j.cma.2024.116813](https://doi.org/10.1016/j.cma.2024.116813)

whose data is CC BY-NC-SA 4.0. **The file here is not theirs**: it is written by
`tools/make_ks_data.py`, which solves the same equation from the same initial condition and agrees
with the published dataset to 9.5e-11 over the whole window the paper uses. See `THIRD_PARTY.md`.

It is a chaotic KS solution of

```
u_t + a u u_x + b u_xx + c u_xxxx = 0,   a = 100/16, b = 100/16^2, c = 100/16^4
```

for `u(x, 0) = cos(x) (1 + sin(x))`. Those coefficients are the standard KS equation rescaled from
`x` in [0, 32 pi], `t` in [0, 100] by `X = 16 x`, `T = 100 t`, which leaves `u` itself unscaled.
What is stored is 512 x 251: `x` is 512 points over [0, 2 pi] **inclusive**, so the first and last
column are the same physical point and one of them has to be dropped before taking a periodic
derivative; `t` is 251 uniform levels over [0, 1].

Fitting the equation back out of the stored field, with spectral `x` derivatives and an 8th-order
`t` difference, returns all three coefficients to six digits:

| | fitted / nominal | |
|---|---|---|
| `a` | 0.999999 | `100/16 = 6.25` |
| `b` | 0.999999 | `100/16^2 = 0.390625` |
| `c` | 0.999999 | `100/16^4 = 1.525879e-03` |

with `R^2 = 1.00000000`. A second-order `t` difference instead gives 0.9916 for all three and
`R^2 = 0.9999`: the 0.8 % is the time differencing on `dt = 4e-3`, not the data. That the deficit
is the *same* for all three terms is the signature of an error in `u_t` alone, since it is `u_t`
that the three are fitted against.

The field does not depend on the grid. Running `make_ks_data.py` at N = 511, 512, 1022 and 2044
and comparing Fourier coefficients up to `|k| = 40`, which is well past the dissipation scale
`sqrt(b/c) = 16`, gives the same field to 2.6e-11 at `t = 1` in every case. N = 511 is chosen only
so that the output lands on the stored sample points without interpolation. Re-running the script
reproduces the file shipped here exactly, bit for bit, on the same platform.

The two time slabs the paper calls dataset A and dataset B are cut out of this one field by
`data.t_window`: [0.40, 0.45] for the discovery run, [0.70, 0.80] for the transfer.

## Newtonian fluid

* `CFD_Re400.mat` — dataset A, lid-driven cavity at Re 400, `icoFoam` on OpenFOAM-v2412, the
  square [0, 1] x [0, 1] with 200 x 200 cells, stored at the 201 x 201 nodes. The lid velocity is
  smoothed near the two top corners (Eq. 35 of the paper) to avoid the singularity. The 201
  stored nodes on `y = 1` follow that profile to 3.0e-03, the difference being the finite-volume
  reconstruction from face values to nodes.
* `Re20_cylinder.mat` — dataset B, flow past a cylinder of diameter 1 at Re 20, spectral/hp
  element method in Nektar++, 34 368 quadrilateral elements. **The file holds the whole
  computational domain**, `x` in [-7.5, 22.5] and `y` in [-10, 10], as 53 700 unstructured
  points. The paper uses the sub-region near the cylinder, and so does the configuration:
  `ns2d/apply_cylinder.yaml` sets `domain.x` and `domain.y` to [-2, 2] and excludes the cylinder
  itself with `domain.exclude_circle` (centre 0,0, radius 0.5). 24 936 of the points fall in that
  square.

## Shear-thinning fluid

`NN_Re400c.mat` and `NN_Re100c.mat` — the same cavity at Re 400 (dataset A, discovery) and Re 100
(dataset B, generalisation), computed with `nonNewtonianIcoFoam` on OpenFOAM-v2412 with the same
lid regularisation. Only the velocity fields are used for training.

Both are stored as 401 x 401 nodes, i.e. a 400 x 400 grid, where section 3.5 of the paper says
200 x 200 cells. The viscosity field `nu` runs over [1.303751e-03, 2.500000e-03] at Re 400 and
[5.275474e-03, 1.000000e-02] at Re 100. Its upper end is the zero-shear value and equals `1/Re`
exactly in both files, which is the check that the non-dimensionalisation is the one the paper
describes.
