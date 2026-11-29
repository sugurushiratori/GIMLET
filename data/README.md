# The datasets

Seven MATLAB v5 files, 7.6 MB in all. Each holds flat column vectors of the same length, one per
field, so a file is a list of points rather than an array with a grid built into its shape. The
originals of the paper were in several different layouts; the values are unchanged, only the
layout. `tools/unify_data_mat.py` is the converter; the Kuramoto-Sivashinsky field is not converted from
anything but generated outright by `tools/make_ks_data.py`.

Which file a case uses is set by `data.name` in its configuration, and the region actually used is
set by `domain` there, which is not always the whole file (see the cylinder below).

| File | Fields | Points | Grid | Used by |
|---|---|---|---|---|
| `01_Burgers/Burgers_000.mat` | x, t, u | 51 712 | 512 x 101 | `burgers1d/paper.yaml` |
| `01_Burgers/Burgers_001.mat` | x, t, u | 51 712 | 512 x 101 | `burgers1d/apply.yaml` |
| `02_KS/ks_chaotic.mat` | x, t, u | 128 512 | 512 x 251 | `ks/paper.yaml`, `ks/apply.yaml` |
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

## Kuramoto-Sivashinsky

The paper took this field from the dataset of

> S. Wang, S. Sankaran and P. Perdikaris, *Respecting causality for training physics-informed
> neural networks*, Computer Methods in Applied Mechanics and Engineering **421** (2024) 116813,
> [doi:10.1016/j.cma.2024.116813](https://doi.org/10.1016/j.cma.2024.116813)

whose data is CC BY-NC-SA 4.0. **The file here is not theirs**: it is written by
`tools/make_ks_data.py`, which solves the same equation from the same initial condition and agrees
with the published dataset to 9.5e-11 over the whole window the paper uses. See `THIRD_PARTY.md`.

It is a chaotic KS solution for `phi(x, 0) = cos(x) (1 + sin(x))`, computed with a Fourier spectral
method with 512 modes and 4th-order Runge-Kutta at a time step of 1e-5. What is stored here is
512 x 251: `x` is 512 points over [0, 2 pi] **inclusive**, so the first and last column are the
same physical point and one of them has to be dropped before taking a periodic derivative;
`t` is 251 uniform levels over [0, 1].

Fitting the stored field directly recovers

```
u_t + 6.1972 u u_x + 0.38734 u_xx + 0.001513 u_xxxx = 0      (R^2 = 0.9999)
```

against the nominal `100/16`, `100/16^2` and `100/16^4`, i.e. the standard KS equation rescaled
from `x` in [0, 32 pi], `t` in [0, 100]. All three coefficients come out low by the same 0.84 %,
which is a property of the fit rather than of the data: the three spatial derivatives are spectral
while `u_t` is a second-order difference on `dt = 4e-3`.

The two time slabs the paper calls dataset A and dataset B are cut out of this one field by
`data.t_window`: [0.40, 0.45] for the discovery run, [0.70, 0.80] for the transfer.

## Newtonian fluid

* `CFD_Re400.mat` — dataset A, lid-driven cavity at Re 400, `icoFoam` on OpenFOAM-v2412, the
  square [0, 1] x [0, 1] with 200 x 200 cells, stored at the 201 x 201 nodes. The lid velocity is
  smoothed near the two top corners (Eq. 35 of the paper) to avoid the singularity.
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
200 x 200 cells. The viscosity field `nu` runs over [1.304e-03, 2.500e-03] at Re 400 and
[5.275e-03, 1.000e-02] at Re 100; its upper end is the zero-shear value, 1/Re in each case.
