# Symmetry ladder and gauge freedom of the dissipation potential

This note documents the `model.dissipation.symmetry` option and the gauge freedoms that
make some parts of a learned potential unobservable. It replaces the internal lab manual
referred to in some source comments.

## The ladder

The dissipation potential `Phi` is built from an input-convex neural network `h` applied to
features of the velocity gradient `L = grad u`, with `q = (u_x, u_y, v_x, v_y)`. Each stage
restricts the admissible functions further while keeping `Phi` convex in `q`, because every
stage composes `h` with a **linear** feature map (or, for `isotropic`, with a norm).

| `symmetry` | features fed to `h` | what it imposes |
|---|---|---|
| `none` | `q` itself | nothing beyond convexity |
| `even` | `q` and `-q` symmetrised | `Phi(q) = Phi(-q)` |
| `deviatoric` | `d1 = (u_x - v_y)/2`, `d2 = (u_y + v_x)/2`, `omega = (v_x - u_y)/2` | no dependence on `tr L` (incompressibility) |
| `objective` | `d1`, `d2` | additionally frame indifference (no spin dependence) |
| `isotropic` | `gamma_dot = sqrt((u_x - v_y)^2 + (u_y + v_x)^2 + eps^2)` | additionally isotropy |

In 1D (`burgers1d`) `isotropic` carries no information beyond parity and is treated as `even`.

`Phi` is normalised so that `Phi(0) = 0` and `grad Phi(0) = 0`:

```
kind = "shift"  : Phi = h(Aq) - h(0) - grad h(0) . (Aq)      (A = None means identity)
kind = "even"   : Phi = [h(q) + h(-q)]/2 - h(0)
kind = "radial" : Phi = [h(gamma_dot) + h(-gamma_dot)]/2 - chi_eps
```

## Gauge freedom

Only the viscous force

```
F_i(x) = d_j ( dPhi / dL_ij )
```

enters the momentum equation, so on a divergence-free field several additions to `Phi` are
invisible. `tests/test_gauge_ns2d.py` checks all of these numerically:

1. `Phi + c det L` — `det L` is a null Lagrangian, `F` is unchanged.
2. `Phi + (tr L) h(L)` — the change is a pure gradient, absorbed by the pressure.
3. `Phi + omega^2` and `Phi + |d|^2` give the same `F` (because `omega^2 = det L + |d|^2 - (tr L)^2/4`).
4. `Phi + omega^4` **does** change `F` with a non-zero curl: quartic spin dependence is observable.

Two consequences for interpreting results:

* With `symmetry: none` the flow curve written to `flow_curve.tsv` (a simple-shear probe,
  `tau_xy = dPhi/du_y`) is gauge dependent. It is still the quantity the paper reports, but a
  gauge-free comparison uses the force, as `tools/eval_viscosity_ns2d.py` does.
* `tools/eval_viscosity_ns2d.py` reports a "non-Newtonian residual" that does not reach zero even
  for an exactly Newtonian fluid, because the null parts above survive in `F` when the PINN field
  is only approximately divergence free. The flatness of `nu` against the shear rate is the
  meaningful test.

## Free energy for the Kuramoto-Sivashinsky case

`ks` is different: `free0` and `free1` are **free energies**, not dissipation potentials, and they
are *not* constrained to be convex (`model.free.convex: false`, which matches the original code).
KS has a positive `u_xx` coefficient (anti-diffusion), which forces `phi0` to be concave:

```
u_t + a u u_x + A u_xx + B u_xxxx = 0,   A, B > 0
u_t + a u u_x - M mu_xx = 0,   mu = phi0'(u) - d/dx[phi1'(u_x)]
  =>  M phi0'' = -A < 0  (concave),   M phi1'' = +B > 0  (convex)
```

The second law is still satisfied by construction: the dissipation rate is `M * integral |mu_x|^2 >= 0`
and `M = softplus(.) > 0`. It is the mobility, not the convexity of the free energy, that encodes it —
a non-convex free energy is exactly what drives the pattern formation.
