# Third-party code and attribution

This repository is released under the MIT License (see `LICENSE`). The following parts derive
from, or depend on, work by others.

## `GIMLET_common/ssbroyden_np.py`

A NumPy implementation of the self-scaled Broyden / BFGS family, used by the TensorFlow backend
when a SciPy accepting `method_bfgs` / `hess_inv0` is not available (see below).

* **Algorithm.** Self-scaled Broyden updates as described in
  J. Urbán, S. Stefanou and J. Pons, *Unveiling the optimization process of physics informed
  neural networks*, Journal of Computational Physics **523** (2025) 113656.
* **Implementation.** The update formulas follow
  `scimba_torch.optimizers.ssbroyden.SSBroyden` line by line, so that the TensorFlow and PyTorch
  backends run the same algorithm. Scimba (<https://gitlab.com/scimba/scimba>) is distributed
  under the MIT licence, Copyright (c) 2023 Emmanuel Franck. Its licence text is reproduced in
  [`LICENSES/scimba-MIT.txt`](LICENSES/scimba-MIT.txt) and must be kept with any redistribution
  of this file.
* **Line search.** SciPy's strong-Wolfe `scipy.optimize.line_search` (c1 = 1e-4, c2 = 0.9).

## `torch-ssbroyden`

The PyTorch backend uses the self-scaled Broyden optimiser from
<https://github.com/sugurushiratori/torch-ssbroyden>, a public repository installed separately
(see `README.md`). It is not vendored here, and it is archived on Zenodo under
[doi:10.5281/zenodo.23998784](https://doi.org/10.5281/zenodo.23998784).

## Optimiser builds that are not distributed here

Two backends can use a quasi-Newton implementation that this repository does not ship. Neither is
ours to redistribute, and no part of either is included.

* **TensorFlow.** Under `backend.tf.qn_impl: scipy_patched`, the backend passes `hess_inv0` and
  `method_bfgs` to `scipy.optimize.minimize`, options that stock SciPy does not accept. They come
  from the SciPy build of

  > E. Kiyani, K. Shukla, J. F. Urbán, J. Darbon and G. E. Karniadakis, *Optimizing the
  > optimizer for physics-informed neural networks and Kolmogorov-Arnold networks*,
  > Computer Methods in Applied Mechanics and Engineering **446** (2025) 118308,
  > [doi:10.1016/j.cma.2025.118308](https://doi.org/10.1016/j.cma.2025.118308)

  which is the self-scaled Broyden implementation the paper's runs were made with. That paper's
  own code is at <https://github.com/EliKiani/Optimizing_the_Optimizer_PINNs>. The default,
  `auto`, detects whether those options exist and otherwise uses
  `GIMLET_common/ssbroyden_np.py`, which runs the same algorithm, so nothing here depends on that
  build being present.

* **JAX.** `GIMLET_jax/optim.py` looks for `AbstractSSBroyden` and `AbstractSSBFGS` in whichever
  optimistix is installed and uses them when they exist. Stock optimistix has neither, and the
  quasi-Newton stage then falls back to `optimistix.BFGS` with a warning. A fork of optimistix
  that carries those solvers is at <https://github.com/sugurushiratori/optimistix/tree/ss-optimistix>; see that repository for its own licence and
  provenance, and `install/README.md` for how to install it in place of the PyPI package.

## Data in `data/`

The datasets are the ones used in the paper, in a common flat layout of one column vector per
field. [`data/README.md`](data/README.md) describes each file, how it was computed, and which
configuration uses it.

All seven are our own calculations - Fourier spectral for 1D Burgers and Kuramoto-Sivashinsky,
OpenFOAM-v2412 for the two cavities, Nektar++ for the cylinder - and are covered by this
repository's MIT licence.

The Kuramoto-Sivashinsky field is written by `tools/make_ks_data.py`, which solves the equation of
section 3.3 from the initial condition given there. That problem setup is taken from

> S. Wang, S. Sankaran and P. Perdikaris, *Respecting causality for training physics-informed
> neural networks*, Computer Methods in Applied Mechanics and Engineering **421** (2024) 116813,
> [doi:10.1016/j.cma.2024.116813](https://doi.org/10.1016/j.cma.2024.116813)

and should be cited along with this work by anyone reusing that case.

## Weights in `weights/`

TensorFlow checkpoints written by the original implementation used for the paper. They are
included so that the published constitutive laws can be inspected without retraining
(`tools/check_paper_weights_ks.py`, `tools/check_paper_weights_nonnewton.py`).

Each file is named after the directory of the original implementation that wrote it, so
`02_KS_17_apply_*` are the free energies and the PINN of the Kuramoto-Sivashinsky transfer run of
Fig. 4(f-j).
