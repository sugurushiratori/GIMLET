# Third-party code and attribution

This repository is released under the MIT License (see `LICENSE`). The following parts derive
from, or depend on, work by others.

## `GIMLET_common/ssbroyden_np.py`

A NumPy implementation of the self-scaled Broyden / BFGS family, used by the TensorFlow backend
when the patched SciPy with `method_bfgs` / `hess_inv0` is not available.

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

## Data in `data/`

The datasets are the ones used in the paper, converted to a common flat layout of one column
vector per field; the values are unchanged. [`data/README.md`](data/README.md) describes each
file, how it was computed, and which configuration uses it.

All seven are our own calculations - Fourier spectral for 1D Burgers and Kuramoto-Sivashinsky,
OpenFOAM-v2412 for the two cavities, Nektar++ for the cylinder - and are covered by this
repository's MIT licence.

The Kuramoto-Sivashinsky case needs a note, because the paper took its field from the dataset of

> S. Wang, S. Sankaran and P. Perdikaris, *Respecting causality for training physics-informed
> neural networks*, Computer Methods in Applied Mechanics and Engineering **421** (2024) 116813,
> [doi:10.1016/j.cma.2024.116813](https://doi.org/10.1016/j.cma.2024.116813)

whose data is distributed at <https://github.com/PredictiveIntelligenceLab/CausalPINNs> under
CC BY-NC-SA 4.0 - a licence that does not sit well inside an MIT repository, since it forbids
commercial use and requires derivatives to carry it too.

So the file shipped here is not theirs. `tools/make_ks_data.py` solves the same equation from the
same initial condition with a Fourier spectral discretisation and ETDRK4, and
`data/02_KS/KS_etdrk4.mat` is its output; the name is deliberately not the upstream one. It
agrees with the published dataset to 5.5e-12 at `t = 0.45` and 9.5e-11 at `t = 0.80`, the ends
of the two time windows the paper uses, and every number in
`REPRODUCTION.md` that touches this case is identical on either field - including the 2.3023e-03
that the published weights give on dataset B.

That agreement is neither a coincidence nor a copy. The problem is well posed and the two
discretisations are both far past convergence, so they integrate the same solution; what grows
from 1e-15 to 2e-10 over `t` in [0, 1] is this flow's own Lyapunov amplification acting on
double-precision rounding. Nor is it a matter of having matched their grid: run `make_ks_data.py`
at N = 511, 512, 1022 or 2044 and the Fourier coefficients agree with the published field to
2.6e-11 all the same. N = 511 is chosen only so that the output lands on the stored sample points
without interpolation. Wang et al. are cited because the paper's problem setup, down to the
initial condition and the rescaling, is theirs; the file is ours and is MIT like the rest.

## Weights in `weights/`

TensorFlow checkpoints written by the original implementation used for the paper. They are
included so that the published constitutive laws can be inspected without retraining
(`tools/check_paper_weights_ks.py`, `tools/check_paper_weights_nonnewton.py`).

Each file is named after the directory of the original implementation that wrote it. The
Kuramoto-Sivashinsky files come from `02_KS/17_apply`, which is the run behind Fig. 4(f-j): its
`tmax` is 0.80, its PINN is 5 x 30, and its PINN weights reproduce dataset B to the maximum
absolute error of 2.3e-03 quoted in the paper. That directory has a near-identical sibling,
`19_apply`, written after submission, with `tmax = 1.0`, a 5 x 40 PINN and `Nobs = 30000`; it is
not the published run and nothing here is taken from it.
