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

Six of the seven files are our own calculations (Fourier spectral for 1D Burgers, OpenFOAM-v2412
for the two cavities, Nektar++ for the cylinder) and are covered by this repository's MIT licence.

**`data/02_KS/ks_chaotic.mat` is not ours.** It is the Kuramoto-Sivashinsky field from the open
dataset of

> S. Wang, S. Sankaran and P. Perdikaris, *Respecting causality for training physics-informed
> neural networks*, Computer Methods in Applied Mechanics and Engineering **421** (2024) 116813,
> [doi:10.1016/j.cma.2024.116813](https://doi.org/10.1016/j.cma.2024.116813)

and is redistributed here, unchanged in value and only re-laid-out, under that dataset's own
terms. Anyone reusing it should cite that paper as well as this one.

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
