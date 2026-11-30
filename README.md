<p align="center">
  <img src="docs/logotype.svg" alt="GIMLET — embedded thermodynamics"
       width="470" height="145">
</p>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.24683795"><img
     src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24683795-4F5956?style=flat-square&labelColor=16211F"
     alt="DOI 10.5281/zenodo.24683795"></a>
</p>

Reference implementation and reproduction package for

> S. Shiratori, E. Kiyani, K. Shukla and G. E. Karniadakis,
> **GIMLET: Generalizable and Interpretable Model Learning through Embedded Thermodynamics**,
> *Journal of Computational Physics* **570** (2027) 115566.
> [doi:10.1016/j.jcp.2026.115566](https://doi.org/10.1016/j.jcp.2026.115566)

GIMLET learns a **free energy** and a **dissipation potential** as neural networks instead of
fitting a closure term directly. The constitutive law is then a functional derivative of those
potentials, so the second law of thermodynamics holds by construction rather than as a penalty,
and what the network learns can be read off as a curve with physical units.

The same model, loss, data pipeline and initial weights are implemented in **JAX, PyTorch and
TensorFlow**, and every setting lives in a YAML file. All four cases of the paper, their transfer
runs, and the data they need are included.

---

## Quick start

```bash
git clone https://github.com/sugurushiratori/GIMLET.git
cd GIMLET

python3 -m pip install -r requirements/common.txt -r requirements/torch.txt
python3 -m pip install "torch-ssbroyden @ git+https://github.com/sugurushiratori/torch-ssbroyden.git"

python3 tools/check_env.py --backend torch       # environment check
python3 GIMLET_torch/train.py --config configs/burgers1d/_smoke.yaml   # ~1 minute
```

See [`install/README.md`](install/README.md) for the JAX and TensorFlow environments and for the
GPU builds; keep one virtual environment per backend.

Anything in a config can be overridden on the command line with OmegaConf dot-list syntax:

```bash
python3 GIMLET_torch/train.py --config configs/burgers1d/paper.yaml \
    output_dir=/tmp/test data.n_data=2000 train.quasi_newton.epochs=5000
```

The settings actually used are written to `<output_dir>/config_used.yaml`.

---

## Reproducing the paper

Each case has a `paper.yaml` holding the exact settings of the published run, and most have a
transfer (`apply`) run that freezes the learned potential and re-uses it on a different problem.

| Case | Config | Observations | Residual pts | Quasi-Newton | Learned quantity |
|---|---|---|---|---|---|
| 1D Burgers | `configs/burgers1d/paper.yaml` | 10 000 | 10 000 | 100 000 | viscosity `eta(u_x)` |
| &nbsp;&nbsp;transfer | `configs/burgers1d/apply.yaml` | 10 000 | 10 000 | 100 000 | — (potential frozen) |
| Kuramoto-Sivashinsky | `configs/ks/paper.yaml` | 5 000 | 30 000 | 200 000 | free energies `phi0(u)`, `phi1(u_x)` |
| &nbsp;&nbsp;transfer | `configs/ks/apply.yaml` | 10 000 | 30 000 | 500 000 | — (free energies frozen) |
| Lid-driven cavity, Re 400 | `configs/ns2d/paper.yaml` | 10 000 | 20 000 | 100 000 | dissipation potential |
| &nbsp;&nbsp;transfer to cylinder, Re 20 | `configs/ns2d/apply_cylinder.yaml` | 10 000 | 20 000 | 100 000 | Reynolds-number ratio |
| &nbsp;&nbsp;rotated frames (Fig. 9) | `configs/ns2d/rotation.yaml` | 10 000 | 5 x 10 000 | 100 000 | dissipation potential, 5 PINNs |
| Shear-thinning cavity, Re 400 | `configs/nonnewton/paper.yaml` | 30 000 | 30 000 | 100 000 | flow curve `eta(gamma_dot)` |
| &nbsp;&nbsp;transfer to Re 100 | `configs/nonnewton/apply.yaml` | 30 000 | 30 000 | 100 000 | Reynolds-number ratio |

```bash
python3 GIMLET_torch/train.py --config configs/burgers1d/paper.yaml
python3 GIMLET_torch/train.py --config configs/ns2d/apply_cylinder.yaml \
    apply.weights=paper_ns/checkpoints/params.npz
```

[`REPRODUCTION.md`](REPRODUCTION.md) lists the expected numbers, the wall-clock times and the
settings that matter. Runs are checkpointed, so `train.max_seconds=<n>` lets a job stop and resume.

### Checking the published constitutive laws without training

The TensorFlow weights of the published runs are in `weights/`. Two scripts map them onto this
code and compare them with the data directly, in seconds:

```bash
python3 tools/check_paper_weights_ks.py           # free energies, signs, residual on the data
python3 tools/check_paper_weights_nonnewton.py    # flow curve against the ground-truth viscosity
```

---

## Layout

```
GIMLET_common/   backend-independent: config, data, collocation points and RAD resampling,
                 parameter layout and initialisation, output, NumPy SS-Broyden
GIMLET_torch/    PyTorch backend   (core.py = model and loss, train.py = driver)
GIMLET_jax/      JAX backend
GIMLET_tf/       TensorFlow backend (no Kuramoto-Sivashinsky support)
configs/         one directory per problem; paper.yaml holds the published settings
data/            the seven data files, as flat x / t / u or x / y / u / v / p (/ nu) columns;
                 data/README.md says what each one is and which config uses it
weights/         TensorFlow checkpoints of the published runs
tools/           environment check, cross-backend comparison, evaluation and conversion scripts,
                 and make_ks_data.py, which generates the Kuramoto-Sivashinsky field
tests/           property tests of the dissipation potential and of the gauge freedoms
docs/            symmetry ladder and gauge freedom
miyabi/, oscar/  the authors' job scripts for two HPC systems, kept as worked examples
                 (notes in those directories are in Japanese)
```

All three backends store parameters under the same names and shapes, so a model trained with one
can be evaluated with another (`tools/compare_backends.py`, `checkpoints/params.npz`).

## How a case is specified

A config declares the problem, the data, how the potential is parameterised, and how it is trained.

* **`model.dissipation.symmetry`** — `none`, `even`, `deviatoric`, `objective` or `isotropic`.
  Each step restricts the admissible potentials further while keeping convexity; see
  [`docs/symmetry.md`](docs/symmetry.md), which also explains why parts of a learned potential are
  unobservable and how that affects the comparisons.
* **`model.free.convex`** — Kuramoto-Sivashinsky only. The free energies are **not** convex there:
  the positive `u_xx` coefficient of KS forces `phi0` to be concave. The second law is still
  satisfied, through the positive mobility.
* **`train.quasi_newton`** — Adam first, then self-scaled Broyden in chunks. Residual points are
  resampled by RAD at every chunk boundary, so `chunk` sets the resampling frequency.
* **`apply`** — freezes the listed parameter groups and loads them from a previous run.

## Requirements

Python 3.10 or newer (3.11 or newer for the JAX backend, which needs optimistix), and one of
PyTorch 2.x (recommended, and the backend used for the published runs), JAX, or TensorFlow 2.x. `h5py` is needed only by the two `check_paper_weights_*` scripts.
The PyTorch backend needs
[`torch-ssbroyden`](https://github.com/sugurushiratori/torch-ssbroyden)
([doi:10.5281/zenodo.23998784](https://doi.org/10.5281/zenodo.23998784)) for the quasi-Newton step.
Pinned versions per backend are in `requirements/`.

## Citing

See [`CITATION.cff`](CITATION.cff). Please cite the paper and, if the software itself matters to
your work, this repository.

## Licence

MIT, see [`LICENSE`](LICENSE), and that covers the code, all seven data files and the weights.
Third-party code and the provenance of the data and weights are documented in
[`THIRD_PARTY.md`](THIRD_PARTY.md).

The GIMLET mark in `docs/` is not covered by that licence. It identifies this project, so
please do not use it for anything else, and do not use it in a way that suggests this
project endorses your work. Forks are welcome to keep it while they are plainly forks.
