# Installing GIMLET

The same model is implemented three times, in **PyTorch, JAX and TensorFlow**. Pick one.

| Backend | Code | Quasi-Newton (SS-Broyden) | GPU |
|---|---|---|---|
| **PyTorch** (recommended; used for the published runs) | `GIMLET_torch/` | `torch-ssbroyden`, installed by pip | Linux, native Windows, WSL2 |
| JAX | `GIMLET_jax/` | an optimistix fork, installed separately; else falls back to BFGS | Linux, WSL2 |
| TensorFlow | `GIMLET_tf/` | the bundled NumPy implementation | Linux, WSL2 |

The TensorFlow backend does not support the Kuramoto-Sivashinsky case or the rotated frames.

## Ground rules

1. **Python 3.12** is a good choice: all three backends support it. JAX needs 3.11 or newer
   (optimistix); TensorFlow 2.21 supports 3.10 to 3.13.
2. **One virtual environment per backend.** Installing all three together can produce conflicting
   CUDA libraries. Name them `.venv-torch`, `.venv-jax`, `.venv-tf`; `.gitignore` already covers
   `.venv*`.
3. Everything runs in **double precision**. High-order derivatives of a PINN lose too much
   accuracy in single precision, so do not change `precision` in the configs.
4. After installing, run the environment check. `NG` must be zero; `WARN` (no GPU, BFGS instead of
   SS-Broyden) still runs.

   ```bash
   python tools/check_env.py --backend torch    # jax / tf / all
   ```

## PyTorch

Install torch first, because CPU and GPU builds come from different indexes.

```bash
python3 -m venv .venv-torch && . .venv-torch/bin/activate   # Windows: .venv-torch\Scripts\activate
python -m pip install --upgrade pip

pip install torch --index-url https://download.pytorch.org/whl/cpu    # CPU
# pip install torch --index-url https://download.pytorch.org/whl/cu128  # NVIDIA GPU
# pip install torch                                                     # macOS

pip install -r requirements/torch.txt
```

`requirements/torch.txt` pulls in `torch-ssbroyden` from GitHub. Installing it separately:

```bash
pip install "torch-ssbroyden @ git+https://github.com/sugurushiratori/torch-ssbroyden.git"
```

`train.quasi_newton.impl` chooses the implementation: `auto` (prefer `torch-ssbroyden`),
`torch_ssbroyden`, or `scimba` if you have `scimba` installed instead.

On Apple silicon, use the CPU: MPS has no float64.

## JAX

```bash
python3 -m venv .venv-jax && . .venv-jax/bin/activate
python -m pip install --upgrade pip
pip install -r requirements/jax.txt                                   # CPU
# pip install -r requirements/jax.txt -r requirements/jax-cuda.txt    # NVIDIA GPU, Linux / WSL2
```

The GPU build needs an NVIDIA driver >= 580 (CUDA 13); for a driver >= 525 use `jax[cuda12]` in
`requirements/jax-cuda.txt`.

Stock optimistix has no self-scaled Broyden, so with `requirements/jax.txt` alone the
quasi-Newton stage falls back to `optimistix.BFGS` and warns that it has done so. To take the
same step the paper took, replace optimistix with the fork that carries those solvers:

```bash
pip install --force-reinstall --no-deps \
    "optimistix @ git+https://github.com/sugurushiratori/optimistix.git@ss-optimistix"
```

`tools/check_env.py --backend jax` reports which of the two is in use. The fork carries a local
version suffix, so after a successful swap the `optimistix` line reads `0.1.0+ss....` and
SS-Broyden is reported as OK rather than as a warning.

## TensorFlow

```bash
python3 -m venv .venv-tf && . .venv-tf/bin/activate
python -m pip install --upgrade pip
pip install -r requirements/tf.txt                                 # CPU
# pip install -r requirements/tf.txt -r requirements/tf-cuda.txt   # NVIDIA GPU, Linux / WSL2
```

Native Windows has no GPU support for TensorFlow; use WSL2. The quasi-Newton stage runs the
NumPy SS-Broyden in `GIMLET_common/ssbroyden_np.py`, which needs nothing beyond stock SciPy.
`backend.tf.qn_impl: scipy_patched` instead routes the step through `scipy.optimize.minimize`
with `hess_inv0` and `method_bfgs`, which only a SciPy carrying those options accepts; that
build is the one the paper's runs used and is not distributed here; it comes from Kiyani et al.,
whose own code is at <https://github.com/EliKiani/Optimizing_the_Optimizer_PINNs> (see
`THIRD_PARTY.md`). The default, `auto`, picks the second when it is available and the first
otherwise.

## Windows and WSL2

PyTorch works natively, GPU included. For JAX or TensorFlow on a GPU, install WSL2
(`wsl --install` in an administrator PowerShell) and follow the Linux instructions inside Ubuntu.
Only the Windows-side NVIDIA driver is needed; do not install a driver inside WSL2. Clone the
repository into the WSL2 home directory rather than `/mnt/c/...`, which is much slower.

## First run

```bash
python GIMLET_torch/train.py --config configs/burgers1d/_smoke.yaml output_dir=runs/debug
```

The data is in `data/` and the configs point at it, so nothing else needs setting up. See
[`../README.md`](../README.md) for the full cases and [`../REPRODUCTION.md`](../REPRODUCTION.md)
for the expected numbers.

## Common problems

| Symptom | Cause |
|---|---|
| `No module named 'torch_ssbroyden'` | `requirements/torch.txt` not installed, or a different environment is active |
| `No module named 'omegaconf'` | the system Python is being used instead of the virtual environment |
| SS-Broyden reported as NG | neither `torch-ssbroyden` nor `scimba` is installed |
| No GPU in `jax.devices()` | only the CPU build is installed, or native Windows (use WSL2) |
| Loss is `nan` immediately | single precision; check `precision` in the config |
