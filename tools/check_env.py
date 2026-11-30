"""Check that the environment can run GIMLET.

    python tools/check_env.py                 # test every backend that is installed
    python tools/check_env.py --backend torch # test one of them (jax | torch | tf)

What is checked:
  * versions of Python and of the shared packages (numpy, scipy, omegaconf, matplotlib)
  * the backend's own version and the compute devices it sees (CPU / GPU)
  * whether double precision (float64) works
  * whether SS-Broyden is available (otherwise it reports the fallback to BFGS / the NumPy version)
  * whether the training script actually runs (a few iterations, if the data file is present)
A summary of OK / WARN / NG is printed at the end; exit code 1 if anything is NG.
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import os
import platform
import sys
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

RESULTS: list[tuple[str, str, str]] = []  # (status, item, message)


def report(status: str, item: str, msg: str = ""):
    RESULTS.append((status, item, msg))
    print(f"  [{status:4s}] {item:28s} {msg}")


def version_of(mod_name: str):
    try:
        m = importlib.import_module(mod_name)
        return m, getattr(m, "__version__", "?")
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"


def check_common():
    print("== shared ==")
    v = sys.version_info
    ok = (3, 10) <= (v.major, v.minor)
    report("OK" if ok else "NG", "python", f"{platform.python_version()} ({platform.system()} {platform.machine()})")
    for name in ["numpy", "scipy", "omegaconf", "matplotlib"]:
        m, ver = version_of(name)
        report("OK" if m else ("WARN" if name == "matplotlib" else "NG"), name, ver)


def smoke_test(backend: str):
    """Run the training script for a few iterations using configs/burgers1d/paper.yaml.

    The data is located exactly as in a real run (data_root + data.name).
    The DATA_ROOT environment variable takes precedence, so this agrees with the job scripts.
    """
    cfg_path = os.path.join(ROOT, "configs", "burgers1d", "paper.yaml")
    import subprocess
    import tempfile
    root = os.environ.get("DATA_ROOT")
    extra = [f"data_root={root}"] if root else []
    try:
        from GIMLET_common.config import load_config
        cfg = load_config(cfg_path, extra)
        if not os.path.exists(cfg.data.file):
            report("WARN", "smoke test", f"skipped, data file missing: {cfg.data.file}")
            return
    except Exception as e:  # noqa: BLE001
        report("NG", "smoke test", f"cannot read the config: {type(e).__name__}: {e}")
        return
    out = tempfile.mkdtemp(prefix=f"gimlet_check_{backend}_")
    cmd = [sys.executable, os.path.join(ROOT, f"GIMLET_{backend}", "train.py"), "--config", cfg_path,
           *extra, f"output_dir={out}", "train.adam.epochs=2", "train.quasi_newton.epochs=2",
           "train.quasi_newton.chunk=2", "residual.n_points=200", "data.n_data=50",
           "train.log_every=1"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode == 0 and "done:" in r.stdout:
        report("OK", "smoke test", "the training script ran 2+2 iterations")
    else:
        tail = (r.stderr or r.stdout).strip().splitlines()[-1:] or ["?"]
        report("NG", "smoke test", tail[0][:120])


def check_jax(smoke: bool):
    print("== JAX (GIMLET_jax) ==")
    os.environ.setdefault("JAX_ENABLE_X64", "True")
    jax, ver = version_of("jax")
    if jax is None:
        report("--", "jax", "not installed (fine unless you use the JAX backend)")
        return
    report("OK", "jax", ver)
    jax.config.update("jax_enable_x64", True)
    devs = jax.devices()
    kinds = sorted({d.platform for d in devs})
    report("OK", "devices", ", ".join(f"{d.platform}:{d.id}" for d in devs))
    if "gpu" not in kinds and "cuda" not in kinds:
        report("WARN", "GPU", "no GPU visible (will run on the CPU)")
    import jax.numpy as jnp
    x = jnp.ones(3, dtype=jnp.float64)
    report("OK" if x.dtype == jnp.float64 else "NG", "float64", str(x.dtype))
    for name in ["equinox", "optax", "optimistix"]:
        m, v = version_of(name)
        report("OK" if m else "NG", name, v)
    optx, _ = version_of("optimistix")
    if optx is not None:
        if hasattr(optx, "AbstractSSBroyden"):
            report("OK", "SS-Broyden", "optimistix provides AbstractSSBroyden")
        else:
            report("WARN", "SS-Broyden", "stock optimistix: the quasi-Newton stage falls back to BFGS "
                                     "(install/README.md says where to get the fork)")
    if smoke:
        smoke_test("jax")


def check_torch(smoke: bool):
    print("== PyTorch (GIMLET_torch) ==")
    torch, ver = version_of("torch")
    if torch is None:
        report("--", "torch", "not installed (fine unless you use the PyTorch backend)")
        return
    major_minor = tuple(int(p) for p in ver.split("+")[0].split(".")[:2])
    report("OK" if major_minor >= (2, 9) else "NG", "torch", ver + ("" if major_minor >= (2, 9) else "  (2.9 or newer required)"))
    if torch.cuda.is_available():
        names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        report("OK", "CUDA", f"{torch.version.cuda}: " + ", ".join(names))
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        report("WARN", "GPU", "Apple MPS has no float64, so GIMLET uses the CPU")
    else:
        report("WARN", "GPU", "no GPU visible (will run on the CPU)")
    x = torch.ones(3, dtype=torch.float64)
    report("OK", "float64", str(x.dtype))
    from importlib.metadata import version as _pkg_version
    found = []
    try:
        from torch_ssbroyden import SSBroyden  # noqa: F401
        try:
            found.append(f"torch-ssbroyden {_pkg_version('torch-ssbroyden')}")
        except Exception:  # noqa: BLE001
            found.append("torch-ssbroyden")
    except Exception:  # noqa: BLE001
        pass
    try:
        from scimba_torch.optimizers.ssbroyden import SSBroyden as _S  # noqa: F401
        try:
            found.append(f"Scimba {_pkg_version('scimba')}")
        except Exception:  # noqa: BLE001
            found.append("Scimba")
    except Exception:  # noqa: BLE001
        pass
    if found:
        report("OK", "SS-Broyden", ", ".join(found)
               + ("   (train.quasi_newton.impl selects one)" if len(found) > 1 else ""))
    else:
        report("NG", "SS-Broyden", "neither torch-ssbroyden nor Scimba is installed; "
                                   "see README.md for the install line")
    if smoke:
        smoke_test("torch")


def check_tf(smoke: bool):
    print("== TensorFlow (GIMLET_tf) ==")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    tf, ver = version_of("tensorflow")
    if tf is None:
        report("--", "tensorflow", "not installed (fine unless you use the TensorFlow backend)")
        return
    report("OK", "tensorflow", ver)
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        report("OK", "GPU", ", ".join(g.name for g in gpus))
    else:
        report("WARN", "GPU", "no GPU visible (will run on the CPU; native Windows has no GPU support)")
    x = tf.ones(3, dtype=tf.float64)
    report("OK", "float64", str(x.dtype.name))
    from scipy.optimize import _optimize
    if "method_bfgs" in inspect.signature(_optimize._minimize_bfgs).parameters:
        report("OK", "SS-Broyden", "this SciPy accepts method_bfgs / hess_inv0")
    else:
        report("WARN", "SS-Broyden", "stock SciPy: the NumPy SS-Broyden is used (same update formulas)")
    if smoke:
        smoke_test("tf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["jax", "torch", "tf", "all"], default="all")
    ap.add_argument("--no-smoke", action="store_true", help="skip actually running the model")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    check_common()
    smoke = not a.no_smoke
    if a.backend in ("jax", "all"):
        check_jax(smoke)
    if a.backend in ("torch", "all"):
        check_torch(smoke)
    if a.backend in ("tf", "all"):
        check_tf(smoke)
    n_ng = sum(s == "NG" for s, _, _ in RESULTS)
    n_warn = sum(s == "WARN" for s, _, _ in RESULTS)
    print(f"\nresult: {n_ng} NG, {n_warn} WARN")
    if n_ng:
        print("Check the NG items against the guides in install/.")
    sys.exit(1 if n_ng else 0)


if __name__ == "__main__":
    main()
