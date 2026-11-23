"""Check the released KS free energies of the paper against the data, without training.

    python tools/check_paper_weights_ks.py

The TensorFlow weights in ``weights/02_KS_17_apply_*.weights.h5`` are mapped onto the parameter
layout of this code and evaluated with the PyTorch backend. Three things are verified:

1. the learned slopes, multiplied by the mobility M that the paper's transfer run hard-codes,
   reproduce the reference coefficients A = 100/16^2 and B = 100/16^4 with the signs the equation
   requires (phi0 concave, phi1 convex);
2. the residual u_t + a u u_x - M mu_xx evaluated directly on the data is small, whereas forcing
   phi0' to a constant - the best a convex phi0 could do - leaves a residual two orders larger;
3. the PINN of the transfer run reproduces dataset B, t in [0.70, 0.80], to the maximum absolute
   error quoted in the paper for the model application.

Expected output::

    phi0' (u)    slope = -5.097489e-02   reference -5.097496e-02   ratio +1.0000
    phi1' (u_x)  slope = +1.991220e-04   reference +1.991209e-04   ratio +1.0000
    paper phi0 (concave)    |R|/|u_t| = 1.3268e-02
    phi0' = 0 (best convex) |R|/|u_t| = 3.4009e+00
    max |u_PINN - u_data| = 2.3023e-03

Requires h5py in addition to the PyTorch backend requirements.
"""
import os
import sys

import h5py
import numpy as np
import scipy.io as sio
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from GIMLET_torch.core import icnn_batch  # noqa: E402

torch.set_default_dtype(torch.float64)

W_DIR = os.path.join(ROOT, "weights")
MAT = os.path.join(ROOT, "data", "02_KS", "ks_chaotic.mat")
# 02_KS/17_apply/Model_total.py hard-codes the raw coeff at 7.66260615 and uses softplus(coeff).
M = float(np.log1p(np.exp(-7.66260615)) + 7.66260615)
A = 100.0 / 16.0 ** 2           # coefficient of u_xx
B = 100.0 / 16.0 ** 4           # coefficient of u_xxxx
a = 100.0 / 16.0                # coefficient of u u_x


def h5_to_params(path, pre, n_layers=4):
    """Map the weights of the original INN1 onto free{j}.* of this code (matrices transposed)."""
    items = {}
    with h5py.File(path, "r") as f:
        f.visititems(lambda n, o: items.__setitem__(n, o[()]) if isinstance(o, h5py.Dataset) else None)

    def nm(l):
        return "" if l == 0 else "_%d" % l

    p = {}
    for l in range(n_layers):
        p["%s.Wx%d" % (pre, l)] = items["hiddenLayersW/dense%s/vars/0" % nm(l)].T.copy()
        p["%s.bx%d" % (pre, l)] = items["hiddenLayersW/dense%s/vars/1" % nm(l)].copy()
    for l in range(1, n_layers):
        p["%s.Wz%d" % (pre, l)] = items["hiddenLayersY/dense%s/vars/0" % nm(l - 1)].T.copy()
    p["%s.Wout" % pre] = [v for k, v in items.items() if k.startswith("layers/")][0].T.copy()
    return p


P = {}
P.update(h5_to_params(os.path.join(W_DIR, "02_KS_17_apply_model_G0.weights.h5"), "free0"))
P.update(h5_to_params(os.path.join(W_DIR, "02_KS_17_apply_model_G1.weights.h5"), "free1"))
P = {k: torch.tensor(v) for k, v in P.items()}
RANGE = [(torch.tensor([-3.0]), torch.tensor([3.0])),
         (torch.tensor([-20.0]), torch.tensor([20.0]))]


def dphi(j, q):
    z = torch.as_tensor(np.asarray(q, dtype=float)).reshape(-1, 1).requires_grad_(True)
    phi = icnn_batch(P, z, 4, RANGE[j][0], RANGE[j][1], pre="free%d" % j, convex=False)
    g, = torch.autograd.grad(phi.sum(), z)
    return g[:, 0].numpy()


# ---- 1. slopes --------------------------------------------------------------------------------
print("slopes of the learned free energies  (least squares on phi'(q) - phi'(0))")
for j, (lo, hi, ref, label) in enumerate(((-3.0, 3.0, -A / M, "phi0' (u)  "),
                                          (-20.0, 20.0, B / M, "phi1' (u_x)"))):
    q = np.linspace(0.8 * lo, 0.8 * hi, 9)
    g = dphi(j, q) - dphi(j, [0.0])[0]
    slope = np.polyfit(q, g, 1)[0]
    print("  %s  slope = %+.6e   reference %+.6e   ratio %+.4f" % (label, slope, ref, slope / ref))
print("  (reference = -A/M and +B/M with A = 100/16^2, B = 100/16^4, M = %.8f)" % M)

# ---- 2. residual on the data ------------------------------------------------------------------
d = sio.loadmat(MAT)
if "usol" in d:                                    # original grid format
    x, t, U = d["x"].ravel()[:-1], d["t"].ravel(), d["usol"][:-1]
else:                                              # unified x / t / u format
    x_all, t_all, u_all = (d[k].ravel() for k in ("x", "t", "u"))
    x, t = np.unique(x_all), np.unique(t_all)
    U = u_all.reshape(len(x), len(t))
    x, U = x[:-1], U[:-1]                          # x = 0 and x = 2 pi are the same point

n = len(x)
kk = 2 * np.pi * np.fft.fftfreq(n, d=2 * np.pi / n)


def D(arr, order):
    return np.real(np.fft.ifft(((1j * kk) ** order)[:, None] * np.fft.fft(arr, axis=0), axis=0))


ux = D(U, 1)
ut = np.gradient(U, t[1] - t[0], axis=1, edge_order=2)
inner = slice(3, -3)


def rms(Z):
    return float(np.sqrt((Z[:, inner] ** 2).mean()))


g1x = D(dphi(1, ux.ravel()).reshape(U.shape), 1)
mu = dphi(0, U.ravel()).reshape(U.shape) - g1x
R = ut + a * U * ux - M * D(mu, 2)
R_convex = ut + a * U * ux - M * D(-g1x, 2)        # phi0' constant

print()
print("residual of  u_t + a u u_x - M mu_xx  on the data")
print("  paper phi0 (concave)    |R|/|u_t| = %.4e" % (rms(R) / rms(ut)))
print("  phi0' = 0 (best convex) |R|/|u_t| = %.4e" % (rms(R_convex) / rms(ut)))
print()
print("The first number is limited by the finite-difference u_t; forcing convexity is %.0f times worse."
      % (rms(R_convex) / rms(R)))

# ---- 3. the transfer PINN against dataset B ---------------------------------------------------
T_WINDOW = (0.70, 0.80)                 # dataset B of the paper, section 3.3
X_RANGE = (0.0, 2 * np.pi)

with h5py.File(os.path.join(W_DIR, "02_KS_17_apply_PINN.weights.h5"), "r") as f:
    it = {}
    f.visititems(lambda n, o: it.__setitem__(n, o[()]) if isinstance(o, h5py.Dataset) else None)
    n_hidden = sum(1 for k in it if k.startswith("hiddenLayers/") and k.endswith("vars/0"))
    layers = [(it["hiddenLayers/dense%s/vars/0" % ("" if l == 0 else "_%d" % l)],
               it["hiddenLayers/dense%s/vars/1" % ("" if l == 0 else "_%d" % l)])
              for l in range(n_hidden)]
    out = [v for k, v in sorted(it.items()) if k.startswith("layers/")]
    layers.append((out[0], out[1]))

if "usol" in d:                                    # original grid format
    xb, tb, Ub = d["x"].ravel(), d["t"].ravel(), d["usol"]
else:                                              # unified x / t / u format
    xb, tb = np.unique(x_all), np.unique(t_all)
    Ub = u_all.reshape(len(xb), len(tb))

msk = (tb >= T_WINDOW[0] - 1e-12) & (tb <= T_WINDOW[1] + 1e-12)
Tg, Xg = np.meshgrid(tb[msk], xb)
Z = np.stack([Xg.ravel(), Tg.ravel()], axis=1)
lo = np.array([X_RANGE[0], T_WINDOW[0]])
hi = np.array([X_RANGE[1], T_WINDOW[1]])
Z = 2.0 * (Z - lo) / (hi - lo) - 1.0               # the same input scaling as Model_PINN.scale
for W_, b_ in layers[:-1]:
    Z = np.tanh(Z @ W_ + b_)
u_pred = (Z @ layers[-1][0] + layers[-1][1]).ravel()
u_ref = Ub[:, msk].ravel()

print()
print("transfer PINN on dataset B, t in [%.2f, %.2f]  (%d of %d time levels, %d points)"
      % (T_WINDOW[0], T_WINDOW[1], int(msk.sum()), len(tb), u_ref.size))
print("  max |u_PINN - u_data| = %.4e      (paper: 2e-3 for the model application)"
      % np.abs(u_pred - u_ref).max())
print("  relative L2 error     = %.4e" % (np.linalg.norm(u_pred - u_ref) / np.linalg.norm(u_ref)))
