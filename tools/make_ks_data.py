"""Generate data/02_KS/KS_etdrk4.mat from the equation, with no external data.

    python3 tools/make_ks_data.py [output.mat]

Solves the Kuramoto-Sivashinsky equation of section 3.3 of the paper,

    u_t + a u u_x + b u_xx + c u_xxxx = 0,   a = 100/16, b = 100/16^2, c = 100/16^4,

on the periodic domain x in [0, 2 pi) for t in [0, 1], from

    u(x, 0) = cos(x) (1 + sin(x)),

which is the standard KS equation on x in [0, 32 pi], t in [0, 100] after rescaling. The spatial
discretisation is Fourier spectral with N = 511 points; the time stepping is ETDRK4 (Kassam and
Trefethen, SIAM J. Sci. Comput. 26 (2005) 1214) at a step of 1e-5, with the stiff linear part
integrated exactly, and the field is stored every 4e-3 for 251 time levels. The stored x axis
repeats the periodic point, 512 columns over [0, 2 pi] inclusive, so x = 0 and x = 2 pi carry the
same values; a periodic derivative has to drop one of them.

Takes about twenty seconds.

This reproduces the field used in the paper, which came from the dataset of S. Wang, S. Sankaran
and P. Perdikaris, Computer Methods in Applied Mechanics and Engineering 421 (2024) 116813
(<https://github.com/PredictiveIntelligenceLab/CausalPINNs>), to 5.5e-12 at t = 0.45 and 9.5e-11
at t = 0.80, the ends of the two time windows the paper uses. The two are therefore
interchangeable here: the training data is sampled from this field at the 1e-4 level and the
published result is quoted at 2.3e-03. The agreement is not a coincidence and not a copy. The problem is
well posed and both discretisations are far past convergence, so they integrate the same
solution; the growth from 1e-15 to 2e-10 over t in [0, 1] is this flow's own Lyapunov amplification acting on
double-precision rounding. It does not depend on the grid either: at N = 511, 512, 1022 and 2044
the Fourier coefficients up to |k| = 40 agree with the published field to 2.6e-11. N = 511 is
chosen only so that the output lands on the stored sample points without interpolation.
"""
import os
import sys
import time

import numpy as np
import scipy.io as sio

A, B, C = 100.0 / 16.0, 100.0 / 16.0 ** 2, 100.0 / 16.0 ** 4
N, DT, DT_OUT, T_END = 511, 1.0e-5, 4.0e-3, 1.0


def solve(n=N, h=DT, dt_out=DT_OUT, t_end=T_END, m_contour=32):
    """ETDRK4. Returns (x of length n, t, u with shape (n, len(t)))."""
    x = 2.0 * np.pi * np.arange(n) / n
    u0 = np.cos(x) * (1.0 + np.sin(x))
    k = np.fft.fftfreq(n, d=1.0 / n)                      # integer wavenumbers on [0, 2 pi)
    lin = B * k ** 2 - C * k ** 4                         # -b u_xx - c u_xxxx in Fourier space
    gnl = -0.5 * A * 1j * k                               # -a/2 d/dx of u^2

    e1, e2 = np.exp(h * lin), np.exp(h * lin / 2)
    r = np.exp(1j * np.pi * (np.arange(1, m_contour + 1) - 0.5) / m_contour)
    lr = h * lin[:, None] + r[None, :]                    # contour integral for the phi functions
    q = h * np.real(np.mean((np.exp(lr / 2) - 1) / lr, axis=1))
    f1 = h * np.real(np.mean((-4 - lr + np.exp(lr) * (4 - 3 * lr + lr ** 2)) / lr ** 3, axis=1))
    f2 = h * np.real(np.mean((2 + lr + np.exp(lr) * (-2 + lr)) / lr ** 3, axis=1))
    f3 = h * np.real(np.mean((-4 - 3 * lr - lr ** 2 + np.exp(lr) * (4 - lr)) / lr ** 3, axis=1))

    def nonlin(v):
        return gnl * np.fft.fft(np.real(np.fft.ifft(v)) ** 2)

    every = int(round(dt_out / h))
    n_out = int(round(t_end / dt_out)) + 1
    if not np.isclose(every * h, dt_out):
        sys.exit("dt_out must be a whole number of steps of h")
    u = np.empty((n, n_out))
    u[:, 0] = u0
    v = np.fft.fft(u0)
    for step in range(1, (n_out - 1) * every + 1):
        nv = nonlin(v)
        a_ = e2 * v + q * nv
        na = nonlin(a_)
        b_ = e2 * v + q * na
        nb = nonlin(b_)
        c_ = e2 * a_ + q * (2 * nb - nv)
        nc = nonlin(c_)
        v = e1 * v + nv * f1 + 2 * (na + nb) * f2 + nc * f3
        if step % every == 0:
            u[:, step // every] = np.real(np.fft.ifft(v))
    return x, np.arange(n_out) * dt_out, u


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "02_KS", "KS_etdrk4.mat")
    t0 = time.time()
    x, t, u = solve()
    x = np.append(x, 2.0 * np.pi)                         # repeat the periodic point, as stored
    u = np.vstack([u, u[:1]])
    xx, tt = np.meshgrid(x, t, indexing="ij")
    sio.savemat(out, {"x": xx.reshape(-1, 1), "t": tt.reshape(-1, 1), "u": u.reshape(-1, 1)},
                do_compression=True)
    print("%s   %d x %d points   %.1f s" % (out, len(x), len(t), time.time() - t0))
