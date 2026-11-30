"""Self-scaled Broyden / BFGS (Urbán, Stefanou & Pons, J. Comput. Phys. 523 (2025) 113656) in NumPy.

Used by the TensorFlow backend when a patched SciPy (with ``method_bfgs`` / ``hess_inv0``
options) is not installed. Line search: SciPy strong-Wolfe (c1=1e-4, c2=0.9).

The update formulas follow ``scimba_torch.optimizers.ssbroyden.SSBroyden`` line by line, so the
TensorFlow and PyTorch backends run the same algorithm. Scimba is distributed under the MIT
licence, Copyright (c) 2023 Emmanuel Franck (https://gitlab.com/scimba/scimba); its full licence
text is in ``LICENSES/scimba-MIT.txt``.

``fun(x) -> (f, g, aux)`` is evaluated once per trial point (results are cached, so SciPy's
separate f / f' calls do not duplicate work).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import line_search


class _Cache:
    def __init__(self, fun):
        self.fun, self.x, self.val = fun, None, None

    def __call__(self, x):
        if self.x is None or not np.array_equal(x, self.x):
            self.x, self.val = x.copy(), self.fun(x)
        return self.val

    def f(self, x):
        return self(x)[0]

    def g(self, x):
        return self(x)[1]


def ssbroyden_minimize(fun, x0, maxiter, method="ssbroyden", H0=None, callback=None, gtol=1e-12):
    """Returns (x, H, n_iter). callback(k, x, f, aux) after every iteration."""
    fc = _Cache(fun)
    x = np.asarray(x0, dtype=np.float64).copy()
    n = x.size
    H = np.eye(n) if H0 is None else np.array(H0, dtype=np.float64)
    f, g, aux = fc(x)
    k = 0
    for k in range(maxiter):
        if np.max(np.abs(g)) <= gtol:
            break
        d = -H @ g
        if g @ d >= 0:                         # not a descent direction -> reset
            H = np.eye(n)
            d = -g
        alpha, _, _, f_new, _, g_new = line_search(fc.f, fc.g, x, d, g, f, c1=1e-4, c2=0.9, maxiter=25)
        if alpha is None or g_new is None or not np.isfinite(f_new):
            H = np.eye(n)                      # line search failed: restart from steepest descent
            alpha, _, _, f_new, _, g_new = line_search(fc.f, fc.g, x, -g, g, f, c1=1e-4, c2=0.9, maxiter=25)
            if alpha is None or g_new is None:
                break
            d = -g
        s = alpha * d
        x_new = x + s
        y = g_new - g
        Hy = H @ y
        yHy = y @ Hy
        ys = y @ s
        if ys > 1e-300 and yHy > 1e-300:
            v = np.sqrt(yHy) * (s / ys - Hy / yHy)
            tau = min(1.0, -ys / (alpha * (s @ g)))
            phi = 1.0
            if method == "ssbroyden":
                b = -alpha * (s @ g) / ys
                h = yHy / ys
                a = h * b - 1.0
                c = np.sqrt(max(a / (a + 1.0), 0.0))
                rhom = min(1.0, h * (1.0 - c))
                thm = (rhom - 1.0) / a
                thp = 1.0 / rhom
                th = max(thm, min(thp, (1.0 - b) / b))
                sigma = 1.0 + a * th
                sp = sigma ** (-1.0 / (n - 1))
                tau = tau * min(sp, 1.0 / th) if th > 0 else min(tau * sp, sigma)
                phi = (1.0 - th) / (1.0 + a * th)
            H = (1.0 / tau) * (H - np.outer(Hy, Hy) / yHy + phi * np.outer(v, v)) + np.outer(s, s) / ys
        x = x_new
        f, g, aux = fc(x)
        if callback is not None:
            callback(k, x, f, aux)
    return x, H, k + 1
