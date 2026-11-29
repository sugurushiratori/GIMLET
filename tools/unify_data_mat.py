"""Rewrite the paper's data (.mat) into the common layout used by this repository.

Run once before publishing. No value is changed: only the ordering and the key names.

Common layout
-------------
1D (Burgers / KS)        x, t, u                  each (N, 1)
2D (NS / non-Newtonian)  x, y, u, v, p (, nu)     each (N, 1)

Relation to the original formats
--------------------------------
* Burgers : xx, tt, uu                  -> x, t, u        (key names only)
* KS      : x (1,Nx), t (1,Nt), usol (Nx,Nt)
            -> x, t, u, flattened with x outer and t inner: u[k] = usol[i, j], k = i*Nt + j.
            This is the order GIMLET_common/data.py used to build with meshgrid, so with the
            same seed the observation points and the training result are unchanged.
            No file in data/ needs this any more - data/02_KS/KS_etdrk4.mat is written in the
            common layout by tools/make_ks_data.py - but the branch is kept for anyone bringing
            in a Kuramoto-Sivashinsky field that is still in the grid format.
* NS / non-Newtonian : already in the common layout; only checked, never rewritten.

Usage
-----
    python3 tools/unify_data_mat.py <data_root>              # rewrite in place (original kept as .orig)
    python3 tools/unify_data_mat.py <data_root> --out <dir>  # write elsewhere
    python3 tools/unify_data_mat.py <data_root> --check      # only report the format
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

ONE_D = ["01_Burgers/Burgers_000.mat", "01_Burgers/Burgers_001.mat"]
TWO_D = ["03_NS/CFD_Re400.mat", "03_NS/Re20_cylinder.mat",
         "04_nonNewton/NN_Re400c.mat", "04_nonNewton/NN_Re100c.mat"]


def _col(a):
    return np.asarray(a, dtype=np.float64).reshape(-1, 1)


def convert(path: Path):
    """Return (new contents, what was done). The contents are None if the file is already in the common layout."""
    m = loadmat(path)
    keys = {k for k in m if not k.startswith("__")}

    if {"x", "t", "u"} <= keys and m["x"].ndim == 2 and m["x"].shape[1] == 1:
        return None, "already in the common layout"
    if {"x", "y", "u", "v"} <= keys and m["x"].shape[1] == 1:
        return None, "already in the common layout"

    if {"xx", "tt", "uu"} <= keys:                      # Burgers
        out = {"x": _col(m["xx"]), "t": _col(m["tt"]), "u": _col(m["uu"])}
        return out, "xx, tt, uu -> x, t, u"

    if {"x", "t", "usol"} <= keys:                      # KS (grid format)
        x, t, usol = m["x"].ravel(), m["t"].ravel(), np.asarray(m["usol"], dtype=np.float64)
        if usol.shape != (x.size, t.size):
            raise ValueError(f"{path}: usol has shape {usol.shape}, which does not match x({x.size}) x t({t.size})")
        T, X = np.meshgrid(t, x)                        # both (Nx, Nt)
        out = {"x": _col(X), "t": _col(T), "u": _col(usol)}
        return out, f"grid ({x.size} x {t.size}) -> flat ({x.size * t.size}, 1)"

    raise ValueError(f"{path}: unrecognised keys {sorted(keys)}")


def verify(src: Path, dst: Path):
    """Check that not a single (coordinate, value) pair changed in the rewrite."""
    def points(p):
        m = loadmat(p)
        if {"x", "t", "usol"} <= set(m):
            T, X = np.meshgrid(m["t"].ravel(), m["x"].ravel())
            return np.hstack([_col(X), _col(T), _col(m["usol"])])
        if {"xx", "tt", "uu"} <= set(m):
            return np.hstack([_col(m["xx"]), _col(m["tt"]), _col(m["uu"])])
        if {"x", "t", "u"} <= set(m):
            return np.hstack([_col(m["x"]), _col(m["t"]), _col(m["u"])])
        cols = ["x", "y", "u", "v"] + [k for k in ("p", "nu") if k in m]
        return np.hstack([_col(m[k]) for k in cols])
    a, b = points(src), points(dst)
    if a.shape != b.shape:
        raise AssertionError(f"the number of points changed: {a.shape} -> {b.shape}")
    d = np.abs(a - b).max()
    if d != 0.0:
        raise AssertionError(f"the values changed: largest difference {d:.3e}")
    return a.shape[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_root", help="directory holding 01_Burgers/ and the other case directories")
    ap.add_argument("--out", default=None, help="where to write (default: rewrite in place)")
    ap.add_argument("--check", action="store_true", help="only report, do not rewrite")
    ap.add_argument("--keep-original", action="store_true",
                    help="when rewriting in place, keep the original as <name>.orig (kept by default)")
    a = ap.parse_args()

    root = Path(a.data_root).resolve()
    out_root = Path(a.out).resolve() if a.out else root
    n_bad = 0
    for rel in ONE_D + TWO_D:
        src = root / rel
        if not src.exists():
            print(f"[missing ] {rel}")
            n_bad += 1
            continue
        try:
            new, what = convert(src)
        except ValueError as e:
            print(f"[NG  ] {rel}: {e}")
            n_bad += 1
            continue
        if new is None:
            print(f"[OK  ] {rel}: {what}")
            if out_root != root:
                (out_root / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, out_root / rel)
            continue
        if a.check:
            print(f"[convert ] {rel}: {what}")
            continue
        dst = out_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst == src:
            shutil.copy2(src, src.with_suffix(src.suffix + ".orig"))
        savemat(dst, new, do_compression=True)
        n = verify(src.with_suffix(src.suffix + ".orig") if dst == src else src, dst)
        print(f"[done    ] {rel}: {what}  ({n} points, values identical)")
    if a.check:
        print("\n--check given, nothing was rewritten.")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
