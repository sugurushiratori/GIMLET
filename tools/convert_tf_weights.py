"""Convert a .weights.h5 written by the paper's TensorFlow implementation into params.npz.

  python tools/convert_tf_weights.py --out params.npz \
      --pinn  <dir>/PINN.weights.h5 \
      --diss  <dir>/model_G.weights.h5            # burgers1d / ns2d
  python tools/convert_tf_weights.py --out params.npz \
      --pinn  <dir>/PINN.weights.h5 \
      --free0 <dir>/model_G0.weights.h5 --free1 <dir>/model_G1.weights.h5   # ks

Keras stores (in, out) and this code stores (out, in), so matrices are transposed. Both apply
softplus to the stored raw weights for the non-negativity constraint of the ICNN, so the values
carry over unchanged.

Note: the PINN of the paper's TF implementation uses tanh and has no per-layer scale a_l, so set
`model.pinn.activation: tanh` and `adaptive: false` when using converted weights. The mobility
coeff (ks) lives in Model_total and is not stored in the .h5, so it cannot be converted.
"""
from __future__ import annotations

import argparse
import re

import h5py
import numpy as np


def _leaves(h5, group):
    """Return the dense layers under group, ordered by the number in their name: [(name, [vars...]), ...]"""
    if group not in h5:
        return []
    g = h5[group]
    names = sorted(g.keys(), key=lambda s: int(re.search(r"(\d+)$", s).group(1)) if re.search(r"(\d+)$", s) else 0)
    out = []
    for n in names:
        v = g[n]["vars"]
        out.append((n, [np.array(v[k]) for k in sorted(v.keys(), key=int)]))
    return out


def convert_pinn(path):
    with h5py.File(path, "r") as f:
        hid = _leaves(f, "hiddenLayers")
        out = _leaves(f, "layers")
    if not hid or not out:
        raise ValueError(f"{path}: hiddenLayers / layers not found")
    p = {}
    for l, (_, v) in enumerate(hid):
        p[f"pinn.W{l}"] = v[0].T.copy()
        p[f"pinn.b{l}"] = v[1].copy()
    W, b = out[-1][1][0], out[-1][1][1]
    p["pinn.Wout"] = W.T.copy()
    p["pinn.bout"] = b.copy()
    return p


def convert_icnn(path, pre):
    with h5py.File(path, "r") as f:
        wl = _leaves(f, "hiddenLayersW")
        yl = _leaves(f, "hiddenLayersY")
        out = _leaves(f, "layers")
    if not wl or not out:
        raise ValueError(f"{path}: hiddenLayersW / layers not found")
    p = {}
    for l, (_, v) in enumerate(wl):
        p[f"{pre}.Wx{l}"] = v[0].T.copy()
        p[f"{pre}.bx{l}"] = v[1].copy()
    for i, (_, v) in enumerate(yl):          # Y starts at the first layer (l = i+1)
        p[f"{pre}.Wz{i + 1}"] = v[0].T.copy()
    p[f"{pre}.Wout"] = out[-1][1][0].T.copy()
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pinn")
    ap.add_argument("--diss")
    ap.add_argument("--free0")
    ap.add_argument("--free1")
    ap.add_argument("--log_Re", type=float, default=0.0)
    ap.add_argument("--mobility", type=float, default=None,
                    help="ks: the raw value before softplus. The TF side does not store it, so give it by hand")
    a = ap.parse_args()

    p = {}
    if a.pinn:
        p.update(convert_pinn(a.pinn))
    if a.diss:
        p.update(convert_icnn(a.diss, "diss"))
    for j, f in enumerate((a.free0, a.free1)):
        if f:
            p.update(convert_icnn(f, f"free{j}"))
    p["log_Re"] = np.array(float(a.log_Re))
    if a.mobility is not None:
        p["mobility"] = np.array(float(a.mobility))

    np.savez(a.out, **p)
    print(f"{a.out}: {len(p)} parameters, {sum(v.size for v in p.values())} elements in total")
    for k in sorted(p):
        print(f"  {k:16s} {tuple(p[k].shape)}")


if __name__ == "__main__":
    main()
