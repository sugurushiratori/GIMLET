"""File output helpers shared by all backends (loss histories, landscape VTS/TSV, results)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np


def backup_existing_file(filepath: str) -> None:
    """Rename an existing file to <stem>N<suffix> (behaviour of the original run_train.py)."""
    p = Path(filepath)
    if not p.exists():
        return
    counter = 1
    while True:
        new_path = p.with_name(f"{p.stem}{counter}{p.suffix}")
        if not new_path.exists():
            p.rename(new_path)
            print(f"existing file '{p.name}' renamed into '{new_path.name}'")
            return
        counter += 1


def save_loss_history(path, rows, labels, backup=True):
    """rows: list of [iter, total, sub_1, ...]

    backup=False is for overwriting intermediate saves (called repeatedly during a run, so nothing is kept).
    """
    if backup:
        backup_existing_file(path)
    header = "iter\ttotal\t" + "\t".join(labels)
    np.savetxt(path, np.asarray(rows, dtype=np.float64), fmt="%.6e", delimiter="\t", header=header)


def format_log(it, total, labels, values):
    s = f"iter: {it}\t total: {total:.6e}"
    for lab, v in zip(labels, values):
        v = v.detach() if hasattr(v, "detach") else v   # torch warns if requires_grad is still set
        s += f"\t{lab}: {float(v):.3e}"
    return s


# ---------------------------------------------------------------- loss landscape output
def _vts_dataarray(name, arr, ncomp=1):
    body = " ".join(f"{v:.9e}" for v in np.asarray(arr, dtype=np.float64).ravel())
    return (f'<DataArray type="Float64" Name="{name}" NumberOfComponents="{ncomp}" format="ascii">'
            f"{body}</DataArray>\n")


def write_vts(filename, A, B, Z, point_data: dict):
    """Minimal VTK XML StructuredGrid writer (no pyvista dependency).
    A, B, Z: (Na, Nb) arrays; VTK ordering is i (alpha) fastest -> Fortran order."""
    Na, Nb = A.shape
    pts = np.stack([A.ravel(order="F"), B.ravel(order="F"), Z.ravel(order="F")], axis=1)
    ext = f"0 {Na - 1} 0 {Nb - 1} 0 0"
    with open(filename, "w") as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="StructuredGrid" version="0.1" byte_order="LittleEndian">\n')
        f.write(f'<StructuredGrid WholeExtent="{ext}">\n<Piece Extent="{ext}">\n<PointData>\n')
        for k, v in point_data.items():
            f.write(_vts_dataarray(k, np.asarray(v).ravel(order="F")))
        f.write("</PointData>\n<Points>\n")
        f.write(_vts_dataarray("Points", pts, 3))
        f.write("</Points>\n</Piece>\n</StructuredGrid>\n</VTKFile>\n")


def save_landscape(out_dir, alphas, betas, losses, clip_q=0.999, z_mode="log", tag=""):
    a = np.asarray(alphas).ravel()
    b = np.asarray(betas).ravel()
    Z = np.asarray(losses, dtype=np.float64)
    assert Z.shape == (a.size, b.size)
    flat = Z.ravel()
    good = np.isfinite(flat)
    hi = np.quantile(flat[good], clip_q) if good.any() else np.nan
    Zclip = np.minimum(Z, hi) if np.isfinite(hi) else Z
    Zlog = np.log10(Zclip - np.nanmin(Zclip) + 1e-12)
    Zh = {"raw": Z, "clip": Zclip, "log": Zlog}[z_mode]
    A, B = np.meshgrid(a, b, indexing="ij")
    write_vts(os.path.join(out_dir, f"loss_landscape{tag}.vts"), A, B, Zh,
              {"loss_raw": Z, "loss_clip": Zclip, "loss_log": Zlog})
    out = np.stack([A.ravel(), B.ravel(), Z.ravel(), np.log(np.maximum(Z.ravel(), 1e-300))], axis=1)
    np.savetxt(os.path.join(out_dir, f"loss_landscape{tag}.tsv"), out, fmt="%.6e", delimiter="\t",
               header="alpha\tbeta\tloss\tlog_loss")
    _plot_landscape(os.path.join(out_dir, f"loss_landscape{tag}.png"), a, b, Z)
    i, j = np.unravel_index(np.nanargmin(Z), Z.shape)
    return a[i], b[j], Z[i, j]


def _plot_landscape(path, a, b, Z):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    L = np.log10(np.maximum(Z, 1e-300))
    cs = ax.contourf(a, b, L.T, levels=40, cmap="viridis")
    ax.contour(a, b, L.T, levels=15, colors="k", linewidths=0.3)
    ax.plot(0, 0, "r+", ms=10)
    fig.colorbar(cs, ax=ax, label="log10 loss")
    ax.set_xlabel(r"$\alpha$ (direction 1)")
    ax.set_ylabel(r"$\beta$ (direction 2)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_pca_info(out_dir, S, scores1, scores2):
    S = np.asarray(S)
    np.savetxt(os.path.join(out_dir, "PCA_spectrum.dat"), S / (S[0] + 1e-12), fmt="%.6e")
    np.savetxt(os.path.join(out_dir, "PCA_sample_projection.dat"),
               np.stack([np.asarray(scores1), np.asarray(scores2)], axis=1), fmt="%.6e", delimiter="\t")


def pca_directions(G):
    """G: (n_samples, n_params) per-sample gradients. Returns orthonormal v1, v2, S, scores."""
    G = G - G.mean(axis=0, keepdims=True)
    _, S, Vt = np.linalg.svd(G, full_matrices=False)
    v1 = Vt[0] / (np.linalg.norm(Vt[0]) + 1e-12)
    v2 = Vt[1] - (Vt[1] @ v1) * v1
    v2 = v2 / (np.linalg.norm(v2) + 1e-12)
    return v1, v2, S, G @ v1, G @ v2


def random_directions(params: dict, names, rng):
    """Filter-normalised random directions (Li et al., NeurIPS 2018), per parameter tensor/row."""
    def one():
        parts = []
        for k in names:
            w = params[k]
            if hasattr(w, "detach"):          # torch: may live on the GPU
                w = w.detach().cpu()
            w = np.asarray(w, dtype=np.float64)
            d = rng.standard_normal(w.shape)
            if w.ndim >= 2:     # per output row ("filter")
                d *= np.linalg.norm(w, axis=1, keepdims=True) / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
            else:
                d *= np.linalg.norm(w) / (np.linalg.norm(d) + 1e-12)
            parts.append(d.ravel())
        return np.concatenate(parts)
    return one(), one()


def subsample(X, n, rng):
    if n is None or n >= X.shape[0]:
        return X
    return X[rng.choice(X.shape[0], n, replace=False)]
