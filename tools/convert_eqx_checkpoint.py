"""Convert a checkpoint of the ORIGINAL JAX code (model.eqx) into the v2 format (params.npz).

    python tools/convert_eqx_checkpoint.py --orig_dir ../jax/1D_Burgers \
        --config configs/burgers1d/base.yaml --eqx server/saved_weights/model.eqx --out params.npz

The v2 config must describe the same architecture (model.pinn.*, model.dissipation.layers/neurons,
symmetry: none). Put the resulting file at <checkpoint.dir>/params.npz to continue training or to
run the loss landscape with any backend.
NOTE (ns2d): models trained with the original 2D code used the buggy Model_total.net_G4
(dPhi/du_y replaced by dPhi/dv_y); their parameters are converted as they are.
"""
import argparse
import os
import sys

os.environ["JAX_ENABLE_X64"] = "True"
V2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, V2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig_dir", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--eqx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()

    import equinox as eqx
    import jax
    import numpy as np

    from GIMLET_common.config import load_config
    from GIMLET_common.params import save_npz
    from GIMLET_common.runner import Setup

    cfg = load_config(a.config, ["output_dir=/tmp/_convert"] + a.overrides)
    S = Setup(cfg, verbose=False)
    eqx_path = os.path.abspath(a.eqx)
    out_path = os.path.abspath(a.out)
    sys.path.insert(0, os.path.abspath(a.orig_dir))
    os.chdir(a.orig_dir)
    import FCINN as OF
    import Model_total as OM
    import Network as ON

    L, N = cfg.model.pinn.layers, cfg.model.pinn.neurons
    n_out = 1 if cfg.problem == "burgers1d" else 3
    k = jax.random.split(jax.random.PRNGKey(0), 3)
    pinn = ON.RotativeNetwork(lb=list(S.box[:, 0]), ub=list(S.box[:, 1]), input_dim=2, output_dim=n_out,
                              layer_sizes=[N] * L, domain=None, key=k[0])
    Gcls = OF.FCINN1 if cfg.problem == "burgers1d" else OF.FCINN4
    G = Gcls(lb=S.diss_lb, ub=S.diss_ub, inputDim=len(S.diss_lb), numLayers=cfg.model.dissipation.layers,
             numNeurons=cfg.model.dissipation.neurons, key=k[1])
    model = OM.Model_total(pinn, G)
    with open(eqx_path, "rb") as f:
        model = eqx.tree_deserialise_leaves(f, model)

    p = {}
    for l in range(L):
        lin = model.pinn.hiddenLayers.layers[2 * l]
        p[f"pinn.W{l}"], p[f"pinn.b{l}"] = lin.weight, lin.bias
        p[f"pinn.a{l}"] = model.pinn.hiddenLayers.layers[2 * l + 1].coeff
    p["pinn.Wout"], p["pinn.bout"] = model.pinn.outputLayer.weight, model.pinn.outputLayer.bias
    for l in range(G.numLayers):
        p[f"diss.Wx{l}"], p[f"diss.bx{l}"] = model.model_G1.hiddenLayersW[l].weight, model.model_G1.hiddenLayersW[l].bias
    for l in range(1, G.numLayers):
        p[f"diss.Wz{l}"] = model.model_G1.hiddenLayersY[l - 1].weight
    p["diss.Wout"] = model.model_G1.outputLayerY.weight
    p["log_Re"] = model.ratio_Re
    p = {kk: np.asarray(v) for kk, v in p.items()}
    ref = S.params0
    assert set(p) == set(ref) and all(p[kk].shape == ref[kk].shape for kk in p), "architecture mismatch"
    save_npz(out_path, p)
    print("written", out_path)


if __name__ == "__main__":
    main()
