"""Generate the N_data x noise sweep of the original input_files/ (server_NdXXXXX_noiseYYYY.yaml).

    python tools/make_sweep.py            -> configs/burgers1d/sweep/*.yaml
Each file only contains the differences to base.yaml.
"""
import itertools
from pathlib import Path

ND = [100, 1000, 2500, 5000, 10000]
NOISE = [0.0, 0.01, 0.1, 0.25, 0.5]
QN_EPOCHS = 19000

out = Path(__file__).resolve().parents[1] / "configs" / "burgers1d" / "sweep"
out.mkdir(parents=True, exist_ok=True)
for nd, nz in itertools.product(ND, NOISE):
    name = f"server_Nd{nd:05d}_noise{int(round(nz * 1000)):04d}"
    (out / f"{name}.yaml").write_text(
        f"_base_: ../base.yaml\noutput_dir: {name}\n"
        f"data: {{n_data: {nd}, noise: {nz}}}\n"
        f"train:\n  quasi_newton: {{epochs: {QN_EPOCHS}}}\n")
print(f"written {len(ND) * len(NOISE)} files to {out}")
