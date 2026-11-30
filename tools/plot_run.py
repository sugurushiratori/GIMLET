"""Quick plot of a training run (1D Burgers).

    python tools/plot_run.py <output_dir>

Run tools/eval_eta_burgers.py first to produce eta_ux.tsv.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]
adam = np.loadtxt(f"{out}/loss_Adam.dat")    # iter total GE OBS Test L2 Re
qn = np.loadtxt(f"{out}/loss_BFGS.dat")
e = np.loadtxt(f"{out}/eta_ux.tsv")          # output of eval_eta_burgers.py: u_x  eta

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for arr, lab in [(adam, "Adam"), (qn, "SS-Broyden")]:
    ax[0].semilogy(arr[:, 0], arr[:, 2], label=f"GE ({lab})")
    ax[0].semilogy(arr[:, 0], arr[:, 3], "--", label=f"OBS ({lab})")
ax[0].set_xlabel("iteration"); ax[0].set_ylabel("loss"); ax[0].legend(fontsize=7)

ax[1].plot(e[:, 0], e[:, 1], "-", label="learned")
ax[1].axhline(0.01 / np.pi, color="k", ls="--", lw=1, label=r"true $0.01/\pi$")
ax[1].set_xlabel(r"$u_x$"); ax[1].set_ylabel(r"$\eta=\theta'(u_x)/u_x$")
ax[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(f"{out}/summary.png", dpi=150)
print("saved", f"{out}/summary.png")
