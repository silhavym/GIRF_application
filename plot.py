"""Plot helpers used by run.py: rosette turns (nominal vs GIRF) and one-TR gradients."""
import matplotlib.pyplot as plt
import numpy as np


def str2bool(v):
    return str(v).lower() in ("true", "t", "1", "yes", "y")


def plot_turns(k_nom, k_gir, m, turns=1, plotover=True, out="rosette"):
    """First `turns` turns of every shot. plotover=True: nominal + GIRF on one axes."""
    numshots = k_nom.shape[0]
    pts = int(round(np.pi / (m.omegaHz * m.adcDwellTimeHz)))     # samples per turn
    n = turns * pts + 1
    colors = plt.cm.hsv(np.linspace(0, 1, numshots, endpoint=False))

    if plotover:
        fig, ax = plt.subplots(figsize=(8, 8))
        for s in range(numshots):
            ax.plot(k_nom[s, :n].real, k_nom[s, :n].imag, "--", color="gray", lw=0.8)
            ax.plot(k_gir[s, :n].real, k_gir[s, :n].imag, color=colors[s], lw=1.3)
        ax.set_title(f"{numshots} shots, first {turns} turn(s): nominal (gray dashed) vs GIRF")
        axes = [ax]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(14, 7))
        for s in range(numshots):
            axes[0].plot(k_nom[s, :n].real, k_nom[s, :n].imag, color=colors[s])
            axes[1].plot(k_gir[s, :n].real, k_gir[s, :n].imag, color=colors[s])
        axes[0].set_title("Nominal"); axes[1].set_title("GIRF")
    for a in axes:
        a.set_aspect("equal"); a.grid(True); a.set_xlabel("kx (1/mm)"); a.set_ylabel("ky (1/mm)")
    fig.tight_layout(); fig.savefig(f"{out}_turns.png", dpi=150); plt.close(fig)


def plot_gradient(k_nom, k_gir, m, gamma_hz_per_t, shot=0, out="rosette"):
    """Nominal vs GIRF gradient for one TR (one shot), overlaid. k assumed in 1/mm."""
    dt = m.adcDwellTimeHz
    g = lambda k: np.gradient(k, dt) * 1e3 / gamma_hz_per_t * 1e3   # -> mT/m
    gn, gg = g(k_nom[shot]), g(k_gir[shot])
    t = m.t * 1e3
    fig, ax = plt.subplots(2, 1, figsize=(14, 7))
    for a, (lab, x, y) in zip(ax, [("Gx", gn.real, gg.real), ("Gy", gn.imag, gg.imag)]):
        a.plot(t, x, label="nominal", lw=1); a.plot(t, y, label="GIRF", lw=1, alpha=0.85)
        a.set_ylabel(f"{lab} (mT/m)"); a.grid(True)
    ax[0].legend(); ax[1].set_xlabel("time (ms)")
    ax[0].set_title(f"Gradient, one TR (shot {shot}), gamma = {gamma_hz_per_t/1e6:.4f} MHz/T")
    fig.tight_layout(); fig.savefig(f"{out}_gradient_TR.png", dpi=150); plt.close(fig)