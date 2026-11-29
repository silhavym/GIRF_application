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


def plot_gradient(k_nom, k_gir, m, gamma_hz_per_t, shot=0, zoom_ms=4.0, out="rosette",
                  k_gir_nopad=None):
    """Nominal vs GIRF gradient for one TR (one shot), overlaid.
    Small full-TR row on top, large zooms on the first and last `zoom_ms` below.
    If k_gir_nopad is given it is drawn too (dashed) to compare with the padded result."""
    dt = m.adcDwellTimeHz
    g = lambda k: np.gradient(k, dt) * 1e3 / gamma_hz_per_t * 1e3   # k 1/mm -> mT/m
    t = m.t * 1e3
    curves = [("nominal", g(k_nom[shot]), dict(lw=1.2)),
              ("GIRF", g(k_gir[shot]), dict(lw=1.2, alpha=0.85))]
    if k_gir_nopad is not None:
        curves.append(("GIRF, no pad", g(k_gir_nopad[shot]), dict(lw=1.0, ls="--")))
    z = int(round(zoom_ms * 1e-3 / dt))
    views = [("full TR", slice(None)), (f"first {zoom_ms:g} ms", slice(0, z)),
             (f"last {zoom_ms:g} ms", slice(len(t) - z, None))]
    fig = plt.figure(figsize=(15, 12))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 3, 3])
    for r, (name, sl) in enumerate(views):
        for c, (lab, part) in enumerate([("Gx", np.real), ("Gy", np.imag)]):
            a = fig.add_subplot(gs[r, c])
            for label, gr, kw in curves:
                a.plot(t[sl], part(gr)[sl], label=label, **kw)
            a.set_title(f"{lab} - {name}"); a.set_ylabel("mT/m"); a.grid(True)
            if r == 0 and c == 0: a.legend(loc="upper right", fontsize=8)
            if r == 2: a.set_xlabel("time (ms)")
    fig.suptitle(f"Gradient, one TR (shot {shot}), gamma = {gamma_hz_per_t/1e6:.4f} MHz/T")
    fig.tight_layout(); fig.savefig(f"{out}_gradient_TR.png", dpi=150); plt.close(fig)
