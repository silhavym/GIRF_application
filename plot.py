"""Interactive plot helpers used by run.py: rosette turns and one-TR gradients."""
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, Slider


def choose_backend(requested=None):
    """Pick a backend that can actually show a window and print which one is used.
    Falls back to 'webagg' (interactive figure in your web browser) when there is no display."""
    if requested:
        plt.switch_backend(requested)
    else:
        cur = matplotlib.get_backend().lower()
        headless = sys.platform.startswith("linux") and not (
            os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        if cur in ("agg", "pdf", "svg", "ps", "cairo", "template") or headless:
            for b in ([] if headless else ["QtAgg", "TkAgg", "MacOSX"]) + ["webagg"]:
                try:
                    plt.switch_backend(b)
                    break
                except Exception:
                    continue
    print(f"matplotlib backend: {matplotlib.get_backend()}")
    if matplotlib.get_backend().lower() == "webagg":
        print("No window backend available: the figures open in your browser "
              "(URL printed below; Ctrl-C to quit).")


def str2bool(v):
    return str(v).lower() in ("true", "t", "1", "yes", "y")


def plot_turns(k_nom, k_gir, m, turns=1, plotover=True, out="rosette", save=False):
    """First `turns` turns of every shot. plotover=True: nominal + GIRF on one axes.
    Slider: axis range (1/mm)."""
    numshots = k_nom.shape[0]
    pts = int(round(np.pi / (m.omegaHz * m.adcDwellTimeHz)))     # samples per turn
    n = turns * pts + 1
    colors = plt.cm.hsv(np.linspace(0, 1, numshots, endpoint=False))

    if plotover:
        fig, ax = plt.subplots(figsize=(8, 9))
        for s in range(numshots):
            ax.plot(k_nom[s, :n].real, k_nom[s, :n].imag, "--", color="gray", lw=0.8)
            ax.plot(k_gir[s, :n].real, k_gir[s, :n].imag, color=colors[s], lw=1.3)
        ax.set_title(f"{numshots} shots, first {turns} turn(s): nominal (gray dashed) vs GIRF")
        axes = [ax]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(14, 8))
        for s in range(numshots):
            axes[0].plot(k_nom[s, :n].real, k_nom[s, :n].imag, color=colors[s])
            axes[1].plot(k_gir[s, :n].real, k_gir[s, :n].imag, color=colors[s])
        axes[0].set_title("Nominal"); axes[1].set_title("GIRF")
    for a in axes:
        a.set_aspect("equal"); a.grid(True); a.set_xlabel("kx (1/mm)"); a.set_ylabel("ky (1/mm)")
    fig.tight_layout(rect=[0, 0.08, 1, 1])

    kmax = float(np.abs(k_nom).max())
    sl = Slider(fig.add_axes([0.25, 0.03, 0.5, 0.03]), "Axis range (1/mm)",
                kmax * 0.02, kmax * 1.3, valinit=kmax * 1.05)

    def set_range(v):
        for a in axes:
            a.set_xlim(-v, v); a.set_ylim(-v, v)
        fig.canvas.draw_idle()

    sl.on_changed(set_range); set_range(kmax * 1.05)
    fig._widgets = [sl]                                          # keep references alive
    if save:
        fig.savefig(f"{out}_turns.png", dpi=150)
    return fig


def plot_gradient(k_nom, k_gir, m, gamma_hz_per_t, shot=0, zoom_ms=4.0, out="rosette",
                  k_gir_nopad=None, save=False):
    """Nominal vs GIRF gradient for one TR (one shot), overlaid.
    Top: full TR (small). Middle/bottom: first/last `zoom_ms` (large).
    Sliders: zoom window (ms) and y-limit (mT/m); 'Auto Y' button re-fits y to the data."""
    dt = m.adcDwellTimeHz
    g = lambda k: np.gradient(k, dt) * 1e3 / gamma_hz_per_t * 1e3   # k 1/mm -> mT/m
    t = m.t * 1e3
    T = t[-1]
    curves = [("nominal", g(k_nom[shot]), dict(lw=1.2)),
              ("GIRF", g(k_gir[shot]), dict(lw=1.2, alpha=0.85))]
    if k_gir_nopad is not None:
        curves.append(("GIRF, no pad", g(k_gir_nopad[shot]), dict(lw=1.0, ls="--")))

    fig = plt.figure(figsize=(15, 12))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 3, 3])
    axs = [[fig.add_subplot(gs[r, c]) for c in range(2)] for r in range(3)]
    names = ["full TR", "first window", "last window"]
    for r in range(3):
        for c, (lab, part) in enumerate([("Gx", np.real), ("Gy", np.imag)]):
            a = axs[r][c]
            for label, gr, kw in curves:
                a.plot(t, part(gr), label=label, **kw)
            a.set_title(f"{lab} - {names[r]}"); a.set_ylabel("mT/m"); a.grid(True)
    axs[0][0].legend(loc="upper right", fontsize=8)
    for c in range(2):
        axs[2][c].set_xlabel("time (ms)")
    fig.suptitle(f"Gradient, one TR (shot {shot}), gamma = {gamma_hz_per_t/1e6:.4f} MHz/T")
    fig.tight_layout(rect=[0, 0.11, 1, 0.97])

    state = {"auto": True}
    gmax = max(np.abs(gr).max() for _, gr, _ in curves)

    def auto_y():
        for r in (1, 2):
            for c, part in enumerate((np.real, np.imag)):
                lo, hi = axs[r][c].get_xlim()
                mask = (t >= lo) & (t <= hi)
                vals = np.concatenate([part(gr)[mask] for _, gr, _ in curves])
                pad = 0.06 * (vals.max() - vals.min() + 1e-12)
                axs[r][c].set_ylim(vals.min() - pad, vals.max() + pad)

    def set_zoom(v):
        for c in range(2):
            axs[1][c].set_xlim(0, v); axs[2][c].set_xlim(T - v, T)
        if state["auto"]:
            auto_y()
        fig.canvas.draw_idle()

    def set_ylim(v):
        state["auto"] = False
        for r in (1, 2):
            for c in range(2):
                axs[r][c].set_ylim(-v, v)
        fig.canvas.draw_idle()

    def reset_y(_event=None):
        state["auto"] = True
        auto_y(); fig.canvas.draw_idle()

    s_zoom = Slider(fig.add_axes([0.15, 0.06, 0.5, 0.025]), "Zoom window (ms)",
                    0.2, 30.0, valinit=zoom_ms)
    s_y = Slider(fig.add_axes([0.15, 0.02, 0.5, 0.025]), "Y limit ± (mT/m)",
                 0.5, gmax * 1.3, valinit=min(gmax * 1.1, gmax * 1.3))
    btn = Button(fig.add_axes([0.72, 0.02, 0.1, 0.065]), "Auto Y")
    s_zoom.on_changed(set_zoom); s_y.on_changed(set_ylim); btn.on_clicked(reset_y)
    set_zoom(zoom_ms)
    fig._widgets = [s_zoom, s_y, btn]
    if save:
        fig.savefig(f"{out}_gradient_TR.png", dpi=150)
    return fig
