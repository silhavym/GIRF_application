from pathlib import Path
import numpy as np

def _load_axis_girf_spectrum(
    axis_dir: Path,
    n_samples: int,
    dt: float,
) -> np.ndarray:
    """
    Load GIFR_FT.npy and roTime.npy from an axis subfolder (e.g. girf_out/x)
    and align the transfer function onto np.fft.fftfreq(n_samples, d=dt).
    """
    ft_path = axis_dir / "GIFR_FT.npy"
    ro_time_path = axis_dir / "roTime.npy"

    h_raw = np.asarray(np.load(ft_path)).ravel()
    target_freqs = np.fft.fftfreq(n_samples, d=dt)

    if ro_time_path.exists():
        ro_time = np.asarray(np.load(ro_time_path), dtype=np.float64).ravel()
        dt_girf = float(np.median(np.diff(ro_time))) if ro_time.size >= 2 else dt
    else:
        dt_girf = dt

    n_girf = h_raw.size
    if n_girf == n_samples and np.isclose(dt_girf, dt):
        return h_raw.astype(np.complex128)

    f_unshifted = np.fft.fftfreq(n_girf, d=dt_girf)
    if np.abs(h_raw[0]) < np.abs(h_raw[n_girf // 2]):
        f_src = np.fft.fftshift(np.fft.fftfreq(n_girf, d=dt_girf))
        h_src = np.fft.fftshift(h_raw)
    else:
        order = np.argsort(f_unshifted)
        f_src = f_unshifted[order]
        h_src = h_raw[order]

    mag = np.interp(target_freqs, f_src, np.abs(h_src), left=0.0, right=0.0)
    phase = np.interp(
        target_freqs, f_src, np.unwrap(np.angle(h_src)), left=0.0, right=0.0
    )
    return mag * np.exp(1j * phase)


def apply_girf_kspace(
    k_trajectory: np.ndarray,
    t: np.ndarray,
    girf_dir: str | Path,
    include_z: bool = False,
    gamma: float = 1.0,
) -> np.ndarray:
    """
    Apply x and y GIRFs from <girf_dir>/x and <girf_dir>/y (with optional z)
    to a complex 2D (kx + 1j*ky) k-space trajectory.
    """
    k_nom = np.asarray(k_trajectory, dtype=np.complex128)
    t = np.asarray(t, dtype=np.float64).ravel()
    n_samples = t.shape[0]
    dt = float(t[1] - t[0])

    if k_nom.shape[-1] != n_samples:
        raise ValueError("Last axis of k_trajectory must match len(t).")

    base_dir = Path(girf_dir)
    Hx = _load_axis_girf_spectrum(base_dir / "x", n_samples, dt)
    Hy = _load_axis_girf_spectrum(base_dir / "y", n_samples, dt)
    if include_z and (base_dir / "z").exists():
        _ = _load_axis_girf_spectrum(base_dir / "z", n_samples, dt)

    # 1. Nominal gradients Gx(t), Gy(t)
    dk_dt = np.gradient(k_nom, t, axis=-1, edge_order=2)
    gx_nom = dk_dt.real / gamma
    gy_nom = dk_dt.imag / gamma

    # 2. Filter nominal gradients in frequency domain
    gx_actual = np.fft.ifft(np.fft.fft(gx_nom, axis=-1) * Hx[None, :], axis=-1).real
    gy_actual = np.fft.ifft(np.fft.fft(gy_nom, axis=-1) * Hy[None, :], axis=-1).real

    # 3. Integrate actual gradients back to k-space
    dt_vec = np.diff(t)
    inc_x = 0.5 * gamma * (gx_actual[:, :-1] + gx_actual[:, 1:]) * dt_vec[None, :]
    inc_y = 0.5 * gamma * (gy_actual[:, :-1] + gy_actual[:, 1:]) * dt_vec[None, :]

    kx_actual = np.zeros_like(k_nom.real)
    ky_actual = np.zeros_like(k_nom.imag)
    kx_actual[:, 1:] = np.cumsum(inc_x, axis=-1)
    ky_actual[:, 1:] = np.cumsum(inc_y, axis=-1)

    k_actual = kx_actual + 1j * ky_actual
    k_actual += k_nom[:, :1] - k_actual[:, :1]
    return k_actual

    
