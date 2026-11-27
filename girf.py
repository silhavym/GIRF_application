import os
import numpy as np
from scipy.interpolate import Akima1DInterpolator, interp1d
from scipy.signal.windows import tukey


def _load_girf_axis(girf_dir, axis):
    folder = os.path.join(girf_dir, axis)

    girf = np.load(os.path.join(folder, "GIRF_FT.npy"))
    ro_time = np.asarray(
        np.load(os.path.join(folder, "roTime.npy"))
    ).squeeze()

    # Expected GIRF layout: [zeroth, x, y, z] x frequency samples
    if girf.ndim != 2:
        raise ValueError(
            f"{axis}: expected a 2D GIRF_FT array; got {girf.shape}"
        )

    if girf.shape[0] != 4 and girf.shape[1] == 4:
        girf = girf.T

    if girf.shape[0] != 4:
        raise ValueError(
            f"{axis}: expected 4 GIRF components "
            f"(zeroth, x, y, z); got {girf.shape}"
        )

    if ro_time.ndim != 1 or len(ro_time) != girf.shape[1]:
        raise ValueError(
            f"{axis}: roTime length {len(ro_time)} does not match "
            f"GIRF length {girf.shape[1]}"
        )

    dt = np.median(np.diff(ro_time))

    if dt <= 0 or not np.allclose(np.diff(ro_time), dt):
        raise ValueError(f"{axis}: roTime must be uniformly sampled")

    return girf, dt


def _interpolate_complex(x, y, x_new, use_akima):
    """
    Interpolate a complex response onto x_new. Frequencies outside the
    measured band [x[0], x[-1]] get a response of zero (no extrapolation),
    which avoids NaNs (Akima) and unbounded growth (linear).
    """
    x_new = np.asarray(x_new)
    inside = (x_new >= x[0]) & (x_new <= x[-1])
    out = np.zeros(x_new.shape, dtype=np.complex128)

    xq = x_new[inside]
    if xq.size == 0:
        return out

    if use_akima:
        real = Akima1DInterpolator(x, np.real(y))(xq)
        imag = Akima1DInterpolator(x, np.imag(y))(xq)
    else:
        real = interp1d(x, np.real(y), kind="linear")(xq)
        imag = interp1d(x, np.imag(y), kind="linear")(xq)

    out[inside] = real + 1j * imag
    return out


def apply_bacon_girf_kspace(k_nominal, t, girf_dir):
    """
    Apply the first-order spatial GIRF responses to a 3D nominal
    k-space trajectory.

    k_nominal shape: (..., samples, 3)
    t shape: (samples,)

    Each axis folder must contain:
        GIRF_FT.npy: (4, frequency_samples)
        roTime.npy:  (frequency_samples,)
    """

    k_nominal = np.asarray(k_nominal)
    t = np.asarray(t).squeeze()

    if k_nominal.shape[-1] != 3:
        raise ValueError(
            "Expected k_nominal to have x, y, z in its last dimension"
        )

    if k_nominal.shape[-2] != len(t):
        raise ValueError(
            "The trajectory sample dimension must match len(t)"
        )

    dt = np.median(np.diff(t))

    if dt <= 0 or not np.allclose(np.diff(t), dt):
        raise ValueError("Trajectory time vector must be uniformly sampled")

    # Load one GIRF for each commanded input-gradient axis.
    girfs = {axis: _load_girf_axis(girf_dir, axis) for axis in ("x", "y", "z")}

    n = len(t)
    freq = np.fft.fftshift(np.fft.fftfreq(n, d=dt))

    # Bacon-style Tukey filtering of the input spectrum.
    window = tukey(n, alpha=0.93) ** 25

    # Flatten all shots/loops while preserving the sample and xyz axes.
    original_shape = k_nominal.shape
    k = k_nominal.reshape(-1, n, 3)

    k_corrected = np.zeros(k.shape, dtype=np.complex128)

    for p, input_axis in enumerate(("x", "y", "z")):

        girf, girf_dt = girfs[input_axis]

        girf_freq = np.fft.fftshift(
            np.fft.fftfreq(girf.shape[1], d=girf_dt)
        )

        # FFT of the nominal k trajectory along the sample dimension.
        input_k_ft = np.fft.fftshift(
            np.fft.fft(k[:, :, p], axis=-1),
            axes=-1
        )

        # Bacon's finite-sampling sinc correction (same for all outputs).
        girf_sinc = np.sinc(girf_freq * girf_dt)
        girf_sinc = np.where(np.abs(girf_sinc) < 1e-8, 1e-8, girf_sinc)

        for output_axis in range(3):

            # GIRF row 0 is zeroth order; rows 1,2,3 are x,y,z.
            response = girf[output_axis + 1] / girf_sinc

            # Akima for same-axis terms, linear for cross-axis terms.
            use_akima = (p == output_axis)

            response_interp = _interpolate_complex(
                girf_freq, response, freq, use_akima
            )

            corrected_ft = (
                input_k_ft
                * response_interp[None, :]
                * window[None, :]
            )

            corrected = np.fft.ifft(
                np.fft.ifftshift(corrected_ft, axes=-1),
                axis=-1
            )

            k_corrected[:, :, output_axis] += corrected

    # Preserve the original trajectory shape and return real k-space.
    return np.real(k_corrected).reshape(original_shape)


def apply_girf_kspace(k_complex, t, girf_dir):
    """
    Convenience wrapper for 2D trajectories stored as kx + 1j*ky.

    k_complex shape: (shots, samples), complex
    Returns: (shots, samples), complex (corrected kx + 1j*ky)
    """
    k_complex = np.asarray(k_complex)
    k3 = np.stack(
        [k_complex.real, k_complex.imag, np.zeros_like(k_complex.real)],
        axis=-1,
    )  # (shots, samples, 3)

    k_out = apply_bacon_girf_kspace(k3, t, girf_dir)

    return k_out[..., 0] + 1j * k_out[..., 1]