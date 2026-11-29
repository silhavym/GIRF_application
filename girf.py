import glob
import os
import numpy as np
from scipy.interpolate import Akima1DInterpolator, interp1d
from scipy.signal.windows import tukey


def _load_girf_axis(girf_dir, axis, order=1):
    """
    Load a GIRF written by jbbacon/GIRF_PE_Python
    (PE_script_OptimizedGIRFCalculation.py), which saves

        SphericalHarmonics_{X|Y|Z}_{order}.npz
            GIRF_FT  : list of (nRO, 1) arrays -> (ncoef, nRO, 1)
                       coefficient order: B0, x, y, z, ...
            freqFull : (nRO,) frequency axis in Hz (fft-shifted)
            roTime   : not used here

    The file is searched for in girf_dir (recursively, so a Results<N>
    subfolder is fine).
    """
    base = f"SphericalHarmonics_{axis.upper()}_{order}"
    root = str(girf_dir)

    # Either the .npz itself, or a folder of the same name holding the
    # unzipped GIRF_FT.npy / freqFull.npy files.
    npz_matches = sorted(
        glob.glob(os.path.join(root, "**", base + ".npz"), recursive=True)
    )
    dir_matches = sorted(
        p for p in glob.glob(os.path.join(root, "**", base), recursive=True)
        if os.path.isdir(p)
    )
    matches = npz_matches + dir_matches

    if not matches:
        raise FileNotFoundError(f"Could not find {base}(.npz) under {root}")
    if len(matches) > 1:
        raise ValueError(
            f"Found several {base} matches, point --girf_dir at one: "
            f"{matches}"
        )

    match = matches[0]
    if os.path.isdir(match):
        girf = np.asarray(
            np.load(os.path.join(match, "GIRF_FT.npy"), allow_pickle=True)
        )
        freq = np.asarray(
            np.load(os.path.join(match, "freqFull.npy"), allow_pickle=True)
        ).squeeze()
    else:
        with np.load(match, allow_pickle=True) as d:
            girf = np.asarray(d["GIRF_FT"])
            freq = np.asarray(d["freqFull"]).squeeze()

    # (ncoef, nRO, 1) -> (ncoef, nRO)
    if girf.ndim == 3 and girf.shape[-1] == 1:
        girf = girf[..., 0]

    if girf.ndim != 2:
        raise ValueError(f"{axis}: unexpected GIRF_FT shape {girf.shape}")

    if girf.shape[0] < 4:
        raise ValueError(
            f"{axis}: need at least 4 coefficients (B0, x, y, z); "
            f"got {girf.shape[0]}"
        )

    girf = girf[:4]  # B0, x, y, z

    if freq.ndim != 1 or len(freq) != girf.shape[1]:
        raise ValueError(
            f"{axis}: freqFull length {len(freq)} does not match "
            f"GIRF length {girf.shape[1]}"
        )

    df = np.median(np.diff(freq))
    if df <= 0 or not np.allclose(np.diff(freq), df, rtol=1e-6):
        raise ValueError(f"{axis}: freqFull must be uniform and ascending")

    # Sampling interval implied by the frequency axis (seconds).
    dt = 1.0 / (len(freq) * df)

    return girf, freq, dt


def _interpolate_complex(x, y, x_new, use_akima):
    """
    Interpolate a complex response onto x_new. Frequencies outside the
    measured band [x[0], x[-1]] get a response of zero (no extrapolation),
    which avoids NaNs (Akima) and unbounded growth (linear).
    """
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()
    x_new = np.asarray(x_new).ravel()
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


def apply_bacon_girf_kspace(k_nominal, t, girf_dir, order=1):
    """
    Apply the first-order spatial GIRF responses to a 3D nominal
    k-space trajectory.

    k_nominal shape: (..., samples, 3)
    t shape: (samples,)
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

    # One GIRF per commanded input-gradient axis.
    girfs = {
        axis: _load_girf_axis(girf_dir, axis, order)
        for axis in ("x", "y", "z")
    }

    n = len(t)
    freq = np.fft.fftshift(np.fft.fftfreq(n, d=dt))

    # Bacon-style Tukey filtering of the input spectrum.
    window = tukey(n, alpha=0.93) ** 25

    # Flatten all shots/loops while preserving the sample and xyz axes.
    original_shape = k_nominal.shape
    k = k_nominal.reshape(-1, n, 3)

    k_corrected = np.zeros(k.shape, dtype=np.complex128)

    for p, input_axis in enumerate(("x", "y", "z")):

        girf, girf_freq, girf_dt = girfs[input_axis]

        # FFT of the nominal k trajectory along the sample dimension.
        input_k_ft = np.fft.fftshift(
            np.fft.fft(k[:, :, p], axis=-1),
            axes=-1
        )

        # Bacon's finite-sampling sinc correction (same for all outputs).
        girf_sinc = np.sinc(girf_freq * girf_dt)
        girf_sinc = np.where(np.abs(girf_sinc) < 1e-8, 1e-8, girf_sinc)

        for output_axis in range(3):

            # GIRF row 0 is B0; rows 1,2,3 are x,y,z.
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


def apply_girf_kspace(k_complex, t, girf_dir, order=1, pad=0):
    """
    Convenience wrapper for 2D trajectories stored as kx + 1j*ky.

    k_complex shape: (shots, samples), complex
    pad: number of samples added on each side before the FFT filtering and
         cropped afterwards. The front is zero (k = 0, gradient off) and the
         end holds the last k value (gradient off), which removes the
         wrap-around spikes at the start and end of the readout.
    Returns: (shots, samples), complex (corrected kx + 1j*ky)
    """
    k_complex = np.asarray(k_complex)
    t = np.asarray(t).squeeze()
    n = k_complex.shape[-1]
    if pad > 0:
        dt = np.median(np.diff(t))
        front = np.zeros(k_complex.shape[:-1] + (pad,), dtype=complex)
        back = np.repeat(k_complex[..., -1:], pad, axis=-1)
        k_complex = np.concatenate([front, k_complex, back], axis=-1)
        t = t[0] + (np.arange(n + 2 * pad) - pad) * dt

    k3 = np.stack(
        [k_complex.real, k_complex.imag, np.zeros_like(k_complex.real)],
        axis=-1,
    )  # (shots, samples, 3)

    k_out = apply_bacon_girf_kspace(k3, t, girf_dir, order)
    out = k_out[..., 0] + 1j * k_out[..., 1]
    return out[..., pad:pad + n] if pad > 0 else out
