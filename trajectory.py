import numpy as np
import pandas as pd


class Trajectory:
    """
    k_trajectory : (nTR, nReadoutPoints) complex array, kx + 1j*ky
    imageSize    : (ny, nx)
    FoV          : (y, x) in mm
    """

    def __init__(self, name: str, k_trajectory: np.ndarray, imageSize: tuple,
                 spectralLength: float, FoV: tuple, dwellTime: float, sw: float,
                 t: np.ndarray, spatialPoints: int, TR: float = 1.0):

        self.name = name
        self.k_trajectory = np.asarray(k_trajectory, dtype=complex)
        self.imageSize = tuple(imageSize)
        self.spectralLength = spectralLength
        self.dwellTime = dwellTime
        self.sw = sw
        self.t = np.asarray(t).ravel()
        self.spatialPoints = int(spatialPoints)
        self.TR = TR

        # FoV and pixel width, both as [y, x]
        self.FoV_y, self.FoV_x = FoV
        self.pixel_width_y = self.FoV_y / self.imageSize[0]
        self.pixel_width_x = self.FoV_x / self.imageSize[1]

        # Pixel-center coordinates
        self.spatial_coordinates_y = (
            -self.FoV_y / 2 + self.pixel_width_y / 2
            + np.arange(self.imageSize[0]) * self.pixel_width_y
        )
        self.spatial_coordinates_x = (
            -self.FoV_x / 2 + self.pixel_width_x / 2
            + np.arange(self.imageSize[1]) * self.pixel_width_x
        )

        # Same formula as the MATLAB version
        self.scanTime = self.k_trajectory.shape[0] * (
            self.TR + self.k_trajectory.shape[1] * self.dwellTime
        )

    def write_trajectory_to_file(self, filename: str):
        n_tr = self.k_trajectory.shape[0]
        sp = self.spatialPoints

        spatial_slice = self.k_trajectory[:, :sp]          # (nTR, sp)
        linear_traj = spatial_slice.reshape(-1)            # TR1 points, TR2 points, ...

        tr_idx = np.repeat(np.arange(1, n_tr + 1), sp)     # 1,1,...,2,2,...
        time = np.tile(self.t[:sp], n_tr)                  # t[:sp] repeated per TR

        df = pd.DataFrame({
            "TR": tr_idx,
            "Kx": linear_traj.real,
            "Ky": linear_traj.imag,
            "time": time,
        })
        df.to_csv(filename, index=False)







