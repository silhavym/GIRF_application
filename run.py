import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from girf import apply_girf_kspace
from properties import MRSI
from trajectory import Trajectory
from plot import plot_turns, plot_gradient, str2bool


def main(girf_dir: str | Path = "girf_output", numshots: int = 12, turns: int = 1,
         plotover: bool = True, larmor: float = 127.732, b0: float = 3.0) -> None:
    m = MRSI(numShots=numshots)
    gamma = larmor * 1e6 / b0          # Hz/T, from Larmor frequency (MHz) and B0 (T)
    k_girf = apply_girf_kspace(m.KSpaceTrajectory, m.t, girf_dir=girf_dir)

    traj_girf = Trajectory(
        name="Rosette",
        k_trajectory=k_girf,
        imageSize=m.imagesize[:2],
        spectralLength=m.imagesize[2],
        FoV=m.Fovmm,
        dwellTime=m.adcDwellTimeHz,
        sw=m.spectralWidth,
        t=m.t,
        spatialPoints=m.spatialPointsPerLoop,
        TR=1,
    )
    traj_girf.write_trajectory_to_file("rosette_girf.csv")

    traj_nom = Trajectory(
        name="Rosette",
        k_trajectory=m.KSpaceTrajectory,
        imageSize=m.imagesize[:2],
        spectralLength=m.imagesize[2],
        FoV=m.Fovmm,
        dwellTime=m.adcDwellTimeHz,
        sw=m.spectralWidth,
        t=m.t,
        spatialPoints=m.spatialPointsPerLoop,
        TR=1,
    )
    traj_nom.write_trajectory_to_file("rosette_nom.csv")

    plot_turns(m.KSpaceTrajectory, k_girf, m, turns=turns, plotover=plotover)
    plot_gradient(m.KSpaceTrajectory, k_girf, m, gamma)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate GIRF-corrected rosette trajectory.")
    parser.add_argument(
        "--girf_dir",
        type=Path,
        default=Path("girf_output"),
        help="Path to folder containing x/, y/, and z/ GIRF subdirectories.",
    )
    parser.add_argument("--numshots", type=int, default=12)
    parser.add_argument("--turns", type=int, default=1)
    parser.add_argument("--plotover", type=str2bool, default=True,
                        help="true: nominal + GIRF of all shots on one axes")
    parser.add_argument("--larmor", type=float, default=127.732,
                        help="Larmor frequency in MHz (default 1H at 3 T)")
    parser.add_argument("--b0", type=float, default=3.0, help="Field strength in T")
    args = parser.parse_args()
    main(args.girf_dir, args.numshots, args.turns, args.plotover, args.larmor, args.b0)