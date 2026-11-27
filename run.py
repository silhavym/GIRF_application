import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from girf import apply_girf_kspace
from properties import MRSI
from trajectory import Trajectory


def main(girf_dir: str | Path = "girf_output") -> None:
    m = MRSI()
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

    points = int(np.ceil(np.pi / (m.omegaHz * m.adcDwellTimeHz)))

    plt.figure(figsize=(7, 7))
    for shot in k_girf:
        plt.plot(shot[:points].real, shot[:points].imag)
    plt.axis("equal")
    plt.xlabel("kx")
    plt.ylabel("ky")
    plt.title("Rosette - GIRF Trajectory")
    plt.grid(True)
    plt.savefig("rosette_girf.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 7))
    for shot in m.KSpaceTrajectory:
        plt.plot(shot[:points].real, shot[:points].imag)
    plt.axis("equal")
    plt.xlabel("kx")
    plt.ylabel("ky")
    plt.title("Rosette - Nominal Trajectory")
    plt.grid(True)
    plt.savefig("rosette_nom.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate GIRF-corrected rosette trajectory.")
    parser.add_argument(
        "--girf_dir",
        type=Path,
        default=Path("girf_output"),
        help="Path to folder containing x/, y/, and z/ GIRF subdirectories.",
    )
    args = parser.parse_args()
    main(girf_dir=args.girf_dir)