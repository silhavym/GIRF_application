from properties import MRSI
import numpy as np
from trajectory import Trajectory
from girf import apply_girf_kspace
import matplotlib.pyplot as plt

m = MRSI()
k_girf = apply_girf_kspace(
    m.KSpaceTrajectory,
    m.t,
    girf_dir="path/to/girf_output",  # folder containing x/, y/, z/
)

traj = Trajectory(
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
traj.write_trajectory_to_file("rosette_girf.csv")


traj = Trajectory( name = "Rosette", k_trajectory = m.KSpaceTrajectory, imageSize = m.imagesize[:2], spectralLength = m.imagesize[2],FoV=m.Fovmm, dwellTime=m.adcDwellTimeHz, sw=m.spectralWidth, t=m.t, spatialPoints=m.spatialPointsPerLoop, TR=1)

traj.write_trajectory_to_file("rosette_nom.csv")
print("rosette_nom.csv")

points = int(np.ceil(np.pi / (m.omegaHz * m.adcDwellTimeHz)))

plt.figure(figsize=(7,7))
for shot in k_girf:
    plt.plot(shot[:points].real, shot[:points].imag)

plt.axis("equal")
plt.xlabel("kx")
plt.ylabel("ky")
plt.title("Rosette - GIRF Trajectory")
plt.grid(True)
plt.show()

plt.figure(figsize=(7,7))
for shot in m.KSpaceTrajectory:
    plt.plot(shot[:points].real, shot[:points].imag)

plt.axis("equal")
plt.xlabel("kx")
plt.ylabel("ky")
plt.title("Rosette - Nominal Trajectory")
plt.grid(True)
plt.show()