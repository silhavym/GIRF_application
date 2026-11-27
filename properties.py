import numpy as np 

# Note omega1 and omega2 are the same for this rosette transform 

class MRSI:
    def __init__(self,spectralWidth = 1990, Fovmm = [400,400], kmax = 0.0260, imageSize = [21,21,512],
        omegaHz = 3739.99, numShots = 32, adcDwellTimeHz = 10e-6):

        # Defines the values 

        self.spectralWidth = spectralWidth
        self.Fovmm = Fovmm
        self.kmax = kmax 
        self.imagesize = imageSize
        self.omegaHz = omegaHz
        self.numShots = numShots
        self.adcDwellTimeHz = adcDwellTimeHz
        # defines the shape of each value 

        self.spectralWidth_shape = (1,1)
        self.Fovmm_shape = (1,2)
        self.kmax_shape = (1,1) 
        self.imagesize_shape = (3,1)
        self.omegaHz_shape = (1,1)
        self.numShots_shape = (1,1)
        self.adcDwellTimeHz_shape = (1,1)

    # Determine Spectral Dwell Time & Determine number of points per loop in rosette trajectory 
        self.spectralDwellTime = 1 / self.spectralWidth
        self.spatialPointsPerLoop = int(round(self.spectralDwellTime/ self.adcDwellTimeHz))
  
    # Determine number of points per shot 
        self.numAdcPoints = self.spatialPointsPerLoop * self.imagesize[2]

    # Determine time vector
        self.t = np.arange(self.numAdcPoints) * self.adcDwellTimeHz
    
        self.KSpaceTrajectory = np.zeros((numShots, len(self.t)), dtype = complex)
        w = self.omegaHz
    # Rosette trajectory formulat from shirda paper 
        shot0 = self.kmax * - np.sin(w * self.t) * np.exp(1j *w* self.t)

    # Generate k-space
        angles = -2 * np.pi * np.arange(numShots) / numShots
        self.KSpaceTrajectory = np.exp(1j * angles)[:, None] * shot0[None, :]