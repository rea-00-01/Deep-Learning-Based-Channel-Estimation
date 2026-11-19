import os
from ..config import DATA_RAW, DATA_PROCESSED

from scipy.io import loadmat
import numpy as np
from ..models import interpolation

SNR              = 22         # change to 22 (or any future SNR) to generate that interpolated set
Number_of_pilots = 48
method            = "rbf"

noisy_file = os.path.join(DATA_RAW, f"My_noisy_H_{SNR}.mat")

print("Loading noisy dataset...", flush=True)
noisy_input = loadmat(noisy_file)["My_noisy_H"]

print(f"Loaded noisy_input shape : {noisy_input.shape}", flush=True)
print(f"Running {method} interpolation on {len(noisy_input)} samples ... this may take a while", flush=True)

interp_noisy = interpolation(noisy_input, SNR, Number_of_pilots, method)

out_file = os.path.join(DATA_PROCESSED, f"interp_{method}_{Number_of_pilots}_{SNR}.npy")
np.save(out_file, interp_noisy)

print(f"Saved -> {out_file}", flush=True)
print(f"Saved shape : {interp_noisy.shape}", flush=True)
print("Interpolation complete!", flush=True)