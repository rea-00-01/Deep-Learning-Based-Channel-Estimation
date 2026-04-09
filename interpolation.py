from scipy.io import loadmat
import numpy as np
from models import interpolation

# ─── Config ───────────────────────────────────────────────────────────────────
SNR              = 12
Number_of_pilots = 48
method           = "rbf"   # "rbf" or "spline"
# ──────────────────────────────────────────────────────────────────────────────

print("Loading noisy dataset...", flush=True)
if SNR == 22:
    noisy_input = loadmat("My_noisy_H_22.mat")["My_noisy_H"]
elif SNR == 12:
    noisy_input = loadmat("My_noisy_H_12.mat")["My_noisy_H"]
else:
    raise ValueError(f"Unsupported SNR: {SNR}")

print(f"Loaded noisy_input shape : {noisy_input.shape}", flush=True)
print(f"Running {method} interpolation on {len(noisy_input)} samples ... this may take a while", flush=True)

interp_noisy = interpolation(noisy_input, SNR, Number_of_pilots, method)

out_file = f"interp_{method}_{Number_of_pilots}_{SNR}.npy"
np.save(out_file, interp_noisy)

print(f"Saved → {out_file}", flush=True)
print(f"Saved shape : {interp_noisy.shape}", flush=True)
print("Interpolation complete!", flush=True)