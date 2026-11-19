import os
import numpy as np
from scipy.io import loadmat

from ..config import DATA_RAW, DATA_PROCESSED, LOGS_DIR
from ..models import SRCNN_predict, DNCNN_predict, RESNET_predict, SERESNET_predict

# ---- must match the run you trained ----
channel_model = "VehA"
SNR = 22
Number_of_pilots = 48
method = "rbf"


def nmse(t, p):
    return np.mean((t - p) ** 2) / np.mean(t ** 2)


def mae(t, p):
    return np.mean(np.abs(t - p))


perfect = loadmat(os.path.join(DATA_RAW, "Perfect_H_40000.mat"))['My_perfect_H']
N = len(perfect)

interp_noisy = np.load(os.path.join(DATA_PROCESSED, f"interp_{method}_{Number_of_pilots}_{SNR}.npy"))

perfect_image = np.zeros((N, 72, 14, 2))
perfect_image[:, :, :, 0] = np.real(perfect)
perfect_image[:, :, :, 1] = np.imag(perfect)
perfect_image = np.concatenate((perfect_image[:, :, :, 0], perfect_image[:, :, :, 1]), axis=0).reshape(2 * N, 72, 14, 1)

# same deterministic split as every train script
split = int(0.8 * N)
val_data = np.concatenate([interp_noisy[split:N], interp_noisy[N + split:]])
val_label = np.concatenate([perfect_image[split:N], perfect_image[N + split:]])

srcnn_pred = SRCNN_predict(val_data, channel_model, Number_of_pilots, SNR)

preds = {
    "Interpolated (RBF)": val_data,
    "SRCNN": srcnn_pred,
    "SRCNN+DnCNN": DNCNN_predict(srcnn_pred, channel_model, Number_of_pilots, SNR),
    "SRCNN+ResNet": RESNET_predict(srcnn_pred, channel_model, Number_of_pilots, SNR),
    "SRCNN+SE-ResNet": SERESNET_predict(srcnn_pred, channel_model, Number_of_pilots, SNR),
}

rows = []
for name, p in preds.items():
    n = nmse(val_label, p)
    rows.append((name, n, 10 * np.log10(n), mae(val_label, p)))

print(f"\n=== Validation results | {channel_model}, {Number_of_pilots} pilots, {SNR} dB ===")
print("| Model | NMSE | NMSE (dB) | MAE |")
print("|---|---|---|---|")
for name, n, n_db, m in rows:
    print(f"| {name} | {n:.6f} | {n_db:.2f} | {m:.5f} |")

csv_path = os.path.join(LOGS_DIR, f"results_{channel_model}_{Number_of_pilots}_{SNR}dB.csv")
with open(csv_path, "w") as f:
    f.write("model,nmse,nmse_db,mae\n")
    for name, n, n_db, m in rows:
        f.write(f"{name},{n:.6f},{n_db:.2f},{m:.5f}\n")
print(f"\nSaved -> {csv_path}")
