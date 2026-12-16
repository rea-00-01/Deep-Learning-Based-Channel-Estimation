# src/evaluate/results_table.py
import os, sys
import numpy as np
from scipy.io import loadmat

from ..config import DATA_RAW, DATA_PROCESSED, LOGS_DIR
from ..baselines import pilot_indices_48, estimate_Rhh, empirical_sigma2, lmmse_estimate
from ..models import (SRCNN_predict, DNCNN_predict, RESNET_predict, SERESNET_predict,
                      RESNETG_predict, SERESNETG_predict)

channel_model = "VehA"
Number_of_pilots = 48
method = "rbf"
SNR = 12   # python -m src.evaluate.results_table 22


def nmse(t, p):
    return np.mean((t - p) ** 2) / np.mean(t ** 2)

def mae(t, p):
    return np.mean(np.abs(t - p))


# ---- data (same layout and split as the train scripts) ----
perfect = loadmat(os.path.join(DATA_RAW, "Perfect_H_40000.mat"))['My_perfect_H']
noisy = loadmat(os.path.join(DATA_RAW, f"My_noisy_H_{SNR}.mat"))["My_noisy_H"]
N = len(perfect)
split = int(0.8 * N)

interp = np.load(os.path.join(DATA_PROCESSED, f"interp_{method}_{Number_of_pilots}_{SNR}.npy"))

perfect_image = np.zeros((N, 72, 14, 2))
perfect_image[..., 0] = np.real(perfect)
perfect_image[..., 1] = np.imag(perfect)
perfect_image = np.concatenate((perfect_image[..., 0], perfect_image[..., 1]), axis=0).reshape(2 * N, 72, 14, 1)

val_data = np.concatenate([interp[split:N], interp[N + split:]])
val_label = np.concatenate([perfect_image[split:N], perfect_image[N + split:]])

# ---- LMMSE baseline: statistics from TRAIN split only ----
idx = pilot_indices_48()
R = estimate_Rhh(perfect[:split])
sigma2 = empirical_sigma2(noisy[:split], perfect[:split])
print(f"Empirical sigma^2 (train): {sigma2:.5f}")
lmmse_c = lmmse_estimate(noisy[split:], R, sigma2, idx)             # (n_val,72,14) complex
n_val = N - split
lmmse_out = np.concatenate([lmmse_c.real, lmmse_c.imag], axis=0).reshape(2 * n_val, 72, 14, 1)

# ---- network cascade ----
srcnn_out = SRCNN_predict(val_data, channel_model, Number_of_pilots, SNR)

restorers = {
    "SRCNN+DnCNN (ChannelNet)": DNCNN_predict,
    "SRCNN+ResNet":             RESNET_predict,
    "SRCNN+SE-ResNet":          SERESNET_predict,
    "SRCNN+ResNet-G":           RESNETG_predict,
    "SRCNN+SE-ResNet-G":        SERESNETG_predict,
}

preds = {
    "LS+RBF (interpolation)": val_data,
    f"LMMSE ({Number_of_pilots} pilots)": lmmse_out,
    "SRCNN": srcnn_out,
}
for name, fn in restorers.items():
    try:
        preds[name] = fn(srcnn_out, channel_model, Number_of_pilots, SNR)
    except Exception as e:                       # e.g. weights not trained yet
        print(f"[skip] {name}: {type(e).__name__}: {e}")

# ---- table ----
nm = {k: nmse(val_label, v) for k, v in preds.items()}
ref_srcnn, ref_cnet = nm["SRCNN"], nm.get("SRCNN+DnCNN (ChannelNet)")

rows = []
for k, v in preds.items():
    n = nm[k]
    vs_s = 100 * (n - ref_srcnn) / ref_srcnn if k.startswith("SRCNN+") else None
    vs_c = 100 * (n - ref_cnet) / ref_cnet if (ref_cnet and k.startswith("SRCNN+")) else None
    rows.append((k, n, 10 * np.log10(n), mae(val_label, v), vs_s, vs_c))

fmt = lambda x: "-" if x is None else f"{x:+.1f}%"
print(f"\n=== Validation | {channel_model}, {Number_of_pilots} pilots, {SNR} dB ===")
print("| Model | NMSE | NMSE (dB) | MAE | vs SRCNN | vs ChannelNet |")
print("|---|---|---|---|---|---|")
for k, n, db, m, vs, vc in rows:
    print(f"| {k} | {n:.6f} | {db:.2f} | {m:.5f} | {fmt(vs)} | {fmt(vc)} |")

csv_path = os.path.join(LOGS_DIR, f"results_all_{channel_model}_{Number_of_pilots}_{SNR}dB.csv")
with open(csv_path, "w") as f:
    f.write("model,nmse,nmse_db,mae,vs_srcnn_pct,vs_channelnet_pct\n")
    for k, n, db, m, vs, vc in rows:
        f.write(f"{k},{n:.6f},{db:.2f},{m:.5f},{'' if vs is None else f'{vs:.2f}'},{'' if vc is None else f'{vc:.2f}'}\n")
print(f"\nSaved -> {csv_path}")