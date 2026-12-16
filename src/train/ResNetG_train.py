import os
import numpy as np
from scipy.io import loadmat

from ..config import DATA_RAW, DATA_PROCESSED
from ..models import SRCNN_predict, RESNETG_train

if __name__ == "__main__":
    channel_model = "VehA"
    Number_of_pilots = 48
    SNR = 12
    method = "rbf"

    # Ground-truth channels -> 2-channel (real, imag) stacked as separate images
    perfect = loadmat(os.path.join(DATA_RAW, "Perfect_H_40000.mat"))['My_perfect_H']
    N = len(perfect)

    # Interpolated noisy input, produced earlier by interpolation.py
    interp_file = os.path.join(DATA_PROCESSED, f"interp_{method}_{Number_of_pilots}_{SNR}.npy")
    interp_noisy = np.load(interp_file)

    perfect_image = np.zeros((N, 72, 14, 2))
    perfect_image[:, :, :, 0] = np.real(perfect)
    perfect_image[:, :, :, 1] = np.imag(perfect)
    perfect_image = np.concatenate((perfect_image[:, :, :, 0], perfect_image[:, :, :, 1]), axis=0).reshape(2 * N, 72, 14, 1)

    # Same deterministic 80/20 split as every other train script
    split = int(0.8 * N)
    train_data = np.concatenate([interp_noisy[0:split], interp_noisy[N:N + split]])
    train_label = np.concatenate([perfect_image[0:split], perfect_image[N:N + split]])
    val_data = np.concatenate([interp_noisy[split:N], interp_noisy[N + split:]])
    val_label = np.concatenate([perfect_image[split:N], perfect_image[N + split:]])

    # Restorer input = SRCNN output (SRCNN weights must already exist for this SNR)
    srcnn_train_pred = SRCNN_predict(train_data, channel_model, Number_of_pilots, SNR)
    srcnn_val_pred = SRCNN_predict(val_data, channel_model, Number_of_pilots, SNR)

    RESNETG_train(srcnn_train_pred, train_label, srcnn_val_pred, val_label,
                  channel_model, Number_of_pilots, SNR)

    print("ResNet-G training complete. Weights saved as:")
    print(f"  RESNETG_{channel_model}_{Number_of_pilots}_{SNR}.weights.h5")