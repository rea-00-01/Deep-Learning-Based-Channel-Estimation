import os
from ..config import DATA_RAW, DATA_PROCESSED

import numpy as np
from scipy.io import loadmat
from ..models import SRCNN_train

if __name__ == "__main__":
    channel_model = "VehA"
    SNR = 22
    Number_of_pilots = 48
    method = "rbf"

    perfect_path = os.path.join(DATA_RAW, "Perfect_H_40000.mat")
    perfect = loadmat(perfect_path)['My_perfect_H']
    N = len(perfect)

    interp_file = os.path.join(DATA_PROCESSED, f"interp_{method}_{Number_of_pilots}_{SNR}.npy")
    interp_noisy = np.load(interp_file)

    perfect_image = np.zeros((len(perfect), 72, 14, 2))
    perfect_image[:, :, :, 0] = np.real(perfect)
    perfect_image[:, :, :, 1] = np.imag(perfect)
    perfect_image = np.concatenate((perfect_image[:, :, :, 0], perfect_image[:, :, :, 1]), axis=0).reshape(2 * len(perfect), 72, 14, 1)

    split = int(0.8 * N)
    train_data = np.concatenate([interp_noisy[0:split], interp_noisy[N:N + split]])
    train_label = np.concatenate([perfect_image[0:split], perfect_image[N:N + split]])
    val_data = np.concatenate([interp_noisy[split:N], interp_noisy[N + split:]])
    val_label = np.concatenate([perfect_image[split:N], perfect_image[N + split:]])

    SRCNN_train(train_data, train_label, val_data, val_label, channel_model, Number_of_pilots, SNR)

    print("SRCNN training complete. Weights saved as:")
    print(f"  SRCNN_{channel_model}_{Number_of_pilots}_{SNR}.weights.h5")