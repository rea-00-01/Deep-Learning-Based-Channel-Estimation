import os
from ..config import DATA_RAW, DATA_PROCESSED, WEIGHTS_SRCNN, WEIGHTS_DNCNN, WEIGHTS_RESNET, WEIGHTS_SERESNET, FIG_LOSS_CURVES, FIG_EVALUATION

import time
import numpy as np
from scipy.io import loadmat
from ..models import SRCNN_predict, DNCNN_predict, RESNET_predict, SERESNET_predict, MMSE_estimation
import matplotlib.pyplot as plt


def nmse(h_true, h_pred):
    mse = np.mean((h_true - h_pred) ** 2)
    power = np.mean(h_true ** 2)
    return mse / power

def mse(h_true, h_pred):
    return np.mean((h_true - h_pred) ** 2)

def mae(h_true, h_pred):
    return np.mean(np.abs(h_true - h_pred))

def psnr(h_true, h_pred):
    mse_val = np.mean((h_true - h_pred) ** 2)
    signal_power = np.mean(h_true ** 2)
    return 10 * np.log10(signal_power / mse_val)

def f1_score_metric(h_true, h_pred, threshold=0.1):
    true_bin = (np.abs(h_true) > threshold).astype(int)
    pred_bin = (np.abs(h_pred) > threshold).astype(int)
    TP = np.sum((true_bin == 1) & (pred_bin == 1))
    FP = np.sum((true_bin == 0) & (pred_bin == 1))
    FN = np.sum((true_bin == 1) & (pred_bin == 0))
    precision = TP / (TP + FP + 1e-8)
    recall = TP / (TP + FN + 1e-8)
    return 2 * (precision * recall) / (precision + recall + 1e-8)

def f2_score_metric(h_true, h_pred, threshold=0.1):
    true_bin = (np.abs(h_true) > threshold).astype(int)
    pred_bin = (np.abs(h_pred) > threshold).astype(int)
    TP = np.sum((true_bin == 1) & (pred_bin == 1))
    FP = np.sum((true_bin == 0) & (pred_bin == 1))
    FN = np.sum((true_bin == 1) & (pred_bin == 0))
    precision = TP / (TP + FP + 1e-8)
    recall = TP / (TP + FN + 1e-8)
    beta = 2
    return (1 + beta**2) * (precision * recall) / ((beta**2 * precision) + recall + 1e-8)


if __name__ == "__main__":
    channel_model = "VehA"
    SNR = 22
    Number_of_pilots = 48
    method = "rbf"

    perfect_path = os.path.join(DATA_RAW, "Perfect_H_40000.mat")
    perfect = loadmat(perfect_path)['My_perfect_H']

    noisy_file_22 = os.path.join(DATA_RAW, "My_noisy_H_22.mat")
    noisy_input_22 = loadmat(noisy_file_22)["My_noisy_H"]

    N = len(perfect)

    interp_file = os.path.join(DATA_PROCESSED, f"interp_{method}_{Number_of_pilots}_{SNR}.npy")
    interp_noisy = np.load(interp_file)

    perfect_image = np.zeros((len(perfect), 72, 14, 2))
    perfect_image[:, :, :, 0] = np.real(perfect)
    perfect_image[:, :, :, 1] = np.imag(perfect)
    perfect_image = np.concatenate((perfect_image[:, :, :, 0], perfect_image[:, :, :, 1]), axis=0).reshape(2 * len(perfect), 72, 14, 1)

    split = int(0.8 * N)
    val_data = np.concatenate([interp_noisy[split:N], interp_noisy[N+split:]])
    val_label = np.concatenate([perfect_image[split:N], perfect_image[N+split:]])

    start = time.time()

    val_noisy_for_mmse = noisy_input_22[split:N]
    mmse_complex = MMSE_estimation(val_noisy_for_mmse, SNR)
    n_val = N - split
    mmse_output = np.concatenate([np.real(mmse_complex), np.imag(mmse_complex)], axis=0).reshape(2 * n_val, 72, 14, 1)

    srcnn_pred_validation = SRCNN_predict(val_data, channel_model, Number_of_pilots, SNR)
    dncnn_pred_validation = DNCNN_predict(srcnn_pred_validation, channel_model, Number_of_pilots, SNR)
    resnet_pred_validation = RESNET_predict(srcnn_pred_validation, channel_model, Number_of_pilots, SNR)
    seresnet_pred_validation = SERESNET_predict(srcnn_pred_validation, channel_model, Number_of_pilots, SNR)

    end = time.time()
    print(f"Evaluation time: {end-start:.2f} seconds")

    nmse_mmse = nmse(val_label, mmse_output)
    psnr_mmse = psnr(val_label, mmse_output)
    f1_mmse = f1_score_metric(val_label, mmse_output)
    f2_mmse = f2_score_metric(val_label, mmse_output)

    nmse_interp   = nmse(val_label, val_data)
    nmse_srcnn    = nmse(val_label, srcnn_pred_validation)
    nmse_dncnn    = nmse(val_label, dncnn_pred_validation)
    nmse_resnet   = nmse(val_label, resnet_pred_validation)
    nmse_seresnet = nmse(val_label, seresnet_pred_validation)

    psnr_interp   = psnr(val_label, val_data)
    psnr_srcnn    = psnr(val_label, srcnn_pred_validation)
    psnr_dncnn    = psnr(val_label, dncnn_pred_validation)
    psnr_resnet   = psnr(val_label, resnet_pred_validation)
    psnr_seresnet = psnr(val_label, seresnet_pred_validation)

    f1_interp   = f1_score_metric(val_label, val_data)
    f1_srcnn    = f1_score_metric(val_label, srcnn_pred_validation)
    f1_dncnn    = f1_score_metric(val_label, dncnn_pred_validation)
    f1_resnet   = f1_score_metric(val_label, resnet_pred_validation)
    f1_seresnet = f1_score_metric(val_label, seresnet_pred_validation)

    f2_interp   = f2_score_metric(val_label, val_data)
    f2_srcnn    = f2_score_metric(val_label, srcnn_pred_validation)
    f2_dncnn    = f2_score_metric(val_label, dncnn_pred_validation)
    f2_resnet   = f2_score_metric(val_label, resnet_pred_validation)
    f2_seresnet = f2_score_metric(val_label, seresnet_pred_validation)

    print("\n===== NMSE =====")
    print(nmse_interp, nmse_srcnn, nmse_dncnn, nmse_resnet, nmse_seresnet)
    print("\n===== PSNR =====")
    print(psnr_interp, psnr_srcnn, psnr_dncnn, psnr_resnet, psnr_seresnet)
    print("\n===== F1 Score =====")
    print(f1_interp, f1_srcnn, f1_dncnn, f1_resnet, f1_seresnet)
    print("\n===== F2 Score =====")
    print(f2_interp, f2_srcnn, f2_dncnn, f2_resnet, f2_seresnet)

    methods = ["Interpolated", "SRCNN", "SRCNN + DNCNN", "SRCNN + RESNET", "SRCNN + SERESNET"]
    values = [nmse_interp, nmse_srcnn, nmse_dncnn, nmse_resnet, nmse_seresnet]

    plt.figure()
    plt.bar(methods, values)
    plt.ylabel("NMSE")
    plt.title("Channel Estimation Performance (ResNet vs SE-ResNet)")
    plt.grid(True)
    plt.xticks(rotation=15)
    plt.savefig(os.path.join(FIG_EVALUATION, "channel_estimation_nmse_seresnet.png"))
    plt.show()

    seresnet_train_loss = np.load(os.path.join(FIG_LOSS_CURVES, "seresnet_train_loss.npy"))
    seresnet_val_loss = np.load(os.path.join(FIG_LOSS_CURVES, "seresnet_val_loss.npy"))

    plt.figure()
    plt.plot(seresnet_train_loss, label="Train Loss")
    plt.plot(seresnet_val_loss, label="Validation Loss")
    plt.xlabel("Epochs"); plt.ylabel("Loss")
    plt.title("SE-ResNet Training vs Validation Loss")
    plt.legend(); plt.grid(True)
    plt.savefig(os.path.join(FIG_LOSS_CURVES, "seresnet_loss_curve.png"))
    plt.show()

    print("\n=== Model Comparison on Validation Set ===")
    print(f"{'Model':<15} {'NMSE':<12} {'PSNR':<12} {'F1':<10} {'F2':<10}")
    print(f"{'MMSE':<15} {nmse_mmse:<12.6f} {psnr_mmse:<12.2f} {f1_mmse:<10.4f} {f2_mmse:<10.4f}")
    print(f"{'SRCNN':<15} {nmse_srcnn:<12.6f} {psnr_srcnn:<12.2f} {f1_srcnn:<10.4f} {f2_srcnn:<10.4f}")
    print(f"{'SRCNN+DnCNN':<15} {nmse_dncnn:<12.6f} {psnr_dncnn:<12.2f} {f1_dncnn:<10.4f} {f2_dncnn:<10.4f}")
    print(f"{'SRCNN+RESNET':<15} {nmse_resnet:<12.6f} {psnr_resnet:<12.2f} {f1_resnet:<10.4f} {f2_resnet:<10.4f}")
    print(f"{'SRCNN+SERESNET':<15} {nmse_seresnet:<12.6f} {psnr_seresnet:<12.2f} {f1_seresnet:<10.4f} {f2_seresnet:<10.4f}")