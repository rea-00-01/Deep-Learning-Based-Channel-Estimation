import time
import numpy as np
from scipy.io import loadmat
from models import interpolation, SRCNN_predict, DNCNN_predict
#from train import SNR
import matplotlib.pyplot as plt
from models import MMSE_estimation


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
    # For channel estimation, use signal power as max value
    signal_power = np.mean(h_true ** 2)
    return 10 * np.log10(signal_power / mse_val)

# -------- F1 & F2 (Threshold-based) -------- #

def f1_score_metric(h_true, h_pred, threshold=0.1):
    # Convert regression → binary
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
    # load datasets 
    channel_model = "VehA"
    SNR = 12
    Number_of_pilots = 48
    method= "rbf" # "rbf" or "spline"
    perfect = loadmat("Perfect_H_40000.mat")['My_perfect_H']

    if SNR == 22:
        noisy_input = loadmat("My_noisy_H_22.mat")['My_noisy_H']
    elif SNR == 12:
        noisy_input = loadmat("My_noisy_H_12.mat")['My_noisy_H']
    else:
        raise ValueError(f"Unsupported SNR: {SNR}")
    
    N = len(perfect)
                      
    interp_file = f"interp_{method}_{Number_of_pilots}_{SNR}.npy"
    interp_noisy = np.load(interp_file)

    perfect_image = np.zeros((len(perfect),72,14,2))
    perfect_image[:,:,:,0] = np.real(perfect)
    perfect_image[:,:,:,1] = np.imag(perfect)
    perfect_image = np.concatenate((perfect_image[:,:,:,0], perfect_image[:,:,:,1]), axis=0).reshape(2*len(perfect), 72, 14, 1)
    
    # Deterministic split (80% train, 20% validation) - use last 20% for validation
    split = int(0.8 * N)
    val_data = np.concatenate([interp_noisy[split:N], interp_noisy[N+split:]])
    val_label = np.concatenate([perfect_image[split:N], perfect_image[N+split:]])

    start = time.time()

    # MMSE on raw complex noisy — same 20% block
    val_noisy_for_mmse = noisy_input[split:N]          # shape (n_val, 72, 14)
    mmse_complex = MMSE_estimation(val_noisy_for_mmse, SNR)

    # Now double it to match val_label shape
    n_val = N - split
    mmse_output = np.concatenate(
        [np.real(mmse_complex), np.imag(mmse_complex)], axis=0
    ).reshape(2 * n_val, 72, 14, 1)

    # Ab shapes guaranteed match karenge:
    # val_label  → (2*n_val, 72, 14, 1)
    # mmse_output → (2*n_val, 72, 14, 1)  ✓

    ####### ------ prediction using SRCNN ------ #######
    srcnn_pred_validation = SRCNN_predict(val_data, channel_model , Number_of_pilots , SNR)  
                            
    ####### ------ prediction using DNCNN (SRCNN output -> DNCNN)------ #######
    dncnn_pred_validation = DNCNN_predict(srcnn_pred_validation, channel_model , Number_of_pilots , SNR)

    end=time.time()
    print(f"Evaluation time: {end-start:.2f} seconds")  
    ####### ------ evaluation ------ #######
    
    #COMPARISON BTW BASE LINE (MMSE) AND OUR MODELS (SRCNN, DNCNN) ON VALIDATION SET
    nmse_mmse = nmse(val_label, mmse_output)
    mse_mmse = mse(val_label, mmse_output)
    mae_mmse = mae(val_label, mmse_output)
    psnr_mmse = psnr(val_label, mmse_output)
    f1_mmse = f1_score_metric(val_label, mmse_output)
    f2_mmse = f2_score_metric(val_label, mmse_output)

    # -------- NMSE -------- #
    nmse_interp = nmse(val_label, val_data)
    nmse_srcnn = nmse(val_label, srcnn_pred_validation)
    nmse_dncnn = nmse(val_label, dncnn_pred_validation)

    # -------- MSE -------- #
    mse_interp = mse(val_label, val_data)
    mse_srcnn = mse(val_label, srcnn_pred_validation)
    mse_dncnn = mse(val_label, dncnn_pred_validation)

    # -------- MAE -------- #
    mae_interp = mae(val_label, val_data)
    mae_srcnn = mae(val_label, srcnn_pred_validation)
    mae_dncnn = mae(val_label, dncnn_pred_validation)

    # -------- PSNR -------- #
    psnr_interp = psnr(val_label, val_data)
    psnr_srcnn = psnr(val_label, srcnn_pred_validation)
    psnr_dncnn = psnr(val_label, dncnn_pred_validation)

    # -------- F1 / F2 -------- #
    f1_interp = f1_score_metric(val_label, val_data)
    f1_srcnn = f1_score_metric(val_label, srcnn_pred_validation)
    f1_dncnn = f1_score_metric(val_label, dncnn_pred_validation)

    f2_interp = f2_score_metric(val_label, val_data)
    f2_srcnn = f2_score_metric(val_label, srcnn_pred_validation)
    f2_dncnn = f2_score_metric(val_label, dncnn_pred_validation)
    
    print("\n===== NMSE =====")
    print(nmse_interp, nmse_srcnn, nmse_dncnn)

    print("\n===== MSE =====")
    print(mse_interp, mse_srcnn, mse_dncnn)

    print("\n===== MAE =====")
    print(mae_interp, mae_srcnn, mae_dncnn)

    print("\n===== PSNR =====")
    print(psnr_interp, psnr_srcnn, psnr_dncnn)
    
    print("\n===== F1 Score =====")
    print(f1_interp, f1_srcnn, f1_dncnn)

    print("\n===== F2 Score =====")
    print(f2_interp, f2_srcnn, f2_dncnn)

    # Plotting the results #
    
    methods = ["Interpolated", "SRCNN", "SRCNN + DNCNN"]
    values = [nmse_interp, nmse_srcnn, nmse_dncnn]

    plt.figure()
    plt.bar(methods, values)
    plt.ylabel("NMSE")
    plt.title("Channel Estimation Performance")
    plt.grid(True)
    plt.savefig("channel_estimation_nmse.png")
    plt.show()

    # ------- Loss Curve Plot ------- #

    srcnn_train_loss = np.load("srcnn_train_loss.npy")
    srcnn_val_loss = np.load("srcnn_val_loss.npy")

    plt.figure()
    plt.plot(srcnn_train_loss, label="Train Loss")
    plt.plot(srcnn_val_loss, label="Validation Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("SRCNN Training vs Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig("srcnn_loss_curve.png")
    plt.show()


    dncnn_train_loss = np.load("dncnn_train_loss.npy")
    dncnn_val_loss = np.load("dncnn_val_loss.npy")

    plt.figure()
    plt.plot(dncnn_train_loss, label="Train Loss")
    plt.plot(dncnn_val_loss, label="Validation Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("DnCNN Training vs Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig("dncnn_loss_curve.png")
    plt.show()

    #comapre table 
    print("\n=== Model Comparison on Validation Set ===")
    print(f"{'Model':<15} {'NMSE':<12} {'PSNR':<12} {'F1':<10} {'F2':<10}")

    print(f"{'MMSE':<15} {nmse_mmse:<12.6f} {psnr_mmse:<12.2f} {f1_mmse:<10.4f} {f2_mmse:<10.4f}")
    print(f"{'SRCNN':<15} {nmse_srcnn:<12.6f} {psnr_srcnn:<12.2f} {f1_srcnn:<10.4f} {f2_srcnn:<10.4f}")
    print(f"{'SRCNN+DnCNN':<15} {nmse_dncnn:<12.6f} {psnr_dncnn:<12.2f} {f1_dncnn:<10.4f} {f2_dncnn:<10.4f}")