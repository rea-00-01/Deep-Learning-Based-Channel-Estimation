import numpy as np
from models import interpolation, SRCNN_train , DNCNN_train ,SRCNN_predict
from scipy.io import loadmat



if __name__ == "__main__":
    # load datasets 
    channel_model = "VehA"
    SNR = 12
    Number_of_pilots = 48
    method= "rbf" 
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
    
    # Deterministic split (80% train, 20% validation)
    split = int(0.8 * N)
    train_data = np.concatenate([interp_noisy[0:split], interp_noisy[N:N+split]])
    train_label = np.concatenate([perfect_image[0:split], perfect_image[N:N+split]])
    val_data = np.concatenate([interp_noisy[split:N], interp_noisy[N+split:]])
    val_label = np.concatenate([perfect_image[split:N], perfect_image[N+split:]])

    # --- train SRCNN (50 epochs) ---
    SRCNN_train(train_data, train_label, val_data, val_label, channel_model, Number_of_pilots, SNR)

    train_srcnn_out = SRCNN_predict(train_data, channel_model, Number_of_pilots, SNR)
    val_srcnn_out = SRCNN_predict(val_data, channel_model, Number_of_pilots, SNR)

    # --- train DNCNN (50 epochs) ---
    DNCNN_train(train_srcnn_out, train_label, val_srcnn_out, val_label, channel_model, Number_of_pilots, SNR)
  
    print("Training complete. Weights saved as: ")
    print(f"  SRCNN_{channel_model}_{Number_of_pilots}_{SNR}.weights.h5")
    print(f"  DNCNN_{channel_model}_{Number_of_pilots}_{SNR}.weights.h5")

    