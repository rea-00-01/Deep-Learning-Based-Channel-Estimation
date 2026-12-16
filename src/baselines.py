# src/baselines.py
import numpy as np

def pilot_indices_48():
    # must match interpolation() in models.py
    return ([14*i for i in range(1,72,6)] + [4+14*i for i in range(4,72,6)]
          + [7+14*i for i in range(1,72,6)] + [11+14*i for i in range(4,72,6)])

def estimate_Rhh(h_train):
    """h_train: (M,72,14) complex, TRAIN channels only. Returns (1008,1008) E[h h^H]."""
    H = h_train.reshape(len(h_train), -1)
    return (H.T @ H.conj()) / len(H)

def empirical_sigma2(noisy_train, perfect_train):
    """Noise power measured on the train split (checks the 'noisy = H + n' assumption)."""
    return np.mean(np.abs(noisy_train - perfect_train) ** 2)

def lmmse_estimate(noisy, R, sigma2, idx):
    """noisy: (n,72,14) complex. Uses only the 48 pilot values (LS)."""
    p = np.array(idx)
    h_p = noisy.reshape(len(noisy), -1)[:, p]                       # (n,48)
    W = R[:, p] @ np.linalg.inv(R[np.ix_(p, p)] + sigma2 * np.eye(len(p)))  # (1008,48)
    return (h_p @ W.T).reshape(-1, 72, 14)