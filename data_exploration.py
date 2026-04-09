import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from models import interpolation

# --- Configuration (same as training) ---
channel_model = "VehA"
SNR = 12
Number_of_pilots = 48

# --- Load datasets ---
perfect = loadmat("Perfect_H_40000.mat")['My_perfect_H']
if SNR == 22:
    noisy_input = loadmat("My_noisy_H_22.mat")['My_noisy_H']
elif SNR == 12:
    noisy_input = loadmat("My_noisy_H_12.mat")['My_noisy_H']
else:
    raise ValueError(f"Unsupported SNR: {SNR}")

print("=== Dataset Shapes ===")
print(f"Perfect (ground truth): {perfect.shape}")
print(f"Noisy input: {noisy_input.shape}")

# --- Data Quality Checks ---
print("\n=== Data Quality Checks (Noisy Input) ===")
print(f"Data type: {noisy_input.dtype}")
print(f"NaN values: {np.sum(np.isnan(noisy_input))}")
print(f"Inf values: {np.sum(np.isinf(noisy_input))}")
print(f"Zero values: {np.sum(noisy_input == 0)}")
print(f"Unique values (approx): {len(np.unique(np.round(noisy_input, 6)))}")
print(f"Memory usage: {noisy_input.nbytes / 1e6:.2f} MB")

print("\n=== Data Quality Checks (Perfect) ===")
print(f"Data type: {perfect.dtype}")
print(f"NaN values: {np.sum(np.isnan(perfect))}")
print(f"Inf values: {np.sum(np.isinf(perfect))}")
print(f"Zero values: {np.sum(perfect == 0)}")
print(f"Unique values (approx): {len(np.unique(np.round(perfect, 6)))}")
print(f"Memory usage: {perfect.nbytes / 1e6:.2f} MB")

# --- Basic statistics ---
print("\n=== Basic Stats (Noisy Input) ===")
print(f"Mean: {np.mean(noisy_input):.4f}")
print(f"Std: {np.std(noisy_input):.4f}")
print(f"Min: {np.min(noisy_input):.4f}, Max: {np.max(noisy_input):.4f}")

print("\n=== Basic Stats (Perfect) ===")
print(f"Mean: {np.mean(perfect):.4f}")
print(f"Std: {np.std(perfect):.4f}")
print(f"Min: {np.min(perfect):.4f}, Max: {np.max(perfect):.4f}")

# --- Global correlation (magnitude) ---
corr = np.corrcoef(
    np.abs(noisy_input).flatten(),
    np.abs(perfect).flatten()
)[0, 1]
print(f"\nGlobal Correlation (|Noisy| vs |Perfect|): {corr:.4f}")
print("  → Close to 1.0: High similarity (good SNR)")
print("  → 0.5-0.8: Moderate similarity (typical)")
print("  → < 0.5: Very noisy data")

# --- Check for ordering bias (plot values vs index) ---
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

# Real part of noisy
axes[0,0].plot(np.real(noisy_input).flatten()[:1000], 'b.', alpha=0.5)
axes[0,0].set_title("Noisy Input Real (first 1000 samples)")
axes[0,0].set_xlabel("Index")
axes[0,0].set_ylabel("Value")

# Imag part of noisy
axes[0,1].plot(np.imag(noisy_input).flatten()[:1000], 'r.', alpha=0.5)
axes[0,1].set_title("Noisy Input Imag (first 1000 samples)")
axes[0,1].set_xlabel("Index")
axes[0,1].set_ylabel("Value")

# Real part of perfect
axes[1,0].plot(np.real(perfect).flatten()[:1000], 'g.', alpha=0.5)
axes[1,0].set_title("Perfect Real (first 1000 samples)")
axes[1,0].set_xlabel("Index")
axes[1,0].set_ylabel("Value")

# Imag part of perfect
axes[1,1].plot(np.imag(perfect).flatten()[:1000], 'm.', alpha=0.5)
axes[1,1].set_title("Perfect Imag (first 1000 samples)")
axes[1,1].set_xlabel("Index")
axes[1,1].set_ylabel("Value")

plt.tight_layout()
plt.savefig("data_ordering_check.png")
plt.show()

# --- Histograms ---
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].hist(np.real(noisy_input).flatten(), bins=50, alpha=0.7, label='Real')
axes[0].hist(np.imag(noisy_input).flatten(), bins=50, alpha=0.7, label='Imag')
axes[0].set_title("Noisy Input Distribution")
axes[0].legend()

axes[1].hist(np.real(perfect).flatten(), bins=50, alpha=0.7, label='Real')
axes[1].hist(np.imag(perfect).flatten(), bins=50, alpha=0.7, label='Imag')
axes[1].set_title("Perfect Distribution")
axes[1].legend()

plt.tight_layout()
plt.savefig("data_histograms.png")
plt.show()

# --- Preprocessing preview (interpolation + reshaping) ---
interp_noisy = interpolation(noisy_input, SNR, Number_of_pilots, 'rbf')

perfect_image = np.zeros((len(perfect), 72, 14, 2), dtype=np.float32)
perfect_image[:, :, :, 0] = np.real(perfect)
perfect_image[:, :, :, 1] = np.imag(perfect)
perfect_image = np.concatenate(
    (perfect_image[:, :, :, 0], perfect_image[:, :, :, 1]), axis=0
).reshape(2 * len(perfect), 72, 14, 1)

print(f"\nAfter interpolation: {interp_noisy.shape}")
print(f"After reshaping perfect: {perfect_image.shape}")

# Plot a sample channel matrix
sample_idx = 0
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].imshow(np.abs(noisy_input[sample_idx]), cmap='viridis')
axes[0].set_title("Original Noisy |H|")

axes[1].imshow(np.abs(perfect[sample_idx]), cmap='viridis')
axes[1].set_title("Perfect |H|")

axes[2].imshow(interp_noisy[sample_idx, :, :, 0], cmap='viridis')
axes[2].set_title("Interpolated Noisy")

plt.tight_layout()
plt.savefig("sample_channel_matrices.png")
plt.show()

# --- Additional Plots ---

# Correlation: Real vs Imag scatter
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

sample_noisy = noisy_input[sample_idx].flatten()
axes[0].scatter(np.real(sample_noisy), np.imag(sample_noisy), alpha=0.5, s=1)
axes[0].set_title("Noisy: Real vs Imag (Sample)")
axes[0].set_xlabel("Real")
axes[0].set_ylabel("Imag")

sample_perfect = perfect[sample_idx].flatten()
axes[1].scatter(np.real(sample_perfect), np.imag(sample_perfect), alpha=0.5, s=1)
axes[1].set_title("Perfect: Real vs Imag (Sample)")
axes[1].set_xlabel("Real")
axes[1].set_ylabel("Imag")

plt.tight_layout()
plt.savefig("real_imag_scatter.png")
plt.show()

# Error distribution (Perfect - Noisy)
error = perfect - noisy_input
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].hist(np.real(error).flatten(), bins=50, alpha=0.7)
axes[0].set_title("Error Real Distribution")
axes[0].set_xlabel("Error")
axes[0].set_ylabel("Frequency")

axes[1].hist(np.imag(error).flatten(), bins=50, alpha=0.7)
axes[1].set_title("Error Imag Distribution")
axes[1].set_xlabel("Error")
axes[1].set_ylabel("Frequency")

plt.tight_layout()
plt.savefig("error_distribution.png")
plt.show()

# Mean channel power per sample
noisy_power = np.mean(np.abs(noisy_input)**2, axis=(1,2))
perfect_power = np.mean(np.abs(perfect)**2, axis=(1,2))

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(noisy_power[:1000], label='Noisy Power', alpha=0.7)
ax.plot(perfect_power[:1000], label='Perfect Power', alpha=0.7)
ax.set_title("Channel Power per Sample (First 1000)")
ax.set_xlabel("Sample Index")
ax.set_ylabel("Mean |H|^2")
ax.legend()
plt.savefig("channel_power_trend.png")
plt.show()

print("\nPreprocessing complete. Check saved plots for insights.")
print("If ordering bias exists, values would trend up/down with index.")
print("Adjust preprocessing (e.g., shuffle data) if needed before training.")