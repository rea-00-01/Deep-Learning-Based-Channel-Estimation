import os
from ..config import DATA_RAW, FIG_DATA_EXPLORATION
os.makedirs(FIG_DATA_EXPLORATION, exist_ok=True)

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from ..models import interpolation

channel_model = "VehA"
SNR = 12
Number_of_pilots = 48

perfect_path = os.path.join(DATA_RAW, "Perfect_H_40000.mat")
perfect = loadmat(perfect_path)['My_perfect_H']

noisy_file = os.path.join(DATA_RAW, f"My_noisy_H_{SNR}.mat")
noisy_input = loadmat(noisy_file)["My_noisy_H"]

print("=== Dataset Shapes ===")
print(f"Perfect (ground truth): {perfect.shape}")
print(f"Noisy input: {noisy_input.shape}")


# ============================================================
# ADDITIONAL DATA AUDIT
# Purpose:
# 1. Inspect sample ordering
# 2. Measure lag autocorrelation of per-channel features
# 3. Compare adjacent-channel similarity with random-pair similarity
# 4. Check perfect/noisy sample alignment indicators
#
# IMPORTANT:
# These are diagnostics, not proof of statistical independence.
# ============================================================

# ------------------------------------------------------------
# 1. BASIC VALIDATION
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("SAMPLE DEPENDENCE AUDIT")
print("=" * 65)

perfect = np.asarray(perfect)
noisy_input = np.asarray(noisy_input)

if perfect.shape != noisy_input.shape:
    raise ValueError(
        "Perfect and noisy arrays have different shapes.\n"
        f"Perfect: {perfect.shape}\n"
        f"Noisy:   {noisy_input.shape}\n"
        "Verify the dataset files and sample correspondence."
    )

if perfect.ndim != 3:
    raise ValueError(
        "Expected channel arrays with shape (N, 72, 14). "
        f"Received {perfect.shape}."
    )

if not np.iscomplexobj(perfect):
    raise ValueError(
        "Perfect channel array is not complex-valued. "
        "Verify the loaded MATLAB variable."
    )

if not np.iscomplexobj(noisy_input):
    raise ValueError(
        "Noisy channel array is not complex-valued. "
        "Verify the loaded MATLAB variable."
    )

N = len(perfect)

print(f"Number of original complex channels: {N}")
print(f"Channel shape: {perfect.shape[1:]}")
print(f"Perfect dtype: {perfect.dtype}")
print(f"Noisy dtype: {noisy_input.dtype}")

print(
    "Perfect finite:",
    bool(np.all(np.isfinite(perfect)))
)

print(
    "Noisy finite:",
    bool(np.all(np.isfinite(noisy_input)))
)


# ------------------------------------------------------------
# 2. CALCULATE ONE FEATURE PER ORIGINAL CHANNEL
# ------------------------------------------------------------
# We calculate features BEFORE splitting real and imaginary
# components into separate CNN images.
#
# Each feature corresponds to one original complex channel.
# ------------------------------------------------------------

perfect_power = np.mean(
    np.abs(perfect) ** 2,
    axis=(1, 2)
)

noisy_power = np.mean(
    np.abs(noisy_input) ** 2,
    axis=(1, 2)
)

perfect_mean_magnitude = np.mean(
    np.abs(perfect),
    axis=(1, 2)
)

noisy_mean_magnitude = np.mean(
    np.abs(noisy_input),
    axis=(1, 2)
)

perfect_mean_real = np.mean(
    np.real(perfect),
    axis=(1, 2)
)

perfect_mean_imag = np.mean(
    np.imag(perfect),
    axis=(1, 2)
)

noisy_mean_real = np.mean(
    np.real(noisy_input),
    axis=(1, 2)
)

noisy_mean_imag = np.mean(
    np.imag(noisy_input),
    axis=(1, 2)
)

features = {
    "Perfect power": perfect_power,
    "Noisy power": noisy_power,
    "Perfect mean magnitude": perfect_mean_magnitude,
    "Noisy mean magnitude": noisy_mean_magnitude,
    "Perfect mean real": perfect_mean_real,
    "Perfect mean imaginary": perfect_mean_imag,
    "Noisy mean real": noisy_mean_real,
    "Noisy mean imaginary": noisy_mean_imag,
}


# ------------------------------------------------------------
# 3. PLOT FEATURES AGAINST ORIGINAL SAMPLE INDEX
# ------------------------------------------------------------

max_plot_samples = min(N, 2000)

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 9)
)

axes[0, 0].plot(
    perfect_power[:max_plot_samples],
    linewidth=0.8
)
axes[0, 0].set_title("Perfect Channel Power vs Sample Index")
axes[0, 0].set_xlabel("Original channel index")
axes[0, 0].set_ylabel("Mean |H|²")

axes[0, 1].plot(
    noisy_power[:max_plot_samples],
    linewidth=0.8
)
axes[0, 1].set_title("Noisy Channel Power vs Sample Index")
axes[0, 1].set_xlabel("Original channel index")
axes[0, 1].set_ylabel("Mean |H|²")

axes[1, 0].plot(
    perfect_mean_magnitude[:max_plot_samples],
    linewidth=0.8
)
axes[1, 0].set_title("Perfect Mean Magnitude vs Sample Index")
axes[1, 0].set_xlabel("Original channel index")
axes[1, 0].set_ylabel("Mean |H|")

axes[1, 1].plot(
    noisy_mean_magnitude[:max_plot_samples],
    linewidth=0.8
)
axes[1, 1].set_title("Noisy Mean Magnitude vs Sample Index")
axes[1, 1].set_xlabel("Original channel index")
axes[1, 1].set_ylabel("Mean |H|")

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIG_DATA_EXPLORATION,
        "sample_feature_ordering_audit.png"
    ),
    dpi=150
)

plt.show()


# ------------------------------------------------------------
# 4. LAG AUTOCORRELATION
# ------------------------------------------------------------
# Question:
# Does the feature of sample i tend to be related to
# the feature of sample i + lag?
#
# This checks ordering-related dependence in a summary feature.
# It does NOT test complete channel independence.
# ------------------------------------------------------------

def lag_correlation(values, lag):
    values = np.asarray(values, dtype=np.float64)

    if lag <= 0 or lag >= len(values):
        return np.nan

    x = values[:-lag]
    y = values[lag:]

    if (
        not np.all(np.isfinite(x))
        or not np.all(np.isfinite(y))
    ):
        return np.nan

    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan

    return np.corrcoef(x, y)[0, 1]


lags = [
    lag for lag in
    [1, 2, 5, 10, 20, 50, 100]
    if lag < N
]

print("\nLag autocorrelation of per-channel features")
print("-" * 65)

for feature_name, values in features.items():
    correlations = [
        lag_correlation(values, lag)
        for lag in lags
    ]

    print(f"\n{feature_name}")

    for lag, corr in zip(lags, correlations):
        print(f"  Lag {lag:>3}: {corr:.5f}")


# Plot selected features' lag correlations.

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 4)
)

for feature_name in [
    "Perfect power",
    "Noisy power"
]:
    values = features[feature_name]

    correlations = [
        lag_correlation(values, lag)
        for lag in lags
    ]

    axes[0].plot(
        lags,
        correlations,
        marker="o",
        label=feature_name
    )

axes[0].set_title("Power Feature Lag Autocorrelation")
axes[0].set_xlabel("Lag in original channel samples")
axes[0].set_ylabel("Correlation")
axes[0].legend()
axes[0].grid(True, alpha=0.3)


for feature_name in [
    "Perfect mean magnitude",
    "Noisy mean magnitude"
]:
    values = features[feature_name]

    correlations = [
        lag_correlation(values, lag)
        for lag in lags
    ]

    axes[1].plot(
        lags,
        correlations,
        marker="o",
        label=feature_name
    )

axes[1].set_title("Mean Magnitude Lag Autocorrelation")
axes[1].set_xlabel("Lag in original channel samples")
axes[1].set_ylabel("Correlation")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIG_DATA_EXPLORATION,
        "sample_lag_autocorrelation.png"
    ),
    dpi=150
)

plt.show()


# ------------------------------------------------------------
# 5. ADJACENT VS RANDOM-PAIR CHANNEL SIMILARITY
# ------------------------------------------------------------
# Compare the absolute normalized complex inner product between:
# A. Consecutive channel samples
# B. Randomly selected channel pairs
#
# A higher adjacent similarity may suggest ordering structure.
# However, common channel statistics can also produce similarity.
# ------------------------------------------------------------

rng = np.random.default_rng(42)

# Subsample channels to keep computation manageable.
sample_count = min(N, 2000)

sample_indices = np.sort(
    rng.choice(
        N,
        size=sample_count,
        replace=False
    )
)

# Flatten each selected channel into one complex vector.
H = perfect[sample_indices].reshape(
    sample_count,
    -1
).astype(np.complex128)

norms = np.linalg.norm(H, axis=1)

valid = norms > 0

H = H[valid]
norms = norms[valid]
kept_indices = sample_indices[valid]

# Similarity between selected consecutive original indices.
adjacent_mask = np.diff(kept_indices) == 1

left = np.where(adjacent_mask)[0]
right = left + 1

if len(left) > 0:
    adjacent_inner = np.sum(
        np.conj(H[left]) * H[right],
        axis=1
    )

    adjacent_similarity = (
        np.abs(adjacent_inner)
        / (norms[left] * norms[right])
    )
else:
    adjacent_similarity = np.array([])


# Random pairs from the same selected sample pool.
pair_count = min(5000, sample_count * 2)

if len(H) >= 2:
    random_left = rng.integers(
        0,
        len(H),
        size=pair_count
    )

    random_right = rng.integers(
        0,
        len(H),
        size=pair_count
    )

    valid_pairs = random_left != random_right

    random_left = random_left[valid_pairs]
    random_right = random_right[valid_pairs]

    random_inner = np.sum(
        np.conj(H[random_left])
        * H[random_right],
        axis=1
    )

    random_similarity = (
        np.abs(random_inner)
        / (norms[random_left] * norms[random_right])
    )
else:
    random_similarity = np.array([])


print("\nAdjacent vs random-pair channel similarity")
print("-" * 65)

if len(adjacent_similarity) > 0:
    print(
        "Adjacent-pair count:",
        len(adjacent_similarity)
    )

    print(
        "Adjacent similarity median:",
        np.median(adjacent_similarity)
    )

    print(
        "Adjacent similarity mean:",
        np.mean(adjacent_similarity)
    )
else:
    print(
        "Not enough consecutive selected samples "
        "to calculate adjacent similarity."
    )

if len(random_similarity) > 0:
    print(
        "Random-pair count:",
        len(random_similarity)
    )

    print(
        "Random similarity median:",
        np.median(random_similarity)
    )

    print(
        "Random similarity mean:",
        np.mean(random_similarity)
    )


fig, ax = plt.subplots(figsize=(8, 5))

if len(adjacent_similarity) > 0:
    ax.hist(
        adjacent_similarity,
        bins=40,
        alpha=0.6,
        label="Adjacent samples"
    )

if len(random_similarity) > 0:
    ax.hist(
        random_similarity,
        bins=40,
        alpha=0.6,
        label="Random pairs"
    )

ax.set_title(
    "Complex Channel Similarity: Adjacent vs Random Pairs"
)

ax.set_xlabel(
    "Absolute normalized complex inner product"
)

ax.set_ylabel("Frequency")
ax.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIG_DATA_EXPLORATION,
        "adjacent_vs_random_similarity.png"
    ),
    dpi=150
)

plt.show()


# ------------------------------------------------------------
# 6. PERFECT / NOISY PER-SAMPLE CORRESPONDENCE INDICATOR
# ------------------------------------------------------------
# This checks whether corresponding array entries appear related.
# It does NOT prove that the files are correctly paired.
# Dataset generation records or source-code verification are needed.
# ------------------------------------------------------------

perfect_flat = perfect.reshape(N, -1)
noisy_flat = noisy_input.reshape(N, -1)

perfect_norm = np.linalg.norm(
    perfect_flat,
    axis=1
)

noisy_norm = np.linalg.norm(
    noisy_flat,
    axis=1
)

denominator = perfect_norm * noisy_norm

valid = denominator > 0

sample_similarity = np.full(
    N,
    np.nan,
    dtype=np.float64
)

inner = np.sum(
    np.conj(perfect_flat[valid])
    * noisy_flat[valid],
    axis=1
)

sample_similarity[valid] = (
    np.abs(inner) / denominator[valid]
)

print("\nPerfect/noisy corresponding-index similarity")
print("-" * 65)

print(
    "Median:",
    np.nanmedian(sample_similarity)
)

print(
    "Mean:",
    np.nanmean(sample_similarity)
)

fig, ax = plt.subplots(figsize=(9, 4))

ax.plot(
    sample_similarity[:max_plot_samples],
    linewidth=0.8
)

ax.set_title(
    "Perfect/Noisy Similarity by Original Sample Index"
)

ax.set_xlabel("Original channel index")
ax.set_ylabel("Normalized complex similarity")

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIG_DATA_EXPLORATION,
        "perfect_noisy_sample_similarity.png"
    ),
    dpi=150
)

plt.show()

print("\nAdditional sample dependence audit completed.")
print(
    "Interpret these diagnostics alongside the "
    "dataset-generation procedure."
)

#########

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

print("\n=== Basic Stats (Noisy Input) ===")
print(f"Mean: {np.mean(noisy_input):.4f}")
print(f"Std: {np.std(noisy_input):.4f}")
print(f"Min: {np.min(noisy_input):.4f}, Max: {np.max(noisy_input):.4f}")

print("\n=== Basic Stats (Perfect) ===")
print(f"Mean: {np.mean(perfect):.4f}")
print(f"Std: {np.std(perfect):.4f}")
print(f"Min: {np.min(perfect):.4f}, Max: {np.max(perfect):.4f}")

corr = np.corrcoef(np.abs(noisy_input).flatten(), np.abs(perfect).flatten())[0, 1]
print(f"\nGlobal Correlation (|Noisy| vs |Perfect|): {corr:.4f}")
print("  -> Close to 1.0: High similarity (good SNR)")
print("  -> 0.5-0.8: Moderate similarity (typical)")
print("  -> < 0.5: Very noisy data")

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes[0,0].plot(np.real(noisy_input).flatten()[:1000], 'b.', alpha=0.5)
axes[0,0].set_title("Noisy Input Real (first 1000 samples)")
axes[0,0].set_xlabel("Index"); axes[0,0].set_ylabel("Value")

axes[0,1].plot(np.imag(noisy_input).flatten()[:1000], 'r.', alpha=0.5)
axes[0,1].set_title("Noisy Input Imag (first 1000 samples)")
axes[0,1].set_xlabel("Index"); axes[0,1].set_ylabel("Value")

axes[1,0].plot(np.real(perfect).flatten()[:1000], 'g.', alpha=0.5)
axes[1,0].set_title("Perfect Real (first 1000 samples)")
axes[1,0].set_xlabel("Index"); axes[1,0].set_ylabel("Value")

axes[1,1].plot(np.imag(perfect).flatten()[:1000], 'm.', alpha=0.5)
axes[1,1].set_title("Perfect Imag (first 1000 samples)")
axes[1,1].set_xlabel("Index"); axes[1,1].set_ylabel("Value")

plt.tight_layout()
plt.savefig(os.path.join(FIG_DATA_EXPLORATION, "value_vs_index.png"))
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].hist(np.real(noisy_input).flatten(), bins=50, alpha=0.7, label='Real')
axes[0].hist(np.imag(noisy_input).flatten(), bins=50, alpha=0.7, label='Imag')
axes[0].set_title("Noisy Input Distribution"); axes[0].legend()

axes[1].hist(np.real(perfect).flatten(), bins=50, alpha=0.7, label='Real')
axes[1].hist(np.imag(perfect).flatten(), bins=50, alpha=0.7, label='Imag')
axes[1].set_title("Perfect Distribution"); axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(FIG_DATA_EXPLORATION, "data_histograms.png"))
plt.show()

interp_noisy = interpolation(noisy_input, SNR, Number_of_pilots, 'rbf')

perfect_image = np.zeros((len(perfect), 72, 14, 2), dtype=np.float32)
perfect_image[:, :, :, 0] = np.real(perfect)
perfect_image[:, :, :, 1] = np.imag(perfect)
perfect_image = np.concatenate((perfect_image[:, :, :, 0], perfect_image[:, :, :, 1]), axis=0).reshape(2 * len(perfect), 72, 14, 1)

print(f"\nAfter interpolation: {interp_noisy.shape}")
print(f"After reshaping perfect: {perfect_image.shape}")

sample_idx = 0
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].imshow(np.abs(noisy_input[sample_idx]), cmap='viridis'); axes[0].set_title("Original Noisy |H|")
axes[1].imshow(np.abs(perfect[sample_idx]), cmap='viridis'); axes[1].set_title("Perfect |H|")
axes[2].imshow(interp_noisy[sample_idx, :, :, 0], cmap='viridis'); axes[2].set_title("Interpolated Noisy")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DATA_EXPLORATION, "sample_channel_matrices.png"))
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sample_noisy = noisy_input[sample_idx].flatten()
axes[0].scatter(np.real(sample_noisy), np.imag(sample_noisy), alpha=0.5, s=1)
axes[0].set_title("Noisy: Real vs Imag (Sample)"); axes[0].set_xlabel("Real"); axes[0].set_ylabel("Imag")

sample_perfect = perfect[sample_idx].flatten()
axes[1].scatter(np.real(sample_perfect), np.imag(sample_perfect), alpha=0.5, s=1)
axes[1].set_title("Perfect: Real vs Imag (Sample)"); axes[1].set_xlabel("Real"); axes[1].set_ylabel("Imag")

plt.tight_layout()
plt.savefig(os.path.join(FIG_DATA_EXPLORATION, "real_imag_scatter.png"))
plt.show()

error = perfect - noisy_input
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].hist(np.real(error).flatten(), bins=50, alpha=0.7)
axes[0].set_title("Error Real Distribution"); axes[0].set_xlabel("Error"); axes[0].set_ylabel("Frequency")
axes[1].hist(np.imag(error).flatten(), bins=50, alpha=0.7)
axes[1].set_title("Error Imag Distribution"); axes[1].set_xlabel("Error"); axes[1].set_ylabel("Frequency")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DATA_EXPLORATION, "error_distribution.png"))
plt.show()

noisy_power = np.mean(np.abs(noisy_input)**2, axis=(1,2))
perfect_power = np.mean(np.abs(perfect)**2, axis=(1,2))
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(noisy_power[:1000], label='Noisy Power', alpha=0.7)
ax.plot(perfect_power[:1000], label='Perfect Power', alpha=0.7)
ax.set_title("Channel Power per Sample (First 1000)")
ax.set_xlabel("Sample Index"); ax.set_ylabel("Mean |H|^2")
ax.legend()
plt.savefig(os.path.join(FIG_DATA_EXPLORATION, "channel_power_trend.png"))
plt.show()

print("\nPreprocessing complete. Check saved plots for insights.")
print("If ordering bias exists, values would trend up/down with index.")
print("Adjust preprocessing (e.g., shuffle data) if needed before training.")