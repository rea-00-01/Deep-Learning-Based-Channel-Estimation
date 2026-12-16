# src/evaluate/plot_curves.py
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")                      # save to file, no window needed
import matplotlib.pyplot as plt

from ..config import FIG_LOSS_CURVES, FIG_EVALUATION

SNR = int(sys.argv[1]) if len(sys.argv) > 1 else 12   # python -m src.evaluate.plot_curves 22

# (label, train file, val file). Old models have NO snr in the filename; G-models do.
models = {
    "SRCNN":      ("srcnn_train_loss.npy",              "srcnn_val_loss.npy"),
    "DnCNN":      ("dncnn_train_loss.npy",              "dncnn_val_loss.npy"),
    "ResNet":     ("resnet_train_loss.npy",             "resnet_val_loss.npy"),
    "SE-ResNet":  ("seresnet_train_loss.npy",           "seresnet_val_loss.npy"),
    "ResNet-G":   (f"resnetg_train_loss_{SNR}.npy",     f"resnetg_val_loss_{SNR}.npy"),
    "SE-ResNet-G":(f"seresnetg_train_loss_{SNR}.npy",   f"seresnetg_val_loss_{SNR}.npy"),
}
legacy = {"SRCNN", "DnCNN", "ResNet", "SE-ResNet"}     # SNR not recorded in filename

curves = {}
for name, (tr, va) in models.items():
    tp, vp = os.path.join(FIG_LOSS_CURVES, tr), os.path.join(FIG_LOSS_CURVES, va)
    if os.path.exists(tp) and os.path.exists(vp):
        curves[name] = (np.load(tp), np.load(vp))
    else:
        print(f"[skip] {name}: loss files not found")

# ---- numbers: epoch-1 loss is the check for the global-skip hypothesis ----
print(f"\n{'Model':<12} {'epochs':>6} {'ep1 train':>10} {'ep1 val':>10} {'best val':>10} {'@epoch':>7}")
for name, (tr, va) in curves.items():
    tag = "*" if name in legacy else " "
    print(f"{name:<11}{tag} {len(va):>6} {tr[0]:>10.5f} {va[0]:>10.5f} {va.min():>10.5f} {va.argmin()+1:>7}")
print("* = SNR not recorded in filename (old naming); check it matches the run you think it does")

# ---- Figure 1: validation loss, restorers overlaid ----
plt.figure(figsize=(8, 5))
for name, (tr, va) in curves.items():
    if name == "SRCNN":
        continue                                        # different stage/input, not a restorer
    plt.plot(range(1, len(va) + 1), va, label=name + ("*" if name in legacy else ""))
plt.yscale("log")
plt.xlabel("Epoch"); plt.ylabel("Validation MSE (log)")
plt.title(f"Restorer validation loss ({SNR} dB run)")
plt.legend(); plt.grid(True, alpha=0.3)
out1 = os.path.join(FIG_EVALUATION, f"val_loss_overlay_{SNR}dB.png")
plt.savefig(out1, dpi=150, bbox_inches="tight"); plt.close()

# ---- Figure 2: train vs val per model ----
n = len(curves)
cols = 3
rows = int(np.ceil(n / cols))
fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.6 * rows), squeeze=False)
for ax, (name, (tr, va)) in zip(axes.ravel(), curves.items()):
    ax.plot(range(1, len(tr) + 1), tr, label="train")
    ax.plot(range(1, len(va) + 1), va, label="val")
    ax.set_yscale("log"); ax.set_title(name); ax.set_xlabel("Epoch"); ax.grid(True, alpha=0.3)
    ax.legend()
for ax in axes.ravel()[n:]:
    ax.axis("off")
plt.tight_layout()
out2 = os.path.join(FIG_EVALUATION, f"train_val_grid_{SNR}dB.png")
plt.savefig(out2, dpi=150, bbox_inches="tight"); plt.close()

print(f"\nSaved -> {out1}\nSaved -> {out2}")