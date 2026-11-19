import os


# The data directory is a sibling of src/, while generated artifacts live
# inside src/.
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR)

# Backward-compatible project-root name used by any older scripts.
BASE_DIR = PROJECT_ROOT

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DATA_RAW = DATA_DIR
DATA_PROCESSED = DATA_DIR

WEIGHTS_SRCNN = os.path.join(SRC_DIR, "weights", "srcnn")
WEIGHTS_DNCNN = os.path.join(SRC_DIR, "weights", "dncnn")
WEIGHTS_RESNET = os.path.join(SRC_DIR, "weights", "resnet")
WEIGHTS_SERESNET = os.path.join(SRC_DIR, "weights", "se_resnet")

FIG_DATA_EXPLORATION = os.path.join(SRC_DIR, "figures", "data_exploration")
FIG_LOSS_CURVES = os.path.join(SRC_DIR, "figures", "loss_curves")
FIG_EVALUATION = os.path.join(SRC_DIR, "figures", "evaluation")

LOGS_DIR = os.path.join(SRC_DIR, "logs")

# Create output folders so training and evaluation can save artifacts after a
# fresh checkout, where empty directories may not be present in Git.
for output_dir in (
    WEIGHTS_SRCNN,
    WEIGHTS_DNCNN,
    WEIGHTS_RESNET,
    WEIGHTS_SERESNET,
    FIG_DATA_EXPLORATION,
    FIG_LOSS_CURVES,
    FIG_EVALUATION,
    LOGS_DIR,
):
    os.makedirs(output_dir, exist_ok=True)
