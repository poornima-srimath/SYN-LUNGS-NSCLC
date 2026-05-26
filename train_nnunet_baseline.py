"""
Baseline Training Script — Standard nnU-Net (No SYN-LUNGS Augmentation)
========================================================================
Paper ID : 20262769
Journal  : International Journal of Intelligent Engineering and Systems (IJIES)
Authors  : Poornima G, Anand L
Contact  : pg4316@srmist.edu.in

Description
-----------
Baseline nnU-Net trained on LUNA16 training split only, without any
SYN-LUNGS synthetic augmentation. Used as the comparison baseline
reported in Table 3 of the manuscript.

Results (Baseline — LUNA16 only, no SYN-LUNGS)
------------------------------------------------
- DSC               : 0.83
- AUC Detection     : 0.85  (LUNA16 external test)
- AUC Classification: 0.87  (DLCSD24 external test)
- RMSE              : 8%
"""

# ============================================================
# STEP 1: Environment Setup
# ============================================================
# Install nnU-Net (Apache 2.0 License — free):
#   pip install nnunetv2
#
# Set environment variables:
#   export nnUNet_raw="/path/to/raw/data"
#   export nnUNet_preprocessed="/path/to/preprocessed"
#   export nnUNet_results="/path/to/results"

# ============================================================
# STEP 2: Dataset Preparation
# ============================================================
# Download LUNA16 (free, public):
#   https://luna16.grand-challenge.org/
#
# Convert to nnU-Net format (Dataset001_LUNA16):
#   nnUNetv2_convert_MSD_dataset -i /path/to/LUNA16 -overwrite_id 001
#
# Verify dataset integrity:
#   nnUNetv2_plan_and_preprocess -d 001 --verify_dataset_integrity

# ============================================================
# STEP 3: Training Configuration
# ============================================================
BASELINE_CONFIG = {
    "dataset"          : "LUNA16 only (no SYN-LUNGS augmentation)",
    "model"            : "nnU-Net 3D full-resolution",
    "patch_size"       : [128, 128, 128],
    "batch_size"       : 2,
    "optimizer"        : "AdamW",
    "learning_rate"    : 3e-4,
    "lr_schedule"      : "cosine decay",
    "epochs"           : 1000,
    "loss_function"    : "Dice + Cross-Entropy",
    "random_seed"      : 42,
    "hardware"         : "NVIDIA A100 GPU (40 GB)",
    "validation_metric": "DSC (target >= 0.90)",
}

# ============================================================
# STEP 4: Run Training (5-fold cross-validation)
# ============================================================
#   nnUNetv2_train 001 3d_fullres 0 --npz
#   nnUNetv2_train 001 3d_fullres 1 --npz
#   nnUNetv2_train 001 3d_fullres 2 --npz
#   nnUNetv2_train 001 3d_fullres 3 --npz
#   nnUNetv2_train 001 3d_fullres 4 --npz

# ============================================================
# STEP 5: Inference on LUNA16 External Test Set
# ============================================================
#   nnUNetv2_predict -i /path/to/LUNA16_test \
#                   -o /path/to/output \
#                   -d 001 \
#                   -c 3d_fullres \
#                   --save_probabilities

# ============================================================
# STEP 6: Evaluate Results
# ============================================================
#   nnUNetv2_evaluate_folder /path/to/LUNA16_test_labels \
#                            /path/to/output \
#                            -djfile /path/to/dataset.json \
#                            -pfile /path/to/plans.json
#
# Produces: DSC, sensitivity, specificity per scan

# ============================================================
# NOTE
# ============================================================
# nnU-Net is open source (Apache 2.0): github.com/MIC-DKFZ/nnUNet
# LUNA16 dataset is freely available: luna16.grand-challenge.org
# See train_proposed_framework.py for full pipeline with SYN-LUNGS.
# See parameters.txt for full configuration details.
