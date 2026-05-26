"""
nnU-Net Inference and Evaluation Script
========================================
Paper ID : 20262769
Journal  : International Journal of Intelligent Engineering and Systems (IJIES)
Authors  : Poornima G, Anand L
Contact  : pg4316@srmist.edu.in

Description
-----------
Inference and evaluation script for both baseline and proposed nnU-Net models.
Evaluates on LUNA16 external test set (888 scans).
"""

# ============================================================
# STEP 1: Run Inference — Baseline Model
# ============================================================
#
#   nnUNetv2_predict \
#       -i  /path/to/LUNA16_test_images \
#       -o  /path/to/baseline_predictions \
#       -d  001 \
#       -c  3d_fullres \
#       -f  0 1 2 3 4 \
#       --save_probabilities

# ============================================================
# STEP 2: Run Inference — Proposed Model (SYN-LUNGS)
# ============================================================
#
#   nnUNetv2_predict \
#       -i  /path/to/LUNA16_test_images \
#       -o  /path/to/proposed_predictions \
#       -d  002 \
#       -c  3d_fullres \
#       -f  0 1 2 3 4 \
#       --save_probabilities

# ============================================================
# STEP 3: Evaluate DSC
# ============================================================
#
#   nnUNetv2_evaluate_folder \
#       /path/to/LUNA16_test_labels \
#       /path/to/baseline_predictions \
#       -djfile /path/to/dataset.json \
#       -pfile  /path/to/plans.json
#
#   nnUNetv2_evaluate_folder \
#       /path/to/LUNA16_test_labels \
#       /path/to/proposed_predictions \
#       -djfile /path/to/dataset.json \
#       -pfile  /path/to/plans.json

# ============================================================
# STEP 4: Compute AUC (Python)
# ============================================================

import numpy as np
from sklearn.metrics import roc_auc_score

def compute_auc(y_true, y_prob):
    """
    Compute AUC for nodule detection/classification.

    Args:
        y_true : array of ground truth labels (0=benign, 1=malignant)
        y_prob : array of predicted probabilities
    Returns:
        auc    : float, area under ROC curve
    """
    auc = roc_auc_score(y_true, y_prob)
    return auc

# Example usage:
# y_true = np.load('/path/to/ground_truth_labels.npy')
# y_prob = np.load('/path/to/predicted_probabilities.npy')
# auc = compute_auc(y_true, y_prob)
# print(f"AUC: {auc:.4f}")

# ============================================================
# STEP 5: Statistical Significance (paired t-test)
# ============================================================

from scipy import stats

def paired_ttest(baseline_scores, proposed_scores, alpha=0.05):
    """
    Paired t-test comparing baseline vs proposed DSC scores.
    Valid only when both models are evaluated on the same cases.

    Args:
        baseline_scores : array of per-scan DSC scores (baseline)
        proposed_scores : array of per-scan DSC scores (proposed)
        alpha           : significance level (default 0.05)
    Returns:
        t_stat, p_value, significant
    """
    t_stat, p_value = stats.ttest_rel(proposed_scores, baseline_scores)
    significant = p_value < alpha
    return t_stat, p_value, significant

# Example usage:
# baseline_dsc = np.load('/path/to/baseline_dsc_per_scan.npy')
# proposed_dsc = np.load('/path/to/proposed_dsc_per_scan.npy')
# t, p, sig = paired_ttest(baseline_dsc, proposed_dsc)
# print(f"t={t:.3f}, p={p:.4f}, significant={sig}")

# ============================================================
# NOTE
# ============================================================
# nnU-Net: github.com/MIC-DKFZ/nnUNet (Apache 2.0)
# LUNA16:  luna16.grand-challenge.org  (free public dataset)
# Paired t-test is valid only for nnU-Net baseline comparison
# where predictions exist for the same scans.
