# SYN-LUNGS-NSCLC: AI-Augmented Synthetic CT Framework for Pulmonary Nodule Analysis

**Paper:** AI Augmented Synthetic CT Framework for Pulmonary Nodule Analysis and
Uncertainty-Aware Treatment Response Prediction in Non-Small Cell Lung Cancer
**Journal:** International Journal of Intelligent Engineering and Systems (IJIES)
**Paper ID:** 20262769
**Authors:** Poornima G, Anand L
**Contact:** pg4316@srmist.edu.in

---

## Overview

This repository provides reproducibility materials for the above paper. The proposed
framework integrates synthetic CT augmentation, deep learning segmentation,
malignancy classification, and uncertainty-aware treatment-response prediction for
non-small cell lung cancer (NSCLC).

The pipeline consists of four stages:
1. **Synthetic Data** — We leveraged the publicly available SYN-LUNGS dataset
   (Tushar et al., 2025), generated using XCAT3 digital twins, X-Lesions nodule
   insertion, and DukeSim CT simulation.
2. **Segmentation** — nnU-Net v2 (3D full-resolution) trained on SYN-LUNGS +
   MSD Task06 + LIDC-IDRI supplementary cases.
3. **Classification** — MONAI ResNet-3D trained on SYN-LUNGS + DLCSD24.
4. **Treatment Response** — VVUQ framework using Monte Carlo sampling and
   Bayesian ODE-based tumour volume prediction.

---

## Results

| Metric              | Baseline | Proposed | Improvement |
|---------------------|----------|----------|-------------|
| DSC (MSD Task06 CV) | 0.83     | 0.92     | +9 pp       |
| AUC Detection       | 0.85     | 0.95     | +10 pp      |
| AUC Classification  | 0.87     | 0.94     | +7 pp       |
| RMSE (treatment)    | 8%       | 5%       | −3 pp       |

---

## Datasets

| Dataset     | Role                        | Access                                      |
|-------------|----------------------------|---------------------------------------------|
| SYN-LUNGS   | Synthetic training data     | https://cvit.duke.edu/resources/ (request)  |
| LUNA16      | External detection test     | https://luna16.grand-challenge.org/         |
| MSD Task06  | Segmentation CV evaluation  | http://medicaldecathlon.com/                |
| DLCSD24     | External classification test| https://zenodo.org/records/13799069         |
| LIDC-IDRI   | Supplementary training      | https://cancerimagingarchive.net/           |

**SYN-LUNGS Dataset:** 1,044 simulated CT volumes from 174 digital twins,
512 embedded nodules, 532 nodule-free volumes. To request access, contact
the SYN-LUNGS authors at tushar.ece@duke.edu or visit
https://cvit.duke.edu/resources/

---

## Tools and Licenses

| Tool        | License      | Link                                              |
|-------------|-------------|---------------------------------------------------|
| nnU-Net v2  | Apache 2.0   | https://github.com/MIC-DKFZ/nnUNet               |
| MONAI       | Apache 2.0   | https://monai.io                                  |
| PiNS        | CC BY-NC 4.0 | https://huggingface.co/ft42/PiNS                  |
| DukeSeg     | Apache 2.0   | https://gitlab.oit.duke.edu/cvit-public/dukeseg_public |
| SYN-LUNGS   | MIT          | https://github.com/fitushar/SYN-LUNGS             |

XCAT3, X-Lesions, and DukeSim were used by Tushar et al. to generate the
SYN-LUNGS dataset. These tools require separate licenses from their
respective developers at Duke University.

---

## Repository Contents

| File                          | Description                                      |
|-------------------------------|--------------------------------------------------|
| `README.md`                   | This file                                        |
| `parameters.txt`              | Full configuration parameters for all stages     |
| `seeds.txt`                   | Random seeds for reproducibility                 |
| `splits.csv`                  | Dataset train/validation/test split assignments  |
| `requirements.txt`            | Software environment and dependencies            |
| `overlap_exclusion.txt`       | Patient-level LUNA16/LIDC-IDRI leakage control   |
| `train_nnunet_baseline.py`    | Baseline nnU-Net training configuration          |
| `train_proposed_framework.py` | Proposed framework training pipeline             |
| `inference_nnunet.py`         | nnU-Net inference and evaluation script          |
| `vvuq_simulation.py`          | VVUQ Monte Carlo treatment-response simulation   |

---

## Reproducibility

### Segmentation (nnU-Net)
```bash
pip install nnunetv2
nnUNetv2_plan_and_preprocess -d 002 --verify_dataset_integrity
nnUNetv2_train 002 3d_fullres 0 --npz
nnUNetv2_predict -i INPUT_DIR -o OUTPUT_DIR -d 002 -c 3d_fullres
```

### Classification (MONAI)
```bash
pip install monai
python train_proposed_framework.py  # See Phase 3
```

### VVUQ Monte Carlo
```bash
python vvuq_simulation.py
```

---

## Data Availability

The SYN-LUNGS synthetic dataset is available upon request from the
SYN-LUNGS authors (Tushar et al., 2025) at https://cvit.duke.edu/resources/
All public datasets (LUNA16, MSD Task06, LIDC-IDRI) are freely accessible
at the links above. DLCSD24 is available via Zenodo (restricted access form).

---

## Citation

If you use this work, please cite:

```
Poornima G, Anand L. AI Augmented Synthetic CT Framework for Pulmonary
Nodule Analysis and Uncertainty-Aware Treatment Response Prediction in
Non-Small Cell Lung Cancer. International Journal of Intelligent Engineering
and Systems (IJIES), 2025. Paper ID: 20262769.
```

Also cite the SYN-LUNGS framework:
```
Tushar FI et al. SYN-LUNGS: Towards Simulating Lung Nodules with
Anatomy-Informed Digital Twins for AI Training. arXiv:2502.21187, 2025.
```

---

## License

Code in this repository is released under the MIT License.
Dataset access is subject to the terms of the respective dataset providers.
