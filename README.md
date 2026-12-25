# BreaKHis: ResNet-50 vs ViT-Small vs CTransPath

Benign vs malignant classification of breast histopathology images (BreaKHis), comparing a CNN, a Vision Transformer and a histology-pretrained transformer under **identical training and evaluation**: patient-level 5-fold cross-validation, 95% confidence intervals and paired statistical comparison.

Everything is in one notebook: [`BCD_CNN_ViT_CTrans.ipynb`](BCD_CNN_ViT_CTrans.ipynb). It is saved with all outputs (tables, ROC curves, error analysis, Grad-CAM heatmaps), so the results can be read without running it.

## Results (5-fold cross-validation, 82 patients, 7,909 images)

Mean ± std over the 5 folds (threshold chosen per fold on validation for ≥ 95% sensitivity):

| Model | AUC | Sensitivity | Specificity | Balanced acc. | Patient acc. |
|---|---|---|---|---|---|
| ResNet-50 | 0.934 ± 0.037 | 0.955 ± 0.020 | 0.679 ± 0.143 | 0.817 ± 0.070 | 0.891 ± 0.093 |
| ViT-Small | 0.912 ± 0.080 | 0.941 ± 0.032 | 0.695 ± 0.250 | 0.818 ± 0.116 | 0.878 ± 0.087 |
| CTransPath | **0.951 ± 0.033** | 0.939 ± 0.070 | **0.739 ± 0.239** | **0.839 ± 0.097** | 0.890 ± 0.066 |

All tested patients pooled, value [95% CI] from a patient-level bootstrap (2,000 resamples):

| Model | AUC | Sensitivity | Specificity | Balanced acc. | Patient acc. |
|---|---|---|---|---|---|
| ResNet-50 | 0.927 [0.880–0.964] | 0.956 [0.931–0.976] | 0.654 [0.524–0.784] | 0.805 [0.742–0.871] | 0.890 [0.829–0.951] |
| ViT-Small | 0.899 [0.815–0.957] | 0.943 [0.909–0.972] | 0.658 [0.513–0.804] | 0.801 [0.726–0.878] | 0.878 [0.817–0.939] |
| CTransPath | 0.929 [0.883–0.965] | 0.945 [0.902–0.978] | 0.713 [0.581–0.847] | 0.829 [0.758–0.896] | 0.890 [0.829–0.951] |

**Paired comparison** (same resampled patients for both models): the only significant differences are CTransPath over ViT-Small in specificity (+0.055, p = 0.007) and balanced accuracy (+0.028, p = 0.039). All other differences between the three models are not significant at p < 0.05.

## Method

- **Data split:** patient-level, class-stratified 5-fold cross-validation (fixed in `working/dataset_folds.csv`, so every run uses the same folds). In each fold: 1 fold = test, 15% of the remaining patients (per class) = validation, the rest = training. No patient appears in more than one split.
- **Models** (via `timm`): ResNet-50 (ImageNet), ViT-S/16 (ImageNet-21k → 1k), CTransPath (Swin-T with a conv stem, pretrained on histology). Each gets a single-logit head.
- **Training, identical for all models:**
  - stage 1 trains the head only (≤ 15 epochs);
  - stage 2 fine-tunes all layers (≤ 25 epochs, per-model learning rate: ResNet 1e-4, ViT 2e-5, CTransPath 5e-5);
  - AdamW, warm-up, reduce-on-plateau, gradient clipping, mixed precision;
  - early stopping and checkpoint selection on validation AUC.
- **Class imbalance:** weighted random sampling (balanced batches) with focal loss.
- **Augmentation:** random crop/zoom, flips, 90° rotations, colour jitter.
- **Evaluation:**
  - test-time augmentation (original + flips + rot90) for both validation and test;
  - threshold chosen on validation;
  - patient-level diagnosis by averaging image probabilities;
  - per-magnification and per-subtype error analysis, Grad-CAM heatmaps;
  - bootstrap CIs and a paired bootstrap between models.

## How to run

1. **Get the dataset.** Download BreaKHis from the [official page](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/) and extract it so this folder exists:
   ```
   BreaKHis_v1/histology_slides/breast/{benign,malignant}/...
   ```
2. **Install the packages.** Tested with Python 3.14:
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
   For a GPU, install the PyTorch build that matches your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/) first.
3. **Run the notebook.** Open `BCD_CNN_ViT_CTrans.ipynb` from the repository root and run all cells.
   - Choose which models to train in section 2 (`RUN_CNN`, `RUN_VIT`, `RUN_CTRANSPATH`).
   - Pretrained weights are downloaded automatically on first use.
   - Outputs (models, CSVs, figures) are written to `working/`.

On an 8 GB GPU (RTX 3060 Ti) one model takes roughly 0.6–1 hour for all 5 folds.

## References

- F. A. Spanhol, L. S. Oliveira, C. Petitjean, L. Heutte. *A Dataset for Breast Cancer Histopathological Image Classification.* IEEE Transactions on Biomedical Engineering, 2016.
- X. Wang et al. *Transformer-based unsupervised contrastive learning for histopathological image classification.* Medical Image Analysis, 2022 (CTransPath).
