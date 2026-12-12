# Diabetic Retinopathy Detection Report

## Objective

This project builds an educational diabetic retinopathy severity classifier using EfficientNet and public retinal fundus datasets. The model predicts five severity classes: no diabetic retinopathy, mild, moderate, severe, and proliferative diabetic retinopathy.

The implementation focuses on reproducibility, transparent evaluation, and practical quality assurance before training or inference.

## Implemented System

- EfficientNet-B0 classifier for five-class DR grading.
- Unified manifest pipeline for APTOS, DeepDRiD, and DDR-style datasets.
- Dataset normalizers for APTOS, DeepDRiD, DDR, and a Hugging Face APTOS mirror.
- Fundus quality gate for low contrast, blur, suspicious crops, missing retina, off-center retina, retina-shape problems, and likely wrong orientation.
- Training loop with class weighting, mixed precision, early stopping, and checkpointing.
- Evaluation with accuracy, macro F1, quadratic weighted kappa, confusion matrix, and per-class report.
- Grad-CAM visualization script.
- Streamlit single-image inference app.
- SCC-ready commands and configs.

## Latest SCC Experiment

The latest experiment was run on BU SCC with EfficientNet-B0 at 384 px using two A100 GPUs. The run used the quality-filtered unified manifest.

Important caveat: DDR was only partially available because Hugging Face rate-limited the anonymous SCC download. This run should therefore be described as APTOS + DeepDRiD + partial DDR, not the final full-DDR experiment.

| Source | Rows Before QA |
| --- | ---: |
| APTOS | 3,662 |
| DeepDRiD | 1,600 |
| DDR partial | 479 |
| Total | 5,741 |

Quality audit rejected the following rows:

| Source | Rejected |
| --- | ---: |
| APTOS | 207 |
| DeepDRiD | 425 |
| DDR partial | 185 |

## Training Configuration

| Setting | Value |
| --- | --- |
| Model | EfficientNet-B0 |
| Input size | 384 px |
| Batch size | 64 |
| Epoch limit | 40 |
| Early stopping patience | 8 |
| Optimizer | AdamW |
| Learning rate | 0.0002 |
| Weight decay | 0.0001 |
| Drop rate | 0.25 |
| Hardware | 2x A100 |

The run stopped after 14 recorded epochs. The best validation checkpoint occurred at epoch 6.

## Results

| Metric | Value |
| --- | ---: |
| Best validation QWK | 0.893 |
| Final test accuracy | 0.800 |
| Final test macro F1 | 0.674 |
| Final test QWK | 0.888 |
| Final test loss | 0.971 |

Per-class F1:

| Class | Meaning | F1 |
| ---: | --- | ---: |
| 0 | No DR | 0.970 |
| 1 | Mild | 0.700 |
| 2 | Moderate | 0.700 |
| 3 | Severe | 0.484 |
| 4 | Proliferative DR | 0.514 |

## Interpretation

The strongest result is the quadratic weighted kappa of about 0.888. QWK is important for DR grading because it accounts for ordered severity: predicting a neighboring grade is less severe than predicting a grade far away from the true label.

Accuracy is also solid at 0.800. Macro F1 is lower at about 0.674 because the minority severe classes remain harder. Class 0 performance is strong, while classes 3 and 4 need additional data, better balancing, and possibly ordinal-regression training.

## Limitations

- This is an educational research project, not a clinical tool.
- DDR is only partially included in the current run.
- The severe and proliferative classes remain weaker due to class imbalance and visual ambiguity.
- The QA model is heuristic and should be spot-checked by reviewing rejected images.
- Real clinical use would require external validation, calibration, bias analysis, and expert review.

## Recommended Next Work

1. Add the complete DDR dataset using an authenticated Hugging Face token or manual SCC upload.
2. Rebuild the full APTOS + DeepDRiD + DDR manifest.
3. Re-run the same quality-filtered EfficientNet-B0 experiment for an apples-to-apples comparison.
4. Test ordinal-regression losses for better severity ordering.
5. Improve minority class performance for severe and proliferative DR.
