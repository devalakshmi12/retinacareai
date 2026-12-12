# Notebook Plan

Use this folder for exploration after the dataset is available.

Recommended notebook sequence:

1. `01_dataset_exploration.ipynb`
   - class balance
   - sample fundus images per severity level
   - image dimensions and brightness distribution

2. `02_quality_gate_review.ipynb`
   - accepted vs rejected examples
   - threshold tuning
   - rejection reason counts

3. `03_results_analysis.ipynb`
   - baseline CNN vs EfficientNet metrics
   - confusion matrix
   - Grad-CAM examples

The production pipeline lives in `src/dr_detection/`; notebooks should explain and inspect results, not become the only runnable implementation.
