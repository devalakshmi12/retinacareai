# Diabetic Retinopathy Detection

EfficientNet-based diabetic retinopathy severity classification with fundus image quality assurance, multi-dataset manifest training, Grad-CAM visualization, and a small Streamlit inference app.

This project predicts the standard five diabetic retinopathy grades:

| Label | Grade |
| ---: | --- |
| 0 | No DR |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |

## Highlights

- EfficientNet-B0 training pipeline for fundus images.
- Unified manifest builder for APTOS, DeepDRiD, and DDR-style sources.
- Image quality gate for low contrast, blur, invalid crops, missing retina, off-center retina, and likely wrong orientation.
- Optional laterality/quality metadata support for datasets that provide it.
- Metrics focused on medical grading: accuracy, macro F1, confusion matrix, and quadratic weighted kappa.
- Grad-CAM script for visual explanations.
- Streamlit app for single-image inference with quality rejection.
- SCC-ready training scripts and reproducible config files.

## Current Best Run

The latest SCC run used EfficientNet-B0 at 384 px with ImageNet initialization, quality filtering, class weighting, early stopping, and two A100 GPUs.

Important caveat: the DDR download was rate-limited by Hugging Face on SCC, so this run uses **APTOS + DeepDRiD + partial DDR** rather than the full DDR dataset.

| Metric | Value |
| --- | ---: |
| Test accuracy | 0.800 |
| Test macro F1 | 0.674 |
| Test quadratic weighted kappa | 0.888 |
| Test loss | 0.971 |
| Best validation QWK | 0.893 |
| Best validation epoch | 6 |

Per-class F1 from the final test split:

| Class | F1 |
| ---: | ---: |
| 0 | 0.970 |
| 1 | 0.700 |
| 2 | 0.700 |
| 3 | 0.484 |
| 4 | 0.514 |

The model is strong at separating no-DR and moderate disease, but minority severe classes still need more data and tuning. The next major improvement should use the complete DDR dataset, stronger class-balanced validation, and potentially ordinal-regression losses.

## Dataset Status

The pipeline supports all three configured sources:

| Source | Status | Notes |
| --- | --- | --- |
| APTOS 2019 / HF mirror | Used | Main APTOS-format dataset. |
| DeepDRiD regular fundus | Used | Normalized with `scripts/prepare_deepdrid.py`. |
| DDR DR grading | Partially used | SCC anonymous HF download was rate-limited; full run needs HF token or manual upload. |

Latest available manifest before QA filtering:

| Source | Rows |
| --- | ---: |
| APTOS | 3,662 |
| DeepDRiD | 1,600 |
| DDR partial | 479 |
| Total | 5,741 |

Quality audit rejected:

| Source | Rejected |
| --- | ---: |
| APTOS | 207 |
| DeepDRiD | 425 |
| DDR partial | 185 |

## Repository Structure

```text
app/                      Streamlit inference app
configs/                  Model and dataset source configs
docs/                     Written report and PDF report
notebooks/                Notebook notes
scripts/                  Dataset prep, training, evaluation, QA, Grad-CAM
src/dr_detection/         Python package
tests/                    Unit tests
```

Local datasets, trained checkpoints, logs, and generated artifacts are intentionally ignored by Git.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

Run tests:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Prepare Datasets

APTOS/Hugging Face mirror:

```bash
mkdir -p data/raw/hf_aptos data/raw/aptos

python scripts/prepare_hf_aptos.py \
  --parquet data/raw/hf_aptos/train.parquet \
  --output-root data/raw/aptos
```

DeepDRiD:

```bash
python scripts/prepare_deepdrid.py \
  --root data/raw/deepdrid \
  --output data/raw/deepdrid/labels.csv
```

DDR:

```bash
python scripts/prepare_ddr.py \
  --root data/raw/ddr \
  --output data/raw/ddr/labels.csv
```

Check all configured sources:

```bash
PYTHONPATH=src python scripts/check_dataset_sources.py \
  --sources configs/dataset_sources.json \
  --output artifacts/dataset_checks/source_availability.json
```

## Build and Audit Manifest

```bash
PYTHONPATH=src python scripts/build_dataset_manifest.py \
  --sources configs/dataset_sources.json \
  --output data/processed/manifest.csv \
  --summary data/processed/manifest_summary.json \
  --require-images
```

Run the fundus QA filter:

```bash
PYTHONPATH=src python scripts/audit_manifest_quality.py \
  --manifest data/processed/manifest.csv \
  --output artifacts/quality_audit/manifest_quality_audit.csv \
  --summary artifacts/quality_audit/manifest_quality_summary.json \
  --accepted-output data/processed/manifest_quality_accepted.csv \
  --rejected-output artifacts/quality_audit/manifest_quality_rejected.csv
```

Train on the accepted manifest, not the raw manifest, when doing a quality-filtered run.

## Train

Manifest-based EfficientNet-B0:

```bash
PYTHONPATH=src python scripts/train_manifest.py \
  --manifest data/processed/manifest_quality_accepted.csv \
  --output-dir artifacts/manifest_b0_384_quality \
  --model efficientnet_b0 \
  --epochs 40 \
  --batch-size 64 \
  --workers 4 \
  --image-size 384 \
  --learning-rate 0.0002 \
  --weight-decay 0.0001 \
  --drop-rate 0.25 \
  --patience 8
```

BU SCC example:

```bash
module purge
module load python3/3.8.10
module load pytorch/1.13.1

PYTHONPATH=src:$PYTHONPATH python3 -u scripts/train_manifest.py \
  --manifest data/processed/manifest_quality_accepted.csv \
  --output-dir artifacts/manifest_b0_384_quality \
  --model efficientnet_b0 \
  --epochs 40 \
  --batch-size 64 \
  --workers 4 \
  --image-size 384 \
  --learning-rate 0.0002 \
  --weight-decay 0.0001 \
  --drop-rate 0.25 \
  --patience 8
```

## Evaluate

Evaluate a manifest checkpoint:

```bash
PYTHONPATH=src python scripts/evaluate_manifest_checkpoint.py \
  --manifest data/processed/manifest_quality_accepted.csv \
  --checkpoint artifacts/manifest_b0_384_quality/best_model.pt \
  --output-dir artifacts/manifest_b0_384_quality_eval \
  --model efficientnet_b0 \
  --batch-size 128 \
  --workers 4 \
  --image-size 384 \
  --tta hflip
```

## Inference

Single image:

```bash
python -m dr_detection.infer \
  --config configs/efficientnet_b0.json \
  --checkpoint artifacts/manifest_b0_384_quality/best_model.pt \
  --image path/to/fundus.png
```

The inference path runs the QA gate first. If the image is too blurry, too dark, badly cropped, or probably rotated, the app returns rejection reasons instead of a diagnosis.

Streamlit demo:

```bash
streamlit run app/app.py
```

## Grad-CAM

```bash
python scripts/make_gradcam.py \
  --config configs/efficientnet_b0.json \
  --checkpoint artifacts/manifest_b0_384_quality/best_model.pt \
  --image path/to/fundus.png \
  --output artifacts/gradcam.png
```

## Limitations

- This is an educational research project, not a medical device.
- DDR is only partially included in the current reported run.
- Severe and proliferative classes remain weaker because they are minority classes.
- The QA module is heuristic; rejected images should be spot-checked before being permanently excluded.
- Clinical deployment would require larger external validation, calibration, bias analysis, and expert review.

## Next Steps

- Add the complete DDR dataset with authenticated Hugging Face access or manual upload.
- Re-run full APTOS + DeepDRiD + DDR training.
- Compare EfficientNet-B0 against ConvNeXt or EfficientNetV2.
- Add ordinal-regression loss or CORAL-style severity modeling.
- Improve minority-class performance for severe and proliferative DR.
