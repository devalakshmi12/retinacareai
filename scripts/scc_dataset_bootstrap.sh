#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

module purge
module load python3/3.8.10
module load pytorch/1.13.1

mkdir -p data/raw/hf_aptos data/raw/aptos data/processed artifacts/dataset_checks

if [[ ! -s data/raw/hf_aptos/train.parquet ]]; then
  wget -O data/raw/hf_aptos/train.parquet \
    https://huggingface.co/datasets/bumbledeep/aptos/resolve/main/data/train-00000-of-00001.parquet
fi

if [[ ! -s data/raw/aptos/train.csv || ! -d data/raw/aptos/train_images ]]; then
  python scripts/prepare_hf_aptos.py \
    --parquet data/raw/hf_aptos/train.parquet \
    --output-root data/raw/aptos
fi

PYTHONPATH=src python scripts/check_dataset_sources.py \
  --sources configs/dataset_sources.json \
  --output artifacts/dataset_checks/source_availability.json

PYTHONPATH=src python scripts/build_dataset_manifest.py \
  --sources configs/dataset_sources.json \
  --output data/processed/manifest.csv \
  --summary data/processed/manifest_summary.json \
  --require-images

echo "Bootstrap complete."
echo "Next external datasets to add manually or with credentials:"
echo "- DeepDRiD -> data/raw/deepdrid"
echo "- DDR -> data/raw/ddr"
echo "- EyePACS/APTOS/Messidor combined dataset if Kaggle credentials are available"
