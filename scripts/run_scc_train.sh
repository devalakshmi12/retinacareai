#!/usr/bin/env bash
# Example BU SCC Slurm submission script. Adjust project/account and partition as needed.
# Submit with: qsub scripts/run_scc_train.sh or adapt to your SCC course template.

#$ -l h_rt=06:00:00
#$ -l gpus=1
#$ -pe omp 8
#$ -l mem_per_core=8G
#$ -N dr-efficientnet-b0-improved
#$ -j y

set -euo pipefail

cd "${PWD}"

module purge
module load python3/3.8.10
module load pytorch/1.13.1

mkdir -p weights artifacts/hf_efficientnet_b0_improved
if [[ ! -f weights/efficientnet_b0_imagenet.pth ]]; then
  wget -O weights/efficientnet_b0_imagenet.pth \
    https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth
fi

python scripts/train_hf_parquet.py \
  --parquet data/raw/hf_aptos/train.parquet \
  --output-dir artifacts/hf_efficientnet_b0_improved \
  --weights-path weights/efficientnet_b0_imagenet.pth \
  --epochs 25 \
  --batch-size 64 \
  --workers 8 \
  --image-size 320 \
  --loss cross_entropy \
  --sampler none \
  --freeze-epochs 0 \
  --augmentation basic \
  --no-contrast-enhance \
  --tta
