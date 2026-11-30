#!/bin/bash
#SBATCH --job-name=20_baselines
#SBATCH --partition=gpu_a100
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --output=logs/%x-%j.out
# Projects 1 and 2's systems refitted for the 5 folds of seed 0, checked against their saved predictions, and scored
# on the robustness sets. After 01_paraphrase. ~40 min.
source jobs/env.sh
set -e
python -m part3.run baselines --system p1-mlp_bow
python -m part3.run baselines --system p2-pool
python -m part3.run baselines --system p2-rnn
