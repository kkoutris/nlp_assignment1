#!/bin/bash
#SBATCH --job-name=01_paraphrase
#SBATCH --partition=gpu_a100
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --output=logs/%x-%j.out
# Paraphrases 400 IMDb pool reviews with DIPPER (T5-XXL, 11B) and by back-translation, then measures them. ~1 h.
source jobs/env.sh
set -e
python -m part3.run paraphrase --method dipper
python -m part3.run paraphrase --method backtranslation
python -m part3.run paraphrase-quality
