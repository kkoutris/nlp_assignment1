#!/bin/bash
#SBATCH --job-name=10_qwen_prompts
#SBATCH --partition=gpu_a100
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --output=logs/%x-%j.out
# Qwen2.5-0.5B: staged zero- and few-shot prompt search on dev, and decoding by generation. ~40 min.
source jobs/env.sh
set -e
python -m part3.run prompt-search --model qwen-0.5b
