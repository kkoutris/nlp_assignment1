#!/bin/bash
#SBATCH --job-name=11_qwen
#SBATCH --partition=gpu_a100
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --output=logs/%x-%j.out
# Qwen2.5-0.5B, after 10_qwen_prompts and 01_paraphrase. ~5-6 h:
# LoRA search (options on a quarter of the pool, the final configuration on all of it with 3 seeds),
# 5 folds x 3 seeds for zero-shot, few-shot and LoRA, robustness with the 5 fold models of seed 0, learning curve.
source jobs/env.sh
set -e
python -m part3.run lora-search --model qwen-0.5b
python -m part3.run cv --system qwen-0.5b-zero
python -m part3.run cv --system qwen-0.5b-few
python -m part3.run cv --system qwen-0.5b-lora
python -m part3.run robustness --system qwen-0.5b-zero
python -m part3.run robustness --system qwen-0.5b-few
python -m part3.run robustness --system qwen-0.5b-lora
python -m part3.run lora-curve --model qwen-0.5b
