#!/bin/bash
#SBATCH --job-name=12_llama
#SBATCH --partition=gpu_a100
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --output=logs/%x-%j.out
# Llama-3.2-3B, after 10_qwen_prompts and 01_paraphrase. ~1.5 h: zero-shot prompt search on dev, Qwen's few-shot
# settings with 3 seeds on dev, zero-shot cross-validation and robustness.
# LLAMA_FEW_CV=1 sbatch ... also cross-validates few-shot and tests its robustness (adds about 3 h).
source jobs/env.sh
set -e
python -m part3.run prompt-search --model llama-3b --transfer-few-from qwen-0.5b
python -m part3.run cv --system llama-3b-zero
python -m part3.run robustness --system llama-3b-zero
if [ "${LLAMA_FEW_CV:-0}" = "1" ]; then
  python -m part3.run cv --system llama-3b-few
  python -m part3.run robustness --system llama-3b-few
fi
