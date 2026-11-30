#!/bin/bash
#SBATCH --job-name=40_test
#SBATCH --partition=gpu_a100
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --output=logs/%x-%j.out
# ONCE, for the system the notebook selects (section 5). usage: sbatch jobs/40_test.sh <system>
source jobs/env.sh
set -e
python -m part3.run test --system "$1"
