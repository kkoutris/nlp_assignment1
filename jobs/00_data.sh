#!/bin/bash
#SBATCH --job-name=00_data
#SBATCH --partition=genoa
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x-%j.out
# Downloads every model (about 60 GB into HF_HOME, mostly DIPPER), checks that the splits are Project 1's,
# and builds the robustness sets. CPU only.
source jobs/env.sh
set -e
python -m part3.run download
python -m part3.run data
python -m part3.run robustness-sets
