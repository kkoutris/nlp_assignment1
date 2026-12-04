# Sourced by every job script. Submit jobs from the repository root (see README.md, 'Project 3 on Snellius').

# The same Python module the virtual environment was built with (see README.md, 'Project 3 on Snellius').
module load 2024 2>/dev/null && module load Python/3.12.3-GCCcore-13.3.0 2>/dev/null

export PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_DIR" || exit 1
source "$PROJECT_DIR/.venv/bin/activate" || { echo "no .venv in $PROJECT_DIR (README.md, 'Project 3 on Snellius')"; exit 1; }

# Fail fast, before any GPU time is spent, if the code or the environment is incomplete.
for folder in part3 nlp1_tutorial nlp2_tutorial results results_part2; do
  [ -d "$folder" ] || { echo "ERROR: $folder/ is missing here: commit it on your laptop, push, and git pull (README.md, 'Project 3 on Snellius')"; exit 1; }
done
python -c "import transformers, peft, accelerate, sentencepiece, datasets, torch" 2>/dev/null || {
  echo "ERROR: .venv lacks Project 3's packages. On the login node: git pull; source .venv/bin/activate; pip install -r requirements.txt"
  exit 1
}

# Hugging Face models and datasets (about 60 GB, mostly DIPPER). The default is your home directory; set HF_HOME
# before submitting to put them elsewhere (e.g. a project space), and use the same HF_HOME for `hf auth login`.
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export PART3_CACHE="${PART3_CACHE:-$PROJECT_DIR/cache.nosync}"   # adapters, robustness sets, token caches
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

echo "job ${SLURM_JOB_ID:-local} (array task ${SLURM_ARRAY_TASK_ID:-none}) on $(hostname), $(date '+%H:%M:%S %d/%m/%y')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
