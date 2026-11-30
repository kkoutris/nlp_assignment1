#!/bin/bash
#SBATCH --job-name=05_check
#SBATCH --partition=gpu_a100
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --output=logs/%x-%j.out
# A quick check of the whole GPU pipeline on a few reviews, in a scratch folder (nothing touches the real results).
# usage: sbatch jobs/05_check.sh      then: tail logs/05_check-<jobid>.out   (should end with CHECK PASSED)
source jobs/env.sh
export PART3_RESULTS="$PROJECT_DIR/cache.nosync/check/results_part3" PART3_CACHE="$PROJECT_DIR/cache.nosync/check/cache"
rm -rf "$PROJECT_DIR/cache.nosync/check"
set -e
python -m part3.run data
python -m part3.run prompt-search --model qwen-0.5b --limit 16
python -m part3.run lora-search --model qwen-0.5b --limit 16
python -m part3.run cv --system qwen-0.5b-lora --limit 16 --task 0
python -m part3.run cv --system qwen-0.5b-zero --limit 16
if python -c "from huggingface_hub import auth_check; auth_check('meta-llama/Llama-3.2-3B-Instruct')" 2>/dev/null; then
  python - <<'EOF'
from part3.data import load_imdb
from part3.experiments import PromptRunner
from part3.llm import LLM
from part3 import prompts as P
data = load_imdb()
runner = PromptRunner(LLM("llama-3b"), data)
out = runner.score(dict(P.BASE_SPEC), data.dev.texts[:64], data.dev.keys[:64])
acc = ((out["p_positive"] > 0.5) == data.dev.labels[:64]).mean()
print(f"llama-3b zero-shot on 64 dev reviews: accuracy {acc:.3f}, label mass {out['label_mass'].mean():.3f}, {out['seconds']:.1f}s")
EOF
else
  echo "Llama not accessible to this account yet (licence or hf auth login): its jobs would fail"
fi
echo CHECK PASSED
