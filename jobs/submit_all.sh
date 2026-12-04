#!/bin/bash
# Submits every Project 3 job, chained with dependencies, except the test evaluation (that waits for model selection
# in the notebook). Run it once, from the repository root on a Snellius login node:   bash jobs/submit_all.sh
#
#   00_data ──┬── 01_paraphrase ───────────────┬── 20_baselines
#             │                                ├── 11_qwen   (also after 10_qwen_prompts)
#             └── 10_qwen_prompts ─────────────┴── 12_llama  (also after 01_paraphrase)
#
# About 10-12 A100 hours in all; the chain takes roughly 7-9 hours plus queueing. Every stage skips work that is
# already saved, so a failed job can simply be resubmitted on its own (README.md, 'Project 3 on Snellius').
set -eo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

LLAMA="${LLAMA:-1}"                 # 0: no Llama-3.2-3B at all (Qwen only)
LLAMA_FEW_CV="${LLAMA_FEW_CV:-0}"   # 1: also cross-validate Llama few-shot and test its robustness (about 3 more hours)
SKIP_DATA="${SKIP_DATA:-0}"         # 1: the three commands of jobs/00_data.sh were already run (e.g. on the login node)

sub() { sbatch --parsable "$@"; }
# --dependency=afterok:<ids> for the non-empty job ids given (nothing if there are none)
after() { local ids=() i; for i in "$@"; do [ -n "$i" ] && ids+=("$i"); done; [ ${#ids[@]} -gt 0 ] && (IFS=:; echo "--dependency=afterok:${ids[*]}"); return 0; }

# Pre-flight: the environment exists, and (if Llama is used) this account can download it.
module load 2024 2>/dev/null && module load Python/3.12.3-GCCcore-13.3.0 2>/dev/null || true
source .venv/bin/activate || { echo "No .venv here: follow README.md, 'Project 3 on Snellius'."; exit 1; }
python -c "import part3, transformers, peft" || { echo "Packages missing: pip install -r requirements.txt"; exit 1; }
if [ "$LLAMA" = "1" ]; then
  python -c "from huggingface_hub import auth_check; auth_check('meta-llama/Llama-3.2-3B-Instruct')" 2>/dev/null || {
    echo "This account cannot download meta-llama/Llama-3.2-3B-Instruct yet: see README.md, 'Project 3 on Snellius' (licence and"
    echo "hf auth login). Or submit without Llama: LLAMA=0 bash jobs/submit_all.sh"
    exit 1
  }
fi

if [ "$SKIP_DATA" = "1" ]; then
  DATA=""; echo "00 data and downloads         skipped (SKIP_DATA=1)"
else
  DATA=$(sub jobs/00_data.sh);                                     echo "00 data and downloads         $DATA"
fi
PARA=$(sub $(after $DATA) jobs/01_paraphrase.sh);                   echo "01 paraphrases                $PARA"
QP=$(sub $(after $DATA) jobs/10_qwen_prompts.sh);                   echo "10 Qwen prompt search         $QP"
QWEN=$(sub $(after $QP $PARA) jobs/11_qwen.sh);                     echo "11 Qwen LoRA, CV, robustness  $QWEN"
if [ "$LLAMA" = "1" ]; then
  LL=$(sub --export=ALL,LLAMA_FEW_CV=$LLAMA_FEW_CV $(after $QP $PARA) jobs/12_llama.sh);  echo "12 Llama                      $LL"
fi
BASE=$(sub $(after $PARA) jobs/20_baselines.sh);                    echo "20 Projects 1-2 refits        $BASE"
echo
echo "All submitted. Watch with:  squeue -u \$USER     Logs: logs/"
echo "When nothing is left in the queue, copy results_part3/ to your laptop and run the notebook (README.md, 'Project 3 on Snellius')."
