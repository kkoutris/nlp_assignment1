"""Paths, protocol constants and the model registry shared by every Project 3 stage."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# PART3_RESULTS lets a smoke test write somewhere else than the real results.
RESULTS = Path(os.environ.get("PART3_RESULTS", ROOT / "results_part3"))
CACHE = Path(os.environ.get("PART3_CACHE", ROOT / "cache.nosync"))  # downloads, data, adapters: large, out of git
P1_RESULTS = ROOT / "results"
P2_RESULTS = ROOT / "results_part2"

# The protocol of Projects 1 and 2
SEEDS = [0, 3, 5]
NUM_FOLDS = 5
DEV_SIZE = 2500
ROPE = 0.005

# Compute budget (about 12 A100 hours for everything):
LORA_SEARCH_FRACTION = 0.25  # LoRA search options train on one fixed random quarter of the pool; the final configuration on all of it
ROBUSTNESS_SEEDS = (0,)  # robustness sets are scored by the 5 fold models of seed 0 (cross-validation keeps all 3 seeds)

# Instruction-tuned LLMs. micro_batch: reviews per forward/backward pass in LoRA training (A100 40 GB);
# score_tokens: padded tokens per batch when scoring.
MODELS = {
    "qwen-0.5b": dict(hf_id="Qwen/Qwen2.5-0.5B-Instruct", label="Qwen2.5-0.5B-Instruct", micro_batch=8,
                      score_tokens=32768, checkpointing=False),
    "llama-3b": dict(hf_id="meta-llama/Llama-3.2-3B-Instruct", label="Llama-3.2-3B-Instruct", micro_batch=4,
                     score_tokens=16384, checkpointing=True),
}
# Smoke tests only: PART3_FAKE_LLAMA=1 runs the "llama-3b" pipeline with Qwen's weights (no licence needed), to test
# the code path of jobs/12_llama.sh on a laptop. Never set it for real runs.
if os.environ.get("PART3_FAKE_LLAMA"):
    MODELS["llama-3b"].update(hf_id=MODELS["qwen-0.5b"]["hf_id"], micro_batch=MODELS["qwen-0.5b"]["micro_batch"],
                              score_tokens=MODELS["qwen-0.5b"]["score_tokens"], checkpointing=False)
# Smaller GPUs (e.g. a laptop's 8 GB): PART3_SMALL_GPU=1 halves the batches and turns on gradient checkpointing.
# Micro-batching changes memory and speed (and floating-point rounding), not the method: gradients are accumulated
# over the same batches of 16 reviews.
if os.environ.get("PART3_SMALL_GPU"):
    for spec in MODELS.values():
        spec.update(micro_batch=max(1, spec["micro_batch"] // 4), score_tokens=spec["score_tokens"] // 4, checkpointing=True)


def results_dir(*parts):
    path = RESULTS.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def cache_dir(*parts):
    path = CACHE.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path
