"""
Command line for the Project 3 stages (used by the Snellius job scripts in jobs/).

    python -m part3.run download                             # every model and resource, once (CPU)
    python -m part3.run data                                 # build/check the splits (CPU)
    python -m part3.run robustness-sets                      # domain-shift, counterfactual, rating and paraphrase sources (CPU)
    python -m part3.run paraphrase --method dipper           # or backtranslation (GPU)
    python -m part3.run paraphrase-quality                   # similarity / lexical change, annotation sheet (GPU)
    python -m part3.run prompt-search --model qwen-0.5b      # staged prompt search on dev (GPU)
    python -m part3.run prompt-search --model llama-3b --transfer-few-from qwen-0.5b   # zero-shot searched, few-shot transferred
    python -m part3.run lora-search --model qwen-0.5b        # staged LoRA search on dev (GPU)
    python -m part3.run lora-curve --model qwen-0.5b
    python -m part3.run cv --system qwen-0.5b-lora --task 3  # one (seed, fold) of 15; omit --task for all
    python -m part3.run robustness --system qwen-0.5b-lora [--task i]   # the 5 fold models of seed 0 (task 0-4)
    python -m part3.run baselines --system p2-pool [--task i]          # likewise
    python -m part3.run test --system <selected system>      # once

Add --limit N to any stage for a smoke test on N dev / validation reviews (write to another PART3_RESULTS!).
"""
import argparse
import os
import sys
import time


def download(log):
    """Fetch every model, tokenizer and resource once, before the GPU jobs (which then read them from HF_HOME)."""
    from huggingface_hub import snapshot_download

    from .baselines import FASTTEXT_URL
    from .config import MODELS, cache_dir
    from .data import nltk_ready
    nltk_ready("punkt_tab", "stopwords", "opinion_lexicon")
    weights = ["*.json", "*.safetensors", "*.model", "*.txt", "tokenizer*", "*.spm", "*.bin"]
    repos = [(spec["hf_id"], ["*.json", "*.safetensors", "tokenizer*"]) for spec in MODELS.values()]
    repos += [("sentence-transformers/all-MiniLM-L6-v2", ["*.json", "*.safetensors", "*.txt", "tokenizer*"]),
              ("Helsinki-NLP/opus-mt-en-de", weights), ("Helsinki-NLP/opus-mt-de-en", weights),
              ("google/t5-v1_1-xxl", ["*.json", "*.model"]),  # DIPPER's tokenizer only
              ("kalpeshk2011/dipper-paraphraser-xxl", ["*.json", "*.bin", "*.safetensors", "*.model"])]
    for repo, patterns in repos:
        try:
            snapshot_download(repo, allow_patterns=patterns)
            log(f"downloaded {repo}")
        except Exception as error:  # Llama is gated: accept its licence on Hugging Face and run `hf auth login`
            log(f"COULD NOT DOWNLOAD {repo}: {type(error).__name__}: {error}")
    target = cache_dir("downloads") / "wiki-news-300d-1M.vec.zip"
    if not target.exists():
        import urllib.request
        urllib.request.urlretrieve(FASTTEXT_URL, target.with_suffix(".part"))
        target.with_suffix(".part").rename(target)
    log("downloaded fastText wiki-news-300d-1M (Project 2's embeddings, for the refitted baselines)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage")
    parser.add_argument("--model")
    parser.add_argument("--system")
    parser.add_argument("--task", type=int, help="index of one (seed, fold) in 0..14")
    parser.add_argument("--method", choices=("dipper", "backtranslation"))
    parser.add_argument("--transfer-from", help="lora-search: use this model's LoRA configuration")
    parser.add_argument("--transfer-few-from", help="prompt-search: use this model's few-shot settings")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    if args.limit and "PART3_RESULTS" not in os.environ:
        sys.exit("--limit is for smoke tests: set PART3_RESULTS to a scratch folder so real results stay clean")
    if args.task is None and os.environ.get("SLURM_ARRAY_TASK_ID") and args.stage in ("cv", "robustness", "baselines"):
        args.task = int(os.environ["SLURM_ARRAY_TASK_ID"])

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    from . import experiments as E
    from . import robustness as R
    from .config import results_dir
    from .data import check_against_project1, load_imdb

    start = time.time()
    if args.stage == "download":
        download(log)
    elif args.stage == "data":
        data = load_imdb()
        check_against_project1(data)
        log(f"splits identical to Project 1: pool {len(data.pool.labels)}, dev {len(data.dev.labels)}, test {len(data.test.labels)}")
    elif args.stage == "robustness-sets":
        sets = R.build_sets(load_imdb())
        for name, frame in sets.items():
            log(f"{name}: {len(frame)} texts, {frame['label'].mean():.3f} positive")
    elif args.stage == "paraphrase":
        R.paraphrase_set(args.method, log=log)
    elif args.stage == "paraphrase-quality":
        quality = R.paraphrase_quality()
        quality.to_csv(results_dir() / "paraphrase_quality.csv", index=False)
        sheet = results_dir() / "paraphrase_annotation.csv"
        if not sheet.exists():
            R.annotation_sheet().to_csv(sheet, index=False)
        log(quality.groupby("method")[["cosine", "lexical_change", "length_ratio"]].describe().round(3).to_string())
    elif args.stage == "prompt-search":
        E.prompt_search(args.model, args.limit, log, transfer_few_from=args.transfer_few_from)
    elif args.stage == "lora-search":
        E.lora_search(args.model, args.limit, args.transfer_from, log)
    elif args.stage == "lora-curve":
        E.lora_curve(args.model, limit=args.limit, log=log)
    elif args.stage == "cv":
        E.run_cv(args.system, args.task, args.limit, log)
    elif args.stage == "robustness":
        E.run_robustness(args.system, args.task, args.limit, log)
    elif args.stage == "baselines":
        E.run_baselines(args.system, args.task, args.limit, log)
    elif args.stage == "test":
        E.run_test(args.system, args.limit, log)
    else:
        parser.error(f"unknown stage {args.stage}")
    log(f"{args.stage} done in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
