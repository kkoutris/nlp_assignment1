# IMDb sentiment classification

Binary sentiment classification on [`mteb/imdb`](https://huggingface.co/datasets/mteb/imdb) for the NLP1 projects,
evaluated with cross-validation and a Bayesian analysis against a region of practical equivalence (ROPE).

| Notebook | Project |
|---|---|
| **`imdb_sentiment.ipynb`** | Project 1: sparse text representations (token indicator, bag-of-words, TF-IDF) with log-linear and MLP classifiers |
| **`imdb_sentiment_part2.ipynb`** | Project 2: pretrained word embeddings, embed-and-pool and recurrent encoders, on the same data, folds and protocol |
| **`imdb_sentiment_part3.ipynb`** | Project 3: instruction-tuned LLMs (zero-shot, few-shot, LoRA), compared with Projects 1 and 2 and stress-tested for robustness |

The first two notebooks hold their whole pipeline inline: data, tokeniser, models, tuning, cross-validation, Bayesian
comparison, test evaluation and error analysis. Project 3 needs GPUs for hours, so its pipeline is a package
(`part3/`) run as Snellius jobs (`jobs/`), and its notebook reads the saved results.

## Running

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab imdb_sentiment.ipynb          # or imdb_sentiment_part2.ipynb or imdb_sentiment_part3.ipynb
```

Slow stages save to `results/` (Project 1) or `results_part2/` (Project 2) and skip work already done, so a run from
the saved results takes a few minutes plus the dataset download. To redo everything, set `RECOMPUTE = True` in the
setup cell. That writes to `results_recomputed/` or `results_part2_recomputed/`. Project 1 takes about 1.5 hours on a
laptop CPU. Project 2 ran in under an hour on one A100 GPU and takes several hours on a laptop.

Project 2 needs Project 1's `results/` (same folds, comparisons, error analysis). On its first run it downloads the
GloVe and fastText tables (2.7 GB). It keeps only the rows for IMDb words in `cache.nosync/`, which is not in git.

Project 3's notebook runs on a laptop from the saved `results_part3/`. To recompute it, run the jobs on Snellius
(next section). It needs Projects 1 and 2's `results/` and `results_part2/` (folds, scores, predictions). Any stage can
be smoke-tested on a few reviews with `PART3_RESULTS=/tmp/smoke python -m part3.run <stage> --limit 8 ...`.

### Project 3 on Snellius

Six chained SLURM jobs in `jobs/` (about 10–12 A100 hours). Llama-3.2-3B-Instruct is gated: first request access on
its Hugging Face page and create a Read token.

```bash
# On a Snellius login node, once
git clone https://github.com/kkoutris/nlp_assignment1.git && cd nlp_assignment1
module load 2024 Python/3.12.3-GCCcore-13.3.0
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
hf auth login
bash jobs/submit_all.sh           # LLAMA=0 for Qwen only

# On the laptop, when the queue is empty
scp -r <user>@snellius.surf.nl:nlp_assignment1/results_part3 .
scp -r <user>@snellius.surf.nl:nlp_assignment1/cache.nosync/robustness cache.nosync/
```

Stages skip work already saved, so a failed job can be resubmitted with `sbatch jobs/<job>.sh`. The notebook's
section 5 names the selected system; `sbatch jobs/40_test.sh <system>` then evaluates it on the test set, once.

## Layout

| Path | Contents |
|---|---|
| `imdb_sentiment.ipynb` | The full pipeline, with all project code inline |
| `nlp1_tutorial/` | Tutorial modules used by the notebook, copied unchanged (see Credits) |
| `results/vocab_sweep.csv`, `results/tokenizers/` | Tokeniser candidates and their dev scores |
| `results/tuning.csv`, `results/cv_scores.csv` | Dev tuning and 5-fold × 3-seed CV scores for the nine systems (three architectures × three representations) |
| `results/cv_predictions/` | Validation predictions for every fold, for error analysis |
| `results/test_results.json`, `results/test_predictions.npz` | The single test evaluation |
| `results/figures/` | Figures written by the notebook |
| `results/logs/` | Logs from the original runs |
| `nlp2_tutorial/` | Tutorial 2 modules used by the Part 2 notebook (`clslib.py`, `analysis.py`, ...), and the assignment |
| `nlp3_tutorial/` | Tutorial 3 (LLM prompting, LoRA, paraphrases on Snellius) and the Project 3 assignment, unchanged |
| `results_part2/dev_runs.csv`, `results_part2/dev_histories.jsonl` | Every dev-set run of the Part 2 search, with per-epoch losses |
| `results_part2/cv_scores.csv`, `results_part2/cv_predictions/` | CV scores and validation predictions of the two Part 2 finalists |
| `results_part2/test_results.json`, `results_part2/test_predictions.npz` | The single Part 2 test evaluation |
| `results_part2/coverage.csv`, `bda_posterior.npz`, `reproducibility.json`, `figures/` | Embedding coverage, error-analysis posterior, refit check, figures |
| `part3/` | Project 3 code: data (`data.py`), prompts (`prompts.py`), LLM label scoring and generation (`llm.py`), LoRA (`lora.py`), robustness sets and paraphrasers (`robustness.py`), Projects 1 and 2 refits (`baselines.py`), the stages (`experiments.py`, `run.py`) and the notebook's statistics (`analysis.py`) |
| `jobs/` | Snellius job scripts (`submit_all.sh` chains them; see *Project 3 on Snellius*) |
| `results_part3/dev_prompt/`, `dev_lora/` | Every dev run of the prompt and LoRA searches (`stages.json` lists each stage's options), and `chosen/` the configurations |
| `results_part3/cv_runs/`, `cv_predictions/` | CV scores and validation predictions of the LLM systems, on Projects 1 and 2's folds |
| `results_part3/robustness/`, `baseline_runs/`, `baseline_oof/` | Every fold model's probabilities on the robustness sets; refit checks of Projects 1 and 2 |
| `results_part3/test_results.json`, `test_predictions.npz` | The single Project 3 test evaluation |

## Results, Project 1

Mean CV accuracy over 15 folds:

| | Token indicator | Bag-of-words | TF-IDF |
|---|---|---|---|
| Log-linear | 0.8714 | 0.8723 | 0.8813 |
| MLP, 1 hidden layer | 0.8846 | **0.8885** | 0.8913 |
| MLP, 2 hidden layers | 0.8839 | 0.8874 | 0.8911 |

- **Selected system:** at ROPE 0.005, the one-hidden-layer MLP with bag-of-words. The selected representation changes
  with the ROPE: TF-IDF at 0.0025, token indicator at 0.01.
- **Architectures:** the MLP beats log-linear on every representation (by 0.010 to 0.016); a second hidden layer
  ties with one.
- **Test:** single models average 0.8803, and a majority vote of the 15 fold models reaches 0.8853.

## Results, Project 2

Mean CV accuracy over the same 15 folds:

| System | CV accuracy |
|---|---|
| Embed-and-pool: fastText, mean pooling, fine-tuned embeddings | **0.8961** |
| GRU, max readout, frozen fastText, first 400 tokens | 0.8936 |
| Project 1 best: MLP on TF-IDF | 0.8913 |
| Project 1 selected: MLP on bag-of-words | 0.8885 |

- **Embedding:** fastText wiki-news 300d beat GloVe 2024 300d and 50d on the task (0.842 against 0.818 and 0.73
  frozen), despite lacking `n't` and ratings such as `7/10`.
- **Embed-and-pool:** training the embeddings gains 4.3 points; random embeddings trained from scratch do almost as
  well. Max pooling is poor.
- **Recurrent:** max readout matters most. Fine-tuning, bidirectionality and longer inputs don't help. Pretrained
  embeddings add 5 points with 1,120 training reviews but nothing with all 22,402.
- **Selected system:** embed-and-pool. It ties with the GRU (P(tie) 0.63), beats Project 1's selected system
  (P = 0.81) and ties with its best (+0.47 points).
- **Test:** a majority vote of the 15 fold models reaches 0.8915, against 0.8853 for Project 1 (exact McNemar
  p = 0.0003). Single models average 0.8829.
- **Errors:** most come from reviews whose opinion words point the other way. Word order helps with negation; the GRU
  is hurt by contrast words and truncation.

## Results, Project 3

Mean CV accuracy over the same 15 folds:

| System | CV accuracy |
|---|---|
| Qwen2.5-0.5B-Instruct, LoRA (rank 8, attention, 512 tokens) | **0.9509** |
| Llama-3.2-3B-Instruct, zero-shot | 0.9345 |
| Qwen2.5-0.5B-Instruct, few-shot (2 demonstrations) | 0.9226 |
| Qwen2.5-0.5B-Instruct, zero-shot | 0.9202 |
| Project 2 selected: embed-and-pool | 0.8961 |
| Project 1 selected: MLP on bag-of-words | 0.8885 |

- **Prompting:** classification as label scoring (the probability of the two label words). The instruction barely
  matters; the label words do (*yes/no* sends Llama to chance). Two demonstrations add half a point for Qwen (a tie in
  CV) and 1.4 for Llama on dev. Greedy generation matches label scoring; sampling only hurts.
- **LoRA:** 1.08M trainable parameters (0.22%), 7.5 minutes and 7 GB per model. Most settings are within the seed
  spread. With 1,120 labelled reviews it already beats Projects 1 and 2 trained on 22,402.
- **Selected system:** Qwen LoRA at every ROPE. It beats every other system with P = 1.00, +5.5 points over Project 2.
- **Test:** a majority vote of the 15 fold models reaches 0.9555 (single models 0.9541), against 0.8915 for Project 2
  (exact McNemar p ≈ 6e-228).
- **Robustness:** out of domain Projects 1 and 2 lose 4–16 points, the LLMs 5–7 on Rotten Tomatoes and none on Yelp
  and Amazon. On counterfactually edited reviews, Projects 1 and 2 fall to 0.61, the LLMs keep 0.92–0.97.
  Paraphrases change 5.5–8% of Projects 1 and 2's labels and under 2% of LoRA's. Removing stated ratings costs LoRA
  3.3 points: it relies on them most.
- **Selective prediction:** abstaining on low-confidence answers, LoRA answers 77% of Rotten Tomatoes snippets at 95%
  accuracy, against 3–27% for Projects 1 and 2.

## Credits

`nlp1_tutorial/` contains `analysis.py`, `clslib.py`, `experiment.py`, `loglin.py` and `smlp.py`, copied without
changes from the NLP1 2026 tutorial repository (`part1/`). They are under the Apache License 2.0 (`nlp1_tutorial/LICENSE`).
`nlp2_tutorial/` holds the tutorial's `part2/` modules (`analysis.py`, `clslib.py`, `experiment.py`, `utils.py`), also unchanged,
and `nlp3_tutorial/` the tutorial's `part3/` material.
Embeddings: GloVe 2024 Wikipedia + Gigaword (Stanford NLP) and fastText `wiki-news-300d-1M` (Mikolov et al., 2018).
Opinion lexicon: Hu and Liu (2004), through NLTK.
Data: Maas et al. (2011), *Learning Word Vectors for Sentiment Analysis*, through the `mteb/imdb` copy on Hugging Face.
Project 3: Qwen2.5-0.5B-Instruct (Qwen team, 2024) and Llama-3.2-3B-Instruct (Meta, 2024); LoRA (Hu et al., 2022) with
PEFT; DIPPER (Krishna et al., 2023) and OPUS-MT (Tiedemann and Thottingal, 2020) for paraphrases; all-MiniLM-L6-v2
(Reimers and Gurevych, 2019) for paraphrase similarity; Rotten Tomatoes (Pang and Lee, 2005), Yelp and Amazon polarity
(Zhang et al., 2015) and counterfactually-augmented IMDb (Kaushik et al., 2020) for robustness.
