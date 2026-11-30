"""
The slow stages of Project 3. Each writes one file per run under results_part3/ (or adapters under cache.nosync/)
and skips runs whose file exists, so jobs can be resubmitted, split into array tasks, or run in parallel.

Stages (see run.py and jobs/):
  prompt_search   staged search on dev: instruction, label words, review length, decision rule; few-shot k,
                  selection, order, format; decoding by generation (greedy, sampling, self-consistency)
  lora_search     staged search on dev (on a quarter of the pool): rank, target modules, learning rate, review
                  length; the final configuration on the whole pool with 3 seeds
  lora_curve      learning curve on Project 2's random subsets of the pool
  cv              5 folds x 3 seeds, as in Projects 1 and 2 (zero-shot, few-shot, LoRA)
  robustness      the 5 fold models of seed 0 on every robustness set (and, for LLMs, on paraphrased instructions)
  baselines       Projects 1 and 2's systems refitted for the 5 folds of seed 0, checked against their saved
                  predictions, then scored on the robustness sets
  test            the selected system on the test set, once
"""
import hashlib
import json
import time

import numpy as np
import pandas as pd

from . import prompts as P
from . import robustness as R
from .config import CACHE, MODELS, ROBUSTNESS_SEEDS, ROPE, SEEDS, cache_dir, results_dir
from .data import all_folds, load_imdb

KINDS = ("zero", "few", "lora")


# ===================================================================================================== bookkeeping
def run_key(obj):
    return hashlib.md5(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    tmp.replace(path)


def load_json(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def chosen_path(model):
    return results_dir("chosen") / f"{model}.json"


def load_chosen(model):
    return load_json(chosen_path(model), {})


def update_chosen(model, **entries):
    save_json(chosen_path(model), {**load_chosen(model), **entries})


def choose(summary, order=None, tolerance=ROPE, column="accuracy"):
    """The first variant in `order` (simplest or cheapest first) within `tolerance` of the best mean (Project 2's rule)."""
    best = summary[column].max()
    return next(v for v in (order or list(summary.index)) if summary.loc[v, column] >= best - tolerance)


def parse_system(system):
    model, kind = system.rsplit("-", 1)
    assert model in MODELS and kind in KINDS, f"unknown system {system}"
    return model, kind


def gpu_name():
    import torch
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def _free_gpu():
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Limits:
    """Small subsets for smoke tests: dev reviews, training reviews and validation reviews per fold."""

    def __init__(self, n=None):
        self.n = n

    def dev(self, data):
        if not self.n:
            return np.arange(len(data.dev.labels))
        return np.sort(np.concatenate([np.where(data.dev.labels == c)[0][:self.n // 2] for c in (0, 1)]))

    def ids(self, ids, factor=1):
        return ids if not self.n else ids[:self.n * factor]


# ===================================================================================================== prompting
class PromptRunner:
    """Builds prompts (with demonstrations) and scores them with one LLM."""

    def __init__(self, llm, data):
        self.llm, self.data = llm, data
        self._pool_lengths = None
        self._demo_text = {}

    def pool_lengths(self):
        if self._pool_lengths is None:
            self._pool_lengths = self.llm.lengths(self.data.pool.texts)
        return self._pool_lengths

    def demo(self, i, max_tokens):
        if (i, max_tokens) not in self._demo_text:
            self._demo_text[(i, max_tokens)] = self.llm.truncate(self.data.pool.texts[i], max_tokens)
        return self._demo_text[(i, max_tokens)], int(self.data.pool.labels[i])

    def demonstrations(self, spec, n_queries, query_keys, candidates, seed):
        """Ordered demonstration ids per query (None for zero-shot)."""
        if spec["k"] == 0:
            return None
        rng = np.random.default_rng(seed)
        selector = P.DemoSelector(self.data.pool.keys, self.data.pool.labels,
                                  self.pool_lengths() if spec["selection"] == "short" else np.zeros(len(self.data.pool.keys)),
                                  candidates)
        if spec["selection"] in ("random", "short"):
            neg, pos = selector.fixed(spec["k"], spec["selection"], rng)
            ordered = P.order_demos(neg, pos, spec["order"], rng)
            return [ordered] * n_queries
        return [P.order_demos(neg, pos, spec["order"], rng) for neg, pos in selector.similar(spec["k"], query_keys)]

    def prompts(self, spec, texts, keys, candidates=None, seed=0, instruction_text=None):
        demos = self.demonstrations(spec, len(texts), keys, candidates, seed)
        out = []
        for i, text in enumerate(texts):
            shown = [] if demos is None else [self.demo(j, spec["demo_max_tokens"]) for j, _ in demos[i]]
            messages = P.build_messages(spec, self.llm.truncate(text, spec["max_review_tokens"]), shown, instruction_text)
            out.append(self.llm.prompt_ids(messages))
        return out

    def score(self, spec, texts, keys, candidates=None, seed=0, instruction_text=None, progress=None):
        from .llm import p_positive
        start = time.time()
        prompts = self.prompts(spec, texts, keys, candidates, seed, instruction_text)
        class_ids = self.llm.label_token_ids(P.label_words(spec))
        out = self.llm.score(prompts, class_ids, progress=progress)
        label_ids = {i for ids in class_ids for i in ids}
        return {"p_positive": p_positive(out["logp"]), "label_mass": out["label_mass"],
                "top_is_label": np.isin(out["top_token"], list(label_ids)),
                "prompt_tokens": float(np.mean([len(p) for p in prompts])), "seconds": time.time() - start}

    def generate(self, spec, texts, keys, candidates=None, seed=0, do_sample=False, temperature=1.0, n=1):
        from .llm import parse_answer
        start = time.time()
        prompts = self.prompts(spec, texts, keys, candidates, seed)
        words = P.label_words(spec)
        answers = self.llm.generate(prompts, max_new_tokens=6, do_sample=do_sample, temperature=temperature, num_return_sequences=n, seed=seed)
        parsed = np.array([[parse_answer(a, words) for a in row] for row in answers])
        if n == 1:
            prediction = parsed[:, 0]
        else:  # self-consistency: majority of the valid answers
            pos, neg = (parsed == 1).sum(1), (parsed == 0).sum(1)
            prediction = np.where(pos + neg == 0, -1, (pos > neg).astype(int))
        return {"prediction": prediction, "answers": [row[0] for row in answers], "seconds": time.time() - start,
                "prompt_tokens": float(np.mean([len(p) for p in prompts]))}


def log_loss(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_threshold(p, y):
    """Decision threshold on p(positive) that maximises accuracy (between two neighbouring scores)."""
    order = np.argsort(p)
    ps, ys = p[order], y[order]
    # predicting positive for everything above position i: correct = negatives below + positives at/above
    correct = np.concatenate([[0], np.cumsum(ys == 0)]) + np.concatenate([np.cumsum((ys == 1)[::-1])[::-1], [0]])
    i = int(np.argmax(correct))
    if i == 0:
        return float(ps[0] - 1e-6)
    if i == len(ps):
        return float(ps[-1] + 1e-6)
    return float((ps[i - 1] + ps[i]) / 2)


def cross_fitted_threshold_accuracy(p, y, seed=0):
    """Accuracy of a threshold fitted on one half of dev and applied to the other half, both ways."""
    rng = np.random.default_rng(seed)
    halves = np.array_split(rng.permutation(len(y)), 2)
    correct = 0
    for a, b in [(halves[0], halves[1]), (halves[1], halves[0])]:
        t = fit_threshold(p[a], y[a])
        correct += ((p[b] > t) == y[b]).sum()
    return correct / len(y)


class DevRecorder:
    """Saves one JSON record (plus arrays) per dev run and summarises a stage's variants."""

    def __init__(self, folder):
        self.folder = folder

    def path(self, key):
        return self.folder / f"{key}.json"

    def get(self, key):
        return load_json(self.path(key))

    def save(self, key, record, arrays=None):
        if arrays is not None:
            np.savez_compressed(self.folder / f"{key}.npz", **arrays)
        save_json(self.path(key), record)

    def arrays(self, key):
        return np.load(self.folder / f"{key}.npz")

    def register(self, stage, variant, seed, key):
        register(self.folder, stage, variant, seed, key)


def register(folder, stage, variant, seed, key):
    """Records that run `key` is option `variant` (with `seed`) of `stage`. A run can belong to several stages
    (e.g. the chosen instruction is also the first option of the label-word stage); its record is saved once."""
    path = folder / "stages.json"
    entries = load_json(path, [])
    entry = {"stage": stage, "variant": variant, "seed": seed, "key": key}
    if entry not in entries:
        save_json(path, entries + [entry])


def prompt_search(model, limit=None, log=print, transfer_few_from=None):
    """
    Staged search of the prompt on dev (Project 2's rule: within the ROPE of the best, take the simplest).
    transfer_few_from: instead of searching the few-shot settings (k, selection, order, format) and decoding, take the
    few-shot settings another model chose (used for the larger model, to save compute); zero-shot is always searched.
    """
    from .llm import LLM
    data, lim = load_imdb(), Limits(limit)
    dev_ids = lim.dev(data)
    texts, keys, y = [data.dev.texts[i] for i in dev_ids], [data.dev.keys[i] for i in dev_ids], data.dev.labels[dev_ids]
    candidates = lim.ids(np.arange(len(data.pool.labels)), factor=20)
    llm = LLM(model)
    runner = PromptRunner(llm, data)
    rec = DevRecorder(results_dir("dev_prompt", model))
    log(f"{model} on {gpu_name()}: {len(dev_ids)} dev reviews, {len(candidates)} demonstration candidates")

    def run(stage, name, spec, seed=0):
        key = run_key({"model": model, "spec": spec, "seed": seed, "limit": limit, "mode": "score"})
        record = rec.get(key)
        if record is None:
            out = runner.score(spec, texts, keys, candidates, seed, progress=f"{stage} {name} seed {seed}")
            p = out["p_positive"]
            record = {"stage": stage, "variant": name, "model": model, "spec": spec, "seed": seed, "limit": limit, "mode": "score",
                      "n": len(y), "accuracy": float(((p > 0.5) == y).mean()), "log_loss": log_loss(p, y),
                      "positive_rate": float((p > 0.5).mean()), "label_mass": float(out["label_mass"].mean()),
                      "top_is_label": float(out["top_is_label"].mean()), "prompt_tokens": out["prompt_tokens"],
                      "seconds": out["seconds"], "gpu": gpu_name()}
            rec.save(key, record, {"p_positive": p, "dev_ids": dev_ids})
            log(f"[{stage}] {name}, seed {seed}: accuracy {record['accuracy']:.4f}, {record['prompt_tokens']:.0f} tokens per prompt, {record['seconds']:.0f}s")
        rec.register(stage, name, seed, key)
        return record

    def stage(name, variants, seeds=(0,), order=None):
        rows = []
        for v, spec in variants.items():
            records = [run(name, v, spec, s) for s in seeds]
            accs = [r["accuracy"] for r in records]
            rows.append({"variant": v, "accuracy": np.mean(accs), "sd": np.std(accs, ddof=1) if len(accs) > 1 else np.nan,
                         "log_loss": np.mean([r["log_loss"] for r in records]), "prompt_tokens": records[0]["prompt_tokens"],
                         "seconds": np.mean([r["seconds"] for r in records])})
        summary = pd.DataFrame(rows).set_index("variant")
        chosen = choose(summary, order)
        log(f"[{name}] chosen: {chosen}\n{summary.round(4).to_string()}")
        return chosen, summary

    spec = dict(P.BASE_SPEC)
    # Zero-shot: instruction, label words, review length
    chosen, _ = stage("zero-instruction", {name: {**spec, "instruction": name} for name in P.INSTRUCTIONS})
    spec["instruction"] = chosen
    chosen, _ = stage("zero-verbalizer", {name: {**spec, "verbalizer": name} for name in P.VERBALIZERS})
    spec["verbalizer"] = chosen
    lengths = {f"{n} tokens": {**spec, "max_review_tokens": n} for n in (256, 512, 1024)}
    chosen, _ = stage("zero-length", lengths)
    spec = lengths[chosen]
    zero = dict(spec)

    # Decision rule (no new forward passes): argmax vs a threshold fitted on dev (cross-fitted to score it honestly)
    base_key = run_key({"model": model, "spec": zero, "seed": 0, "limit": limit, "mode": "score"})
    p = rec.arrays(base_key)["p_positive"]
    threshold_acc = cross_fitted_threshold_accuracy(p, y)
    use_threshold = threshold_acc >= ((p > 0.5) == y).mean() + ROPE
    threshold = fit_threshold(p, y) if use_threshold else 0.5
    save_json(rec.folder / "decision_rule.json", {"argmax_accuracy": float(((p > 0.5) == y).mean()),
                                                  "threshold_accuracy_crossfitted": float(threshold_acc),
                                                  "threshold_full_dev": fit_threshold(p, y), "use_threshold": bool(use_threshold),
                                                  "positive_rate": float((p > 0.5).mean())})
    log(f"[zero-decision] argmax {((p > 0.5) == y).mean():.4f}, dev-fitted threshold {threshold_acc:.4f} (cross-fitted): "
        f"{'threshold' if use_threshold else 'argmax'} kept")
    update_chosen(model, zero={"spec": zero, "threshold": threshold})

    if transfer_few_from:
        other = load_chosen(transfer_few_from).get("few", {}).get("spec")
        assert other, f"run the prompt search for {transfer_few_from} first"
        few = {**zero, **{k: other[k] for k in ("k", "selection", "order", "demo_format", "demo_max_tokens")}}
        stage("few-transfer", {f"{transfer_few_from}'s few-shot settings": few}, seeds=SEEDS)
        update_chosen(model, few={"spec": few, "threshold": 0.5, "transferred_from": transfer_few_from})
        log(f"Chosen for {model}: {json.dumps(load_chosen(model), indent=1)}")
        return

    # Few-shot: number of demonstrations, then selection, order and format, 3 demonstration seeds each
    shots = {f"k={k}": {**zero, "k": k} for k in (2, 4, 8)}
    chosen, k_summary = stage("few-k", shots, seeds=SEEDS)
    few = shots[chosen]
    chosen, _ = stage("few-selection", {s: {**few, "selection": s} for s in ("random", "short", "similar")}, seeds=SEEDS)
    few["selection"] = chosen
    chosen, _ = stage("few-order", {o: {**few, "order": o} for o in ("alternating", "pos-last", "neg-last")}, seeds=SEEDS)
    few["order"] = chosen
    chosen, few_summary = stage("few-format", {f: {**few, "demo_format": f} for f in ("chat", "inline")}, seeds=SEEDS)
    few["demo_format"] = chosen
    update_chosen(model, few={"spec": few, "threshold": 0.5})

    # Decoding by generation, on the chosen zero-shot prompt
    decoding = [("greedy", dict(do_sample=False), (0,), 1), ("sample T=0.7", dict(do_sample=True, temperature=0.7), SEEDS, 1),
                ("sample T=1.0", dict(do_sample=True, temperature=1.0), SEEDS, 1), ("sample T=1.5", dict(do_sample=True, temperature=1.5), SEEDS, 1),
                ("self-consistency, 5 samples at T=0.7", dict(do_sample=True, temperature=0.7), (0,), 5)]
    for name, kwargs, seeds, n in decoding:
        for seed in seeds:
            key = run_key({"model": model, "spec": zero, "seed": seed, "limit": limit, "mode": "generate", "decoding": name})
            rec.register("decoding", name, seed, key)
            if rec.get(key) is not None:
                continue
            out = runner.generate(zero, texts, keys, None, seed, n=n, **kwargs)
            pred = out["prediction"]
            record = {"stage": "decoding", "variant": name, "model": model, "spec": zero, "seed": seed, "limit": limit, "mode": "generate",
                      "n": len(y), "accuracy": float((pred == y).mean()), "invalid_rate": float((pred == -1).mean()),
                      "accuracy_valid": float((pred[pred >= 0] == y[pred >= 0]).mean()) if (pred >= 0).any() else np.nan,
                      "positive_rate": float((pred == 1).mean()), "prompt_tokens": out["prompt_tokens"], "seconds": out["seconds"],
                      "examples": out["answers"][:20], "gpu": gpu_name()}
            rec.save(key, record, {"prediction": pred, "dev_ids": dev_ids})
            log(f"[decoding] {name}, seed {seed}: accuracy {record['accuracy']:.4f}, invalid {record['invalid_rate']:.3f}")
    log(f"Chosen for {model}: {json.dumps(load_chosen(model), indent=1)}")


# ===================================================================================================== LoRA search
def lora_record_dir(model):
    return results_dir("dev_lora", model)


def adapter_dir(*parts):
    return cache_dir("adapters", *parts)


def lora_dev_run(model, stage, name, prompt_spec, lora_spec, seed, fraction=1.0, limit=None, log=print, subset_seed=None):
    """One LoRA fit on the pool (or a random fraction of it), scored on dev. The subset is drawn with subset_seed
    (default: the training seed, as in Project 2's learning curves; the search fixes it so options share one subset)."""
    from .lora import train_lora
    folder = lora_record_dir(model)
    subset_seed = seed if subset_seed is None else subset_seed
    key = run_key({"model": model, "prompt": prompt_spec, "lora": lora_spec, "seed": seed, "fraction": fraction, "limit": limit,
                   **({"subset_seed": subset_seed} if subset_seed != seed else {})})
    path = folder / f"{key}.json"
    register(folder, stage, name, seed, key)
    if path.exists():
        return load_json(path)
    data, lim = load_imdb(), Limits(limit)
    n = len(data.pool.labels)
    train_ids = np.arange(n) if fraction == 1 else np.sort(np.random.default_rng(subset_seed).choice(n, round(fraction * n), replace=False))
    train_ids = lim.ids(train_ids, factor=4)
    dev_ids = lim.dev(data)
    log(f"[{stage}] {name}, seed {seed}, fraction {fraction}: training on {len(train_ids)} reviews")
    _, info = train_lora(model, prompt_spec, lora_spec, [data.pool.texts[i] for i in train_ids], data.pool.labels[train_ids],
                         [data.dev.texts[i] for i in dev_ids], data.dev.labels[dev_ids], seed,
                         save_to=adapter_dir("dev", model, key) if fraction == 1 else None, log=log)
    record = {"stage": stage, "variant": name, "seed": seed, "fraction": fraction, "subset_seed": subset_seed, "limit": limit, "key": key,
              **{k: v for k, v in info.items() if k != "dev_p_positive"}}
    np.save(folder / f"{key}_dev_p.npy", info["dev_p_positive"])
    save_json(path, record)
    log(f"[{stage}] {name}, seed {seed}: dev accuracy {info['dev_accuracy']:.4f}, best at epoch {info['best_epoch']:.2f}, "
        f"{info['train_seconds'] / 60:.1f} min, peak {info['peak_gpu_gb']} GB")
    return record


def lora_search(model, limit=None, transfer_from=None, log=print):
    """
    Staged LoRA search on dev, one seed per option; the starting point gets 3 seeds to show the seed spread. To save
    compute, every option trains on the same random quarter of the pool (LORA_SEARCH_FRACTION); the chosen
    configuration is then fitted on the whole pool with 3 seeds.
    transfer_from: skip the search and use another model's chosen LoRA configuration.
    """
    from .config import LORA_SEARCH_FRACTION
    from .lora import LORA_BASE
    prompt_spec = load_chosen(model).get("zero", {}).get("spec")
    assert prompt_spec, f"run the prompt search for {model} first"
    prompt_spec = {**prompt_spec, "k": 0}

    def stage(name, variants, seeds=(0,), order=None, fraction=LORA_SEARCH_FRACTION):
        rows = []
        for v, spec in variants.items():
            recs = [lora_dev_run(model, name, v, prompt_spec, spec, s, fraction, limit, log, subset_seed=0 if fraction < 1 else None)
                    for s in seeds]
            accs = [r["dev_accuracy"] for r in recs]
            rows.append({"variant": v, "accuracy": np.mean(accs), "sd": np.std(accs, ddof=1) if len(accs) > 1 else np.nan,
                         "dev_loss": np.mean([r["dev_loss"] for r in recs]), "minutes": np.mean([r["train_seconds"] for r in recs]) / 60,
                         "peak_gpu_gb": recs[0]["peak_gpu_gb"], "trainable_params": recs[0]["trainable_params"]})
        summary = pd.DataFrame(rows).set_index("variant")
        chosen = choose(summary, order)
        log(f"[{name}] chosen: {chosen}\n{summary.round(4).to_string()}")
        return chosen, summary

    if transfer_from:
        spec = dict(load_chosen(transfer_from)["lora"]["lora_spec"])
        stage("lora-transfer", {"transferred": spec}, seeds=SEEDS, fraction=1.0)
    else:
        spec = dict(LORA_BASE)
        stage("lora-start", {"start": spec}, seeds=SEEDS)
        ranks = {f"r={r}": {**spec, "r": r} for r in (4, 8, 16, 32)}
        spec = ranks[stage("lora-rank", ranks)[0]]
        targets = {t: {**spec, "targets": t} for t in ("attn", "all")}
        spec = targets[stage("lora-targets", targets)[0]]
        rates = {f"lr={lr:g}": {**spec, "lr": lr} for lr in (2e-4, 1e-4, 5e-4)}
        spec = rates[stage("lora-lr", rates)[0]]
        lengths = {f"{n} tokens": {**spec, "max_review_tokens": n} for n in (256, 512, 1024)}
        spec = lengths[stage("lora-length", lengths)[0]]
        stage("lora-final", {"final": spec}, seeds=SEEDS, fraction=1.0)
    update_chosen(model, lora={"prompt_spec": prompt_spec, "lora_spec": spec})


def lora_curve(model, fractions=(0.05, 0.15, 0.4), limit=None, log=print):
    """Learning curve of the chosen LoRA configuration on Project 2's subsets (same fractions and seeds)."""
    chosen = load_chosen(model)["lora"]
    for fraction in fractions:
        for seed in SEEDS:
            lora_dev_run(model, "lora-curve", f"fraction {fraction}", chosen["prompt_spec"], chosen["lora_spec"], seed, fraction, limit, log)


# ===================================================================================================== CV, robustness, test
def cv_paths(system, seed, fold):
    return (results_dir("cv_predictions") / f"{system}_s{seed}_f{fold}.npz", results_dir("cv_runs") / f"{system}_s{seed}_f{fold}.json")


def fold_adapter(system, seed, fold):
    return CACHE / "adapters" / "cv" / f"{system}_s{seed}_f{fold}"


def selected_folds(data, task=None, limit=None, seeds=None):
    """[(seed, fold, training ids, validation ids)]: all 15, or only those of `seeds`; `task` picks one of them."""
    folds = [f for f in all_folds(data) if seeds is None or f[0] in seeds]
    if task is not None:
        folds = [folds[task]]
    lim = Limits(limit)
    return [(s, f, lim.ids(tr, 4), lim.ids(va)) for s, f, tr, va in folds]


class SystemScorer:
    """Scores texts with one fold model of an LLM system (loads adapters as needed)."""

    def __init__(self, system, data):
        from .llm import LLM
        self.system, self.data = system, data
        self.model, self.kind = parse_system(system)
        self.chosen = load_chosen(self.model)
        entry = self.chosen[self.kind]
        self.spec = entry["spec"] if self.kind != "lora" else {**entry["prompt_spec"], "max_review_tokens": entry["lora_spec"]["max_review_tokens"]}
        self.threshold = entry.get("threshold", 0.5)
        self.llm = LLM(self.model)
        self.runner = PromptRunner(self.llm, data)
        self._adapter = None

    def use_fold(self, seed, fold):
        if self.kind == "lora" and self._adapter != (seed, fold):
            self.llm.load_adapter(fold_adapter(self.system, seed, fold))
            self.runner = PromptRunner(self.llm, self.data)
            self._adapter = (seed, fold)

    def score(self, texts, keys, train_ids, seed, fold, instruction_text=None, progress=None):
        self.use_fold(seed, fold)
        return self.runner.score(self.spec, texts, keys, train_ids, seed * 1000 + fold, instruction_text, progress)


def run_cv(system, task=None, limit=None, log=print):
    from sklearn.metrics import f1_score
    model, kind = parse_system(system)
    data = load_imdb()
    folds = selected_folds(data, task, limit)
    todo = [(s, f, tr, va) for s, f, tr, va in folds if not cv_paths(system, s, f)[1].exists()]
    if not todo:
        return
    chosen = load_chosen(model)
    scorer, zero_pool = None, None
    for seed, fold, tr, va in todo:
        pred_path, run_path = cv_paths(system, seed, fold)
        texts, keys = [data.pool.texts[i] for i in va], [data.pool.keys[i] for i in va]
        info = {}
        if kind == "lora":
            from .lora import train_lora
            entry = chosen["lora"]
            dev_ids = Limits(limit).dev(data)
            llm, info = train_lora(model, entry["prompt_spec"], entry["lora_spec"], [data.pool.texts[i] for i in tr], data.pool.labels[tr],
                                   [data.dev.texts[i] for i in dev_ids], data.dev.labels[dev_ids], seed * 1000 + fold,
                                   save_to=fold_adapter(system, seed, fold), log=log)
            info.pop("dev_p_positive", None)
            runner = PromptRunner(llm, data)
            spec = {**entry["prompt_spec"], "max_review_tokens": entry["lora_spec"]["max_review_tokens"]}
            out = runner.score(spec, texts, keys, progress=f"{system} s{seed} f{fold}")
            threshold = 0.5
            del llm, runner
            _free_gpu()
        else:
            scorer = scorer or SystemScorer(system, data)
            threshold = scorer.threshold
            if kind == "zero":  # the prediction does not depend on the fold: score the whole pool once
                cache = results_dir("cv_cache") / f"{system}_pool_limit{limit}.npz"
                if zero_pool is None and cache.exists():
                    zero_pool = dict(np.load(cache))
                if zero_pool is None:
                    all_ids = np.unique(np.concatenate([v for *_, v in selected_folds(data, None, limit)]))
                    o = scorer.score([data.pool.texts[i] for i in all_ids], [data.pool.keys[i] for i in all_ids], None, 0, 0, progress=f"{system} pool")
                    p_all = np.full(len(data.pool.labels), np.nan)
                    p_all[all_ids] = o["p_positive"]
                    zero_pool = {"p_positive": p_all, "seconds_per_review": np.array(o["seconds"] / len(all_ids)), "prompt_tokens": np.array(o["prompt_tokens"])}
                    np.savez_compressed(cache, **zero_pool)
                out = {"p_positive": zero_pool["p_positive"][va], "seconds": float(zero_pool["seconds_per_review"]) * len(va),
                       "prompt_tokens": float(zero_pool["prompt_tokens"])}
            else:
                out = scorer.score(texts, keys, tr, seed, fold, progress=f"{system} s{seed} f{fold}")
        p = out["p_positive"]
        pred = (p > threshold).astype(int)
        labels = data.pool.labels[va]
        np.savez_compressed(pred_path, ids=va, predictions=pred, p_positive=p)
        record = {"system": system, "seed": seed, "fold": fold, "accuracy": float((pred == labels).mean()),
                  "macro_f1": float(f1_score(labels, pred, average="macro")), "threshold": threshold,
                  "infer_seconds": out["seconds"], "prompt_tokens": out["prompt_tokens"], "n": len(va), "gpu": gpu_name(),
                  "limit": limit, **{k: info[k] for k in ("train_seconds", "best_epoch", "trainable_params", "peak_gpu_gb", "tokens_seen") if k in info}}
        save_json(run_path, record)
        log(f"{system} seed {seed} fold {fold}: accuracy {record['accuracy']:.4f}")


def robustness_path(system, seed, fold):
    return results_dir("robustness") / f"{system}_s{seed}_f{fold}.npz"


def _merge_save(path, new):
    old = dict(np.load(path)) if path.exists() else {}
    np.savez_compressed(path, **{**old, **new})


def robustness_texts(llm_system=True):
    """{set name: (texts, keys, instruction_text)}: every available set; for LLMs also para_original under 5 paraphrased instructions."""
    sets = {}
    for name in R.available_sets():
        frame = R.load_set(name)
        sets[name] = (frame["text"].tolist(), frame["key"].tolist(), None)
    if llm_system and "para_original" in sets:
        texts, keys, _ = sets["para_original"]
        for i, instruction in enumerate(P.INSTRUCTION_PARAPHRASES):
            sets[f"instr_{i}"] = (texts, keys, instruction)
    return sets


def run_robustness(system, task=None, limit=None, log=print):
    """p(positive) of every fold model on every robustness set; resumable per set."""
    model, kind = parse_system(system)
    data = load_imdb()
    sets = robustness_texts()
    if limit:
        sets = {n: (t[:limit], k[:limit], i) for n, (t, k, i) in sets.items()}
    scorer, shared = None, {}
    for seed, fold, tr, _ in selected_folds(data, task, limit, seeds=ROBUSTNESS_SEEDS):
        path = robustness_path(system, seed, fold)
        done = set(np.load(path).files) if path.exists() else set()
        missing = [n for n in sets if n not in done]
        if not missing:
            continue
        if kind == "lora" and not fold_adapter(system, seed, fold).exists():
            log(f"no adapter for {system} seed {seed} fold {fold}: run cv first")
            continue
        scorer = scorer or SystemScorer(system, data)
        new = {}
        for name in missing:
            texts, keys, instruction = sets[name]
            if kind == "zero" and name in shared:
                new[name] = shared[name]
                continue
            new[name] = scorer.score(texts, keys, tr, seed, fold, instruction, progress=f"{system} s{seed} f{fold} {name}")["p_positive"]
            if kind == "zero":
                shared[name] = new[name]
        _merge_save(path, new)
        log(f"{system} seed {seed} fold {fold}: scored {', '.join(missing)}")


def run_baselines(system, task=None, limit=None, log=print):
    """Refit a Project 1 or 2 system fold by fold, check it reproduces the saved predictions, score the robustness sets."""
    from .baselines import BaselineInputs
    from .config import P1_RESULTS, P2_RESULTS
    data = load_imdb()
    sets = {n: k for n, (_, k, _) in robustness_texts(llm_system=False).items()}
    folds = selected_folds(data, task, limit, seeds=ROBUSTNESS_SEEDS)
    todo = []
    for seed, fold, tr, va in folds:
        path = robustness_path(system, seed, fold)
        done = set(np.load(path).files) if path.exists() else set()
        if not set(sets) <= done or not (results_dir("baseline_runs") / f"{system}_s{seed}_f{fold}.json").exists():
            todo.append((seed, fold, tr, va))
    if not todo:
        return
    start = time.time()
    inputs = BaselineInputs(system, data, sets)
    log(f"{system}: inputs ready in {time.time() - start:.0f}s")
    saved_dir, saved_name = (P1_RESULTS, system.removeprefix("p1-")) if system.startswith("p1-") else (P2_RESULTS, system.removeprefix("p2-"))
    for seed, fold, tr, va in todo:
        t0 = time.time()
        model, info = inputs.fit(tr, data.pool.labels[tr], data.dev.labels, seed * 1000 + fold)
        p_val = inputs.p_positive(model, "pool", va)
        saved = np.load(saved_dir / "cv_predictions" / f"{saved_name}_s{seed}_f{fold}.npz")
        agreement = float(((p_val > 0.5).astype(int) == saved["predictions"][:len(va)]).mean()) if np.array_equal(saved["ids"][:len(va)], va) else np.nan
        new = {name: inputs.p_positive(model, name) for name in sets}
        _merge_save(robustness_path(system, seed, fold), new)
        np.savez_compressed(results_dir("baseline_oof") / f"{system}_s{seed}_f{fold}.npz", ids=va, p_positive=p_val,
                            predictions=(p_val > 0.5).astype(int))
        record = {"system": system, "seed": seed, "fold": fold, "agreement_with_saved": agreement,
                  "accuracy": float(((p_val > 0.5) == data.pool.labels[va]).mean()), "fit_seconds": time.time() - t0,
                  "gpu": gpu_name(), **{k: v for k, v in info.items() if k != "state"}}
        save_json(results_dir("baseline_runs") / f"{system}_s{seed}_f{fold}.json", record)
        log(f"{system} seed {seed} fold {fold}: accuracy {record['accuracy']:.4f}, agreement with the saved predictions {agreement:.4f}")


def run_test(system, limit=None, log=print):
    """The selected system on test: its fold models' single-model scores and their majority vote (15 models, as in
    Projects 1 and 2; a few-shot system uses the 5 of seed 0, since its long prompts make 15 test passes too costly)."""
    from sklearn.metrics import f1_score
    model, kind = parse_system(system)
    test_path, votes_path = results_dir() / "test_results.json", results_dir() / "test_predictions.npz"
    if test_path.exists():
        log(f"{test_path} exists: the test set has been used")
        return
    data = load_imdb()
    ids = np.arange(len(data.test.labels)) if not limit else np.arange(limit)
    texts, keys, gold = [data.test.texts[i] for i in ids], [data.test.keys[i] for i in ids], data.test.labels[ids]
    scorer = SystemScorer(system, data)
    votes, probs, single = [], [], []
    zero = None
    start = time.time()
    for seed, fold, tr, _ in selected_folds(data, None, limit, seeds=ROBUSTNESS_SEEDS if kind == "few" else None):
        if kind == "zero" and zero is not None:
            p = zero
        else:
            p = scorer.score(texts, keys, tr, seed, fold, progress=f"test s{seed} f{fold}")["p_positive"]
            zero = p if kind == "zero" else None
        probs.append(p)
        votes.append((p > scorer.threshold).astype(int))
        single.append(float((votes[-1] == gold).mean()))
        log(f"seed {seed} fold {fold}: test accuracy {single[-1]:.4f}")
    votes = np.stack(votes)
    majority = (votes.mean(0) > 0.5).astype(int)
    np.savez_compressed(votes_path, votes=votes, p_positive=np.stack(probs), majority=majority, labels=gold, ids=ids)
    save_json(test_path, {"system": system, "config": scorer.chosen[kind], "num_models": len(single), "limit": limit,
                          "single_model_accuracy_mean": float(np.mean(single)), "single_model_accuracy_std": float(np.std(single, ddof=1)),
                          "majority_vote": {"accuracy": float((majority == gold).mean()), "macro_f1": float(f1_score(gold, majority, average="macro"))},
                          "seconds": time.time() - start, "gpu": gpu_name()})
