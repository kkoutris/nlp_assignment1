"""
Reading the saved results of every stage and the statistics the notebook reports.

Systems are named "p1:<system>" (Project 1), "p2:<system>" (Project 2) and "<model>-<zero|few|lora>" (Project 3).
For robustness, Projects 1 and 2's refitted fold models are "p1-mlp_bow", "p2-pool" and "p2-rnn".
"""
import json
import sys

import numpy as np
import pandas as pd

from .config import MODELS, NUM_FOLDS, P1_RESULTS, P2_RESULTS, RESULTS, ROBUSTNESS_SEEDS, ROOT, SEEDS
from .data import all_folds

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

P1_NAMES = {"logistic": "P1 log-linear", "mlp": "P1 MLP (1 hidden)", "deep-mlp": "P1 MLP (2 hidden)"}
P1_REPS = {"indicator": "token indicator", "bow": "bag-of-words", "tfidf": "TF-IDF"}
KIND_NAMES = {"zero": "zero-shot", "few": "few-shot", "lora": "LoRA"}
BASELINE_OF = {"p1-mlp_bow": "p1:mlp_bow", "p2-pool": "p2:pool", "p2-rnn": "p2:rnn"}


def label(system):
    if system in BASELINE_OF:
        system = BASELINE_OF[system]
    if system.startswith("p1:"):
        arch, rep = system[3:].split("_")
        return f"{P1_NAMES[arch]} · {P1_REPS[rep]}"
    if system == "p2:pool":
        return "P2 embed-and-pool · fastText (fine-tuned)"
    if system == "p2:rnn":
        return "P2 GRU · max · fastText (frozen)"
    model, kind = system.rsplit("-", 1)
    return f"{MODELS[model]['label']} · {KIND_NAMES[kind]}"


def p3_systems(kinds=("zero", "few", "lora")):
    """Project 3 systems with saved CV runs, simplest first: zero-shot, few-shot, LoRA; the small model first."""
    out = []
    for model in MODELS:
        for kind in kinds:
            system = f"{model}-{kind}"
            if list((RESULTS / "cv_runs").glob(f"{system}_s*_f*.json")):
                out.append(system)
    return out


# ===================================================================================================== dev searches
def _registered_runs(folder):
    """One row per (stage, variant, seed) of the stage registry, with the run's record (a run can serve several stages)."""
    if not (folder / "stages.json").exists():
        return pd.DataFrame()
    records = {p.stem: json.loads(p.read_text()) for p in folder.glob("*.json") if p.name not in ("stages.json", "decision_rule.json")}
    rows = [{**records[e["key"]], "stage": e["stage"], "variant": e["variant"], "seed": e["seed"], "key": e["key"]}
            for e in json.loads((folder / "stages.json").read_text()) if e["key"] in records]
    return pd.DataFrame(rows)


def dev_prompt_runs(model):
    return _registered_runs(RESULTS / "dev_prompt" / model)


def stage_table(runs, stage, column="accuracy"):
    r = runs[runs["stage"] == stage]
    if r.empty:
        return r
    agg = {column: "mean", "seed": "count", "prompt_tokens": "first", "seconds": "mean"}
    if "invalid_rate" in r and r["invalid_rate"].notna().any():
        agg["invalid_rate"] = "mean"
    table = r.groupby("variant", sort=False).agg(**{k if k != "seed" else "seeds": (k, v) for k, v in agg.items()})
    table.insert(1, "sd over seeds", r.groupby("variant", sort=False)[column].std())
    table.insert(2, "per seed", r.sort_values("seed").groupby("variant", sort=False)[column].apply(lambda s: " ".join(f"{a:.4f}" for a in s)))
    return table


def paired_vs_chosen(model, runs, stage, chosen_variant, dev_labels, seed=0):
    """For each option of a stage: mean difference in dev correctness against the chosen option on the same reviews,
    with its standard error (paired, so much tighter than the SE of one accuracy)."""
    folder = RESULTS / "dev_prompt" / model
    r = runs[(runs["stage"] == stage) & (runs["seed"] == seed)]
    if chosen_variant not in set(r["variant"]):
        return pd.DataFrame()

    def correct(key):
        arrays = np.load(folder / f"{key}.npz")
        if "p_positive" not in arrays.files:
            return None
        return (arrays["p_positive"] > 0.5) == dev_labels[arrays["dev_ids"]]

    base = correct(r.loc[r["variant"] == chosen_variant, "key"].iloc[0])
    rows = {}
    for variant, key in zip(r["variant"], r["key"]):
        c = correct(key)
        if c is None or base is None:
            continue
        d = c.astype(float) - base.astype(float)
        rows[variant] = {"Δ accuracy vs chosen": d.mean(), "paired SE": d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan,
                         "reviews that differ": int((d != 0).sum())}
    return pd.DataFrame(rows).T


def chosen_variants(model):
    """The variant chosen in each prompt-search stage, by name."""
    c = chosen(model)
    out = {}
    if "zero" in c:
        z = c["zero"]["spec"]
        out.update({"zero-instruction": z["instruction"], "zero-verbalizer": z["verbalizer"], "zero-length": f"{z['max_review_tokens']} tokens"})
    if "few" in c:
        f = c["few"]["spec"]
        if "transferred_from" in c["few"]:
            out["few-transfer"] = f"{c['few']['transferred_from']}'s few-shot settings"
        else:
            out.update({"few-k": f"k={f['k']}", "few-selection": f["selection"], "few-order": f["order"], "few-format": f["demo_format"]})
    return out


def runs_with_spec(runs, spec, mode="score"):
    key = json.dumps(spec, sort_keys=True)
    same = runs["spec"].apply(lambda s: json.dumps(s, sort_keys=True) == key) & (runs["mode"] == mode)
    return runs[same]


def dev_lora_runs(model):
    return _registered_runs(RESULTS / "dev_lora" / model)


def lora_stage_table(runs, stage):
    r = runs[runs["stage"] == stage]
    if r.empty:
        return r
    g = r.groupby("variant", sort=False)
    return pd.DataFrame({
        "dev accuracy": g["dev_accuracy"].mean(), "sd over seeds": g["dev_accuracy"].std(),
        "per seed": r.sort_values("seed").groupby("variant", sort=False)["dev_accuracy"].apply(lambda s: " ".join(f"{a:.4f}" for a in s)),
        "best epoch": g["best_epoch"].mean(), "minutes": g["train_seconds"].mean() / 60, "peak GPU GB": g["peak_gpu_gb"].mean(),
        "trainable params": g["trainable_params"].first(), "tokens seen (M)": g["tokens_seen"].mean() / 1e6,
    })


def chosen(model):
    path = RESULTS / "chosen" / f"{model}.json"
    return json.loads(path.read_text()) if path.exists() else {}


# ===================================================================================================== cross-validation
def cv_scores():
    """All CV scores: Projects 1 and 2 from their results, Project 3 from cv_runs/."""
    frames = []
    p1 = pd.read_csv(P1_RESULTS / "cv_scores.csv")
    p1["system"] = "p1:" + p1["system"]
    p2 = pd.read_csv(P2_RESULTS / "cv_scores.csv")
    p2["system"] = "p2:" + p2["system"]
    frames += [p1, p2]
    runs = [json.loads(p.read_text()) for p in (RESULTS / "cv_runs").glob("*.json")] if (RESULTS / "cv_runs").exists() else []
    if runs:
        frames.append(pd.DataFrame(runs))
    cols = ["system", "seed", "fold", "accuracy", "macro_f1"]
    return pd.concat([f[cols] for f in frames], ignore_index=True)


def cv_runs():
    folder = RESULTS / "cv_runs"
    return pd.DataFrame([json.loads(p.read_text()) for p in folder.glob("*.json")]) if folder.exists() else pd.DataFrame()


def complete(cv, system):
    return (cv["system"] == system).sum() == len(SEEDS) * NUM_FOLDS


def paired_scores(df, system, metric="accuracy"):
    return df[df["system"] == system].sort_values(["seed", "fold"])[metric].to_numpy()


def compare_pair(df, a, b, metric="accuracy"):
    from nlp1_tutorial import analysis
    return analysis.BenavoliCorrelatedT(paired_scores(df, a, metric), paired_scores(df, b, metric), runs=len(SEEDS), names=[a, b])


def contrasts(df, pairs, rope):
    rows = []
    for a, b in pairs:
        post = compare_pair(df, a, b)
        p_a, p_tie, p_b = post.probs(rope)
        rows.append({"A": label(a), "B": label(b), "mean B-A": post.mean_diff, "P(A wins)": p_a, "P(tie)": p_tie, "P(B wins)": p_b})
    return pd.DataFrame(rows).round(4)


def select_system(df, systems, rope, metric="accuracy", max_p_worse=0.5):
    """Projects 1 and 2's rule: the simplest system the top scorer does not beat by more than the ROPE with P >= 0.5."""
    means = df[df["system"].isin(systems)].groupby("system")[metric].mean()
    best = means.idxmax()
    for system in systems:
        if system == best:
            break
        if compare_pair(df, system, best, metric).probs(rope)[2] < max_p_worse:
            return system, best
    return best, best


def out_of_fold(system, data):
    """(predictions, p_positive) [3, pool size]: each pool review as predicted by the seed's fold model that held it out."""
    if system in BASELINE_OF:  # refitted Projects 1 and 2 models (with probabilities)
        folder, name = RESULTS / "baseline_oof", system
    elif system.startswith("p1:"):
        folder, name = P1_RESULTS / "cv_predictions", system[3:]
    elif system.startswith("p2:"):
        folder, name = P2_RESULTS / "cv_predictions", system[3:]
    else:
        folder, name = RESULTS / "cv_predictions", system
    n = len(data.pool.labels)
    pred, prob = np.full((len(SEEDS), n), -1), np.full((len(SEEDS), n), np.nan)
    for s, seed in enumerate(SEEDS):
        for fold in range(NUM_FOLDS):
            saved = np.load(folder / f"{name}_s{seed}_f{fold}.npz")
            pred[s, saved["ids"]] = saved["predictions"]
            if "p_positive" in saved.files:
                prob[s, saved["ids"]] = saved["p_positive"]
    return pred, with_threshold(prob, threshold_of(system))


# ===================================================================================================== resources
def resources(systems):
    """Per system: trainable parameters, training and inference cost, from the saved run records."""
    runs = cv_runs()
    rows = []
    for system in systems:
        r = runs[runs["system"] == system] if not runs.empty else runs
        if r.empty:
            continue
        model = system.rsplit("-", 1)[0]
        row = {"system": label(system), "GPU": r["gpu"].iloc[0], "prompt tokens per review": r["prompt_tokens"].mean(),
               "inference s per 1,000 reviews": 1000 * r["infer_seconds"].sum() / r["n"].sum()}
        if "train_seconds" in r and r["train_seconds"].notna().any():
            row.update({"trainable params": r["trainable_params"].iloc[0], "training min per fold": r["train_seconds"].mean() / 60,
                        "peak GPU GB (training)": r["peak_gpu_gb"].mean(), "training tokens per fold (M)": r["tokens_seen"].mean() / 1e6})
        else:
            row.update({"trainable params": 0, "training min per fold": 0.0})
        row["model params"] = {"qwen-0.5b": 494e6, "llama-3b": 3.21e9}[model]
        rows.append(row)
    return pd.DataFrame(rows).set_index("system")


# ===================================================================================================== robustness
def threshold_of(system):
    """The decision threshold on p(positive) a system uses (0.5 unless the prompt search chose a dev-fitted one)."""
    if system in BASELINE_OF or ":" in system:
        return 0.5
    model, kind = system.rsplit("-", 1)
    return chosen(model).get(kind, {}).get("threshold", 0.5)


def with_threshold(p, threshold):
    """Shift probabilities so that 0.5 is the system's decision threshold (monotone: rankings are unchanged)."""
    if threshold == 0.5:
        return p
    p = np.clip(p, 1e-7, 1 - 1e-7)
    logit = np.log(p / (1 - p)) - np.log(threshold / (1 - threshold))
    return 1 / (1 + np.exp(-logit))


def robustness_predictions(system):
    """{set name: p_positive [models, n]} for the fold models of ROBUSTNESS_SEEDS (5: seed 0), for sets they all have;
    shifted so that 0.5 is the system's decision threshold."""
    folder = RESULTS / "robustness"
    files = [folder / f"{system}_s{seed}_f{fold}.npz" for seed in ROBUSTNESS_SEEDS for fold in range(NUM_FOLDS)]
    if not all(f.exists() for f in files):
        return {}
    loaded = [np.load(f) for f in files]
    names = set.intersection(*[set(l.files) for l in loaded])
    t = threshold_of(system)
    return {n: with_threshold(np.stack([l[n] for l in loaded]), t) for n in sorted(names)}


def single_model_accuracy(p, labels):
    """Accuracy of each fold model (rows of p); and of their majority vote."""
    correct = (p > 0.5) == labels
    vote = ((p > 0.5).mean(0) > 0.5) == labels
    return correct.mean(1), vote.mean()


def paired_bootstrap(correct_a, correct_b, n=5000, seed=0):
    """correct_*: per-item expected correctness (mean over fold models). Mean difference B - A, 95% interval, P(B > A)."""
    rng = np.random.default_rng(seed)
    diff = correct_b - correct_a
    boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)])
    return {"mean B-A": diff.mean(), "2.5%": np.percentile(boots, 2.5), "97.5%": np.percentile(boots, 97.5), "P(B > A)": (boots > 0).mean()}


def held_out_mask(frame, data):
    """
    [fold models of ROBUSTNESS_SEEDS, items]: True where the fold model never trained on the item's source review.
    An item from the CV pool is scored by the fold model that held its review out (one per seed); every other item
    (other datasets, dev reviews, edited texts of such reviews) by all of them.
    """
    mask = np.ones((len(ROBUSTNESS_SEEDS) * NUM_FOLDS, len(frame)), dtype=bool)
    if "source_split" not in frame:
        return mask
    fold_of = {}
    for seed, fold, _, va in all_folds(data):
        for i in va:
            fold_of[(seed, int(i))] = fold
    for j, (split, index) in enumerate(zip(frame["source_split"], frame["source_index"])):
        if split == "pool":
            mask[:, j] = False
            for s, seed in enumerate(ROBUSTNESS_SEEDS):
                mask[s * NUM_FOLDS + fold_of[(seed, int(index))], j] = True
    return mask


def masked_accuracy(p, labels, mask):
    """Expected single-model accuracy: per item, the mean correctness over the allowed fold models; then over items."""
    correct = ((p > 0.5) == np.asarray(labels)).astype(float)
    return float(((correct * mask).sum(0) / mask.sum(0)).mean())


def masked_agreement(p_a, p_b, mask):
    """Share of allowed (model, item) pairs on which two versions of the items get the same label."""
    same = (p_a > 0.5) == (p_b > 0.5)
    return float(same[mask].mean())


def per_item_correct(p, labels, mask):
    correct = ((p > 0.5) == np.asarray(labels)).astype(float)
    return (correct * mask).sum(0) / mask.sum(0)


def cad_summary(p, cad, data):
    """Accuracy on original and revised reviews, and the share of pairs with both right, from held-out models only."""
    mask = held_out_mask(cad, data)
    labels = cad["label"].to_numpy()
    correct = ((p > 0.5) == labels).astype(float)
    per_item = per_item_correct(p, labels, mask)
    original = (cad["variant"] == "original").to_numpy()
    both = []
    for _, group in cad.groupby("pair_id"):
        i, j = group.index[group["variant"] == "original"][0], group.index[group["variant"] == "revised"][0]
        models = np.where(mask[:, i])[0]
        both.append(np.mean(correct[models, i] * correct[models, j]))
    return {"original": per_item[original].mean(), "revised": per_item[~original].mean(), "both right": float(np.mean(both)),
            "per_item": per_item}


# ===================================================================================================== selective prediction
def risk_coverage(p, labels):
    """Coverage and accuracy when only the most confident predictions are kept (confidence = max(p, 1 - p))."""
    conf = np.maximum(p, 1 - p)
    order = np.argsort(-conf, kind="stable")
    correct = ((p > 0.5) == labels)[order]
    kept = np.arange(1, len(p) + 1)
    return kept / len(p), np.cumsum(correct) / kept


def aurc(p, labels):
    """Area under the risk-coverage curve (lower is better): the mean error over all coverage levels."""
    coverage, accuracy = risk_coverage(p, labels)
    return float(np.mean(1 - accuracy))


def coverage_at(p, labels, target):
    coverage, accuracy = risk_coverage(p, labels)
    ok = np.where(accuracy >= target)[0]
    return float(coverage[ok.max()]) if len(ok) else 0.0


def ece(p, labels, bins=15):
    """Expected calibration error of the predicted label's probability."""
    conf = np.maximum(p, 1 - p)
    correct = (p > 0.5) == labels
    edges = np.linspace(0.5, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)
