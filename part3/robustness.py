"""
Robustness sets. Every set is a DataFrame with columns text (cased), key (Projects 1 and 2's lowercased cleaning),
label, and set-specific metadata. Sets are never used for any choice of system or setting, and none comes from the
test set, which stays sealed until the selected system's single evaluation.

Domain shift (same label space: positive / negative opinion):
- rotten_tomatoes: professional critics' one-sentence snippets about films (Pang & Lee, 2005): same topic, other
  authors and a much shorter, terser style. The whole test split (1,066).
- yelp: Yelp reviews of businesses (Zhang et al., 2015): user reviews like IMDb's, other domain. 1,000 per class.
- amazon: Amazon product reviews, title + text (Zhang et al., 2015): other domain, often short. 1,000 per class.

Sets made from IMDb reviews carry source_split / source_index: where the (original) review sits in our splits. For
pool reviews, the analysis scores each item only with fold models that did not train on it (the seed's fold that held
the review out), as Project 2's error analysis used out-of-fold predictions.

Paraphrastic variation (400 pool reviews of at most 400 words, 200 per class; the paraphrases are added later):
- para_original, para_dipper (DIPPER, Krishna et al., 2023), para_backtranslation (English -> German -> English, Marian)

Our third stress test, counterfactual minimal edits:
- cad: the 488 test pairs of Kaushik et al. (2020). Annotators edited IMDb reviews as little as possible to flip the
  label. All 488 originals are in our pool (428) or dev set (60); the revised reviews are new to every model.

A cheap shortcut test, motivated by Project 1's finding that stated ratings are among the strongest cues:
- rating_original / rating_removed: pool reviews that state a rating out of 10, with every rating expression removed.
"""
import csv
import re
import time
import urllib.request
from collections import Counter

import numpy as np
import pandas as pd

from .config import cache_dir
from .data import RATING, clean_cased, clean_text

CAD_URL = "https://raw.githubusercontent.com/acmi-lab/counterfactually-augmented-data/master/sentiment/"
SET_NAMES = ["rotten_tomatoes", "yelp", "amazon", "cad", "rating_original", "rating_removed",
             "para_original", "para_dipper", "para_backtranslation"]
PARAPHRASE_METHODS = ("dipper", "backtranslation")

RATING_PATTERNS = [
    re.compile(r"\(?\b\d{1,2}(?:\.\d+)?\s?(?:/|out of)\s?10\b\)?(?:\s?stars?)?", re.IGNORECASE),
    re.compile(r"\(?\b\d{1,3}\s?(?:/|out of)\s?100\b\)?", re.IGNORECASE),
    re.compile(r"\(?\b\d(?:\.\d+)?\s?out of\s?(?:4|5)\b\)?(?:\s?stars?)?", re.IGNORECASE),
    re.compile(r"\(?\b\d(?:\.\d+)?\s?/\s?(?:4|5)\s?stars?\b\)?", re.IGNORECASE),
    re.compile(r"\b(?:\d(?:\.\d)?|zero|one|two|three|four|five|half)(?:\s(?:and a half|½))?\s?stars?\b", re.IGNORECASE),
]


def path_of(name):
    return cache_dir("robustness") / f"{name}.pkl"


def load_set(name):
    path = path_of(name)
    return pd.read_pickle(path) if path.exists() else None


def available_sets():
    return [n for n in SET_NAMES if path_of(n).exists()]


def _frame(texts, labels, **meta):
    texts = [clean_cased(t) for t in texts]
    return pd.DataFrame({"text": texts, "key": [t.lower() for t in texts], "label": np.asarray(labels, dtype=np.int64), **meta})


def _balanced_sample(labels, per_class, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    return np.sort(np.concatenate([rng.choice(np.where(labels == c)[0], per_class, replace=False) for c in (0, 1)]))


def remove_ratings(text):
    for pattern in RATING_PATTERNS:
        text = pattern.sub(" ", text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", re.sub(r"\s+", " ", text))
    text = re.sub(r"(?<!\.)\.\.(?!\.)", ".", text)  # "write-off. 4/10." -> "write-off."
    text = re.sub(r"([.!?])[,;:]+", r"\1", text)  # "movie., pretty" -> "movie. pretty"
    text = re.sub(r"\(\s*\)", "", text)
    return re.sub(r"\s+", " ", text).strip()


def build_sets(data, per_class=1000, para_per_class=200, para_max_words=400):
    """Build every set except the paraphrases (which need a GPU) and save them under cache.nosync/robustness/."""
    from datasets import load_dataset
    sets = {}

    rt = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="test")
    sets["rotten_tomatoes"] = _frame(rt["text"], rt["label"], dataset_index=np.arange(len(rt)))

    yelp = load_dataset("fancyzhx/yelp_polarity", split="test")
    idx = _balanced_sample(yelp["label"], per_class)
    sets["yelp"] = _frame([yelp[int(i)]["text"].replace("\\n", " ").replace('\\"', '"') for i in idx],
                          [yelp[int(i)]["label"] for i in idx], dataset_index=idx)

    amazon = load_dataset("fancyzhx/amazon_polarity", split="test")
    idx = _balanced_sample(amazon["label"], per_class)
    rows = [amazon[int(i)] for i in idx]
    sets["amazon"] = _frame([f"{r['title'].strip()}. {r['content']}" if r["title"].strip() else r["content"] for r in rows],
                            [r["label"] for r in rows], dataset_index=idx)

    sets["cad"] = build_cad(data)

    has_rating = np.array([bool(RATING.search(k)) for k in data.pool.keys])
    idx = np.where(has_rating)[0]
    originals = [data.pool.texts[i] for i in idx]
    removed = [remove_ratings(t) for t in originals]
    assert not any(p.search(t) for t in removed for p in RATING_PATTERNS[:1]), "a rating survived removal"
    labels = data.pool.labels[idx]
    sets["rating_original"] = _frame(originals, labels, source_split="pool", source_index=idx)
    sets["rating_removed"] = _frame(removed, labels, source_split="pool", source_index=idx)

    words = np.array([len(t.split()) for t in data.pool.texts])
    eligible = np.where(words <= para_max_words)[0]
    pick = eligible[_balanced_sample(data.pool.labels[eligible], para_per_class, seed=0)]
    sets["para_original"] = _frame([data.pool.texts[i] for i in pick], data.pool.labels[pick], source_split="pool", source_index=pick)

    for name, frame in sets.items():
        frame.to_pickle(path_of(name))
    return sets


def build_cad(data):
    folder = cache_dir("downloads", "cad")
    for remote in ("combined/paired/test_paired.tsv", "orig/test.tsv"):
        local = folder / remote.replace("/", "_")
        if not local.exists():
            urllib.request.urlretrieve(CAD_URL + remote, local)
    read = lambda p: list(csv.DictReader(open(p, encoding="utf-8"), delimiter="\t"))
    paired = read(folder / "combined_paired_test_paired.tsv")
    originals = {r["Text"] for r in read(folder / "orig_test.tsv")}
    where = {}
    for split in ("pool", "dev", "test"):
        for i, k in enumerate(data.split(split).keys):
            where[k] = (split, i)
    # Rows come in pairs, original first (486 of the 488 pairs can be checked against orig/test.tsv; in one pair
    # neither text matches it exactly, in one both do).
    assert all(paired[i]["batch_id"] == paired[i + 1]["batch_id"] for i in range(0, len(paired), 2))
    assert sum(paired[i]["Text"] in originals and paired[i + 1]["Text"] not in originals for i in range(0, len(paired), 2)) >= 486
    rows = []
    for i, r in enumerate(paired):
        is_original = i % 2 == 0
        split, index = where.get(clean_text(r["Text"]), ("none", -1)) if is_original else ("none", -1)
        rows.append({"text": r["Text"], "label": int(r["Sentiment"] == "Positive"), "pair_id": int(r["batch_id"]),
                     "variant": "original" if is_original else "revised", "source_split": split, "source_index": index})
    frame = pd.DataFrame(rows)
    # every pair has one original and one revised review with the opposite label
    pairs = frame.groupby("pair_id")
    assert (pairs.size() == 2).all() and (pairs["variant"].nunique() == 2).all() and (pairs["label"].nunique() == 2).all()
    # each pair gets the original's split and position, so the analysis can pick fold models that never saw it
    info = frame[frame["variant"] == "original"].set_index("pair_id")[["source_split", "source_index"]]
    frame = frame.drop(columns=["source_split", "source_index"]).join(info, on="pair_id")
    return _frame(frame["text"].tolist(), frame["label"].to_numpy(), **{c: frame[c].to_numpy() for c in
                                                                       ("pair_id", "variant", "source_split", "source_index")})


# ---------------------------------------------------------------------------------------------------- paraphrasing
class DipperParaphraser:
    """The DIPPER usage code of Krishna et al. (2023), as in the tutorial, in bfloat16 on one GPU."""

    def __init__(self, model="kalpeshk2011/dipper-paraphraser-xxl", device=None):
        import torch
        from transformers import T5ForConditionalGeneration, T5Tokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = T5Tokenizer.from_pretrained("google/t5-v1_1-xxl")
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = T5ForConditionalGeneration.from_pretrained(model, dtype=dtype).to(self.device).eval()

    def paraphrase(self, text, lex_diversity=40, order_diversity=20, sent_interval=3, **kwargs):
        import torch
        from nltk.tokenize import sent_tokenize
        lex_code, order_code = 100 - lex_diversity, 100 - order_diversity
        sentences = sent_tokenize(" ".join(text.split()))
        prefix, output = "", ""
        for i in range(0, len(sentences), sent_interval):
            window = " ".join(sentences[i:i + sent_interval])
            source = f"lexical = {lex_code}, order = {order_code}" + (f" {prefix}" if prefix else "") + f" <sent> {window} </sent>"
            inputs = {k: v.to(self.device) for k, v in self.tokenizer([source], return_tensors="pt").items()}
            with torch.inference_mode():
                out = self.tokenizer.batch_decode(self.model.generate(**inputs, **kwargs), skip_special_tokens=True)[0]
            prefix += " " + out
            output += " " + out
        return output.strip()


class BackTranslator:
    """English -> German -> English with the Marian OPUS-MT models, sentence by sentence."""

    def __init__(self, device=None):
        import torch
        from transformers import MarianMTModel, MarianTokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.models = {}
        for pair in ("en-de", "de-en"):
            name = f"Helsinki-NLP/opus-mt-{pair}"
            self.models[pair] = (MarianTokenizer.from_pretrained(name), MarianMTModel.from_pretrained(name).to(self.device).eval())

    def _translate(self, sentences, pair, batch_size=16):
        """Beam search (4 beams) in batches of similar length. The output may be at most 1.5 times as long as the input
        (+10 tokens): a translation that starts repeating itself stops there instead of running to the length limit."""
        import torch
        tok, model = self.models[pair]
        lengths = [len(ids) for ids in tok(sentences, truncation=True, max_length=400)["input_ids"]]
        order = np.argsort(lengths, kind="stable")
        out = [None] * len(sentences)
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            batch = tok([sentences[i] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=400).to(self.device)
            with torch.inference_mode():
                gen = model.generate(**batch, num_beams=4, max_length=int(1.5 * batch["input_ids"].shape[1]) + 10)  # decoder length
            for i, text in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
                out[i] = text
        return out

    def paraphrase_many(self, texts):
        from nltk.tokenize import sent_tokenize
        split = [sent_tokenize(t) for t in texts]
        flat = [s for sents in split for s in sents]
        back = self._translate(self._translate(flat, "en-de"), "de-en")
        out, pos = [], 0
        for sents in split:
            out.append(" ".join(back[pos:pos + len(sents)]))
            pos += len(sents)
        return out


def paraphrase_set(method, seed=42, log=print):
    """Paraphrase para_original and save para_<method> (same rows and labels)."""
    import torch

    from .data import nltk_ready
    nltk_ready("punkt_tab")
    original = load_set("para_original")
    start = time.time()
    if method == "dipper":
        torch.manual_seed(seed)
        dp = DipperParaphraser()
        texts = []
        for i, t in enumerate(original["text"]):
            texts.append(dp.paraphrase(t, lex_diversity=40, order_diversity=20, do_sample=True, top_p=0.75, top_k=None, max_length=512))
            if (i + 1) % 25 == 0:
                log(f"  dipper: {i + 1}/{len(original)} ({(time.time() - start) / 60:.1f} min)")
    elif method == "backtranslation":
        texts = BackTranslator().paraphrase_many(original["text"].tolist())
    else:
        raise ValueError(method)
    frame = _frame(texts, original["label"].to_numpy(), source_split=original["source_split"].to_numpy(),
                   source_index=original["source_index"].to_numpy())
    frame.to_pickle(path_of(f"para_{method}"))
    log(f"{method}: {len(frame)} paraphrases in {(time.time() - start) / 60:.1f} min")
    return frame


def _words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def paraphrase_quality(device=None):
    """Per pair: meaning (cosine of MiniLM sentence embeddings), lexical change (1 - unigram F1) and length ratio."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    original = load_set("para_original")
    name = "sentence-transformers/all-MiniLM-L6-v2"
    tok, model = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).to(device).eval()

    def embed(texts):
        vecs = []
        for start in range(0, len(texts), 64):
            batch = tok(texts[start:start + 64], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            with torch.inference_mode():
                h = model(**batch).last_hidden_state
            m = batch["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1)
            vecs.append(torch.nn.functional.normalize(v, dim=-1).cpu().numpy())
        return np.concatenate(vecs)

    base = embed(original["text"].tolist())
    rows = []
    for method in PARAPHRASE_METHODS:
        para = load_set(f"para_{method}")
        if para is None:
            continue
        sims = (base * embed(para["text"].tolist())).sum(1)
        for i, (a, b) in enumerate(zip(original["text"], para["text"])):
            wa, wb = _words(a), _words(b)
            overlap = sum((Counter(wa) & Counter(wb)).values())
            f1 = 2 * overlap / (len(wa) + len(wb)) if wa and wb else 0.0
            rows.append({"method": method, "item": i, "label": int(original["label"].iloc[i]), "cosine": float(sims[i]),
                         "lexical_change": 1 - f1, "length_ratio": len(wb) / max(1, len(wa))})
    return pd.DataFrame(rows)


def annotation_sheet(per_method=25, seed=0):
    """A sample of pairs for the team to judge by hand: does the paraphrase keep the label, and is it fluent?"""
    original = load_set("para_original")
    rng = np.random.default_rng(seed)
    rows = []
    for method in PARAPHRASE_METHODS:
        para = load_set(f"para_{method}")
        if para is None:
            continue
        for i in np.sort(rng.choice(len(original), per_method, replace=False)):
            rows.append({"method": method, "item": int(i), "gold": "positive" if original["label"].iloc[i] else "negative",
                         "original": original["text"].iloc[i], "paraphrase": para["text"].iloc[i],
                         "keeps_label (yes/no)": "", "fluent (yes/no)": "", "notes": ""})
    return pd.DataFrame(rows)
