"""
IMDb exactly as in Projects 1 and 2: the same cleaning, deduplication, dev split and folds.

Projects 1 and 2 lowercased every review. LLMs read cased text, so each review also keeps a cased version
(the first raw copy, with only the <br /> markup and extra whitespace removed). `keys` are the lowercased
texts of Projects 1 and 2 and identify the same reviews.
"""
import pickle
import re
import sys
from dataclasses import dataclass

import numpy as np

from .config import CACHE, NUM_FOLDS, DEV_SIZE, P1_RESULTS, ROOT, SEEDS, cache_dir

_LINE_BREAK = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)
_WHITESPACE = re.compile(r"\s+")


def clean_cased(text: str) -> str:
    """Drop the <br /> markup and normalise whitespace, keeping case."""
    return _WHITESPACE.sub(" ", _LINE_BREAK.sub(" ", text)).strip()


def clean_text(text: str) -> str:
    """Projects 1 and 2's cleaning: clean_cased, then lowercase."""
    return clean_cased(text).lower()


@dataclass
class Split:
    texts: list  # cased, for the LLMs
    keys: list  # lowercased, as Projects 1 and 2 saw them
    labels: np.ndarray


@dataclass
class ImdbData:
    pool: Split  # cross-validation
    dev: Split  # tuning and early stopping
    test: Split  # used once for the selected system; afterwards only for robustness analysis

    def split(self, name) -> Split:
        return getattr(self, name)


def _unique_cleaned(texts, labels):
    """Clean, keep one copy of each text; drop texts seen with conflicting labels. Same order as Project 1."""
    seen = {}
    for text, label in zip(texts, labels):
        entry = seen.setdefault(clean_text(text), [set(), clean_cased(text)])
        entry[0].add(label)
    return {key: (next(iter(ls)), cased) for key, (ls, cased) in seen.items() if len(ls) == 1}


def load_imdb(dev_size=DEV_SIZE, seed=0) -> ImdbData:
    path = CACHE / "imdb_part3.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    from datasets import load_dataset
    from sklearn.model_selection import train_test_split

    ds = load_dataset("mteb/imdb")
    train = _unique_cleaned(ds["train"]["text"], ds["train"]["label"])
    test = _unique_cleaned(ds["test"]["text"], ds["test"]["label"])
    for key in [k for k in test if k in train]:
        del test[key]

    train_keys = list(train)
    train_labels = np.array([train[k][0] for k in train_keys], dtype=np.int64)
    pool_ids, dev_ids = train_test_split(np.arange(len(train_keys)), test_size=dev_size, stratify=train_labels, random_state=seed)

    def make(keys, table, ids=None):
        keys = keys if ids is None else [keys[i] for i in ids]
        return Split(texts=[table[k][1] for k in keys], keys=keys, labels=np.array([table[k][0] for k in keys], dtype=np.int64))

    data = ImdbData(pool=make(train_keys, train, pool_ids), dev=make(train_keys, train, dev_ids), test=make(list(test), test))
    cache_dir()
    with open(path, "wb") as f:
        pickle.dump(data, f)
    return data


def _tutorial_experiment():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from nlp1_tutorial import experiment
    return experiment


def fold_ids(data: ImdbData, seed: int):
    """{fold: (training ids, validation ids)} into the pool, from the tutorial's splitter (as in Projects 1 and 2)."""
    experiment = _tutorial_experiment()
    folds = experiment.cross_validation_split(list(zip(data.pool.keys, data.pool.labels)), k=NUM_FOLDS, seed=seed)
    return {f: (np.array(fold["training_ids"], dtype=int), np.array(fold["validation_ids"], dtype=int)) for f, fold in folds.items()}


def all_folds(data: ImdbData):
    """[(seed, fold, training ids, validation ids)] in the order of Projects 1 and 2."""
    return [(seed, fold, tr, va) for seed in SEEDS for fold, (tr, va) in fold_ids(data, seed).items()]


def check_against_project1(data: ImdbData):
    """The splits must be Project 1's: same sizes, and the same 15 validation folds."""
    assert (len(data.pool.keys), len(data.dev.keys), len(data.test.keys)) == (22402, 2500, 24676), "split sizes differ from Project 1"
    assert all(t.lower() == k for split in (data.pool, data.dev, data.test) for t, k in zip(split.texts, split.keys))
    for seed, fold, _, val_ids in all_folds(data):
        saved = np.load(P1_RESULTS / "cv_predictions" / f"mlp_bow_s{seed}_f{fold}.npz")
        assert np.array_equal(saved["ids"], val_ids), f"seed {seed}, fold {fold} differs from Project 1"
        assert np.array_equal(saved["ids"], val_ids)
    return True


RATING = re.compile(r"\b\d{1,2}(?:\.\d)?\s?(?:/|out of)\s?10\b", flags=re.IGNORECASE)  # Projects 1 and 2's definition


def nltk_ready(*resources):
    """Import NLTK with the given data packages downloaded. Recent NLTK runs its tokenisers' regular expressions under a
    5-second guard against pathological patterns; on a busy machine a long review can hit it. Our patterns are NLTK's
    own Treebank and Punkt ones, so the guard is relaxed to 10 minutes (the tokens are unchanged)."""
    import nltk
    try:
        import nltk.redos
        nltk.redos.DEFAULT_TIMEOUT = 600.0
    except ImportError:  # older NLTK: no guard
        pass
    paths = {"punkt_tab": "tokenizers/punkt_tab", "stopwords": "corpora/stopwords", "opinion_lexicon": "corpora/opinion_lexicon"}
    for resource in resources:
        try:
            nltk.data.find(paths[resource])
        except LookupError:
            nltk.download(resource, quiet=True)
    return nltk
