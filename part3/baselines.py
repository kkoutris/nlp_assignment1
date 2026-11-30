"""
The end-to-end systems of Projects 1 and 2, refitted fold by fold so they can be scored on the robustness sets.

The code is Project 1's and Project 2's (copied from their notebooks, unchanged where it matters), with the same
seeds, so a refitted fold model should reproduce the saved out-of-fold predictions: that is checked for every fold.

- p1-mlp_bow: Project 1's selected system (BPE 10k tokens, bag-of-words, one-hidden-layer SparseMLP)
- p2-pool:   Project 2's selected system (fastText, sentiment-aware stopword filter, mean pooling, fine-tuned)
- p2-rnn:    Project 2's GRU (frozen fastText, max readout, first 400 tokens)

Words that occur only in the robustness sets get their fastText vector if the table has one (appended after the
IMDb rows, so the IMDb rows and the unknown-word vector are exactly Project 2's), and <unk> otherwise.
"""
import copy
import hashlib
import json
import sys
import urllib.request
from collections import Counter
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn

from .config import P1_RESULTS, P2_RESULTS, ROOT, cache_dir

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASELINES = ("p1-mlp_bow", "p2-pool", "p2-rnn")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =====================================================================================================================
# Project 1: BPE bag-of-words, SparseMLP
# =====================================================================================================================
def p1_counts(texts, chunk_size=2000):
    """Project 1's encode_counts with its saved 10k BPE tokenizer. texts: lowercased (Project 1's cleaning)."""
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(P1_RESULTS / "tokenizers" / "bpe_10000.json"))
    indptr, indices = [0], []
    for start in range(0, len(texts), chunk_size):
        for encoding in tokenizer.encode_batch_fast(texts[start:start + chunk_size]):
            indices.extend(encoding.ids)
            indptr.append(len(indices))
    counts = sp.csr_matrix((np.ones(len(indices), dtype=np.float32), np.array(indices, dtype=np.int32), np.array(indptr)),
                           shape=(len(texts), tokenizer.get_vocab_size()))
    counts.sum_duplicates()
    return counts


class SparseBatches:
    """Project 1's batcher."""

    def __init__(self, X, y, batch_size, shuffle=False, seed=0):
        self.X, self.y = X.tocsr(), torch.as_tensor(y, dtype=torch.long)
        self.batch_size, self.shuffle = batch_size, shuffle
        self.generator = torch.Generator().manual_seed(seed)

    def __iter__(self):
        from nlp1_tutorial import smlp
        n = self.X.shape[0]
        order = torch.randperm(n, generator=self.generator) if self.shuffle else torch.arange(n)
        for start in range(0, n, self.batch_size):
            ids = order[start:start + self.batch_size]
            yield smlp.scipy_to_torch_sparse(self.X[ids.numpy()]), self.y[ids]


def p1_fit(X_train, y_train, X_dev, y_dev, hidden_dim, dropout, learning_rate, seed, weight_decay=1e-4, batch_size=64,
           max_epochs=30, patience=3):
    """Project 1's fit_mlp (one hidden layer), early stopping on dev loss."""
    from nlp1_tutorial import smlp
    torch.manual_seed(seed)
    model = smlp.SparseMLP(input_dim=X_train.shape[1], hidden_dim=hidden_dim, num_classes=2, dropout=dropout)
    criterion = nn.NLLLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    train_batches = SparseBatches(X_train, y_train, batch_size, shuffle=True, seed=seed)
    dev_batches = SparseBatches(X_dev, y_dev, 512)
    best_state, best_loss, best_epoch = None, float("inf"), -1
    for epoch in range(max_epochs):
        smlp.train_one_epoch(model, train_batches, optimizer, criterion)
        dev_metrics, _ = smlp.evaluate(model, dev_batches, criterion)
        if dev_metrics["loss"] < best_loss:
            best_loss, best_epoch = dev_metrics["loss"], epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return model, {"best_epoch": best_epoch, "dev_loss": best_loss}


@torch.no_grad()
def p1_p_positive(model, X):
    model.eval()
    out = [model(b).exp()[:, 1].numpy() for b, _ in SparseBatches(X, np.zeros(X.shape[0], dtype=np.int64), 512)]
    return np.concatenate(out)


# =====================================================================================================================
# Project 2: NLTK tokens, fastText, embed-and-pool and GRU
# =====================================================================================================================
FASTTEXT_URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-english/wiki-news-300d-1M.vec.zip"
NEGATIONS = {"not", "n't", "no", "never", "nothing", "nobody", "none", "neither", "nor", "nowhere", "cannot", "without", "hardly", "barely"}
CONTRAST = {"but", "however", "although", "though", "yet", "despite", "nevertheless", "nonetheless", "whereas", "except", "otherwise", "still"}
SENTIMENT_FUNCTION_WORDS = NEGATIONS | CONTRAST | {"very", "too", "most", "more", "only", "against", "few", "again", "so", "just"}


def _nltk_ready():
    from .data import nltk_ready
    return nltk_ready("punkt_tab", "stopwords")


@dataclass
class P2Corpus:
    words: list  # IMDb word types in Project 2's order, then words seen only in extra texts
    n_imdb: int  # number of IMDb word types
    ids: dict  # split name -> list of int32 arrays

    def counts(self, split="pool"):
        return np.bincount(np.concatenate(self.ids[split]), minlength=len(self.words))


def p2_corpus(data, extra_texts=None):
    """Project 2's tokenise_corpus, extended with extra texts (dict name -> lowercased texts)."""
    nltk = _nltk_ready()
    extra_texts = extra_texts or {}
    texts = {"pool": data.pool.keys, "dev": data.dev.keys, "test": data.test.keys}
    fingerprint = hashlib.md5("\n".join(t for s in list(texts.values()) + list(extra_texts.values()) for t in s).encode()).hexdigest()[:12]
    path = cache_dir("baselines") / f"p2-tokens-{fingerprint}.npz"
    names = list(texts) + list(extra_texts)
    if path.exists():
        saved = np.load(path, allow_pickle=False)
        ids = {n: np.split(saved[f"{n}_flat"], saved[f"{n}_offsets"]) for n in names}
        return P2Corpus(words=saved["words"].tolist(), n_imdb=int(saved["n_imdb"]), ids=ids)
    tokens = {n: [nltk.word_tokenize(t) for t in ts] for n, ts in {**texts, **extra_texts}.items()}
    pool_counts = Counter(t for review in tokens["pool"] for t in review)
    all_counts = Counter(t for n in texts for review in tokens[n] for t in review)
    words = sorted(all_counts, key=lambda w: (-pool_counts[w], -all_counts[w], w))
    extra = sorted({t for n in extra_texts for review in tokens[n] for t in review} - set(words))
    index = {w: i for i, w in enumerate(words + extra)}
    ids = {n: [np.array([index[t] for t in review], dtype=np.int32) for review in tokens[n]] for n in names}
    arrays = {"words": np.array(words + extra), "n_imdb": len(words)}
    for n in names:
        lengths = [len(r) for r in ids[n]]
        arrays[f"{n}_flat"] = np.concatenate(ids[n]) if sum(lengths) else np.zeros(0, np.int32)
        arrays[f"{n}_offsets"] = np.cumsum(lengths)[:-1]
    np.savez_compressed(path, **arrays)
    return P2Corpus(words=words + extra, n_imdb=len(words), ids=ids)


def fasttext_rows(corpus: P2Corpus):
    """
    (vectors, rows): the embedding matrix and, for every corpus word id, its row (1 = unknown).
    IMDb rows are Project 2's exactly (fastText file order, first casing wins, <unk> = mean of the IMDb rows);
    rows for extra words follow.
    """
    key = hashlib.md5("\n".join(corpus.words).encode()).hexdigest()[:8]
    cached = cache_dir("embeddings") / f"fasttext-part3-{key}.npz"
    if cached.exists():
        saved = np.load(cached)
        return saved["vectors"], saved["rows"]
    from nlp2_tutorial import clslib
    download = cache_dir("downloads") / "wiki-news-300d-1M.vec.zip"
    if not download.exists():
        print(f"Downloading {FASTTEXT_URL} ...", flush=True)
        urllib.request.urlretrieve(FASTTEXT_URL, download.with_suffix(".part"))
        download.with_suffix(".part").rename(download)
    keep_main, keep_extra = set(corpus.words[:corpus.n_imdb]), set(corpus.words[corpus.n_imdb:])
    main_words, main_vecs, extra_words, extra_vecs = [], [], [], []
    for line_number, line in enumerate(clslib.read_lines_from_file(str(download))):
        if line_number == 0:
            continue
        word, _, rest = line.partition(" ")
        word = word.lower()
        target = (main_words, main_vecs, keep_main) if word in keep_main else (extra_words, extra_vecs, keep_extra) if word in keep_extra else None
        if target is None:
            continue
        values = rest.split()
        if len(values) != 300:
            continue
        target[2].discard(word)
        target[0].append(word)
        target[1].append(np.array(values, dtype=np.float32))
    vectors = np.stack([np.zeros(300, np.float32)] * 2 + main_vecs + extra_vecs)
    vectors[1] = np.stack(main_vecs).mean(axis=0)
    row_of = {w: i + 2 for i, w in enumerate(main_words + extra_words)}
    rows = np.array([row_of.get(w, 1) for w in corpus.words], dtype=np.int32)
    np.savez(cached, vectors=vectors, rows=rows)
    return vectors, rows


def p2_filters(words):
    nltk = _nltk_ready()
    stop = set(nltk.corpus.stopwords.words("english"))
    return {
        "all": np.ones(len(words), dtype=bool),
        "no-stopwords-but-sentiment": np.array([w not in stop or w in SENTIMENT_FUNCTION_WORDS for w in words]),
    }


def p2_sequences(ids_list, rows, keep):
    """Project 2's sequences(): table rows of each review's tokens after the filter (never empty)."""
    return [rows[ids[keep[ids]]] if keep[ids].any() else np.array([1], dtype=np.int32) for ids in ids_list]


class PoolEncoder(nn.Module):
    def __init__(self, embedding_matrix, pooling="mean", freeze_embeddings=True, padding_idx=0):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(embedding_matrix, freeze=freeze_embeddings, padding_idx=padding_idx)
        self.pooling = pooling
        self.enc_dim = embedding_matrix.shape[1] * (2 if pooling == "meanmax" else 1)

    def forward(self, x):
        e = self.embedding(x)
        valid = x.ne(self.embedding.padding_idx).unsqueeze(-1)
        total = (e * valid).sum(1)
        if self.pooling == "sum":
            return total
        mean = total / valid.sum(1).clamp_min(1)
        if self.pooling == "mean":
            return mean
        maximum = e.masked_fill(~valid, float("-inf")).max(1).values
        return maximum if self.pooling == "max" else torch.cat([mean, maximum], -1)


class RecurrentEncoder(nn.Module):
    def __init__(self, embedding_matrix, hidden_size, cell="lstm", bidirectional=False, readout="last", word_dropout=0.0,
                 freeze_embeddings=True, padding_idx=0):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(embedding_matrix, freeze=freeze_embeddings, padding_idx=padding_idx)
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        dim = embedding_matrix.shape[1]
        self.forward_rnn = rnn(dim, hidden_size, batch_first=True)
        self.backward_rnn = rnn(dim, hidden_size, batch_first=True) if bidirectional else None
        self.readout, self.word_dropout = readout, word_dropout
        self.enc_dim = hidden_size * (2 if bidirectional else 1)

    def _encode(self, rnn, x, lengths, valid):
        e = self.embedding(x)
        if self.training and self.word_dropout > 0:
            dropped = (torch.rand(x.shape, device=x.device) < self.word_dropout) & valid
            e = e.masked_fill(dropped.unsqueeze(-1), 0.0)
        states, _ = rnn(e)
        if self.readout == "last":
            return states[torch.arange(len(x), device=x.device), lengths - 1]
        return states.masked_fill(~valid.unsqueeze(-1), float("-inf")).max(1).values

    def forward(self, x):
        valid = x.ne(self.embedding.padding_idx)
        lengths = valid.sum(1).clamp_min(1)
        h = self._encode(self.forward_rnn, x, lengths, valid)
        if self.backward_rnn is None:
            return h
        positions = torch.arange(x.shape[1], device=x.device)
        source = (lengths.unsqueeze(1) - 1 - positions).clamp_min(0)
        reversed_x = torch.where(valid, x.gather(1, source), self.embedding.padding_idx)
        return torch.cat([h, self._encode(self.backward_rnn, reversed_x, lengths, valid)], -1)


def p2_build_model(config, vectors):
    from nlp2_tutorial import clslib
    matrix = torch.tensor(vectors)
    assert config["init"] == "pretrained"
    if config["encoder"] == "pool":
        assert config["train_embeddings"], "frozen embed-and-pool used precomputed vectors in Project 2"
        encoder = PoolEncoder(matrix, config["pooling"], freeze_embeddings=not config["train_embeddings"])
    else:
        encoder = RecurrentEncoder(matrix, config["hidden_size"], cell=config["encoder"], bidirectional=config["bidirectional"],
                                   readout=config["readout"], word_dropout=config["word_dropout"],
                                   freeze_embeddings=not config["train_embeddings"])
    h1, h2 = config["hidden"]
    return clslib.SoftmaxRegressor(hidden_size1=h1, hidden_size2=h2, num_classes=2, encoder=encoder, dropout=config["dropout"])


def _truncate(ids, max_len, side):
    if max_len is None or len(ids) <= max_len:
        return ids
    if side == "head":
        return ids[:max_len]
    if side == "tail":
        return ids[-max_len:]
    head = max_len // 4
    return np.concatenate([ids[:head], ids[len(ids) - (max_len - head):]])


class Batches:
    """Project 2's batcher (sequences only)."""

    def __init__(self, X, y, batch_size, shuffle=False, seed=0, max_len=None, truncation="head"):
        self.y = np.asarray(y, dtype=np.int64)
        self.X = [_truncate(x, max_len, truncation) for x in X]
        self.lengths = np.array([len(x) for x in self.X])
        self.batch_size, self.shuffle = batch_size, shuffle
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.y)

    def _batch_ids(self):
        n, size = len(self.y), self.batch_size
        order = self.rng.permutation(n) if self.shuffle else np.arange(n)
        batches = []
        for start in range(0, n, size * 50):
            chunk = order[start:start + size * 50]
            chunk = chunk[np.argsort(self.lengths[chunk], kind="stable")]
            batches += [chunk[i:i + size] for i in range(0, len(chunk), size)]
        return [batches[i] for i in self.rng.permutation(len(batches))] if self.shuffle else batches

    def __iter__(self):
        for ids in self._batch_ids():
            x = np.zeros((len(ids), int(self.lengths[ids].max())), dtype=np.int64)
            for r, i in enumerate(ids):
                x[r, :self.lengths[i]] = self.X[i]
            yield ids, torch.from_numpy(x), torch.from_numpy(self.y[ids])


def _run_epoch(model, batches, device, optimizer=None, clip=None):
    criterion = nn.NLLLoss(reduction="sum")
    model.train(optimizer is not None)
    logprobs, total = np.zeros((len(batches), 2), dtype=np.float32), 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for ids, x, y in batches:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if optimizer is not None:
                optimizer.zero_grad()
                (loss / len(ids)).backward()
                if clip:
                    nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
            total += loss.item()
            logprobs[ids] = out.detach().cpu().numpy()
    return total / len(batches), float((logprobs.argmax(1) == batches.y).mean()), logprobs


def p2_fit(config, vectors, X_train, y_train, X_dev, y_dev, seed, device=DEVICE):
    """Project 2's fit(): early stopping on dev loss, keeping the best trainable state."""
    torch.manual_seed(seed)
    model = p2_build_model(config, vectors).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=config["lr"], weight_decay=config["weight_decay"])
    seq = {"max_len": config.get("max_len"), "truncation": config.get("truncation", "head")}
    train_batches = Batches(X_train, y_train, config["batch_size"], shuffle=True, seed=seed, **seq)
    dev_batches = Batches(X_dev, y_dev, 256, **seq)
    best = None
    for epoch in range(config["max_epochs"]):
        _run_epoch(model, train_batches, device, optimizer, config.get("clip"))
        dev_loss, dev_accuracy, _ = _run_epoch(model, dev_batches, device)
        if best is None or dev_loss < best["dev_loss"]:
            best = {"epoch": epoch, "dev_loss": dev_loss, "dev_accuracy": dev_accuracy,
                    "state": {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}}
        elif epoch - best["epoch"] >= config["patience"]:
            break
    model.load_state_dict(best["state"], strict=False)
    return model, {"best_epoch": best["epoch"], "dev_loss": best["dev_loss"], "dev_accuracy": best["dev_accuracy"]}


def p2_p_positive(model, config, X):
    seq = {"max_len": config.get("max_len"), "truncation": config.get("truncation", "head")}
    logprobs = _run_epoch(model, Batches(X, np.zeros(len(X)), 256, **seq), next(model.parameters()).device)[2]
    return np.exp(logprobs[:, 1])


# =====================================================================================================================
# One interface for the three systems
# =====================================================================================================================
class BaselineInputs:
    """Inputs of a baseline for the pool, dev and every extra text set (prepared once)."""

    def __init__(self, system, data, extra_texts):
        self.system = system
        if system == "p1-mlp_bow":
            self.params = json.loads((P1_RESULTS / "test_results.json").read_text())["params"]
            self.X = {"pool": p1_counts(data.pool.keys), "dev": p1_counts(data.dev.keys)}
            for name, texts in extra_texts.items():
                self.X[name] = p1_counts(texts)
        else:
            self.config = json.loads((P2_RESULTS / "cv_systems.json").read_text())[system.removeprefix("p2-")]
            corpus = p2_corpus(data, extra_texts)
            self.vectors, rows = fasttext_rows(corpus)
            keep = p2_filters(corpus.words)[self.config["filter"]]
            self.X = {name: p2_sequences(ids, rows, keep) for name, ids in corpus.ids.items() if name != "test"}

    def subset(self, name, idx):
        X = self.X[name]
        return X[idx] if isinstance(X, sp.spmatrix) else [X[i] for i in idx]

    def fit(self, train_ids, y_train, y_dev, seed):
        if self.system == "p1-mlp_bow":
            return p1_fit(self.subset("pool", train_ids), y_train, self.X["dev"], y_dev, seed=seed, **self.params)
        return p2_fit(self.config, self.vectors, self.subset("pool", train_ids), y_train, self.X["dev"], y_dev, seed)

    def p_positive(self, model, name, idx=None):
        X = self.X[name] if idx is None else self.subset(name, idx)
        if self.system == "p1-mlp_bow":
            return p1_p_positive(model, X)
        return p2_p_positive(model, self.config, X)
