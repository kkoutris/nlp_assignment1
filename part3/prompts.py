"""
Prompts: instruction, label words (verbaliser), demonstrations and their format.

A prompt specification is a plain dict, so it can be saved, compared and used as a key:
    instruction, verbalizer, k, selection, order, demo_format, max_review_tokens, demo_max_tokens
"""
import numpy as np

INSTRUCTIONS = {  # simplest first
    "minimal": "Classify the sentiment of the movie review.",
    "tutorial": "You are a bot that predicts the sentiment of a movie review.",
    "imdb": ("You will read a movie review from IMDb. Decide whether the reviewer's overall verdict on the film is "
             "positive or negative. Reviews often mix praise and criticism, summarise the plot or use irony: "
             "judge the reviewer's overall opinion of the film."),
    "critic": "You are an experienced film critic. Read the review and decide whether its author liked the film.",
}

# Label words in class order (0 = negative, 1 = positive) and the sentence that tells the model how to answer.
VERBALIZERS = {
    "pos-neg": dict(words=("negative", "positive"), line="Answer with one word: positive or negative."),
    "good-bad": dict(words=("bad", "good"), line="Answer with one word: good or bad."),
    "letters": dict(words=("A", "B"), line="The options are: (A) negative, (B) positive. Answer with the letter only."),
    "yes-no": dict(words=("no", "yes"), line="Did the reviewer like the film? Answer yes or no."),
}

# Semantically equivalent instructions, for the robustness test (used with the chosen verbaliser).
INSTRUCTION_PARAPHRASES = [
    "Decide whether the following movie review is positive or negative.",
    "Read the film review below and tell whether the reviewer's opinion of the film is positive or negative.",
    "Is the sentiment of this movie review positive or negative?",
    "Classify this IMDb review by the reviewer's overall opinion of the film: positive or negative.",
    "Here is a review of a movie. Determine whether its author liked or disliked the film, that is, whether the review is positive or negative.",
]

BASE_SPEC = dict(instruction="minimal", verbalizer="pos-neg", k=0, selection="random", order="alternating",
                 demo_format="chat", max_review_tokens=1024, demo_max_tokens=256)


def label_words(spec):
    return VERBALIZERS[spec["verbalizer"]]["words"]


def system_message(spec, instruction_text=None):
    instruction = instruction_text or INSTRUCTIONS[spec["instruction"]]
    return f"{instruction} {VERBALIZERS[spec['verbalizer']]['line']}"


def user_message(text):
    return f"Review: {text}"


def build_messages(spec, text, demos=(), instruction_text=None):
    """
    Chat messages for one review. demos: [(review text, label)], already truncated and ordered.
    demo_format "chat": each demonstration is a user turn and an assistant turn (the chat models' native format);
    "inline": the demonstrations are listed in the system message, as in the tutorial.
    """
    words = label_words(spec)
    system = system_message(spec, instruction_text)
    messages = []
    if demos and spec["demo_format"] == "inline":
        examples = "\n\n".join(f"{user_message(t)}\nAnswer: {words[y]}" for t, y in demos)
        system += f"\n\nHere are some examples:\n\n{examples}"
    messages.append({"role": "system", "content": system})
    if demos and spec["demo_format"] == "chat":
        for t, y in demos:
            messages += [{"role": "user", "content": user_message(t)}, {"role": "assistant", "content": words[y]}]
    messages.append({"role": "user", "content": user_message(text)})
    return messages


class DemoSelector:
    """
    Chooses k demonstrations (k/2 per class) from a candidate set of labelled reviews.
    random: the same random demonstrations for every query (one draw per seed), as in the tutorial;
    short: the same, among the shortest reviews (cheaper prompts, but less typical reviews);
    similar: per query, the most similar candidates of each class by TF-IDF cosine similarity.
    """

    SHORT_TOKENS = 120

    def __init__(self, keys, labels, token_lengths, candidate_ids):
        self.keys, self.labels = keys, np.asarray(labels)
        self.lengths = np.asarray(token_lengths)
        self.candidates = np.asarray(candidate_ids)
        self._tfidf = None

    def fixed(self, k, strategy, rng):
        pool = self.candidates
        if strategy == "short":
            pool = pool[self.lengths[pool] <= self.SHORT_TOKENS]
        chosen = []
        for label in (0, 1):
            of_class = pool[self.labels[pool] == label]
            chosen.append(rng.choice(of_class, k // 2, replace=False))
        return chosen  # [negative ids, positive ids]

    def similar(self, k, query_keys, chunk=512):
        """[negative ids, positive ids] per query, most similar first."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        if self._tfidf is None:
            vectorizer = TfidfVectorizer(sublinear_tf=True, min_df=2)
            matrix = vectorizer.fit_transform([self.keys[i] for i in self.candidates])
            self._tfidf = (vectorizer, matrix)
        vectorizer, matrix = self._tfidf
        cand_labels = self.labels[self.candidates]
        out = []
        for start in range(0, len(query_keys), chunk):
            sims = (vectorizer.transform(query_keys[start:start + chunk]) @ matrix.T).toarray()
            for row in sims:
                per_class = []
                for label in (0, 1):
                    s = np.where(cand_labels == label, row, -np.inf)
                    top = np.argpartition(-s, k // 2)[:k // 2]
                    per_class.append(self.candidates[top[np.argsort(-s[top])]])
                out.append(per_class)
        return out


def order_demos(neg_ids, pos_ids, order, rng):
    """Order demonstrations. alternating: classes alternate, random first class;
    pos-last: all negatives, then all positives; neg-last: the reverse.
    Lists are given most relevant first; the most relevant end up closest to the query."""
    neg, pos = list(neg_ids)[::-1], list(pos_ids)[::-1]
    if order == "pos-last":
        return [(i, 0) for i in neg] + [(i, 1) for i in pos]
    if order == "neg-last":
        return [(i, 1) for i in pos] + [(i, 0) for i in neg]
    first = int(rng.integers(2))
    seq = []
    for a, b in zip(neg, pos):
        seq += [(b, 1), (a, 0)] if first else [(a, 0), (b, 1)]
    return seq
