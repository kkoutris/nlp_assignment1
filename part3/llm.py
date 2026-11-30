"""
An instruction-tuned LLM as a classifier.

Two ways to read a class off the model:
- label scoring (our default): one forward pass; at the start of the answer, compare the probability of the two
  label words. Every review gets a valid label and a probability, which selective prediction can use.
- generation (the tutorial's way): decode a short answer, greedily or by sampling, and parse a label word out of
  it. Answers that name no label are invalid.
"""
import re
import time

import numpy as np
import torch

from .config import MODELS

LLAMA_DATE = "26 Jul 2024"  # Llama's chat template writes today's date into every prompt unless it is fixed


class LLM:
    def __init__(self, model_key, adapter=None, device=None, dtype=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.key, self.spec = model_key, MODELS[model_key]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = dtype or (torch.bfloat16 if self.device.type == "cuda" else torch.float32)
        self.tok = AutoTokenizer.from_pretrained(self.spec["hf_id"])
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(self.spec["hf_id"], dtype=self.dtype).to(self.device)
        if adapter is not None:
            self.load_adapter(adapter)
        self.model.eval()

    def load_adapter(self, path):
        from peft import PeftModel
        base = self.model.unload() if isinstance(self.model, PeftModel) else self.model  # removes the old LoRA layers
        self.model = PeftModel.from_pretrained(base, str(path)).to(self.device)
        self.model.eval()

    def unload_adapter(self):
        if hasattr(self.model, "unload"):
            self.model = self.model.unload()

    # ---------------------------------------------------------------- text and prompts
    def encode(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def lengths(self, texts, batch=2000):
        out = []
        for start in range(0, len(texts), batch):
            out += [len(ids) for ids in self.tok(texts[start:start + batch], add_special_tokens=False)["input_ids"]]
        return np.array(out)

    def truncate(self, text, max_tokens):
        """Keep a quarter of the budget from the start and the rest from the end (verdicts are often at the end)."""
        if max_tokens is None:
            return text
        ids = self.encode(text)
        if len(ids) <= max_tokens:
            return text
        head = max_tokens // 4
        return self.tok.decode(ids[:head]).rstrip() + " [...] " + self.tok.decode(ids[len(ids) - (max_tokens - head):]).lstrip()

    def _template(self, messages, add_generation_prompt):
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt,
                                            date_string=LLAMA_DATE)

    def prompt_ids(self, messages):
        return self.encode(self._template(messages, True))

    def response_ids(self, messages, answer):
        """Token ids of the assistant's answer as the chat template writes it (label word + end-of-turn)."""
        prompt = self._template(messages, True)
        full = self._template(messages + [{"role": "assistant", "content": answer}], False)
        assert full.startswith(prompt), "chat template does not extend the generation prompt"
        return self.encode(full[len(prompt):])

    def label_token_ids(self, words):
        return label_token_ids(self.tok, words)

    # ---------------------------------------------------------------- label scoring
    def _batches(self, lengths, budget, max_batch=256):
        order = np.argsort(-np.asarray(lengths), kind="stable")
        batch, longest = [], 0
        for i in order:
            longest = max(longest, lengths[i])
            if batch and (len(batch) + 1) * longest > budget or len(batch) >= max_batch:
                yield batch
                batch, longest = [], lengths[i]
            batch.append(i)
        if batch:
            yield batch

    def _left_pad(self, seqs):
        width = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), width), self.tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for r, s in enumerate(seqs):
            ids[r, width - len(s):] = torch.tensor(s)
            mask[r, width - len(s):] = 1
        positions = (mask.cumsum(-1) - 1).clamp(min=0)
        return ids.to(self.device), mask.to(self.device), positions.to(self.device)

    @torch.inference_mode()
    def score(self, prompts, class_ids, token_budget=None, progress=None):
        """
        prompts: token id lists. class_ids: per class, the token ids that start its label word.
        Returns logp [n, classes] (log-probability mass of each class's tokens at the answer position),
        label_mass [n] (total probability of all label tokens) and top_token [n] (the model's most likely token).
        """
        budget = token_budget or self.spec["score_tokens"]
        lengths = np.array([len(p) for p in prompts])
        logp = np.zeros((len(prompts), len(class_ids)), dtype=np.float32)
        mass, top = np.zeros(len(prompts), dtype=np.float32), np.zeros(len(prompts), dtype=np.int64)
        all_ids = sorted({i for ids in class_ids for i in ids})
        was_training = self.model.training
        self.model.eval()
        done, start = 0, time.time()
        for batch in self._batches(lengths, budget):
            ids, mask, positions = self._left_pad([prompts[i] for i in batch])
            logits = self.model(input_ids=ids, attention_mask=mask, position_ids=positions, logits_to_keep=1).logits[:, -1, :]
            lp = torch.log_softmax(logits.float(), dim=-1)
            for c, cids in enumerate(class_ids):
                logp[batch, c] = torch.logsumexp(lp[:, cids], dim=-1).cpu().numpy()
            mass[batch] = torch.logsumexp(lp[:, all_ids], dim=-1).exp().cpu().numpy()
            top[batch] = lp.argmax(-1).cpu().numpy()
            done += len(batch)
            if progress and (done == len(prompts) or done // 2000 != (done - len(batch)) // 2000):
                print(f"  {progress}: {done}/{len(prompts)} ({time.time() - start:.0f}s)", flush=True)
        self.model.train(was_training)
        return {"logp": logp, "label_mass": mass, "top_token": top}

    # ---------------------------------------------------------------- generation
    @torch.inference_mode()
    def generate(self, prompts, max_new_tokens=8, do_sample=False, temperature=1.0, top_p=1.0,
                 num_return_sequences=1, seed=0, batch_size=32):
        """Decoded answers: a list (one per prompt) of lists (num_return_sequences strings)."""
        from transformers import set_seed
        set_seed(seed)
        out = [None] * len(prompts)
        order = np.argsort([-len(p) for p in prompts], kind="stable")
        for start in range(0, len(prompts), batch_size):
            batch = order[start:start + batch_size]
            ids, mask, _ = self._left_pad([prompts[i] for i in batch])
            kwargs = dict(max_new_tokens=max_new_tokens, do_sample=do_sample, num_return_sequences=num_return_sequences,
                          pad_token_id=self.tok.pad_token_id)
            if do_sample:
                kwargs.update(temperature=temperature, top_p=top_p, top_k=0)
            else:
                kwargs.update(temperature=None, top_p=None, top_k=None)
            gen = self.model.generate(input_ids=ids, attention_mask=mask, **kwargs)
            texts = self.tok.batch_decode(gen[:, ids.shape[1]:], skip_special_tokens=True)
            for r, i in enumerate(batch):
                out[i] = texts[r * num_return_sequences:(r + 1) * num_return_sequences]
        return out


def label_token_ids(tokenizer, words):
    """For each class, the first tokens of the ways its label word can start an answer; ids shared by classes removed."""
    per_class = []
    for w in words:
        variants = {w, " " + w, w.capitalize(), " " + w.capitalize()}
        per_class.append({tokenizer(v, add_special_tokens=False)["input_ids"][0] for v in variants})
    shared = set.intersection(*per_class)
    return [sorted(ids - shared) for ids in per_class]


def parse_answer(text, words):
    """Class index of the first label word in a generated answer, or -1 if there is none."""
    if all(len(w) == 1 for w in words):  # letters: case-sensitive, standing alone or in brackets
        match = re.search(r"(?<![A-Za-z])(" + "|".join(map(re.escape, words)) + r")(?![A-Za-z])", text)
        return words.index(match.group(1)) if match else -1
    match = re.search(r"\b(" + "|".join(map(re.escape, words)) + r")\b", text, flags=re.IGNORECASE)
    return [w.lower() for w in words].index(match.group(1).lower()) if match else -1


def p_positive(logp):
    """Probability of the positive class, renormalised over the two label words."""
    return 1.0 / (1.0 + np.exp(-(logp[:, 1] - logp[:, 0])))
