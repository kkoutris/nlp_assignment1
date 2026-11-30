"""
LoRA fine-tuning with the conditional LM loss on the answer only.

The prompt is the zero-shot prompt (instruction, verbaliser, the review cut to max_review_tokens); the response is
the label word followed by the chat template's end-of-turn token. Only response tokens enter the loss: the tutorial's
script also trained on the prompt, i.e. taught the model to write reviews, and cut every example at 256 tokens,
which removes the answer from most IMDb reviews.

Training follows Projects 1 and 2: AdamW, early stopping on dev (the 2-class log-loss of the label-scoring classifier),
keeping the best adapter. Batches group reviews of similar length.
"""
import copy
import json
import time

import numpy as np
import torch

from . import prompts as P
from .config import MODELS
from .llm import LLM, p_positive

TARGETS = {
    "attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}

LORA_BASE = dict(r=8, alpha_ratio=2, dropout=0.05, targets="attn", lr=2e-4, weight_decay=0.0, batch_size=16,
                 max_epochs=1, evals_per_epoch=4, patience=3, warmup=0.06, max_review_tokens=1024)


def make_examples(llm, spec, texts, labels):
    words = P.label_words(spec)
    examples = []
    for text, y in zip(texts, labels):
        messages = P.build_messages(spec, llm.truncate(text, spec["max_review_tokens"]))
        examples.append((llm.prompt_ids(messages), llm.response_ids(messages, words[y])))
    return examples


def dev_prompts(llm, spec, texts):
    return [llm.prompt_ids(P.build_messages(spec, llm.truncate(t, spec["max_review_tokens"]))) for t in texts]


def length_grouped_batches(lengths, batch_size, rng):
    """Shuffled batches of similar length: sort within chunks of 50 batches, then shuffle the batches."""
    order = rng.permutation(len(lengths))
    batches = []
    for start in range(0, len(order), batch_size * 50):
        chunk = order[start:start + batch_size * 50]
        chunk = chunk[np.argsort(np.asarray(lengths)[chunk], kind="stable")]
        batches += [chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size)]
    return [batches[i] for i in rng.permutation(len(batches))]


def response_loss(model, llm, examples, ids):
    """Summed NLL of the response tokens of examples[ids] and the number of response tokens (one micro-batch)."""
    seqs = [examples[i][0] + examples[i][1] for i in ids]
    resp_lens = [len(examples[i][1]) for i in ids]
    input_ids, mask, positions = llm._left_pad(seqs)
    keep = max(resp_lens) + 1
    with torch.autocast(device_type=llm.device.type, dtype=torch.bfloat16, enabled=llm.device.type == "cuda"):
        logits = model(input_ids=input_ids, attention_mask=mask, position_ids=positions, logits_to_keep=keep).logits
    targets = input_ids[:, -keep + 1:]
    target_mask = torch.zeros_like(targets, dtype=torch.bool)
    for r, n in enumerate(resp_lens):
        target_mask[r, -n:] = True
    nll = torch.nn.functional.cross_entropy(logits[:, :-1].float().transpose(1, 2), targets, reduction="none")
    return (nll * target_mask).sum(), int(target_mask.sum())


def evaluate_dev(llm, spec, prompts, labels):
    out = llm.score(prompts, llm.label_token_ids(P.label_words(spec)))
    p = np.clip(p_positive(out["logp"]), 1e-7, 1 - 1e-7)
    labels = np.asarray(labels)
    return {"dev_loss": float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))),
            "dev_accuracy": float(((p > 0.5) == labels).mean()), "p_positive": p}


def train_lora(model_key, prompt_spec, lora_spec, train_texts, train_labels, dev_texts, dev_labels, seed, save_to=None, log=print):
    """
    Fit a LoRA adapter. Returns (llm with the best adapter loaded, info). info holds the per-evaluation history,
    the best evaluation, resource use (seconds, peak GPU memory, trainable parameters, tokens seen) and, if save_to
    is given, the adapter is saved there with info.json.
    """
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    spec = {**prompt_spec, "max_review_tokens": lora_spec["max_review_tokens"], "k": 0}
    start = time.time()
    llm = LLM(model_key)
    if llm.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = llm.model
    model.config.use_cache = False
    if MODELS[model_key]["checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    torch.manual_seed(seed)
    config = LoraConfig(r=lora_spec["r"], lora_alpha=lora_spec["alpha_ratio"] * lora_spec["r"], lora_dropout=lora_spec["dropout"],
                        target_modules=TARGETS[lora_spec["targets"]], bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, config)
    llm.model = model
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    examples = make_examples(llm, spec, train_texts, train_labels)
    lengths = [len(a) + len(b) for a, b in examples]
    dev_p = dev_prompts(llm, spec, dev_texts)
    rng = np.random.default_rng(seed)
    steps_per_epoch = int(np.ceil(len(examples) / lora_spec["batch_size"]))
    total_steps = steps_per_epoch * lora_spec["max_epochs"]
    eval_every = max(1, steps_per_epoch // lora_spec["evals_per_epoch"])
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lora_spec["lr"], weight_decay=lora_spec["weight_decay"])
    warmup = max(1, int(lora_spec["warmup"] * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, max(0.0, (total_steps - s) / max(1, total_steps - warmup))))
    micro = MODELS[model_key]["micro_batch"]
    log(f"LoRA {lora_spec}: {trainable:,} trainable of {total:,} parameters; {len(examples)} reviews, "
        f"{steps_per_epoch} steps per epoch, evaluation every {eval_every} steps")

    history, best, step, tokens_seen, bad_evals, stop = [], None, 0, 0, 0, False
    running = []
    for epoch in range(lora_spec["max_epochs"]):
        for batch in length_grouped_batches(lengths, lora_spec["batch_size"], rng):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            micro_batches = [batch[i:i + micro] for i in range(0, len(batch), micro)]
            n_tokens = sum(len(examples[i][1]) for i in batch)
            batch_loss = 0.0
            for mb in micro_batches:
                loss_sum, _ = response_loss(model, llm, examples, mb)
                (loss_sum / n_tokens).backward()
                batch_loss += loss_sum.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            step += 1
            tokens_seen += sum(lengths[i] for i in batch)
            running.append(batch_loss / n_tokens)
            if step % eval_every == 0 or step == total_steps:
                ev = evaluate_dev(llm, spec, dev_p, dev_labels)
                record = {"step": step, "epoch": step / steps_per_epoch, "train_loss": float(np.mean(running)),
                          "dev_loss": ev["dev_loss"], "dev_accuracy": ev["dev_accuracy"], "seconds": time.time() - start}
                running = []
                history.append(record)
                log(f"  step {step}/{total_steps} (epoch {record['epoch']:.2f}): train loss {record['train_loss']:.4f}, "
                    f"dev loss {record['dev_loss']:.4f}, dev accuracy {record['dev_accuracy']:.4f} ({record['seconds'] / 60:.1f} min)")
                if best is None or ev["dev_loss"] < best["dev_loss"]:
                    best = {**record, "state": copy.deepcopy({k: v.detach().cpu() for k, v in get_peft_model_state_dict(model).items()}),
                            "p_positive": ev["p_positive"]}
                    bad_evals = 0
                else:
                    bad_evals += 1
                    if bad_evals >= lora_spec["patience"]:
                        stop = True
                        break
        if stop:
            break

    set_peft_model_state_dict(model, best["state"])
    model.eval()
    info = {
        "model": model_key, "prompt_spec": spec, "lora_spec": lora_spec, "seed": seed, "train_reviews": len(examples),
        "history": history, "best_step": best["step"], "best_epoch": best["epoch"], "dev_loss": best["dev_loss"],
        "dev_accuracy": best["dev_accuracy"], "trainable_params": trainable, "total_params": total,
        "train_seconds": time.time() - start, "tokens_seen": tokens_seen, "steps": step,
        "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9 if llm.device.type == "cuda" else None,
        "gpu": torch.cuda.get_device_name(0) if llm.device.type == "cuda" else "cpu",
    }
    if save_to is not None:
        model.save_pretrained(str(save_to))
        (save_to / "info.json").write_text(json.dumps(info, indent=2))
        np.save(save_to / "dev_p_positive.npy", best["p_positive"])
    info["dev_p_positive"] = best["p_positive"]
    return llm, info
