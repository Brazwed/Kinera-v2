"""Ablation of an auxiliary next-word head on the text RNN.

The character RNN and a control model have identical parameters and initial
weights. The only difference is whether the word head's loss is added to the
shared recurrent state. This is research code; it does not change checkpoints
or the production model.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kinera import nn  # noqa: E402
from kinera.data import (  # noqa: E402
    BOS, EOS, PAD_SYL, UNK_CHAR, UNK_SYL, load_words,
)
from kinera.rnn import (  # noqa: E402
    RNNModel,
    _batches,
    clip_grads,
    collate,
    generate_rnn,
)
from kinera.text_data import (  # noqa: E402
    _WORD_RE,
    build_text_sequences,
    load_blogset,
    split_sentences,
    split_texts,
    text_vocab,
)


class LexicalAuxRNN(RNNModel):
    """RNN with a classifier applied only at known word-start positions."""

    def __init__(self, n_char, n_syl, n_word, d=32, hidden=64, seed=0,
                 word_weight=0.0):
        super().__init__(n_char, n_syl, d=d, hidden=hidden, seed=seed)
        rng = np.random.default_rng(seed + 9001)
        limit = (6.0 / (hidden + n_word)) ** 0.5
        self.P["W_word"] = rng.uniform(-limit, limit, size=(hidden, n_word))
        self.P["b_word"] = np.zeros(n_word)
        self.G["W_word"] = np.zeros_like(self.P["W_word"])
        self.G["b_word"] = np.zeros_like(self.P["b_word"])
        self._pairs = [(self.P[k], self.G[k]) for k in self.P]
        self.word_weight = float(word_weight)

    def forward(self, x_in, x_syl, word_mask):
        logits = super().forward(x_in, x_syl)
        rows, cols = np.where(word_mask)
        states = self._cache["hs"][rows, cols]
        word_logits = states @ self.P["W_word"] + self.P["b_word"]
        self._cache["word_rows"] = rows
        self._cache["word_cols"] = cols
        self._cache["word_states"] = states
        return (*logits, word_logits)

    def loss_and_grad(self, logits, targets, mask,
                      weights=(1.0, 0.7, 0.3)):
        base_total, losses, dbase = super().loss_and_grad(
            logits[:3], targets, mask, weights=weights)
        y = targets["y_word"][targets["word_mask"]]
        if len(y):
            lw, dw, probs = nn.cross_entropy(logits[3], y)
            acc = float((probs.argmax(axis=1) == y).mean())
            losses["word_loss"] = float(lw)
            losses["word_acc"] = acc
            losses["word_count"] = int(len(y))
        else:
            lw = 0.0
            dw = np.zeros_like(logits[3])
            losses["word_loss"] = 0.0
            losses["word_acc"] = 0.0
            losses["word_count"] = 0
        self._cache["word_dlogits"] = self.word_weight * dw
        total = base_total + self.word_weight * lw
        losses["loss"] = float(total)
        return total, losses, dbase

    def backward(self, dlogits, mask):
        d_c, d_s, d_b = dlogits
        cache = self._cache
        inp, hs = cache["inp"], cache["hs"]
        rows, cols = cache["word_rows"], cache["word_cols"]
        dw = cache["word_dlogits"]
        P, G = self.P, self.G
        G["W_word"] += cache["word_states"].T @ dw
        G["b_word"] += dw.sum(axis=0)
        word_dh = dw @ P["W_word"].T

        G["W_char"] += np.einsum("bth,btc->hc", hs, d_c)
        G["b_char"] += d_c.sum(axis=(0, 1))
        G["W_syl"] += np.einsum("bth,bts->hs", hs, d_s)
        G["b_syl"] += d_s.sum(axis=(0, 1))
        G["W_bound"] += np.einsum("bth,bt->h", hs, d_b[:, :, 0])[:, None]
        G["b_bound"] += d_b.sum(axis=(0, 1))

        dh_next = np.zeros((hs.shape[0], self.hidden))
        for t in range(hs.shape[1] - 1, -1, -1):
            valid = mask[:, t]
            dh = (d_c[:, t, :] @ P["W_char"].T
                  + d_s[:, t, :] @ P["W_syl"].T
                  + d_b[:, t, :] @ P["W_bound"].T
                  + dh_next)
            if len(rows):
                at_t = cols == t
                dh[rows[at_t]] += word_dh[at_t]
            if not valid.any():
                continue
            h_t = hs[:, t, :]
            dtanh = np.zeros_like(dh)
            dtanh[valid] = dh[valid] * (1.0 - h_t[valid] ** 2)
            h_prev = hs[:, t - 1, :] if t > 0 else np.zeros_like(h_t)
            G["W_xh"] += inp[:, t, :][valid].T @ dtanh[valid]
            G["W_hh"] += h_prev[valid].T @ dtanh[valid]
            G["b_h"] += dtanh[valid].sum(axis=0)
            d_inp = dtanh @ P["W_xh"].T
            np.add.at(G["emb_char"], cache["x_in"][valid, t],
                      d_inp[valid, :self.d])
            np.add.at(G["emb_syl"], cache["x_syl"][valid, t],
                      d_inp[valid, self.d:])
            dh_next = np.where(valid[:, None],
                               dtanh @ P["W_hh"].T, dh)


def attach_word_targets(sentences, seqs, word_to_id):
    out = []
    for sentence, seq in zip(sentences, seqs):
        y = np.full(seq["length"], -1, dtype=np.int64)
        for m in _WORD_RE.finditer(sentence):
            # State at t sees the preceding character/space and predicts
            # sentence[t], so word-start t is the next-word prediction point.
            y[m.start()] = word_to_id.get(m.group(0), -1)
        out.append({**seq, "y_word": y})
    return out


def collate_lexical(seqs):
    batch = collate(seqs)
    y_word = np.full(batch["mask"].shape, -1, dtype=np.int64)
    for i, seq in enumerate(seqs):
        y_word[i, :seq["length"]] = seq["y_word"]
    batch["y_word"] = y_word
    batch["word_mask"] = (y_word >= 0) & batch["mask"]
    return batch


def run_epoch(model, seqs, optimizer, rng, batch_size=64, training=True):
    totals = Counter()
    counts = Counter()
    batches = _batches(seqs, batch_size, rng) if training else (
        seqs[i:i + batch_size] for i in range(0, len(seqs), batch_size))
    for group in batches:
        batch = collate_lexical(group)
        model._cache["mask"] = batch["mask"]
        if training:
            model.zero_grad()
        logits = model.forward(batch["x_in"], batch["x_syl"],
                               batch["word_mask"])
        _, losses, dlogits = model.loss_and_grad(logits, batch,
                                                 batch["mask"])
        if training:
            model.backward(dlogits, batch["mask"])
            clip_grads(model)
            optimizer.step()
        n_char = int(batch["mask"].sum())
        n_word = int(batch["word_mask"].sum())
        for k, value in losses.items():
            if k == "word_count":
                continue
            n = n_word if k.startswith("word_") else n_char
            totals[k] += float(value) * n
            counts[k] += n
    return {k: totals[k] / max(counts[k], 1) for k in totals}


def sample_lexical_rate(model, char_vocab, syl_vocab, syl_dict, seed):
    prompts = ["hoje ", "o ", "a ", "eu ", "quando "]
    samples = []
    for i, prompt in enumerate(prompts):
        text = generate_rnn(model, char_vocab, syl_vocab, seed_text=prompt,
                            max_len=120, temperature=0.8, top_k=20,
                            seed=seed + i)
        words = _WORD_RE.findall(text)
        samples.append({"prompt": prompt, "text": text,
                        "n_words": len(words),
                        "known_words": sum(w in syl_dict for w in words)})
    n_words = sum(s["n_words"] for s in samples)
    known = sum(s["known_words"] for s in samples)
    return {"word_count": n_words, "known_word_count": known,
            "lexical_rate": known / max(n_words, 1), "samples": samples}


def _sample_id(logits, char_vocab, rng, temperature=0.8, top_k=20,
              allowed=None):
    scores = logits.copy()
    if UNK_CHAR in char_vocab:
        scores[char_vocab.index(UNK_CHAR)] = -np.inf
    if allowed is not None:
        keep_allowed = np.zeros(len(scores), dtype=bool)
        keep_allowed[list(allowed)] = True
        scores[~keep_allowed] = -np.inf
    if temperature <= 0:
        return int(np.argmax(scores))
    scaled = scores / temperature
    if top_k is not None and top_k < len(scaled):
        valid = np.flatnonzero(np.isfinite(scaled))
        if len(valid) > top_k:
            keep = valid[np.argpartition(-scaled[valid], top_k - 1)[:top_k]]
            mask = np.zeros_like(scaled, dtype=bool)
            mask[keep] = True
            scaled[~mask] = -np.inf
    probs = np.exp(scaled - np.max(scaled[np.isfinite(scaled)]))
    probs[~np.isfinite(scaled)] = 0.0
    probs /= probs.sum()
    return int(rng.choice(len(probs), p=probs))


def _warm(model, char_vocab, syl_vocab, seed_text):
    char_to_id = {c: i for i, c in enumerate(char_vocab)}
    syl_to_id = {s: i for i, s in enumerate(syl_vocab)}
    h = np.zeros(model.hidden)
    last_syl = PAD_SYL
    feed = [char_to_id[BOS]] + [char_to_id[c] for c in seed_text.lower()
                                if c in char_to_id]
    lc = lb = None
    for cid in feed:
        h, lc, _, lb = model.step(
            h, cid, syl_to_id.get(last_syl, syl_to_id[UNK_SYL]))
    return h, lc, lb, char_to_id, syl_to_id, last_syl


def _word_confidences(model, seqs, batch_size=64):
    confidences, correct = [], []
    for i in range(0, len(seqs), batch_size):
        batch = collate_lexical(seqs[i:i + batch_size])
        model._cache["mask"] = batch["mask"]
        logits = model.forward(batch["x_in"], batch["x_syl"],
                               batch["word_mask"])[3]
        if not len(logits):
            continue
        z = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(z)
        probs /= probs.sum(axis=1, keepdims=True)
        pred = probs.argmax(axis=1)
        confidences.extend(probs.max(axis=1).tolist())
        correct.extend((pred == batch["y_word"][batch["word_mask"]]).tolist())
    return np.asarray(confidences), np.asarray(correct, dtype=bool)


def calibrate_word_threshold(model, val, target_precision=0.60):
    conf, correct = _word_confidences(model, val)
    if not len(conf):
        return {"threshold": 1.1, "precision": 0.0, "coverage": 0.0}
    order = np.argsort(-conf)
    sorted_conf = conf[order]
    cumulative_correct = np.cumsum(correct[order])
    last_of_tie = np.r_[sorted_conf[1:] != sorted_conf[:-1], True]
    candidate_idx = np.flatnonzero(last_of_tie)
    precision = cumulative_correct[candidate_idx] / (candidate_idx + 1)
    eligible = candidate_idx[precision >= target_precision]
    if not len(eligible):
        return {"threshold": 1.1, "precision": 0.0, "coverage": 0.0}
    i = int(eligible[-1])
    return {"threshold": float(sorted_conf[i]),
            "precision": float(cumulative_correct[i] / (i + 1)),
            "coverage": float((i + 1) / len(conf))}


def generate_hybrid(model, char_vocab, syl_vocab, word_vocab, syl_dict,
                    seed_text="", max_len=120, temperature=0.8, top_k=20,
                    seed=0, word_threshold=0.0):
    """Use the word head at word starts; low-confidence words stay open-char."""
    rng = np.random.default_rng(seed)
    h, logits_c, logits_b, char_to_id, syl_to_id, last_syl = _warm(
        model, char_vocab, syl_vocab, seed_text)
    out = []
    word_selected = word_fallback = 0
    terminated = False
    current_syl_chars = []

    def feed_char(ch):
        nonlocal h, logits_c, logits_b, last_syl, current_syl_chars
        cid = char_to_id.get(ch, char_to_id.get(UNK_CHAR))
        h, logits_c_new, _, logits_b_new = model.step(
            h, cid, syl_to_id.get(last_syl, syl_to_id[UNK_SYL]))
        logits_c, logits_b = logits_c_new, logits_b_new

    while len(out) < max_len:
        char_id = _sample_id(logits_c, char_vocab, rng, temperature, top_k)
        ch = char_vocab[char_id]
        if ch == EOS:
            terminated = True
            break
        word_logits = h @ model.P["W_word"] + model.P["b_word"]
        z = word_logits - word_logits.max()
        p = np.exp(z)
        p /= p.sum()
        word_id = int(p.argmax())
        if p[word_id] >= word_threshold:
            word = word_vocab[word_id]
            if len(out) + len(word) + 1 > max_len:
                break
            out.extend(word)
            word_selected += 1
            final_syls = syl_dict.get(word)
            current_syl_chars = []
            if final_syls:
                for syl in final_syls:
                    for c in syl:
                        feed_char(c)
                    last_syl = syl
            else:
                for c in word:
                    feed_char(c)
            out.append(" ")
            feed_char(" ")
            continue

        word_fallback += 1
        while len(out) < max_len:
            if ch == EOS:
                terminated = True
                break
            out.append(ch)
            boundary = (float(1.0 / (1.0 + np.exp(-logits_b[0]))) > 0.5)
            current_syl_chars.append(ch)
            if boundary:
                last_syl = "".join(current_syl_chars)
                current_syl_chars = []
            feed_char(ch)
            if ch.isspace():
                break
            char_id = _sample_id(logits_c, char_vocab, rng,
                                 temperature, top_k)
            ch = char_vocab[char_id]
        if terminated:
            break
    text = "".join(out)
    words = _WORD_RE.findall(text)
    return {"text": text, "terminated": terminated,
            "truncated": not terminated and len(out) >= max_len,
            "n_words": len(words),
            "known_words": sum(w in syl_dict for w in words),
            "word_head_count": word_selected,
            "open_char_count": word_fallback}


def _build_trie(words):
    root = {}
    for word in words:
        node = root
        for ch in word:
            node = node.setdefault(ch, {})
        node[None] = True
    return root


def generate_trie(model, char_vocab, syl_vocab, trie, syl_dict,
                  seed_text="", max_len=120, temperature=0.8, top_k=20,
                  seed=0):
    """Character decoding restricted to dictionary prefixes and completions."""
    rng = np.random.default_rng(seed)
    h, logits_c, logits_b, char_to_id, syl_to_id, last_syl = _warm(
        model, char_vocab, syl_vocab, seed_text)
    out, current, current_syl_chars = [], "", []
    node = trie
    terminated = False
    n_completed = 0
    while len(out) < max_len:
        allowed = [char_to_id[ch] for ch in node if ch is not None
                   and ch in char_to_id]
        if None in node:
            if " " in char_to_id:
                allowed.append(char_to_id[" "])
            if n_completed:
                allowed.append(char_to_id[EOS])
        if not allowed:
            break
        nxt = _sample_id(logits_c, char_vocab, rng, temperature, top_k,
                         allowed=allowed)
        ch = char_vocab[nxt]
        if ch == EOS:
            terminated = True
            break
        out.append(ch)
        if ch == " ":
            final_syls = syl_dict.get(current)
            if final_syls:
                last_syl = final_syls[-1]
            n_completed += 1
            current = ""
            current_syl_chars = []
            node = trie
            h, logits_c, _, logits_b = model.step(
                h, nxt, syl_to_id.get(last_syl, syl_to_id[UNK_SYL]))
            continue
        boundary = (float(1.0 / (1.0 + np.exp(-logits_b[0]))) > 0.5)
        current += ch
        if boundary:
            current_syl_chars.append(ch)
            last_syl = "".join(current_syl_chars)
            current_syl_chars = []
        else:
            current_syl_chars.append(ch)
        node = node[ch]
        h, logits_c, _, logits_b = model.step(
            h, nxt, syl_to_id.get(last_syl, syl_to_id[UNK_SYL]))
    text = "".join(out)
    words = _WORD_RE.findall(text)
    return {"text": text, "terminated": terminated,
            "truncated": not terminated and len(out) >= max_len,
            "n_words": len(words),
            "known_words": sum(w in syl_dict for w in words),
            "word_head_count": 0, "open_char_count": 0}


def _summarize_samples(samples):
    n_words = sum(s["n_words"] for s in samples)
    valid = sum(s["known_words"] for s in samples)
    bigrams = [tuple(words[i:i + 2])
               for s in samples for words in [_WORD_RE.findall(s["text"])]
               for i in range(len(words) - 1)]
    unique_words = sum(len(set(_WORD_RE.findall(s["text"])))
                       for s in samples)
    unique_bigrams = sum(len({tuple(words[i:i + 2])
                             for i in range(len(words) - 1)})
                         for s in samples
                         for words in [_WORD_RE.findall(s["text"])])
    return {
        "word_count": n_words,
        "known_word_count": valid,
        "lexical_rate": valid / max(n_words, 1),
        "word_repeat_rate": 1.0 - unique_words / max(n_words, 1),
        "repeated_bigram_rate": 1.0 - unique_bigrams / max(len(bigrams), 1),
        "terminated_count": sum(s["terminated"] for s in samples),
        "truncated_count": sum(s["truncated"] for s in samples),
        "word_head_count": sum(s.get("word_head_count", 0) for s in samples),
        "open_char_count": sum(s.get("open_char_count", 0) for s in samples),
        "samples": samples,
    }


def evaluate_decoders(model, char_vocab, syl_vocab, word_vocab, syl_dict,
                      val, seed):
    """Evaluate free, confidence-gated hybrid, and trie constrained modes."""
    threshold = calibrate_word_threshold(model, val)
    prompts = ["hoje ", "o ", "a ", "eu ", "quando "]
    words = [w for w in syl_dict
             if _WORD_RE.fullmatch(w) and all(ch in char_vocab for ch in w)]
    trie = _build_trie(words)
    results = {"threshold": threshold}
    for mode in ("free", "hybrid", "trie"):
        samples = []
        for i, prompt in enumerate(prompts):
            s = seed + i
            if mode == "free":
                text = generate_rnn(model, char_vocab, syl_vocab,
                                    seed_text=prompt, max_len=120,
                                    temperature=0.8, top_k=20, seed=s)
                words = _WORD_RE.findall(text)
                sample = {"prompt": prompt, "text": text,
                          "terminated": len(text) < 120,
                          "truncated": len(text) >= 120,
                          "n_words": len(words),
                          "known_words": sum(w in syl_dict for w in words),
                          "word_head_count": 0, "open_char_count": 0}
            elif mode == "hybrid":
                sample = generate_hybrid(
                    model, char_vocab, syl_vocab, word_vocab, syl_dict,
                    seed_text=prompt, max_len=120, seed=s,
                    word_threshold=threshold["threshold"])
                sample["prompt"] = prompt
            else:
                sample = generate_trie(
                    model, char_vocab, syl_vocab, trie, syl_dict,
                    seed_text=prompt, max_len=120, seed=s)
                sample["prompt"] = prompt
            samples.append(sample)
        results[mode] = _summarize_samples(samples)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--n-train", type=int, default=5000)
    ap.add_argument("--word-vocab", type=int, default=512)
    ap.add_argument("--weights", type=float, nargs="+", default=[0.5, 1.0])
    ap.add_argument("--seeds", type=int, nargs="+",
                    default=[11, 22, 33, 44, 55])
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--out", type=Path,
                    default=ROOT / "research" / "results"
                            / "lexical_head_5epoch.json")
    args = ap.parse_args()

    blogset_csv = ROOT / "data/raw/blogset/blogsetbr-exemplos.csv"
    syl_csv = ROOT / "data/raw/silabas_pt/syls.csv"
    posts = load_blogset(blogset_csv)
    train_posts, val_posts = split_texts(posts, n_val=200, seed=42)
    train_sents = [s for p in train_posts for s in split_sentences(p)]
    val_sents = [s for p in val_posts for s in split_sentences(p)]
    train_sents = train_sents[:args.n_train]
    syl_dict = dict(load_words(syl_csv))

    counts = Counter(w for s in train_sents for w in _WORD_RE.findall(s))
    word_vocab = [w for w, _ in counts.most_common(args.word_vocab)]
    word_to_id = {w: i for i, w in enumerate(word_vocab)}
    n_train_tokens = sum(counts.values())
    coverage = sum(counts[w] for w in word_vocab) / max(n_train_tokens, 1)
    char_vocab, char_to_id, syl_vocab, syl_to_id = text_vocab(
        train_sents, syl_dict)
    train = attach_word_targets(
        train_sents,
        build_text_sequences(train_sents, char_to_id, syl_to_id, syl_dict),
        word_to_id)
    val = attach_word_targets(
        val_sents,
        build_text_sequences(val_sents, char_to_id, syl_to_id, syl_dict),
        word_to_id)
    val_words = sum(1 for s in val for y in s["y_word"] if y >= 0)
    all_val_words = sum(len(_WORD_RE.findall(s)) for s in val_sents)

    report = {
        "protocol": {"posts": len(posts), "train_sentences": len(train_sents),
                     "val_sentences": len(val_sents),
                     "train_tokens": n_train_tokens,
                     "word_vocab_size": len(word_vocab),
                     "word_vocab_train_token_coverage": coverage,
                     "word_vocab_val_token_coverage": val_words / max(all_val_words, 1),
                     "epochs": args.epochs, "seeds": args.seeds,
                     "word_weights": args.weights,
                     "eval_every": args.eval_every,
                     "batch_size": 64, "lr": 0.01,
                     "split_seed": 42, "decode": {"temperature": 0.8,
                     "top_k": 20, "max_len": 120}},
        "runs": [],
    }
    for seed in args.seeds:
        conditions = [("control", 0.0)] + [
            (f"word_aux_{weight:g}", weight) for weight in args.weights]
        for condition, weight in conditions:
            model = LexicalAuxRNN(len(char_vocab), len(syl_vocab),
                                  len(word_vocab), d=32, hidden=64,
                                  seed=seed, word_weight=weight)
            optimizer = nn.Adam(model.params(), lr=0.01)
            rng = np.random.default_rng(seed)
            epochs = []
            start = time.time()
            for epoch in range(args.epochs):
                tr = run_epoch(model, train, optimizer, rng, training=True)
                row = {"epoch": epoch + 1,
                       **{f"train_{k}": v for k, v in tr.items()}}
                should_eval = ((epoch + 1) % args.eval_every == 0
                               or epoch + 1 == args.epochs)
                if should_eval:
                    va = run_epoch(model, val, optimizer, rng, training=False)
                    row.update({f"val_{k}": v for k, v in va.items()})
                    print(f"seed={seed} {condition} epoch={epoch + 1} "
                          f"char_ce={va['char_loss']:.4f} "
                          f"char_acc={va['char_acc']:.4f} "
                          f"word_ce={va['word_loss']:.4f} "
                          f"word_acc={va['word_acc']:.4f}", flush=True)
                else:
                    print(f"seed={seed} {condition} epoch={epoch + 1} "
                          f"train_char_ce={tr['char_loss']:.4f} "
                          f"train_word_acc={tr['word_acc']:.4f}", flush=True)
                epochs.append(row)
            generated = evaluate_decoders(
                model, char_vocab, syl_vocab, word_vocab, syl_dict, val,
                seed=seed + 500)
            report["runs"].append({"seed": seed, "condition": condition,
                                   "epochs": epochs,
                                   "generation": generated,
                                   "seconds": time.time() - start})
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, ensure_ascii=False,
                                           indent=2), encoding="utf-8")
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                        encoding="utf-8")


if __name__ == "__main__":
    main()
