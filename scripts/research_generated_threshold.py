"""Calibrate lexical-head thresholds on free-generated contexts.

The calibration prompts and held-out evaluation prompts are disjoint. Thresholds
are selected only from confidence quantiles observed during free generation;
held-out outputs report intervention rate and lexical/termination metrics.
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
import research_lexical_head as exp  # noqa: E402
from kinera.data import EOS, UNK_CHAR, UNK_SYL, PAD_SYL  # noqa: E402
from kinera.text_data import (  # noqa: E402
    _WORD_RE,
    build_text_sequences,
    load_blogset,
    split_sentences,
    split_texts,
    text_vocab,
)


CALIBRATION_PROMPTS = [
    "ontem ", "amanhã ", "durante ", "porque ", "minha ",
    "o mundo ", "a vida ", "ele disse ", "eu acho ", "por isso ",
    "muito ", "a cidade ", "dessa forma ", "no brasil ", "tudo ",
    "mas ", "assim ", "para ", "alguns ", "depois ",
]
EVALUATION_PROMPTS = [
    "hoje ", "o ", "a ", "eu ", "nas ", "com ", "se ", "não ",
    "meu ", "nós ", "pessoas ", "essa ", "uma ", "então ", "antes ",
    "faz ", "trabalho ", "pode ", "muitas ", "sobre ",
]
TARGET_SELECTION_RATES = (0.50, 0.25, 0.10)


def generate_free_with_confidences(model, char_vocab, syl_vocab, word_vocab,
                                   seed_text, syl_dict, seed, max_len=120):
    """Sample free text and collect head confidence at generated word starts."""
    rng = np.random.default_rng(seed)
    h, logits_c, logits_b, char_to_id, syl_to_id, last_syl = exp._warm(
        model, char_vocab, syl_vocab, seed_text)
    out = []
    confidences = []
    at_word_start = bool(seed_text and seed_text[-1].isspace())
    terminated = False
    current_syl_chars = []

    while len(out) < max_len:
        if at_word_start:
            z = h @ model.P["W_word"] + model.P["b_word"]
            z = z - z.max()
            p = np.exp(z)
            p /= p.sum()
            wid = int(p.argmax())
            confidences.append({"confidence": float(p[wid]),
                                "prediction": word_vocab[wid],
                                "known": word_vocab[wid] in syl_dict})
            at_word_start = False

        cid = exp._sample_id(logits_c, char_vocab, rng, 0.8, 20)
        ch = char_vocab[cid]
        if ch == EOS:
            terminated = True
            break
        out.append(ch)
        boundary = float(1.0 / (1.0 + np.exp(-logits_b[0]))) > 0.5
        current_syl_chars.append(ch)
        if boundary:
            last_syl = "".join(current_syl_chars)
            current_syl_chars = []
        h, logits_c, _, logits_b = model.step(
            h, cid, syl_to_id.get(last_syl, syl_to_id[UNK_SYL]))
        if ch.isspace():
            at_word_start = True

    text = "".join(out)
    words = _WORD_RE.findall(text)
    return ({"text": text, "terminated": terminated,
             "truncated": not terminated and len(out) >= max_len,
             "n_words": len(words),
             "known_words": sum(w in syl_dict for w in words),
             "word_head_count": 0, "open_char_count": 0}, confidences)


def make_thresholds(confidences):
    """Set thresholds to cover top 50%, 25%, and 10% of calibration scores."""
    values = np.asarray(confidences, dtype=float)
    if not len(values):
        return {f"top_{int(rate * 100)}pct": 1.1
                for rate in TARGET_SELECTION_RATES}
    return {
        f"top_{int(rate * 100)}pct": float(np.quantile(values, 1.0 - rate))
        for rate in TARGET_SELECTION_RATES
    }


def collect_free_calibration(model, char_vocab, syl_vocab, word_vocab,
                             syl_dict, seed):
    samples, confidences = [], []
    for i, prompt in enumerate(CALIBRATION_PROMPTS):
        sample, scores = generate_free_with_confidences(
            model, char_vocab, syl_vocab, word_vocab, prompt, syl_dict,
            seed + i, max_len=120)
        sample["prompt"] = prompt
        samples.append(sample)
        confidences.extend(scores)
    thresholds = make_thresholds([x["confidence"] for x in confidences])
    return {"prompts": CALIBRATION_PROMPTS,
            "free": exp._summarize_samples(samples),
            "head_confidence_count": len(confidences),
            "head_prediction_lexicon_rate": (
                sum(x["known"] for x in confidences) / max(len(confidences), 1)),
            "confidence_quantiles": {
                f"q{q}": float(np.quantile(
                    [x["confidence"] for x in confidences], q / 100))
                for q in (50, 75, 90)} if confidences else {},
            "thresholds": thresholds}


def evaluate_generated_thresholds(model, char_vocab, syl_vocab, word_vocab,
                                  syl_dict, thresholds, seed):
    results = {"prompts": EVALUATION_PROMPTS, "conditions": {}}
    for name, threshold in [("free", None), *thresholds.items()]:
        samples = []
        for i, prompt in enumerate(EVALUATION_PROMPTS):
            sample_seed = seed + i
            if threshold is None:
                sample, _ = generate_free_with_confidences(
                    model, char_vocab, syl_vocab, word_vocab, prompt, syl_dict,
                    sample_seed, max_len=120)
            else:
                sample = exp.generate_hybrid(
                    model, char_vocab, syl_vocab, word_vocab, syl_dict,
                    seed_text=prompt, max_len=120, temperature=0.8,
                    top_k=20, seed=sample_seed, word_threshold=threshold)
            sample["prompt"] = prompt
            samples.append(sample)
        results["conditions"][name] = exp._summarize_samples(samples)
    return results


def train_and_evaluate(seed, train, char_vocab, syl_vocab, word_vocab,
                       word_to_id, val, syl_dict, epochs):
    model = exp.LexicalAuxRNN(len(char_vocab), len(syl_vocab),
                              len(word_vocab), d=32, hidden=64,
                              seed=seed, word_weight=1.0)
    optimizer = exp.nn.Adam(model.params(), lr=0.01)
    rng = np.random.default_rng(seed)
    epoch_rows = []
    started = time.time()
    for epoch in range(epochs):
        tr = exp.run_epoch(model, train, optimizer, rng, training=True)
        va = exp.run_epoch(model, val, optimizer, rng, training=False)
        row = {"epoch": epoch + 1,
               **{f"train_{k}": v for k, v in tr.items()},
               **{f"val_{k}": v for k, v in va.items()}}
        epoch_rows.append(row)
        print(f"seed={seed} epoch={epoch + 1}/{epochs} "
              f"char_ce={va['char_loss']:.4f} "
              f"word_acc={va['word_acc']:.4f}", flush=True)

    calibration = collect_free_calibration(
        model, char_vocab, syl_vocab, word_vocab, syl_dict, seed + 3000)
    evaluation = evaluate_generated_thresholds(
        model, char_vocab, syl_vocab, word_vocab, syl_dict,
        calibration["thresholds"], seed + 6000)
    return {"seed": seed, "condition": "word_aux_1.0",
            "epochs": epoch_rows, "calibration": calibration,
            "evaluation": evaluation, "seconds": time.time() - started}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--n-train", type=int, default=5000)
    ap.add_argument("--word-vocab", type=int, default=512)
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    ap.add_argument("--out", type=Path,
                    default=ROOT / "research" / "results"
                            / "lexical_generated_thresholds.json")
    args = ap.parse_args()

    posts = load_blogset(ROOT / "data/raw/blogset/blogsetbr-exemplos.csv")
    train_posts, val_posts = split_texts(posts, n_val=200, seed=42)
    train_sents = [s for p in train_posts for s in split_sentences(p)][:args.n_train]
    val_sents = [s for p in val_posts for s in split_sentences(p)]
    syl_dict = dict(exp.load_words(ROOT / "data/raw/silabas_pt/syls.csv"))
    counts = Counter(w for s in train_sents for w in _WORD_RE.findall(s))
    word_vocab = [w for w, _ in counts.most_common(args.word_vocab)]
    word_to_id = {w: i for i, w in enumerate(word_vocab)}
    char_vocab, char_to_id, syl_vocab, syl_to_id = text_vocab(
        train_sents, syl_dict)
    train = exp.attach_word_targets(
        train_sents,
        build_text_sequences(train_sents, char_to_id, syl_to_id, syl_dict),
        word_to_id)
    val = exp.attach_word_targets(
        val_sents,
        build_text_sequences(val_sents, char_to_id, syl_to_id, syl_dict),
        word_to_id)
    report = {
        "protocol": {
            "question": "Do thresholds calibrated on free-generated contexts "
                        "make lexical-head interventions useful?",
            "train_posts": len(train_posts), "val_posts": len(val_posts),
            "train_sentences": len(train_sents), "val_sentences": len(val_sents),
            "train_tokens": sum(counts.values()),
            "word_vocab_size": len(word_vocab), "word_weight": 1.0,
            "epochs": args.epochs, "seeds": args.seeds,
            "split_seed": 42, "calibration_prompts": CALIBRATION_PROMPTS,
            "evaluation_prompts": EVALUATION_PROMPTS,
            "calibration": "free-generation confidence quantiles; no validation labels",
            "target_head_selection_rates": TARGET_SELECTION_RATES,
            "decode": {"temperature": 0.8, "top_k": 20, "max_len": 120}},
        "runs": [],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        report["runs"].append(train_and_evaluate(
            seed, train, char_vocab, syl_vocab, word_vocab, word_to_id,
            val, syl_dict, args.epochs))
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
