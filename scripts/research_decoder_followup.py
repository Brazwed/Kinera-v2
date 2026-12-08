"""Test practical syllable seeding and length-normalized lexicon decoding.

Training contexts/seeds share a fixed word split and training setup. Decoding
is evaluated on distinct held-out three-character prefixes. No production
generator code is modified; variants here are research-only.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kinera.data import (  # noqa: E402
    BOS, EOS, PAD_SYL, UNK_CHAR, UNK_SYL, build_examples, build_vocabs,
    load_words, split_words,
)
from kinera.generate import generate  # noqa: E402
from kinera.model import HybridModel  # noqa: E402
from kinera.train import evaluate, train_model  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "data/raw/silabas_pt/syls.csv"


def _probabilities(logits, char_vocab):
    logits = logits.copy()
    if UNK_CHAR in char_vocab:
        logits[char_vocab.index(UNK_CHAR)] = -np.inf
    shifted = logits - np.max(logits)
    probs = np.exp(shifted)
    return probs / probs.sum()


def _oracle_syllable_state(word, syls, prefix_len, syl_to_id):
    """State just before decoding, from the held-out word's annotation."""
    pos = 0
    last_syl = PAD_SYL
    partial = ""
    for syl in syls:
        end = pos + len(syl)
        if end <= prefix_len:
            last_syl = syl
        else:
            partial = syl[:max(0, prefix_len - pos)]
            break
        pos = end
    return syl_to_id.get(last_syl, syl_to_id[UNK_SYL]), list(partial)


def _lexicon_syllable_state(prefix, candidates, syl_to_id):
    """Infer initial syllable state by majority vote among matching words."""
    states = []
    for word, syls in candidates:
        if not word.startswith(prefix):
            continue
        state = _oracle_syllable_state(word, syls, len(prefix), syl_to_id)
        states.append((state[0], tuple(state[1])))
    if not states:
        return None, 0.0, 0
    counts = Counter(states)
    (last_id, partial), votes = counts.most_common(1)[0]
    return (last_id, list(partial)), votes / len(states), len(states)


def _decode_aligned(model, char_vocab, syl_vocab, prefix, max_len,
                    initial_state=None):
    """Greedy decode with boundary applied to the char it labels.

    `initial_state` is either None (PAD/no known partial syllable) or the
    oracle (last completed syllable id, partial current syllable chars).
    """
    char_to_id = {c: i for i, c in enumerate(char_vocab)}
    syl_to_id = {s: i for i, s in enumerate(syl_vocab)}
    context = [BOS] * model.ctx
    for char in prefix:
        context.append(char if char in char_to_id else UNK_CHAR)
    context = context[-model.ctx:]
    last_syl = PAD_SYL
    partial = []
    if initial_state is not None:
        last_id, partial = initial_state
        last_syl = syl_vocab[last_id]

    out = []
    eos = False
    for _ in range(max_len):
        x_char = np.array([[char_to_id[c] for c in context]], dtype=np.int64)
        x_syl = np.array([syl_to_id.get(last_syl, syl_to_id[UNK_SYL])],
                         dtype=np.int64)
        logits_char, _, logits_bound = model.forward(x_char, x_syl)
        char = char_vocab[int(np.argmax(_probabilities(
            logits_char[0], char_vocab)))]
        if char == EOS:
            eos = True
            break

        # y_bound[t] is 1 when the NEXT emitted character starts a syllable.
        starts_syllable = bool(
            model.use_syllable and logits_bound is not None
            and 1.0 / (1.0 + np.exp(-float(logits_bound[0]))) > 0.5)
        if starts_syllable:
            if partial:
                completed = "".join(partial)
                last_syl = completed if completed in syl_to_id else UNK_SYL
            partial = [char]
        else:
            partial.append(char)
        out.append(char)
        context = (context + [char])[-model.ctx:]
    return {"word": prefix + "".join(out), "suffix": "".join(out),
            "eos": eos, "truncated": not eos, "length": len(out)}


def _lexicon_map(words, prefix_len):
    by_prefix = defaultdict(list)
    for word, syls in words:
        if len(word) >= prefix_len:
            by_prefix[word[:prefix_len]].append((word, syls))
    return by_prefix


def _score_lexicon_candidates(model, candidates, prefix, char_vocab,
                              syl_vocab):
    """Return MAP lexicon word using model log-probability through EOS.

    Candidate syllable annotations provide the syllable state used at each
    position. Scores are batched across candidate token positions.
    """
    char_to_id = {c: i for i, c in enumerate(char_vocab)}
    syl_to_id = {s: i for i, s in enumerate(syl_vocab)}
    pad_id = syl_to_id[PAD_SYL]
    unk_syl_id = syl_to_id[UNK_SYL]
    eligible = [(w, syls) for w, syls in candidates
                if w.startswith(prefix) and all(c in char_to_id for c in w)]
    if not eligible:
        return None

    rows = []
    row_to_candidate = []
    candidate_to_word = []
    for ci, (word, syls) in enumerate(eligible):
        candidate_to_word.append(word)
        starts, pos = [], 0
        for syl in syls:
            starts.append(pos)
            pos += len(syl)
        for t in range(len(prefix), len(word) + 1):
            chars = [BOS] * max(0, model.ctx - t) + list(word[max(0, t-model.ctx):t])
            # If t exceeds ctx, the window is the final ctx characters.
            chars = chars[-model.ctx:]
            syl_id = pad_id
            for start, syl in zip(starts, syls):
                if start + len(syl) <= t:
                    syl_id = syl_to_id.get(syl, unk_syl_id)
            target = word[t] if t < len(word) else EOS
            rows.append(([char_to_id.get(c, char_to_id[UNK_CHAR]) for c in chars],
                         syl_id, char_to_id[target]))
            row_to_candidate.append(ci)

    scores = np.zeros(len(eligible), dtype=np.float64)
    for base in range(0, len(rows), 8192):
        chunk = rows[base:base + 8192]
        x_char = np.asarray([r[0] for r in chunk], dtype=np.int64)
        x_syl = np.asarray([r[1] for r in chunk], dtype=np.int64)
        targets = np.asarray([r[2] for r in chunk], dtype=np.int64)
        logits, _, _ = model.forward(x_char, x_syl)
        logits = logits.astype(np.float64)
        logits[:, char_to_id[UNK_CHAR]] = -np.inf
        logits -= np.max(logits, axis=1, keepdims=True)
        log_probs = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
        vals = log_probs[np.arange(len(chunk)), targets]
        for offset, (ci, score) in enumerate(zip(row_to_candidate[base:base+len(chunk)], vals)):
            scores[ci] += score

    lengths = np.asarray([len(word) - len(prefix) + 1
                          for word in candidate_to_word], dtype=np.float64)
    choices = {}
    for alpha, name in ((0.0, "raw"), (0.5, "len_norm_05"),
                        (1.0, "len_norm_10")):
        adjusted = scores / np.power(lengths, alpha)
        best = int(np.argmax(adjusted))
        choices[name] = {
            "word": candidate_to_word[best], "eos": True,
            "truncated": False,
            "length": len(candidate_to_word[best]) - len(prefix),
            "candidate_count": len(eligible),
            "log_probability": float(scores[best]),
            "ranking_score": float(adjusted[best]),
        }
    return choices


def _summarize(mode, outputs, targets, lexicon, prefix_len):
    words = [o["word"] for o in outputs]
    return {
        "mode": mode,
        "count": len(outputs),
        "unique_prefixes": len({target[:prefix_len] for target in targets}),
        "lexicon_hit_rate": sum(w in lexicon for w in words) / max(1, len(words)),
        "exact_target_rate": sum(w == target for w, target in zip(words, targets)) / max(1, len(words)),
        "eos_rate": sum(o["eos"] for o in outputs) / max(1, len(outputs)),
        "truncation_rate": sum(o["truncated"] for o in outputs) / max(1, len(outputs)),
        "mean_generated_chars": float(np.mean([o["length"] for o in outputs])) if outputs else 0.0,
    }


def _select_unique_prefixes(val_words, samples, prefix_len, char_vocab):
    selected, seen = [], set()
    known_chars = set(char_vocab)
    for item in val_words:
        if not all(char in known_chars for char in item[0]):
            continue
        prefix = item[0][:prefix_len]
        if len(prefix) < prefix_len or prefix in seen:
            continue
        selected.append(item)
        seen.add(prefix)
        if len(selected) >= samples:
            break
    if len(selected) < samples:
        raise ValueError(f"only {len(selected)} unique prefixes available; "
                         f"requested {samples}")
    return selected


def evaluate_decoders(model, char_vocab, syl_vocab, val_words, lex_words,
                      samples, max_len, prefix_len):
    lexicon = {w for w, _ in lex_words}
    lex_by_prefix = _lexicon_map(lex_words, prefix_len)
    candidates = _select_unique_prefixes(val_words, samples, prefix_len,
                                         char_vocab)
    targets = [w for w, _ in candidates]
    legacy, aligned_pad, aligned_oracle, aligned_lexicon_seed = [], [], [], []
    syl_to_id = {s: i for i, s in enumerate(syl_vocab)}
    for word, syls in candidates:
        prefix = word[:prefix_len]
        suffix = generate(model, char_vocab, syl_vocab, seed_text=prefix,
                          max_len=max_len, temperature=0, seed=0)
        ended = len(suffix) < max_len
        legacy.append({"word": prefix + suffix, "suffix": suffix,
                       "eos": ended, "truncated": not ended,
                       "length": len(suffix)})
        aligned_pad.append(_decode_aligned(model, char_vocab, syl_vocab,
                                           prefix, max_len))
        initial = _oracle_syllable_state(word, syls, len(prefix), syl_to_id)
        aligned_oracle.append(_decode_aligned(model, char_vocab, syl_vocab,
                                              prefix, max_len, initial))
        inferred, consensus, candidate_count = _lexicon_syllable_state(
            prefix, lex_by_prefix.get(prefix, []), syl_to_id)
        inferred_output = _decode_aligned(model, char_vocab, syl_vocab,
                                          prefix, max_len, inferred)
        inferred_output["state_consensus"] = consensus
        inferred_output["state_candidates"] = candidate_count
        aligned_lexicon_seed.append(inferred_output)

    # Cache constrained MAP once per distinct prompt, then score all held-out
    # prefixes against that same deterministic lexicon completion.
    constrained_by_prefix = {}
    for prefix in dict.fromkeys(w[:prefix_len] for w, _ in candidates):
        constrained_by_prefix[prefix] = _score_lexicon_candidates(
            model, lex_by_prefix.get(prefix, []), prefix, char_vocab, syl_vocab)
    constrained_raw = [constrained_by_prefix[w[:prefix_len]]["raw"]
                       for w, _ in candidates]
    constrained_05 = [constrained_by_prefix[w[:prefix_len]]["len_norm_05"]
                      for w, _ in candidates]
    constrained_10 = [constrained_by_prefix[w[:prefix_len]]["len_norm_10"]
                      for w, _ in candidates]
    summaries = [
        _summarize("existing_generator_PAD_and_current_boundary", legacy,
                   targets, lexicon, prefix_len),
        _summarize("aligned_boundary_PAD_initial_syllable", aligned_pad,
                   targets, lexicon, prefix_len),
        _summarize("aligned_boundary_oracle_initial_syllable", aligned_oracle,
                   targets, lexicon, prefix_len),
        _summarize("aligned_boundary_lexicon_majority_initial_syllable",
                   aligned_lexicon_seed, targets, lexicon, prefix_len),
        _summarize("lexicon_MAP_raw_sum_logprob", constrained_raw,
                   targets, lexicon, prefix_len),
        _summarize("lexicon_MAP_length_norm_alpha_0_5", constrained_05,
                   targets, lexicon, prefix_len),
        _summarize("lexicon_MAP_length_norm_alpha_1", constrained_10,
                   targets, lexicon, prefix_len),
    ]
    candidate_counts = [constrained_by_prefix[p]["raw"]["candidate_count"]
                        for p in constrained_by_prefix]
    for summary in summaries[4:]:
        summary["mean_eligible_lexicon_candidates"] = float(np.mean(candidate_counts))
        summary["coverage_rate"] = len(candidates) / max(1, len(candidates))
    summaries[3]["mean_state_consensus"] = float(np.mean([
        o["state_consensus"] for o in aligned_lexicon_seed]))
    summaries[3]["mean_matching_lexicon_words"] = float(np.mean([
        o["state_candidates"] for o in aligned_lexicon_seed]))
    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--contexts", type=int, nargs="+", default=[4])
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[17, 29, 41])
    parser.add_argument("--n-train", type=int, default=20000)
    parser.add_argument("--n-val", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--prefix-length", type=int, default=3)
    parser.add_argument("--max-len", type=int, default=24)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "research/results/decoder_followup.json")
    args = parser.parse_args()

    if not CSV.exists():
        parser.error(f"{CSV} ausente; execute scripts/import_silabas_pt.py")
    words = load_words(CSV)
    train_words, val_words = split_words(words, args.n_train, args.n_val,
                                         seed=42)
    char_vocab, _, syl_vocab, _ = build_vocabs(train_words)
    results = []
    for ctx in args.contexts:
        train = build_examples(train_words, {c: i for i, c in enumerate(char_vocab)},
                               {s: i for i, s in enumerate(syl_vocab)}, ctx=ctx)
        val = build_examples(val_words, {c: i for i, c in enumerate(char_vocab)},
                             {s: i for i, s in enumerate(syl_vocab)}, ctx=ctx)
        for seed in args.train_seeds:
            print(f"Training ctx={ctx}, seed={seed} ...", flush=True)
            model = HybridModel(len(char_vocab), len(syl_vocab), d=32,
                                hidden=64, ctx=ctx, seed=seed)
            history = train_model(model, train, val, epochs=args.epochs,
                                  batch_size=64, lr=0.01, seed=seed,
                                  verbose=True)
            val_metrics = evaluate(model, val)
            decoder_metrics = evaluate_decoders(
                model, char_vocab, syl_vocab, val_words, words,
                args.samples, args.max_len, args.prefix_length)
            results.append({
                "ctx": ctx, "training_seed": seed,
                "parameters": model.n_params,
                "val_char_loss": val_metrics["char_loss"],
                "val_char_accuracy": val_metrics["char_acc"],
                "val_syllable_loss": val_metrics.get("syl_loss"),
                "val_boundary_loss": val_metrics.get("bound_loss"),
                "last_epoch": history[-1],
                "decoders": decoder_metrics,
            })
            print(f"Finished ctx={ctx}, seed={seed}: "
                  f"val_char_acc={val_metrics['char_acc']:.4f}", flush=True)

    report = {
        "dataset": "silabas-pt",
        "accepted_words": len(words),
        "split_seed": 42,
        "settings": {"n_train": args.n_train, "n_val": args.n_val,
                     "epochs": args.epochs, "contexts": args.contexts,
                     "training_seeds": args.train_seeds,
                     "hidden": 64, "d": 32, "batch_size": 64,
                     "lr": 0.01, "samples": args.samples,
                     "max_len": args.max_len,
                     "prefix_length": args.prefix_length,
                     "sample_selection": "first unique validation prefixes; "
                         "words with unseen characters skipped",
                     "prefixes_are_unique": True},
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                           encoding="utf-8")
    print(f"Report saved to {args.output}")


if __name__ == "__main__":
    main()
