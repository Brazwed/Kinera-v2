"""Controlled context-size sweep for the word-level feedforward model.

Uses the silabas-pt dataset already imported by import_silabas_pt.py. The
held-out words, vocabulary, optimizer, initialization seed and training order
are shared across context sizes. Writes a compact JSON report under
research/results/.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kinera.data import (  # noqa: E402
    build_examples, build_vocabs, load_words, split_words,
)
from kinera.generate import generate  # noqa: E402
from kinera.model import HybridModel  # noqa: E402
from kinera.train import evaluate, train_model  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "data/raw/silabas_pt/syls.csv"


def run(ctx, train_words, val_words, lexicon, char_vocab, syl_vocab,
        epochs, seed, samples):
    c2i = {c: i for i, c in enumerate(char_vocab)}
    s2i = {s: i for i, s in enumerate(syl_vocab)}
    train = build_examples(train_words, c2i, s2i, ctx=ctx)
    val = build_examples(val_words, c2i, s2i, ctx=ctx)
    model = HybridModel(len(char_vocab), len(syl_vocab), d=32, hidden=64,
                        ctx=ctx, seed=seed)
    history = train_model(model, train, val, epochs=epochs, batch_size=64,
                          lr=0.01, seed=seed, verbose=False)
    metrics = evaluate(model, val)

    # Prefixes come from the same held-out words for every model. Greedy
    # decoding makes this a deterministic check of learned completions.
    candidates = val_words[:samples]
    generated = []
    for i, (word, _) in enumerate(candidates):
        prefix = word[:2]
        suffix = generate(model, char_vocab, syl_vocab, seed_text=prefix,
                          max_len=max(1, len(word) + 3), temperature=0,
                          seed=seed + i)
        # EOS is not returned, so a max-length truncation is visible as an
        # overlong completion rather than being silently called a word.
        candidate = prefix + suffix
        generated.append(candidate)

    valid = sum(w in lexicon for w in generated)
    exact = sum(g == w for g, (w, _) in zip(generated, candidates))
    return {
        "ctx": ctx,
        "parameters": model.n_params,
        "train_words": len(train_words),
        "validation_words": len(val_words),
        "epochs": epochs,
        "val_char_loss": metrics["char_loss"],
        "val_char_accuracy": metrics["char_acc"],
        "val_syllable_loss": metrics.get("syl_loss"),
        "val_boundary_loss": metrics.get("bound_loss"),
        "generation": {
            "method": "greedy completion from first two held-out characters",
            "sample_count": len(generated),
            "lexicon_hit_rate": valid / max(len(generated), 1),
            "exact_heldout_word_rate": exact / max(len(generated), 1),
        },
        "last_epoch": history[-1],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--contexts", type=int, nargs="+", default=[4, 8, 12])
    parser.add_argument("--n-train", type=int, default=5000)
    parser.add_argument("--n-val", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "research/results/context_sweep.json")
    args = parser.parse_args()

    if not CSV.exists():
        parser.error(f"{CSV} ausente; execute scripts/import_silabas_pt.py")
    words = load_words(CSV)
    train_words, val_words = split_words(words, args.n_train, args.n_val,
                                         seed=42)
    char_vocab, _, syl_vocab, _ = build_vocabs(train_words)
    lexicon = {w for w, _ in words}
    results = [run(ctx, train_words, val_words, lexicon, char_vocab,
                   syl_vocab, args.epochs, args.seed, args.samples)
               for ctx in args.contexts]
    report = {
        "dataset": "silabas-pt",
        "dataset_rows_loaded": len(words),
        "split_seed": 42,
        "training_seed": args.seed,
        "settings": {"n_train": args.n_train, "n_val": args.n_val,
                     "epochs": args.epochs, "hidden": 64, "d": 32,
                     "batch_size": 64, "lr": 0.01},
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                           encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nRelatório: {args.output}")


if __name__ == "__main__":
    main()
