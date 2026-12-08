"""Comparação experimental GRU vs Elman em BlogSet-BR.

Exemplo: python scripts/research_gru.py --n-train 5000 --epochs 5
As métricas de validação são ponderadas pelo nº de caracteres válidos.
Os resultados são gravados em research/results/gru_elman.json por padrão.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kinera import nn  # noqa: E402
from kinera.data import load_words  # noqa: E402
from kinera.gru import GRUModel  # noqa: E402
from kinera.rnn import (  # noqa: E402
    RNNModel, collate, clip_grads,
)
from kinera.text_data import (  # noqa: E402
    build_text_sequences, load_blogset, split_sentences, split_texts,
    text_vocab,
)

ROOT = Path(__file__).resolve().parent.parent
BLOGSET_CSV = ROOT / "data/raw/blogset/blogsetbr-exemplos.csv"
SYL_CSV = ROOT / "data/raw/silabas_pt/syls.csv"
WEIGHTS = (1.0, 0.7, 0.3)


def evaluate_global(model, seqs, weights=WEIGHTS, batch_size=256):
    """Métricas ponderadas pelo nº de caracteres válidos em cada batch."""
    totals, n_tokens = {}, 0
    for i in range(0, len(seqs), batch_size):
        batch = collate(seqs[i:i + batch_size])
        model._cache["mask"] = batch["mask"]
        logits = model.forward(batch["x_in"], batch["x_syl"])
        _, losses, _ = model.loss_and_grad(logits, batch, batch["mask"],
                                           weights)
        count = int(batch["mask"].sum())
        for key, value in losses.items():
            totals[key] = totals.get(key, 0.0) + value * count
        n_tokens += count
    return {key: value / n_tokens for key, value in totals.items()}


def train_epoch(model, seqs, batch_size, optimizer, rng):
    totals, n_tokens = {}, 0
    order = rng.permutation(len(seqs))
    for i in range(0, len(seqs), batch_size):
        batch = collate([seqs[j] for j in order[i:i + batch_size]])
        model.zero_grad()
        model._cache["mask"] = batch["mask"]
        logits = model.forward(batch["x_in"], batch["x_syl"])
        _, losses, dlogits = model.loss_and_grad(logits, batch,
                                                 batch["mask"], WEIGHTS)
        model.backward(dlogits, batch["mask"])
        clip_grads(model)
        optimizer.step()
        count = int(batch["mask"].sum())
        for key, value in losses.items():
            totals[key] = totals.get(key, 0.0) + value * count
        n_tokens += count
    return {key: value / n_tokens for key, value in totals.items()}


def train_model(model, train, val, epochs, batch_size, lr, seed, name):
    """Treino comum às duas arquiteturas; mesma ordem de minibatches."""
    rng = np.random.default_rng(seed)
    optimizer = nn.Adam(model.params(), lr=lr)
    history = []
    for epoch in range(epochs):
        tr = train_epoch(model, train, batch_size, optimizer, rng)
        va = evaluate_global(model, val)
        row = {"epoch": epoch + 1,
               **{f"train_{k}": v for k, v in tr.items()},
               **{f"val_{k}": v for k, v in va.items()}}
        history.append(row)
        print(f"{name.upper()} seed={seed} época={epoch + 1}: "
              f"val char_loss={va['char_loss']:.4f} "
              f"acc={va['char_acc']:.3f}", flush=True)
    return history


def closest_gru_hidden(n_char, n_syl, d, elman_params):
    best_hidden, best_params, best_gap = None, None, float("inf")
    for hidden in range(1, 129):
        in_dim = 2 * d
        params = (d * (n_char + n_syl)
                  + 3 * (in_dim * hidden + hidden * hidden + hidden)
                  + hidden * (n_char + n_syl + 1)
                  + n_char + n_syl + 1)
        gap = abs(params - elman_params)
        if gap < best_gap:
            best_hidden, best_params, best_gap = hidden, params, gap
    model = GRUModel(n_char, n_syl, d=d, hidden=best_hidden, seed=0)
    if model.n_params != best_params:
        raise RuntimeError("contagem analítica de parâmetros incorreta")
    return model


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=5000)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--n-val-posts", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--elman-hidden", type=int, default=64)
    ap.add_argument("--output", type=Path,
                    default=ROOT / "research/results/gru_elman.json")
    args = ap.parse_args(argv)
    if args.n_train <= 0 or args.epochs <= 0 or not args.seeds:
        ap.error("n-train, epochs e seeds têm de ser positivos")
    if not BLOGSET_CSV.exists() or not SYL_CSV.exists():
        ap.error("Baixe BlogSet-BR e silabas-pt para data/raw/")

    posts = load_blogset(BLOGSET_CSV)
    train_posts, val_posts = split_texts(posts, n_val=args.n_val_posts,
                                         seed=args.split_seed)
    train_sentences = [s for p in train_posts for s in split_sentences(p)]
    val_sentences = [s for p in val_posts for s in split_sentences(p)]
    train_sentences = train_sentences[:args.n_train]
    syl_dict = dict(load_words(SYL_CSV))
    char_vocab, char_to_id, syl_vocab, syl_to_id = text_vocab(
        train_sentences, syl_dict)
    train = build_text_sequences(train_sentences, char_to_id, syl_to_id,
                                 syl_dict)
    val = build_text_sequences(val_sentences, char_to_id, syl_to_id,
                               syl_dict)
    baseline = RNNModel(len(char_vocab), len(syl_vocab), d=args.d,
                        hidden=args.elman_hidden, seed=0)
    gru = closest_gru_hidden(len(char_vocab), len(syl_vocab), args.d,
                             baseline.n_params)
    print(f"BlogSet posts={len(posts)}; treino={len(train)} frases/"
          f"{sum(map(len, train_sentences))} chars; validação="
          f"{len(val)} frases/{sum(map(len, val_sentences))} chars; "
          f"vocab={len(char_vocab)} chars/{len(syl_vocab)} sílabas",
          flush=True)
    print(f"Parâmetros: Elman h={args.elman_hidden}: {baseline.n_params}; "
          f"GRU h={gru.hidden}: {gru.n_params} "
          f"(diferença {100 * (gru.n_params / baseline.n_params - 1):+.2f}%)",
          flush=True)

    results = {"protocol": {
        "source": "BlogSet-BR blogsetbr-exemplos.csv",
        "split_seed": args.split_seed, "n_val_posts": args.n_val_posts,
        "n_train_sentences": len(train), "n_val_sentences": len(val),
        "n_train_chars": sum(map(len, train_sentences)),
        "n_val_chars": sum(map(len, val_sentences)),
        "char_vocab": len(char_vocab), "syllable_vocab": len(syl_vocab),
        "loss_weights": WEIGHTS, "epochs": args.epochs,
        "batch_size": args.batch_size, "lr": args.lr,
        "seeds": args.seeds,
        "validation_aggregation": "weighted by valid character positions",
        "parameter_budget": {"elman_hidden": args.elman_hidden,
                             "elman": baseline.n_params,
                             "gru_hidden": gru.hidden,
                             "gru": gru.n_params}},
        "runs": []}

    for seed in args.seeds:
        for name, model in (
                ("elman", RNNModel(len(char_vocab), len(syl_vocab),
                                   d=args.d, hidden=args.elman_hidden,
                                   seed=seed)),
                ("gru", GRUModel(len(char_vocab), len(syl_vocab), d=args.d,
                                 hidden=gru.hidden, seed=seed))):
            before = evaluate_global(model, val)
            t0 = time.time()
            history = train_model(model, train, val, epochs=args.epochs,
                                  batch_size=args.batch_size, lr=args.lr,
                                  seed=seed, name=name)
            elapsed = time.time() - t0
            result = {"model": name, "seed": seed,
                      "params": model.n_params, "before": before,
                      "history": history, "elapsed_s": elapsed}
            results["runs"].append(result)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(results, indent=2) + "\n",
                                   encoding="utf-8")
            last = history[-1]
            print(f"{name} seed={seed}: val char_loss="
                  f"{last['val_char_loss']:.4f} "
                  f"acc={last['val_char_acc']:.3f}; {elapsed:.0f}s",
                  flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n",
                           encoding="utf-8")
    print(f"Resultados: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
