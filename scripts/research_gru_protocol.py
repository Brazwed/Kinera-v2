"""Protocolo final Elman/GRU: tuning simétrico e teste por postagem.

Fase de busca:
  python scripts/research_gru_protocol.py tune
Fase final (usa a configuração escolhida pela validação):
  python scripts/research_gru_protocol.py final
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kinera import nn  # noqa: E402
from kinera.data import load_words  # noqa: E402
from kinera.gru import GRUModel  # noqa: E402
from kinera.rnn import RNNModel, clip_grads, collate  # noqa: E402
from kinera.text_data import (  # noqa: E402
    build_text_sequences, load_blogset, split_sentences, text_vocab,
)

ROOT = Path(__file__).resolve().parent.parent
BLOGSET_CSV = ROOT / "data/raw/blogset/blogsetbr-exemplos.csv"
SYL_CSV = ROOT / "data/raw/silabas_pt/syls.csv"
WEIGHTS = (1.0, 0.7, 0.3)
TUNE_LRS = (0.003, 0.01, 0.03)
TUNE_CLIPS = (1.0, 5.0)
TUNE_SEEDS = (11, 22)


def split_posts_three_way(posts, n_val=200, n_test=200, seed=42):
    if n_val <= 0 or n_test <= 0 or n_val + n_test >= len(posts):
        raise ValueError("tamanhos de validação/teste incompatíveis com posts")
    order = np.random.default_rng(seed).permutation(len(posts))
    shuffled = [posts[i] for i in order]
    val = shuffled[:n_val]
    test = shuffled[n_val:n_val + n_test]
    train = shuffled[n_val + n_test:]
    return train, val, test


def evaluate_global(model, seqs, batch_size=256):
    totals, n_positions = {}, 0
    for i in range(0, len(seqs), batch_size):
        batch = collate(seqs[i:i + batch_size])
        model._cache["mask"] = batch["mask"]
        logits = model.forward(batch["x_in"], batch["x_syl"])
        _, losses, _ = model.loss_and_grad(logits, batch, batch["mask"],
                                           WEIGHTS)
        count = int(batch["mask"].sum())
        for key, value in losses.items():
            totals[key] = totals.get(key, 0.0) + value * count
        n_positions += count
    return {key: value / n_positions for key, value in totals.items()}


def train_epoch(model, seqs, batch_size, optimizer, rng, clip_norm):
    totals, n_positions = {}, 0
    order = rng.permutation(len(seqs))
    for i in range(0, len(seqs), batch_size):
        batch = collate([seqs[j] for j in order[i:i + batch_size]])
        model.zero_grad()
        model._cache["mask"] = batch["mask"]
        logits = model.forward(batch["x_in"], batch["x_syl"])
        _, losses, dlogits = model.loss_and_grad(logits, batch,
                                                 batch["mask"], WEIGHTS)
        model.backward(dlogits, batch["mask"])
        clip_grads(model, max_norm=clip_norm)
        optimizer.step()
        count = int(batch["mask"].sum())
        for key, value in losses.items():
            totals[key] = totals.get(key, 0.0) + value * count
        n_positions += count
    return {key: value / n_positions for key, value in totals.items()}


def make_model(name, n_char, n_syl, seed, d=32, elman_hidden=64,
               gru_hidden=52):
    if name == "elman":
        return RNNModel(n_char, n_syl, d=d, hidden=elman_hidden, seed=seed)
    return GRUModel(n_char, n_syl, d=d, hidden=gru_hidden, seed=seed)


def choose_gru_hidden(n_char, n_syl, d, elman_params):
    in_dim = 2 * d
    fixed = d * (n_char + n_syl) + n_char + n_syl + 1
    best_hidden = min(
        range(1, 129),
        key=lambda h: abs(fixed + 3 * (in_dim * h + h * h + h)
                          + h * (n_char + n_syl + 1) - elman_params),
    )
    model = GRUModel(n_char, n_syl, d=d, hidden=best_hidden, seed=0)
    return best_hidden, model.n_params


def run_one(name, n_char, n_syl, train, val, seed, epochs, lr, clip_norm,
            batch_size=64, gru_hidden=52, test=None):
    model = make_model(name, n_char, n_syl, seed, gru_hidden=gru_hidden)
    before = evaluate_global(model, val)
    optimizer = nn.Adam(model.params(), lr=lr)
    rng = np.random.default_rng(seed)
    history = []
    start = time.time()
    for epoch in range(epochs):
        tr = train_epoch(model, train, batch_size, optimizer, rng, clip_norm)
        va = evaluate_global(model, val)
        history.append({"epoch": epoch + 1,
                        **{f"train_{k}": v for k, v in tr.items()},
                        **{f"val_{k}": v for k, v in va.items()}})
        print(f"{name.upper()} seed={seed} lr={lr:g} clip={clip_norm:g} "
              f"epoch={epoch + 1}/{epochs} val_char="
              f"{va['char_loss']:.4f} acc={va['char_acc']:.3f}",
              flush=True)
    result = {"model": name, "seed": seed, "lr": lr,
              "clip_norm": clip_norm, "params": model.n_params,
              "before": before, "history": history,
              "elapsed_s": time.time() - start}
    if test is not None:
        result["test"] = evaluate_global(model, test)
    return result


def load_splits(args):
    if not BLOGSET_CSV.exists() or not SYL_CSV.exists():
        raise FileNotFoundError("BlogSet-BR ou silabas-pt ausente em data/raw")
    posts = load_blogset(BLOGSET_CSV)
    tr_posts, va_posts, te_posts = split_posts_three_way(
        posts, n_val=args.n_val_posts, n_test=args.n_test_posts,
        seed=args.split_seed)
    tr_sentences = [s for p in tr_posts for s in split_sentences(p)]
    va_sentences = [s for p in va_posts for s in split_sentences(p)]
    te_sentences = [s for p in te_posts for s in split_sentences(p)]
    if args.n_train is not None:
        if args.n_train <= 0:
            raise ValueError("n_train tem de ser positivo")
        tr_sentences = tr_sentences[:args.n_train]
    syl_dict = dict(load_words(SYL_CSV))
    char_vocab, char_to_id, syl_vocab, syl_to_id = text_vocab(
        tr_sentences, syl_dict)
    elman = RNNModel(len(char_vocab), len(syl_vocab), d=32, hidden=64,
                     seed=0)
    gru_hidden, gru_params = choose_gru_hidden(
        len(char_vocab), len(syl_vocab), d=32, elman_params=elman.n_params)
    train = build_text_sequences(tr_sentences, char_to_id, syl_to_id, syl_dict)
    val = build_text_sequences(va_sentences, char_to_id, syl_to_id, syl_dict)
    test = build_text_sequences(te_sentences, char_to_id, syl_to_id, syl_dict)
    meta = {
        "source": "BlogSet-BR blogsetbr-exemplos.csv",
        "source_sha256": hashlib.sha256(BLOGSET_CSV.read_bytes()).hexdigest(),
        "split_seed": args.split_seed,
        "train_posts": len(tr_posts), "val_posts": len(va_posts),
        "test_posts": len(te_posts),
        "train_sentences": len(train), "val_sentences": len(val),
        "test_sentences": len(test),
        "train_chars": sum(map(len, tr_sentences)),
        "val_chars": sum(map(len, va_sentences)),
        "test_chars": sum(map(len, te_sentences)),
        "train_limit": args.n_train,
        "char_vocab": len(char_vocab), "syllable_vocab": len(syl_vocab),
        "loss_weights": WEIGHTS,
        "validation_metric": "global token-weighted across valid positions",
        "test_metric": "global token-weighted across valid positions",
        "parameter_budget": {"elman_hidden": 64, "elman": elman.n_params,
                             "gru_hidden": gru_hidden, "gru": gru_params},
    }
    return meta, train, val, test, char_vocab, syl_vocab, gru_hidden


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def tune(args):
    meta, train, val, _, char_vocab, syl_vocab, gru_hidden = load_splits(args)
    results = {"protocol": {**meta, "stage": "tune",
                            "epochs": args.epochs,
                            "batch_size": args.batch_size,
                            "tuning_seeds": list(TUNE_SEEDS),
                            "learning_rates": TUNE_LRS,
                            "clip_norms": TUNE_CLIPS}, "runs": []}
    output = args.output
    for lr in TUNE_LRS:
        for clip_norm in TUNE_CLIPS:
            for seed in TUNE_SEEDS:
                for name in ("elman", "gru"):
                    results["runs"].append(run_one(
                        name, len(char_vocab), len(syl_vocab), train, val,
                        seed, args.epochs, lr, clip_norm, args.batch_size,
                        gru_hidden=gru_hidden))
                    write_json(output, results)
    # Escolhe por média de loss de validação na última época entre seeds.
    selected = {}
    for name in ("elman", "gru"):
        configs = {}
        for run in results["runs"]:
            if run["model"] != name:
                continue
            key = (run["lr"], run["clip_norm"])
            configs.setdefault(key, []).append(run["history"][-1]
                                                ["val_char_loss"])
        ranked = sorted((float(np.mean(values)), key, values)
                        for key, values in configs.items())
        selected[name] = {
            "lr": ranked[0][1][0], "clip_norm": ranked[0][1][1],
            "mean_val_char_loss": ranked[0][0],
            "seed_losses": ranked[0][2],
            "ranking": [{"lr": key[0], "clip_norm": key[1],
                         "mean_val_char_loss": mean,
                         "seed_losses": values}
                        for mean, key, values in ranked],
        }
    results["selected"] = selected
    write_json(output, results)
    print("Configurações selecionadas:", json.dumps(selected, indent=2))


def final(args):
    if not args.tuning.exists():
        raise FileNotFoundError(f"resultado de tuning ausente: {args.tuning}")
    tuning = json.loads(args.tuning.read_text(encoding="utf-8"))
    selected = tuning.get("selected")
    if not selected or set(selected) != {"elman", "gru"}:
        raise ValueError("tuning não contém configs selecionadas para os dois modelos")
    meta, train, val, test, char_vocab, syl_vocab, gru_hidden = load_splits(args)
    results = {"protocol": {**meta, "stage": "final_test",
                            "epochs": args.epochs,
                            "batch_size": args.batch_size,
                            "seeds": args.seeds,
                            "selection_source": str(args.tuning),
                            "selected_hyperparameters": selected},
               "runs": []}
    for seed in args.seeds:
        for name in ("elman", "gru"):
            config = selected[name]
            run = run_one(name, len(char_vocab), len(syl_vocab), train, val,
                          seed, args.epochs, config["lr"],
                          config["clip_norm"], args.batch_size,
                          gru_hidden=gru_hidden, test=test)
            results["runs"].append(run)
            write_json(args.output, results)
            print(f"TEST {name.upper()} seed={seed}: "
                  f"char_loss={run['test']['char_loss']:.4f} "
                  f"acc={run['test']['char_acc']:.3f}", flush=True)
    print(f"Resultados finais: {args.output}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="phase", required=True)
    tune_parser = sub.add_parser("tune")
    final_parser = sub.add_parser("final")
    for p in (tune_parser, final_parser):
        p.add_argument("--n-train", type=int, default=5000)
        p.add_argument("--n-val-posts", type=int, default=200)
        p.add_argument("--n-test-posts", type=int, default=200)
        p.add_argument("--split-seed", type=int, default=42)
        p.add_argument("--batch-size", type=int, default=64)
        p.add_argument("--output", type=Path, required=True)
    tune_parser.add_argument("--epochs", type=int, default=2)
    final_parser.add_argument("--epochs", type=int, default=5)
    final_parser.add_argument("--seeds", type=int, nargs="+",
                              default=[11, 22, 33, 44, 55])
    final_parser.add_argument("--tuning", type=Path,
                              default=ROOT / "research/results/gru_tuning.json")
    args = parser.parse_args(argv)
    try:
        if args.phase == "tune":
            tune(args)
        else:
            final(args)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
