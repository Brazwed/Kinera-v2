"""Treina a RNN em texto corrido (ponto 6, issue #1).

Fonte: BlogSet-BR, amostra oficial (tallesl/blogsetbr,
blogsetbr-exemplos.csv, 3.000 posts) em data/raw/blogset/.
O ficheiro completo da PUCRS (7,4M posts, ~4,7 GB) é grande demais
para este modelo — a amostra é do mesmo dataset.

Uso:
    python scripts/train_text_rnn.py [--epochs 2]
        [--n-train 5000] [--save checkpoints/model-text-rnn.json]

Split FIXO ao nível do post (seed 42, val = primeiros 200 posts) e
vocab SÓ do treino (issue #3 / PR #4). As sílabas vêm do dicionário
do silabas-pt (data/raw/silabas_pt/syls.csv); palavras fora dele
ficam com sílaba <unk>.

Imprime um relatório JSON no fim. O checkpoint só é guardado com --save.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kinera import nn  # noqa: E402
from kinera.data import dataset_fingerprint, load_words  # noqa: E402
from kinera.rnn import (  # noqa: E402
    RNNModel,
    build_rnn_sequences,  # noqa: F401  (formato de sequência partilhado)
    evaluate,
    generate_rnn,
    load_checkpoint,
    save_checkpoint,
    train_model,
)
from kinera.text_data import (  # noqa: E402
    build_text_sequences,
    load_blogset,
    load_canarim_outputs,
    split_sentences,
    split_texts,
    text_vocab,
)

ROOT = Path(__file__).resolve().parent.parent
BLOGSET_CSV = ROOT / "data" / "raw" / "blogset" / "blogsetbr-exemplos.csv"
CANARIM_JSONL = ROOT / "data" / "raw" / "canarim" / "canarim-outputs.jsonl"
SYL_CSV = ROOT / "data" / "raw" / "silabas_pt" / "syls.csv"

PROMPTS = ["o ", "a ", "o computador ", "hoje ", "eu "]


def _samples(model, char_vocab, syl_vocab, seed=0, temperature=0.8,
             top_k=None):
    return [generate_rnn(model, char_vocab, syl_vocab, seed_text=p,
                         max_len=80, temperature=temperature, top_k=top_k,
                         seed=seed + i)
            for i, p in enumerate(PROMPTS)]


def _arch_compat_error(model, hidden, d):
    """Devolve uma mensagem de erro se --hidden/--d pedirem uma
    arquitetura diferente da do modelo carregado do checkpoint, ou
    None se baterem. O checkpoint manda na arquitetura: o modelo
    carregado usa hidden/d guardados, por isso pedir outros valores
    não mudaria o modelo — só o relatório mentiria. Revisão PR #2."""
    if hidden != model.hidden or d != model.d:
        return (f"o checkpoint foi treinado com hidden={model.hidden}, "
                f"d={model.d}, esta corrida pede hidden={hidden}, "
                f"d={d}; a arquitetura do checkpoint não pode mudar. "
                f"Use --hidden {model.hidden} --d {model.d} para "
                f"retomar.")
    return None


def _resume_compat_error(state, batch_size, weights=None, split=None):
    """Devolve uma mensagem de erro se o checkpoint foi treinado com
    batch_size, pesos da loss ou conjunto de treino diferentes dos
    pedidos, ou None se for compatível. Um resume com outra ordem de
    lotes, outro objetivo ou outros dados não seria uma retomada
    exata. Checkpoints v1 não guardam estes campos — nesse caso não
    há nada a rejeitar. `split` é um dict com os parâmetros do split
    e o train_fingerprint (ver dataset_fingerprint em kinera/data.py)."""
    if state.get("batch_size") is not None \
            and state["batch_size"] != batch_size:
        return (f"o checkpoint foi treinado com batch_size "
                f"{state['batch_size']}, esta corrida usa {batch_size}; "
                f"a ordem dos lotes muda e o resume deixa de ser exato. "
                f"Use --batch-size {state['batch_size']} para retomar.")
    if weights is not None and state.get("weights") is not None \
            and tuple(state["weights"]) != weights:
        return (f"o checkpoint foi treinado com pesos "
                f"{tuple(state['weights'])}, esta corrida usa {weights}; "
                f"a loss de treino/validação muda e o resume deixa de "
                f"ser exato.")
    if split is not None and state.get("split") is not None:
        saved = state["split"]
        for key, saved_value in saved.items():
            if key in split and split[key] != saved_value:
                return (f"o checkpoint foi treinado com {key} "
                        f"{saved_value!r}, esta corrida usa "
                        f"{split[key]!r}; o conjunto de treino muda e o "
                        f"resume deixa de ser exato.")
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description="Treina a RNN em texto corrido.")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--source", choices=["blogset", "canarim"],
                    default="blogset",
                    help="Fonte do texto corrido (canarim é secundária).")
    ap.add_argument("--n-train", type=int, default=None,
                    help="Nº de frases de treino (omissão: todas).")
    ap.add_argument("--n-val-posts", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.8,
                    help="Temperatura das amostras geradas no relatório "
                         "(<= 0 = ganancioso).")
    ap.add_argument("--top-k", type=int, default=None,
                    help="Top-k das amostras geradas (omissão: sem limite).")
    ap.add_argument("--save", type=Path, default=None)
    ap.add_argument("--resume", type=Path, default=None)
    args = ap.parse_args(argv)

    # n_train aqui é um LIMITE (None = todas as frases), mas 0 ou
    # negativo não pode ser aceite em silêncio: [:0] daria um treino
    # vazio e [:-5] cortava as últimas 5 frases. Revisão PR #2.
    if args.n_train is not None and args.n_train <= 0:
        print(f"ERRO: --n-train ({args.n_train}) tem de ser > 0 "
              f"(ou omitido, para usar todas as frases).",
              file=sys.stderr)
        return 1

    if args.source == "canarim":
        if not CANARIM_JSONL.exists():
            print(f"ERRO: {CANARIM_JSONL} não existe.", file=sys.stderr)
            return 1
        posts = load_canarim_outputs(CANARIM_JSONL)
        source_name = "Canarim-Instruct-PTBR (só outputs)"
    else:
        if not BLOGSET_CSV.exists():
            print(f"ERRO: {BLOGSET_CSV} não existe.", file=sys.stderr)
            return 1
        posts = load_blogset(BLOGSET_CSV)
        source_name = "BlogSet-BR (amostra blogsetbr-exemplos.csv)"
    if not SYL_CSV.exists():
        print(f"ERRO: {SYL_CSV} não existe.", file=sys.stderr)
        return 1

    print(f"Fonte: {source_name}")
    print(f"Posts carregados: {len(posts)}")
    train_posts, val_posts = split_texts(posts, n_val=args.n_val_posts,
                                         seed=args.seed)
    train_sentences = [s for p in train_posts for s in split_sentences(p)]
    val_sentences = [s for p in val_posts for s in split_sentences(p)]
    if args.n_train:
        train_sentences = train_sentences[:args.n_train]
    # Identidade do conjunto de treino (revisão PR #2): o fingerprint
    # e os parâmetros do split vão para o checkpoint, e o resume
    # rejeita dados diferentes.
    split = {"source": args.source, "seed": args.seed,
             "n_val_posts": args.n_val_posts,
             "n_train": len(train_sentences),
             "train_fingerprint": dataset_fingerprint(train_sentences)}
    print(f"Frases: treino {len(train_sentences)}, validação "
          f"{len(val_sentences)} (posts de val fixos, seed {args.seed})")
    n_train_chars = sum(len(s) for s in train_sentences)
    n_val_chars = sum(len(s) for s in val_sentences)
    print(f"Chars: treino {n_train_chars}, validação {n_val_chars}")

    syl_dict = dict(load_words(SYL_CSV))
    char_vocab, char_to_id, syl_vocab, syl_to_id = text_vocab(
        train_sentences, syl_dict)
    val_char_unk = sum(1 for s in val_sentences for ch in s
                       if ch not in char_to_id)
    val_char_total = sum(len(s) for s in val_sentences)
    print(f"Vocab: {len(char_vocab)} chars, {len(syl_vocab)} sílabas; "
          f"desconhecidos na validação: chars "
          f"{val_char_unk}/{val_char_total} "
          f"({val_char_unk / max(val_char_total, 1):.2%})")

    train = build_text_sequences(train_sentences, char_to_id, syl_to_id,
                                 syl_dict)
    val = build_text_sequences(val_sentences, char_to_id, syl_to_id,
                               syl_dict)

    if args.resume:
        (model, ck_char_vocab, ck_syl_vocab, state, _) = load_checkpoint(
            args.resume)
        if ck_char_vocab != char_vocab or ck_syl_vocab != syl_vocab:
            print("ERRO: o checkpoint não corresponde aos vocabulários "
                  "do dataset atual.", file=sys.stderr)
            return 1
        char_vocab, syl_vocab = ck_char_vocab, ck_syl_vocab
        print(f"A retomar de {args.resume} (épocas feitas: "
              f"{state.get('epochs_done', '?')})")
        # A arquitetura do checkpoint manda: --hidden/--d diferentes
        # não mudariam o modelo carregado, só o relatório. Revisão
        # PR #2: rejeitar em vez de exibir valores errados.
        arch_err = _arch_compat_error(model, args.hidden, args.d)
        if arch_err is not None:
            print(f"ERRO: {arch_err}", file=sys.stderr)
            return 1
        start_epoch = state.get("epochs_done", 0)
    else:
        model = RNNModel(len(char_vocab), len(syl_vocab),
                         d=args.d, hidden=args.hidden,
                         seed=args.train_seed)
        state = {}
        start_epoch = 0
    # Ponto 7: o resume repõe o Adam e o RNG do checkpoint, para
    # continuar exatamente onde o treino parou (sem estado guardado,
    # checkpoint v1, recomeçam do zero, como antes). O lr guardado
    # no estado do Adam MANDA: se --lr for diferente do lr do
    # checkpoint, o resume usa o lr guardado e avisa.
    optimizer = nn.Adam(model.params(), lr=args.lr)
    rng = np.random.default_rng(args.train_seed)
    if state.get("optimizer_state") is not None:
        try:
            optimizer.load_state_dict(state["optimizer_state"])
        except ValueError as exc:
            print(f"ERRO: estado do Adam no checkpoint inválido: {exc}",
                  file=sys.stderr)
            return 1
        print(f"Adam restaurado do checkpoint (passo {optimizer.t}, "
              f"lr {optimizer.lr})")
        if optimizer.lr != args.lr:
            print(f"AVISO: --lr {args.lr} ignorado — o checkpoint "
                  f"guardou lr {optimizer.lr}; o resume usa o lr "
                  f"guardado.", file=sys.stderr)
    weights = (1.0, 0.7, 0.3)
    compat_err = _resume_compat_error(state, args.batch_size, weights,
                                      split=split)
    if compat_err is not None:
        print(f"ERRO: {compat_err}", file=sys.stderr)
        return 1
    if state.get("rng_state") is not None:
        try:
            rng = nn.restore_rng(state["rng_state"])
        except ValueError as exc:
            print(f"ERRO: estado do RNG no checkpoint inválido: {exc}",
                  file=sys.stderr)
            return 1
        print("RNG de treino restaurado do checkpoint")
    print(f"Modelo: {model.n_params} parâmetros (hidden {model.hidden}, "
          f"d {model.d})")

    before = evaluate(model, val, weights=weights)
    samples_before = _samples(model, char_vocab, syl_vocab,
                             temperature=args.temperature, top_k=args.top_k)
    print(f"Antes: val loss={before['loss']:.4f} "
          f"char={before['char_loss']:.4f} acc={before['char_acc']:.3f}",
          flush=True)

    t0 = time.time()
    history = train_model(model, train, val, epochs=args.epochs,
                          batch_size=args.batch_size, lr=args.lr,
                          seed=args.train_seed, weights=weights,
                          optimizer=optimizer, rng=rng,
                          start_epoch=start_epoch)
    elapsed = time.time() - t0
    after = evaluate(model, val, weights=weights)
    samples_after = _samples(model, char_vocab, syl_vocab,
                            temperature=args.temperature, top_k=args.top_k)
    print(f"Tempo de treino: {elapsed:.0f}s")

    state = {"epochs_done": start_epoch + args.epochs, "history": history,
             "lr": optimizer.lr, "batch_size": args.batch_size,
             "weights": list(weights), "split": split}
    if args.save:
        save_checkpoint(model, char_vocab, syl_vocab, args.save,
                        training_state=state,
                        optimizer_state=optimizer.state_dict(),
                        rng_state=nn.rng_state_dict(rng))
        print(f"Checkpoint guardado em {args.save}")

    report = {
        "source": source_name,
        "params": model.n_params, "hidden": model.hidden, "d": model.d,
        "n_train_sentences": len(train), "n_val_sentences": len(val),
        "n_train_chars": n_train_chars, "n_val_chars": n_val_chars,
        "n_char_vocab": len(char_vocab), "n_syl_vocab": len(syl_vocab),
        "epochs": args.epochs, "lr": args.lr, "elapsed_s": elapsed,
        "before": before, "after": after, "history": history,
        "samples_before": samples_before, "samples_after": samples_after,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
