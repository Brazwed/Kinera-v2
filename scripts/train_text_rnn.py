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
import math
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
    load_canarim_qa,
    split_sentences,
    split_texts,
    text_vocab,
)

ROOT = Path(__file__).resolve().parent.parent
BLOGSET_CSV = ROOT / "data" / "raw" / "blogset" / "blogsetbr-exemplos.csv"
CANARIM_JSONL = ROOT / "data" / "raw" / "canarim" / "canarim-outputs.jsonl"
CANARIM_QA_JSONL = (ROOT / "data" / "raw" / "canarim"
                    / "canarim-instruct-5000.jsonl")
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


def _saved_weights_error(weights):
    """Devolve uma mensagem de erro se os pesos guardados no
    checkpoint não têm o formato esperado, ou None se estão bons.
    O formato é uma sequência de exatamente 3 números finitos
    (char, sílaba, boundary), com o peso de sílaba >= 0. None
    (checkpoint v1, sem pesos guardados) passa.
    Revisão do PR #8 (P2): restaurar sem validar dava IndexError
    (weights: []) ou ValueError (valor não numérico) com traceback
    — e com a flag explícita, _resume_compat_error() rebentava em
    tuple() de um valor não iterável. Validar aqui, logo após o
    load, protege os dois caminhos."""
    if weights is None:
        return None
    if (not isinstance(weights, (list, tuple)) or len(weights) != 3
            or any(isinstance(w, bool)
                   or not isinstance(w, (int, float))
                   or not math.isfinite(w) for w in weights)):
        return ("os pesos guardados no checkpoint ('weights') não "
                "têm o formato esperado: uma lista de 3 números "
                "finitos (char, sílaba, boundary).")
    if weights[1] < 0:
        return (f"o peso de sílaba guardado no checkpoint ('weights') "
                f"é negativo ({weights[1]}); tem de ser >= 0.")
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description="Treina a RNN em texto corrido.")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--source", choices=["blogset", "canarim",
                                          "canarim-qa"],
                    default="blogset",
                    help="Fonte do texto corrido (canarim é secundária; "
                         "canarim-qa é o piloto pergunta-resposta).")
    ap.add_argument("--csv", type=Path, default=BLOGSET_CSV,
                    help="CSV do BlogSet-BR a usar (omissão: a amostra "
                         "blogsetbr-exemplos.csv).")  # noqa: E501
    ap.add_argument("--n-train", type=int, default=None,
                    help="Nº de frases de treino (omissão: todas).")
    ap.add_argument("--n-val-posts", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--syl-weight", type=float, default=None,
                    help="Peso do head de sílaba na loss "
                         "(char 1.0, boundary 0.3 fixos). Omissão: "
                         "0.7 num treino novo, ou o peso guardado "
                         "no checkpoint num resume.")
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.8,
                    help="Temperatura das amostras geradas no relatório "
                         "(<= 0 = ganancioso).")
    ap.add_argument("--top-k", type=int, default=None,
                    help="Top-k das amostras geradas (omissão: sem limite).")
    ap.add_argument("--save", type=Path, default=None)
    ap.add_argument("--save-every", type=int, default=0,
                    help="Checkpoint a meio da época a cada N lotes "
                         "(0 = desligado). Guarda o modelo + Adam + RNG "
                         "e a posição na época (ordem de lotes e lotes "
                         "feitos) num ficheiro <save>.mid.json — uma "
                         "época longa (10x: ~2,4h) que morra a meio pode "
                         "retomar de onde parou em vez de perder tudo. "
                         "Exige --save.")
    ap.add_argument("--resume", type=Path, default=None)
    args = ap.parse_args(argv)

    # Revisão PR #6 (P2): --epochs 0 (ou negativo) corria zero épocas
    # e, num resume a meio da época, guardava um checkpoint normal
    # sem mid_epoch — a época incompleta perdia-se e um resume
    # posterior recomeçava-a do início com pesos/Adam já atualizados.
    if args.epochs <= 0:
        print("ERRO: --epochs tem de ser > 0.", file=sys.stderr)
        return 1
    # Revisão da main (P3): --syl-weight negativo maximiza a loss da
    # sílaba em silêncio, como no train_rnn.py (ver lá). O texto
    # estava preso no peso 0.7 — o modelo de palavras achou 0.3
    # melhor — por isso o peso passa a ser configurável, com o mesmo
    # default 0.7.
    # Revisão do PR #8 (P2): NaN/inf passam por `x < 0` (NaN < 0 é
    # falso) e contaminavam a loss. O valor tem de ser finito.
    # O default é None: só se valida aqui quando o utilizador
    # informou a flag — o valor omitido resolve-se depois do
    # resume (peso guardado) ou em 0.7 (treino novo), ver abaixo.
    if args.syl_weight is not None and (
            not math.isfinite(args.syl_weight) or args.syl_weight < 0):
        print("ERRO: --syl-weight tem de ser finito e >= 0.",
              file=sys.stderr)
        return 1
    if args.save_every < 0:
        print("ERRO: --save-every tem de ser >= 0 (0 = desligado).",
              file=sys.stderr)
        return 1
    if args.save_every and not args.save:
        print("ERRO: --save-every exige --save (o checkpoint a meio "
              "da época é guardado ao lado do checkpoint final).",
              file=sys.stderr)
        return 1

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
    elif args.source == "canarim-qa":
        if not CANARIM_QA_JSONL.exists():
            print(f"ERRO: {CANARIM_QA_JSONL} não existe.", file=sys.stderr)
            return 1
        posts = load_canarim_qa(CANARIM_QA_JSONL)
        source_name = ("Canarim-Instruct-PTBR (pergunta-resposta, "
                       "piloto)")
    else:
        if not args.csv.exists():
            print(f"ERRO: {args.csv} não existe.", file=sys.stderr)
            return 1
        posts = load_blogset(args.csv)
        source_name = f"BlogSet-BR ({args.csv.name})"
    if not SYL_CSV.exists():
        print(f"ERRO: {SYL_CSV} não existe.", file=sys.stderr)
        return 1

    print(f"Fonte: {source_name}")
    print(f"Posts carregados: {len(posts)}")
    train_posts, val_posts = split_texts(posts, n_val=args.n_val_posts,
                                         seed=args.seed)
    if args.source == "canarim-qa":
        # Piloto pergunta-resposta: cada exemplo é UMA sequência
        # (pergunta -> resposta juntas). Partir em frases destruía
        # a estrutura que o piloto quer testar.
        train_sentences = list(train_posts)
        val_sentences = list(val_posts)
    else:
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
        # Revisão da main (P3): um checkpoint malformado (config em
        # falta, tipos errados) levantava KeyError/TypeError com
        # traceback — agora load_checkpoint levanta ValueError e aqui
        # vira ERRO limpo + saída 1, como as outras rejeições de
        # resume.
        try:
            (model, ck_char_vocab, ck_syl_vocab, state, _) = (
                load_checkpoint(args.resume))
        except ValueError as exc:
            print(f"ERRO: checkpoint inválido: {exc}", file=sys.stderr)
            return 1
        if ck_char_vocab != char_vocab or ck_syl_vocab != syl_vocab:
            print("ERRO: o checkpoint não corresponde aos vocabulários "
                  "do dataset atual.", file=sys.stderr)
            return 1
        char_vocab, syl_vocab = ck_char_vocab, ck_syl_vocab
        # Revisão do PR #8 (P2): os pesos guardados têm de ser
        # validados antes de qualquer uso — restaurar sem validar
        # ou o tuple() do _resume_compat_error() rebentavam com
        # traceback num checkpoint adulterado.
        saved_err = _saved_weights_error(state.get("weights"))
        if saved_err is not None:
            print(f"ERRO: checkpoint inválido: {saved_err}",
                  file=sys.stderr)
            return 1
        print(f"A retomar de {args.resume} (épocas feitas: "
              f"{state.get('epochs_done', '?')})")
        # Resume a meio da época: o checkpoint guarda a ordem de lotes
        # e os lotes feitos da época interrompida; train_model
        # continua essa época do lote onde parou, sem rebaralhar.
        mid_epoch = state.get("mid_epoch")
        if mid_epoch is not None:
            print(f"A retomar a meio da época "
                  f"{mid_epoch['epoch_index'] + 1} "
                  f"(lote {mid_epoch['batches_done']}/"
                  f"{mid_epoch['total_batches']})")
            start_epoch = mid_epoch["epoch_index"]
        else:
            start_epoch = state.get("epochs_done", 0)
        # A arquitetura do checkpoint manda: --hidden/--d diferentes
        # não mudariam o modelo carregado, só o relatório. Revisão
        # PR #2: rejeitar em vez de exibir valores errados.
        arch_err = _arch_compat_error(model, args.hidden, args.d)
        if arch_err is not None:
            print(f"ERRO: {arch_err}", file=sys.stderr)
            return 1
    else:
        model = RNNModel(len(char_vocab), len(syl_vocab),
                         d=args.d, hidden=args.hidden,
                         seed=args.train_seed)
        state = {}
        mid_epoch = None
        start_epoch = 0
    # Revisão do PR #8 (P2): --syl-weight omitido num resume não
    # pode cair no default 0.7 e ser rejeitado por incompatibilidade
    # com um checkpoint treinado com 0.3 — o checkpoint manda. Sem
    # peso guardado (checkpoint v1) ou sem resume, vale o default
    # 0.7. Um valor explícito diferente do guardado continua a ser
    # rejeitado em _resume_compat_error(), abaixo.
    if args.syl_weight is None:
        saved_weights = state.get("weights")
        if saved_weights is not None:
            args.syl_weight = float(saved_weights[1])
            print(f"--syl-weight restaurado do checkpoint: "
                  f"{args.syl_weight}")
        else:
            args.syl_weight = 0.7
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
    weights = (1.0, args.syl_weight, 0.3)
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
    print(f"Loss weights: char 1.0, sílaba {args.syl_weight}, "
          f"boundary 0.3", flush=True)
    # Checkpoint a meio da época (--save-every N): a cada N lotes
    # guarda o modelo + Adam + RNG e a posição na época (ordem de
    # lotes, lotes feitos, totais parciais) no ficheiro .mid.json.
    # epochs_done no checkpoint a meio da época é o nº de épocas
    # COMPLETAS (o índice da época atual, a base 0); ao retomar,
    # essa época continua do lote guardado. Uma falha a guardar não
    # mata o treino — avisa e segue para o próximo intervalo.
    history = list(state.get("history", []))
    on_batch = None
    if args.save_every:
        mid_path = args.save.parent / (
            args.save.stem + ".mid" + args.save.suffix)

        def on_batch(epoch_index, batches_done, total_batches, order,
                     totals, n_batches):
            if batches_done % args.save_every != 0:
                return
            mid_state = {
                "epochs_done": epoch_index, "history": history,
                "lr": optimizer.lr, "batch_size": args.batch_size,
                "weights": list(weights), "split": split,
                "mid_epoch": {
                    "epoch_index": epoch_index,
                    "batches_done": batches_done,
                    "total_batches": total_batches,
                    "order": [int(i) for i in order],
                    "train_totals": {k: float(v)
                                     for k, v in totals.items()},
                    "train_n_batches": n_batches,
                },
            }
            try:
                save_checkpoint(model, char_vocab, syl_vocab, mid_path,
                                training_state=mid_state,
                                optimizer_state=optimizer.state_dict(),
                                rng_state=nn.rng_state_dict(rng))
            except Exception as exc:  # noqa: BLE001 - não matar o treino
                print(f"AVISO: não consegui guardar o checkpoint a "
                      f"meio da época ({exc}); o treino continua.",
                      file=sys.stderr)
                return
            print(f"Checkpoint a meio da época {epoch_index + 1}: "
                  f"lote {batches_done}/{total_batches} -> {mid_path}",
                  flush=True)

    try:
        history = train_model(model, train, val, epochs=args.epochs,
                              batch_size=args.batch_size, lr=args.lr,
                              seed=args.train_seed, weights=weights,
                              optimizer=optimizer, rng=rng,
                              start_epoch=start_epoch,
                              resume_mid_epoch=mid_epoch, on_batch=on_batch,
                              history=history)
    except ValueError as exc:
        # Revisão PR #6 (P2): checkpoint a meio da época adulterado
        # ou incompatível — a validação em rnn.train_model levanta
        # ValueError; aqui vira ERRO e saída 1, como as outras
        # rejeições de resume.
        print(f"ERRO: {exc}", file=sys.stderr)
        return 1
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
        "syl_weight": args.syl_weight,
        "n_train_sentences": len(train), "n_val_sentences": len(val),
        "n_train_chars": n_train_chars, "n_val_chars": n_val_chars,
        "n_char_vocab": len(char_vocab), "n_syl_vocab": len(syl_vocab),
        "epochs": args.epochs, "lr": optimizer.lr, "elapsed_s": elapsed,
        "before": before, "after": after, "history": history,
        "samples_before": samples_before, "samples_after": samples_after,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
