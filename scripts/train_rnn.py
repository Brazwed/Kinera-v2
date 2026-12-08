"""Treina a RNN (Elman) do Kinera v2.

Uso:
    python scripts/train_rnn.py [--epochs 2] [--n-train 10000]
                                [--save checkpoints/model-rnn.json]
                                [--hidden 64] [--lr 0.01] [--seed 0]

Por omissão usa o dataset COMPLETO (148.340 treino + 1.000 val fixa,
seed 42) — o mesmo split do modelo feedforward, para os resultados
serem comparáveis no mesmo val. Com --n-train N usa só as primeiras
N palavras de treino (para uma prova rápida).

Imprime um relatório JSON no fim (loss inicial/final, acurácia e
amostras geradas antes e depois do treino). O checkpoint só é
guardado com --save.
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
from kinera.data import (  # noqa: E402
    build_vocabs,
    dataset_fingerprint,
    load_words,
    split_words,
)
from kinera.rnn import (  # noqa: E402
    RNNModel,
    build_rnn_sequences,
    evaluate,
    generate_rnn,
    load_checkpoint,
    save_checkpoint,
    train_model,
)

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "silabas_pt" / "syls.csv"

PROMPTS = ["co", "ca", "por", "a", "mo"]


def _samples(model, char_vocab, syl_vocab, seed=0, temperature=0.8,
             top_k=None):
    return [generate_rnn(model, char_vocab, syl_vocab, seed_text=p,
                         max_len=20, temperature=temperature, top_k=top_k,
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
    há nada a rejeitar. `split` é um dict com seed, n_train, n_val e
    train_fingerprint (ver dataset_fingerprint em kinera/data.py)."""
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
    ap = argparse.ArgumentParser(description="Treina a RNN do Kinera v2.")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--n-train", type=int, default=None,
                    help="Nº de palavras de treino (omissão: todas).")
    ap.add_argument("--n-val", type=int, default=1000)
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
    ap.add_argument("--temperature", type=float, default=0.8,
                    help="Temperatura das amostras geradas no relatório "
                         "(<= 0 = ganancioso).")
    ap.add_argument("--top-k", type=int, default=None,
                    help="Top-k das amostras geradas (omissão: sem limite).")
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--save", type=Path, default=None)
    ap.add_argument("--resume", type=Path, default=None)
    args = ap.parse_args(argv)

    # Revisão PR #6 (P2): --epochs 0 (ou negativo) corria zero épocas
    # em silêncio e guardava um checkpoint sem treinar nada (no
    # train_text_rnn.py, um resume a meio da época perdia ainda o
    # mid_epoch — ver lá). Recusar logo após o parse, antes de
    # qualquer leitura de ficheiro.
    if args.epochs <= 0:
        print("ERRO: --epochs tem de ser > 0.", file=sys.stderr)
        return 1

    # Revisão da main (P2): --syl-weight negativo maximiza a loss da
    # sílaba em silêncio (o gradiente desse head inverte-se) enquanto
    # a loss total cai — treino errado sem erro nenhum. Não há teto
    # imposto: pesos positivos grandes são hiperparâmetros legítimos
    # (a pesquisa usou 1,0); só o negativo inverte o objetivo.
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

    if not RAW_CSV.exists():
        print(f"ERRO: {RAW_CSV} não existe.", file=sys.stderr)
        return 1
    words = load_words(RAW_CSV)
    print(f"Palavras únicas carregadas: {len(words)}")
    n_train = (args.n_train if args.n_train is not None
               else len(words) - args.n_val)
    # Split PRIMEIRO, vocab SÓ do treino (issue #3 / PR #4): a
    # validação não deve influenciar as classes de char/sílaba nem o
    # corte das 800 sílabas mais frequentes.
    train_words, val_words = split_words(words, n_train, args.n_val,
                                         args.seed)
    # Identidade do conjunto de treino (revisão PR #2): o fingerprint
    # e os parâmetros do split vão para o checkpoint, e o resume
    # rejeita dados diferentes — mudar --seed ou --n-train muda o
    # conjunto e o resume deixaria de ser exato.
    split = {"seed": args.seed, "n_train": n_train, "n_val": args.n_val,
             "train_fingerprint": dataset_fingerprint(train_words)}
    char_vocab, char_to_id, syl_vocab, syl_to_id = build_vocabs(
        train_words)
    val_char_unk = sum(1 for w, _ in val_words for ch in w
                       if ch not in char_to_id)
    val_char_total = sum(len(w) for w, _ in val_words)
    val_syl_unk = sum(1 for _, ss in val_words for s in ss
                      if s not in syl_to_id)
    val_syl_total = sum(len(ss) for _, ss in val_words)
    print(f"Desconhecidos na validação: chars "
          f"{val_char_unk}/{val_char_total} "
          f"({val_char_unk / val_char_total:.2%}), sílabas "
          f"{val_syl_unk}/{val_syl_total} "
          f"({val_syl_unk / val_syl_total:.2%})")
    train = build_rnn_sequences(train_words, char_to_id, syl_to_id)
    val = build_rnn_sequences(val_words, char_to_id, syl_to_id)
    print(f"Treino: {len(train)} palavras, "
          f"validação: {len(val)} palavras (fixa, seed {args.seed})")
    print(f"Vocab: {len(char_vocab)} chars, {len(syl_vocab)} sílabas")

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
        # O checkpoint tem de bater com os vocabs do dataset atual
        # (PR #4): retomar um checkpoint de outro vocab mistura ids.
        if ck_char_vocab != char_vocab or ck_syl_vocab != syl_vocab:
            print("ERRO: o checkpoint não corresponde aos vocabulários "
                  "do dataset atual. Reconstrua o dataset e treine um "
                  "modelo novo, ou use dados compatíveis com o "
                  "checkpoint.", file=sys.stderr)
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
    # Revisão do PR #8 (P2): --syl-weight omitido num resume não
    # pode cair no default 0.7 e ser rejeitado por incompatibilidade
    # com um checkpoint treinado com 0.3 — o checkpoint manda. Sem
    # peso guardado (checkpoint v1) ou sem resume, vale o default
    # 0.7. Um valor explícito diferente do guardado continua a ser
    # rejeitado em _resume_compat_error(), abaixo. Mesmo bug que
    # no train_text_rnn.py, corrigido nos dois.
    if args.syl_weight is None:
        saved_weights = state.get("weights")
        if saved_weights is not None:
            args.syl_weight = float(saved_weights[1])
            print(f"--syl-weight restaurado do checkpoint: "
                  f"{args.syl_weight}")
        else:
            args.syl_weight = 0.7
    # Ponto 7: o resume repõe o Adam e o RNG do checkpoint, para
    # continuar exatamente onde o treino parou. Sem estado guardado
    # (checkpoint v1), o Adam e o RNG recomeçam do zero, como antes.
    # O lr guardado no estado do Adam MANDA: se --lr for diferente
    # do lr do checkpoint, o resume usa o lr guardado e avisa (um
    # resume com outro lr não seria uma retomada exata).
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
        "params": model.n_params, "hidden": model.hidden, "d": model.d,
        "syl_weight": args.syl_weight,
        "n_train_words": len(train), "n_val_words": len(val),
        "epochs": args.epochs, "lr": optimizer.lr, "elapsed_s": elapsed,
        "before": before, "after": after, "history": history,
        "samples_before": samples_before, "samples_after": samples_after,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
