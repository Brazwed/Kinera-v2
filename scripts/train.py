"""Treina o modelo mínimo.

Uso:
    python scripts/train.py [--epochs 2] [--save checkpoints/model.json]
                            [--resume checkpoints/model.json] [--char-only]
                            [--examples 1000] [--lr 0.01] [--seed 0]

Imprime um relatório JSON no fim (loss inicial/final, acurácia e
amostras geradas antes e depois do treino). O checkpoint só é
guardado com --save.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kinera import nn  # noqa: E402
from kinera.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from kinera.data import arrays_fingerprint, load_processed  # noqa: E402
from kinera.generate import generate  # noqa: E402
from kinera.model import HybridModel  # noqa: E402
from kinera.train import evaluate, train_model  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"

PROMPTS = ["co", "ca", "por", "a", "mo"]


def _samples(model, char_vocab, syl_vocab, seed=0):
    return [generate(model, char_vocab, syl_vocab, seed_text=p,
                     max_len=20, temperature=0.8, seed=seed + i)
            for i, p in enumerate(PROMPTS)]


def _arch_compat_error(model, hidden, d, char_only=None):
    """Devolve uma mensagem de erro se --hidden/--d/--char-only pedirem
    uma arquitetura diferente da do modelo carregado do checkpoint,
    ou None se baterem. O checkpoint manda na arquitetura: o modelo
    carregado usa hidden/d/use_syllable guardados, por isso pedir
    outros valores não mudaria o modelo — só o relatório mentiria.
    char_only=None (default) não verifica a sílaba, para compat com
    chamadas antigas; num resume passa-se args.char_only. Revisão
    PR #2."""
    if hidden != model.hidden or d != model.d:
        return (f"o checkpoint foi treinado com hidden={model.hidden}, "
                f"d={model.d}, esta corrida pede hidden={hidden}, "
                f"d={d}; a arquitetura do checkpoint não pode mudar. "
                f"Use --hidden {model.hidden} --d {model.d} para "
                f"retomar.")
    if char_only is not None and (not char_only) != model.use_syllable:
        want = "só-char" if char_only else "com heads de sílaba"
        got = ("só-char" if not model.use_syllable
               else "com heads de sílaba")
        return (f"o checkpoint foi treinado {got}, esta corrida pede "
                f"{want}; a arquitetura do checkpoint não pode mudar. "
                f"Use {'--char-only' if not model.use_syllable else 'sem --char-only'} "
                f"para retomar.")
    return None


def _resume_compat_error(state, batch_size, weights=None, split=None):
    """Devolve uma mensagem de erro se o checkpoint foi treinado com
    batch_size, pesos da loss ou conjunto de treino diferentes dos
    pedidos, ou None se for compatível. Um resume com outra ordem de
    lotes, outro objetivo ou outros dados não seria uma retomada
    exata. Checkpoints v1 não guardam estes campos — nesse caso não
    há nada a rejeitar. O feedforward não guarda pesos da loss (são
    sempre os mesmos), por isso weights é None aqui. `split` é um
    dict com ctx, nº de posições de treino e o fingerprint dos arrays
    de treino (ver arrays_fingerprint em kinera/data.py)."""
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
    ap = argparse.ArgumentParser(description="Treina o Kinera v2 mínimo.")
    ap.add_argument("--data", type=Path, default=DATA_DIR)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=None,
                    help="Tamanho do contexto de chars. Tem de bater com o "
                         "ctx do dataset (ver scripts/build_dataset.py "
                         "--ctx); se for outro, o treino recusa-se a correr.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--char-only", action="store_true",
                    help="Baseline só-char, sem os heads de sílaba.")
    ap.add_argument("--save", type=Path, default=None)
    ap.add_argument("--resume", type=Path, default=None)
    args = ap.parse_args(argv)

    # Revisão PR #6 (P2): --epochs 0 (ou negativo) corria zero épocas
    # em silêncio e guardava um checkpoint sem treinar nada. Recusar
    # logo após o parse, antes de qualquer leitura de ficheiro.
    if args.epochs <= 0:
        print("ERRO: --epochs tem de ser > 0.", file=sys.stderr)
        return 1

    if not (args.data / "dataset.json").exists():
        print(f"ERRO: {args.data / 'dataset.json'} não existe.", file=sys.stderr)
        print("Corra primeiro: python scripts/build_dataset.py", file=sys.stderr)
        return 1
    ctx, char_vocab, syl_vocab, train, val = load_processed(args.data)
    if args.ctx is not None and args.ctx != ctx:
        print(f"ERRO: --ctx {args.ctx} não bate com o ctx do dataset "
              f"({ctx}).", file=sys.stderr)
        print("Reconstroi o dataset: "
              f"python scripts/build_dataset.py --ctx {args.ctx}",
              file=sys.stderr)
        return 1
    # hidden/d só são conhecidos depois de carregar o modelo: num
    # resume vêm do checkpoint, não dos argumentos (revisão PR #2).
    print(f"Contexto: {ctx} chars")
    print(f"Treino: {train['x_char'].shape[0]} posições, "
          f"validação: {val['x_char'].shape[0]} posições")
    print(f"Vocab: {len(char_vocab)} chars, {len(syl_vocab)} sílabas")
    # Identidade do conjunto de treino (revisão PR #2): o fingerprint
    # dos arrays de treino vai para o checkpoint, e o resume rejeita
    # dados diferentes.
    split = {"ctx": ctx,
             "n_train_positions": int(train["x_char"].shape[0]),
             "train_fingerprint": arrays_fingerprint(train)}

    if args.resume:
        # Revisão da main (P3): um checkpoint malformado (config em
        # falta, tipos errados) levantava KeyError/TypeError com
        # traceback — agora load_checkpoint levanta ValueError e aqui
        # vira ERRO limpo + saída 1, como as outras rejeições de
        # resume.
        try:
            (model, checkpoint_char_vocab, checkpoint_syl_vocab, state, _) = (
                load_checkpoint(args.resume, HybridModel))
        except ValueError as exc:
            print(f"ERRO: checkpoint inválido: {exc}", file=sys.stderr)
            return 1
        if (checkpoint_char_vocab != char_vocab
                or checkpoint_syl_vocab != syl_vocab
                or model.ctx != ctx):
            print("ERRO: o checkpoint não corresponde aos vocabulários/contexto "
                  "do dataset atual. Reconstrua o dataset e treine um modelo "
                  "novo, ou use dados compatíveis com o checkpoint.",
                  file=sys.stderr)
            return 1
        char_vocab = checkpoint_char_vocab
        syl_vocab = checkpoint_syl_vocab
        print(f"A retomar de {args.resume} (épocas feitas: "
              f"{state.get('epochs_done', '?')})")
        # A arquitetura do checkpoint manda: --hidden/--d/--char-only
        # diferentes não mudariam o modelo carregado, só o relatório.
        # Revisão PR #2: rejeitar em vez de exibir valores errados.
        arch_err = _arch_compat_error(model, args.hidden, args.d,
                                      args.char_only)
        if arch_err is not None:
            print(f"ERRO: {arch_err}", file=sys.stderr)
            return 1
        start_epoch = state.get("epochs_done", 0)
    else:
        model = HybridModel(len(char_vocab), len(syl_vocab),
                            d=args.d, hidden=args.hidden, ctx=ctx,
                            seed=args.seed,
                            use_syllable=not args.char_only)
        state = {}
        start_epoch = 0
    print(f"Modelo: {model.n_params} parâmetros "
          f"(hidden: {model.hidden}, d: {model.d}, "
          f"char-only: {not model.use_syllable})")
    # Ponto 7: o resume repõe o Adam e o RNG do checkpoint, para
    # continuar exatamente onde o treino parou. Sem estado guardado
    # (checkpoint v1), o Adam e o RNG recomeçam do zero, como antes.
    # O lr guardado no estado do Adam MANDA: se --lr for diferente
    # do lr do checkpoint, o resume usa o lr guardado e avisa.
    optimizer = nn.Adam(model.params(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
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
    compat_err = _resume_compat_error(state, args.batch_size,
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

    before = evaluate(model, val)
    samples_before = _samples(model, char_vocab, syl_vocab)
    print(f"Antes: val loss={before['loss']:.4f} "
          f"char={before['char_loss']:.4f} acc={before['char_acc']:.3f}")

    history = train_model(model, train, val, epochs=args.epochs,
                          batch_size=args.batch_size, lr=args.lr,
                          seed=args.seed, optimizer=optimizer, rng=rng,
                          start_epoch=start_epoch)
    after = evaluate(model, val)
    samples_after = _samples(model, char_vocab, syl_vocab)

    state = {"epochs_done": start_epoch + args.epochs, "history": history,
             "lr": optimizer.lr, "batch_size": args.batch_size,
             "split": split}
    if args.save:
        save_checkpoint(model, char_vocab, syl_vocab, args.save,
                        training_state=state,
                        metadata={"char_only": not model.use_syllable},
                        optimizer_state=optimizer.state_dict(),
                        rng_state=nn.rng_state_dict(rng))
        print(f"Checkpoint guardado em {args.save}")

    report = {
        "params": model.n_params, "char_only": not model.use_syllable,
        "epochs": args.epochs, "lr": optimizer.lr,
        "before": before, "after": after, "history": history,
        "samples_before": samples_before, "samples_after": samples_after,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
