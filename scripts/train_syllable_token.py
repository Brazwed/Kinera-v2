"""Treina o experimento sílaba-como-token.

Uso:
    python scripts/train_syllable_token.py [--epochs 2]
        [--save checkpoints/model-syl-token.json]

Lê as mesmas palavras do dataset de 10k (silabas-pt, seed 42) via
data.py — o split e o vocab de sílaba são os mesmos do run de char.
Imprime um relatório JSON no fim (loss de sílaba antes/depois, baseline
de unigrama, nats por char indicativo, amostras geradas).
"""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kinera import nn  # noqa: E402
from kinera.data import build_vocabs, load_words, split_words  # noqa: E402
from kinera.syllable_token import (  # noqa: E402
    EOS_SYL,
    SyllableTokenModel,
    build_syllable_examples,
    evaluate,
    generate_syllables,
    save_checkpoint,
    train_model,
)

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "silabas_pt" / "syls.csv"

PROMPTS = [["co"], ["ca"], ["por"], [], ["a"]]


def _total_nll(model, examples, batch_size=256):
    """NLL total exata (soma de -log p do alvo) no conjunto."""
    total, n = 0.0, 0
    for i in range(0, examples["x_syl"].shape[0], batch_size):
        batch = {k: v[i:i + batch_size] for k, v in examples.items()}
        probs = nn.softmax(model.forward(batch["x_syl"]))
        tgt = batch["y_syl"]
        total += float(-np.log(np.clip(
            probs[np.arange(len(tgt)), tgt], 1e-12, 1.0)).sum())
        n += len(tgt)
    return total, n


def _unigram_baseline(train_y, val_y, n_vocab):
    """Baseline: prevê sempre segundo a frequência do treino.

    Devolve (loss no val, acurácia no val). Piso 1e-12 para sílabas do
    val que nunca apareceram no treino.
    """
    freq = Counter(int(y) for y in train_y)
    total = sum(freq.values())
    p = np.full(n_vocab, 1e-12)
    for k, v in freq.items():
        p[k] = v / total
    p = p / p.sum()
    val = np.array(val_y)
    loss = float(-np.log(p[val]).mean())
    acc = float((p.argmax() == val).mean())
    return loss, acc


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Treina o experimento sílaba-como-token.")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--ctx-syl", type=int, default=3)
    ap.add_argument("--n-train", type=int, default=10000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", type=Path, default=None)
    args = ap.parse_args(argv)

    # Revisão da main (P2): os outros três scripts de treino já
    # rejeitam --epochs <= 0; este não validava — 0 corria zero épocas
    # em silêncio e guardava um checkpoint sem treinar nada.
    if args.epochs <= 0:
        print("ERRO: --epochs tem de ser > 0.", file=sys.stderr)
        return 1

    if not RAW_CSV.exists():
        print(f"ERRO: {RAW_CSV} não existe.", file=sys.stderr)
        return 1
    words = load_words(RAW_CSV)
    # Split PRIMEIRO, vocab SÓ do treino (issue #3 / PR #4): a
    # validação não deve influenciar as classes de sílaba nem o corte
    # das 800 sílabas mais frequentes.
    train_words, val_words = split_words(words, args.n_train, args.n_val, 42)
    _, _, syl_vocab, syl_to_id = build_vocabs(train_words, max_syl=800)
    token_vocab = list(syl_vocab) + [EOS_SYL]
    eos_id = len(syl_vocab)
    train = build_syllable_examples(train_words, syl_to_id,
                                    args.ctx_syl, eos_id)
    val = build_syllable_examples(val_words, syl_to_id,
                                  args.ctx_syl, eos_id)
    n_chars_val = sum(len(w) for w, _ in val_words)
    unk_rate_train = float((train["y_syl"] == syl_to_id["<unk>"]).mean())
    unk_rate_val = float((val["y_syl"] == syl_to_id["<unk>"]).mean())
    print(f"Treino: {len(train_words)} palavras, "
          f"{train['x_syl'].shape[0]} posições de sílaba; "
          f"validação: {len(val_words)} palavras, "
          f"{val['x_syl'].shape[0]} posições")
    print(f"Vocab de tokens: {len(token_vocab)} "
          f"(802 sílabas + <eos>); <unk> no alvo: "
          f"treino {unk_rate_train:.3f}, val {unk_rate_val:.3f}")

    uni_loss, uni_acc = _unigram_baseline(train["y_syl"], val["y_syl"],
                                          len(token_vocab))
    print(f"Baseline unigrama no val: loss={uni_loss:.4f} acc={uni_acc:.3f} "
          f"(adivinhar ao acaso: loss={math.log(len(token_vocab)):.4f})")

    model = SyllableTokenModel(len(token_vocab), d=args.d,
                               hidden=args.hidden, ctx_syl=args.ctx_syl,
                               seed=args.seed)
    print(f"Modelo: {model.n_params} parâmetros")

    def _samples(m, temperature):
        return ["".join(generate_syllables(
                    m, token_vocab, prompt_syls=p, max_syl=8,
                    temperature=temperature, seed=100 + i))
                for i, p in enumerate(PROMPTS)]

    before = evaluate(model, val)
    print(f"Antes: val syl_loss={before['syl_loss']:.4f} "
          f"acc={before['syl_acc']:.3f}")

    history = train_model(model, train, val, epochs=args.epochs,
                          batch_size=args.batch_size, lr=args.lr,
                          seed=args.seed)
    after = evaluate(model, val)
    nll_val, n_val_pos = _total_nll(model, val)
    nats_per_char = nll_val / n_chars_val
    print(f"Depois: val syl_loss={after['syl_loss']:.4f} "
          f"acc={after['syl_acc']:.3f} | "
          f"NLL total no val={nll_val:.1f} nats em {n_val_pos} posições, "
          f"{n_chars_val} chars -> {nats_per_char:.4f} nats/char (indicativo)")

    samples_t08 = _samples(model, 0.8)
    samples_greedy = _samples(model, 0.0)
    print("Amostras temp 0.8:", samples_t08)
    print("Amostras greedy:", samples_greedy)

    state = {"epochs_done": args.epochs, "history": history}
    if args.save:
        save_checkpoint(model, token_vocab, args.save,
                        training_state=state,
                        metadata={"n_train": args.n_train,
                                  "n_val": args.n_val})
        print(f"Checkpoint guardado em {args.save}")

    report = {
        "params": model.n_params,
        "n_train_words": len(train_words), "n_val_words": len(val_words),
        "n_train_positions": int(train["x_syl"].shape[0]),
        "n_val_positions": int(val["x_syl"].shape[0]),
        "n_chars_val": n_chars_val,
        "unk_rate_train": unk_rate_train, "unk_rate_val": unk_rate_val,
        "unigram_baseline": {"val_loss": uni_loss, "val_acc": uni_acc},
        "random_loss": math.log(len(token_vocab)),
        "epochs": args.epochs, "lr": args.lr,
        "before": before, "after": after, "history": history,
        "val_nll_total": nll_val, "nats_per_char": nats_per_char,
        "samples_temp08": samples_t08, "samples_greedy": samples_greedy,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
