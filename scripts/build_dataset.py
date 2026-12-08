"""Gera os exemplos de treino/validação a partir do silabas-pt.

Entrada: data/raw/silabas_pt/syls.csv (ver scripts/import_silabas_pt.py)
Saída: data/processed/dataset.json com vocabs + exemplos.

Por omissão: 1.000 palavras de treino + 1.000 de validação, seed 42,
como no projeto anterior. O vocabulário de sílaba fica com as 800
mais frequentes. A validação é FIXA: são sempre as primeiras 1.000
palavras do embaralhamento (seed 42), qualquer que seja --n-train,
para os runs serem comparáveis no mesmo val (ver split_words).

Com --fallback (só para o primeiro teste, sem o CSV): usa a amostra
de palavras embutida em src/kinera/data.py, com 100 de treino e 100
de validação, e marca o dataset como fallback no ficheiro.

Uso:
    python scripts/build_dataset.py [--n-train 1000] [--n-val 1000]
                                    [--seed 42] [--fallback]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kinera.data import (  # noqa: E402
    FALLBACK_WORDS,
    build_examples,
    build_vocabs,
    load_words,
    save_processed,
    split_words,
)

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "silabas_pt" / "syls.csv"
OUT_DIR = ROOT / "data" / "processed"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Constrói o dataset.")
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-syl", type=int, default=800)
    ap.add_argument("--ctx", type=int, default=4)
    ap.add_argument("--fallback", action="store_true",
                    help="Usa a amostra embutida, sem o CSV real.")
    args = ap.parse_args(argv)

    if args.fallback:
        print("AVISO: a usar a amostra de reserva (fallback), não o silabas-pt.")
        words = list(FALLBACK_WORDS)
        n_train, n_val = min(args.n_train, 100), min(args.n_val, 100)
        fallback = True
    else:
        if not RAW_CSV.exists():
            print(f"ERRO: {RAW_CSV} não existe.", file=sys.stderr)
            print("Corra: python scripts/import_silabas_pt.py", file=sys.stderr)
            print("Ou use --fallback para o primeiro teste.", file=sys.stderr)
            return 1
        words = load_words(RAW_CSV)
        n_train, n_val = args.n_train, args.n_val
        fallback = False
    print(f"Palavras únicas carregadas: {len(words)}")

    train_words, val_words = split_words(words, n_train, n_val, args.seed)
    # Ajusta os vocabulários apenas no treino: a validação não deve
    # influenciar as classes de char/sílaba nem o corte das 800 sílabas.
    char_vocab, char_to_id, syl_vocab, syl_to_id = build_vocabs(
        train_words, max_syl=args.max_syl)
    train = build_examples(train_words, char_to_id, syl_to_id, args.ctx)
    val = build_examples(val_words, char_to_id, syl_to_id, args.ctx)
    save_processed(OUT_DIR, char_vocab, syl_vocab, train, val, args.ctx)

    val_char_count = sum(len(word) for word, _ in val_words)
    val_char_unk = sum(
        1 for word, _ in val_words for char in word if char not in char_to_id)
    val_syl_count = sum(len(syls) for _, syls in val_words)
    val_syl_unk = sum(
        1 for _, syls in val_words for syl in syls if syl not in syl_to_id)

    meta = {"fallback": fallback,
            "n_train_words": len(train_words), "n_val_words": len(val_words),
            "n_train_positions": int(train["x_char"].shape[0]),
            "n_val_positions": int(val["x_char"].shape[0]),
            "n_char": len(char_vocab), "n_syl": len(syl_vocab),
            "val_char_unknown": val_char_unk,
            "val_char_total": val_char_count,
            "val_char_unknown_rate": (val_char_unk / val_char_count
                                       if val_char_count else 0.0),
            "val_syl_unknown": val_syl_unk,
            "val_syl_total": val_syl_count,
            "val_syl_unknown_rate": (val_syl_unk / val_syl_count
                                     if val_syl_count else 0.0)}
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2),
                                       encoding="utf-8")
    print(f"Treino: {meta['n_train_words']} palavras, "
          f"{meta['n_train_positions']} posições")
    print(f"Validação: {meta['n_val_words']} palavras, "
          f"{meta['n_val_positions']} posições")
    print(f"Vocab: {meta['n_char']} chars, {meta['n_syl']} sílabas")
    print("Desconhecidos na validação: "
          f"chars {val_char_unk}/{val_char_count} "
          f"({meta['val_char_unknown_rate']:.2%}), "
          f"sílabas {val_syl_unk}/{val_syl_count} "
          f"({meta['val_syl_unknown_rate']:.2%})")
    print(f"Guardado em {OUT_DIR / 'dataset.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
