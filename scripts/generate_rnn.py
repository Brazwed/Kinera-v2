"""Gera texto com um checkpoint RNN guardado (ponto 5, issue #1).

Uso:
    python scripts/generate_rnn.py --checkpoint checkpoints/model-rnn.json \
        --prompt co --prompt ca [--temperature 0.8] [--top-k 20] \
        [--max-len 20] [--seed 0] [--n-per-prompt 1]

Serve tanto para o modelo de palavras como para o de texto corrido:
o checkpoint traz os vocabs, por isso basta dar os prompts certos
("co", "ca" para palavras; "o ", "hoje " para texto). A temperatura
<= 0 é gananciosa; top-k limita a amostragem às k letras mais
prováveis de cada passo (omissão: sem limite). <unk> nunca é emitido.
Imprime um relatório JSON com as amostras.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kinera.rnn import generate_rnn, load_checkpoint  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Gera texto com um checkpoint RNN.")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--prompt", action="append", default=[],
                    help="Prompt inicial (pode repetir).")
    ap.add_argument("--max-len", type=int, default=20)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-per-prompt", type=int, default=1,
                    help="Amostras por prompt (seed base + i).")
    args = ap.parse_args(argv)

    model, char_vocab, syl_vocab, state, _ = load_checkpoint(
        args.checkpoint)
    prompts = args.prompt or [""]
    samples = []
    for i, prompt in enumerate(prompts):
        for j in range(args.n_per_prompt):
            samples.append({
                "prompt": prompt,
                "text": generate_rnn(
                    model, char_vocab, syl_vocab, seed_text=prompt,
                    max_len=args.max_len, temperature=args.temperature,
                    top_k=args.top_k, seed=args.seed + i * 100 + j),
            })
    report = {
        "checkpoint": str(args.checkpoint),
        "epochs_done": state.get("epochs_done"),
        "temperature": args.temperature, "top_k": args.top_k,
        "max_len": args.max_len, "seed": args.seed,
        "samples": samples,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
