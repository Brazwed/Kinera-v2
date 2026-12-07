"""Geração: amostra texto letra por letra a partir do modelo treinado.

O head de char é a única saída usada para gerar. A última sílaba
completa é acompanhada com o próprio modelo: quando o head de boundary
prevê uma fronteira depois do char gerado, os chars desde a última
fronteira formam a sílaba completa seguinte (ou <unk>, se ela não
estiver no vocab). Sem um silabificador externo — o modelo decide
onde a sílaba acaba, com o head que foi treinado para isso.
"""

import numpy as np

from .data import BOS, EOS, PAD_SYL, UNK_CHAR, UNK_SYL

__all__ = ["generate"]


def generate(model, char_vocab, syl_vocab, seed_text="", max_len=30,
             temperature=1.0, seed=0):
    """Gera até `max_len` chars. Devolve a string gerada (sem BOS/EOS)."""
    rng = np.random.default_rng(seed)
    char_to_id = {c: i for i, c in enumerate(char_vocab)}
    syl_to_id = {s: i for i, s in enumerate(syl_vocab)}
    ctx = model.ctx

    # Contexto inicial: BOS + chars da semente (minúsculos).
    context = [BOS] * ctx
    for ch in seed_text.lower():
        if ch in char_to_id:
            context.append(ch)
        elif UNK_CHAR in char_to_id:
            context.append(UNK_CHAR)
    context = context[-ctx:]

    last_syl = PAD_SYL
    current_syl_chars = []  # chars da sílaba em curso
    out = []
    for _ in range(max_len):
        x_char = np.array([[char_to_id[c] for c in context]], dtype=np.int64)
        x_syl = np.array([syl_to_id.get(last_syl, syl_to_id[UNK_SYL])],
                         dtype=np.int64)
        logits_char, _, logits_bound = model.forward(x_char, x_syl)
        char_logits = logits_char[0].copy()
        if UNK_CHAR in char_to_id:
            char_logits[char_to_id[UNK_CHAR]] = -np.inf
        probs = np.exp(char_logits - char_logits.max())
        probs = probs / probs.sum()
        if temperature <= 0:
            nxt = int(probs.argmax())
        else:
            scaled = np.log(np.clip(probs, 1e-12, 1.0)) / temperature
            scaled = np.exp(scaled - scaled.max())
            scaled = scaled / scaled.sum()
            nxt = int(rng.choice(len(probs), p=scaled))
        char = char_vocab[nxt]
        if char == EOS:
            break
        out.append(char)
        # Fronteira de sílaba depois deste char? (só no modelo com sílaba)
        if logits_bound is not None and model.use_syllable:
            boundary = float(1.0 / (1.0 + np.exp(-logits_bound[0]))) > 0.5
        else:
            boundary = False
        current_syl_chars.append(char)
        if boundary and model.use_syllable:
            last_syl = "".join(current_syl_chars)
            if last_syl not in syl_to_id:
                last_syl = UNK_SYL
            current_syl_chars = []
        context = (context + [char])[-ctx:]
    return "".join(out)
