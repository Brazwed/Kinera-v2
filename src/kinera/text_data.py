"""Texto corrido (ponto 6, issue #1): treinar em frases, não em palavras isoladas.

Até aqui o modelo só via palavras isoladas do silabas-pt — sem frase,
sem espaço, sem contexto entre palavras. O feedforward saturou nos
~1,98 e o RNN nos ~1,82 de char loss, e nem mais dados nem modelo maior
moveram isso. A hipótese do ponto 6 é que o contexto real de frase
ajuda: o modelo aprende como as palavras se juntam, não só como se
escreve cada uma.

Fonte: BlogSet-BR (via falabrasil/text-datasets). O ficheiro original
da PUCRS tem 7,4M de posts / 2,1B de palavras (~4,7 GB) — grande demais
para este modelo pequeno. Usa-se a amostra oficial do mesmo dataset no
Hugging Face (tallesl/blogsetbr, `blogsetbr-exemplos.csv`, 3.000 posts,
~5,25M de caracteres), guardada em data/raw/blogset/ (gitignored, nunca
commitada). Licença do BlogSet-BR: Apache 2.0.

Limpeza mínima, de propósito: o ponto é manter a estrutura da frase —
espaços, pontuação e fim de frase. Só se tira o que não é texto
(HTML, URLs, entidades) e se normaliza o espaço em branco.

Uma frase é uma SEQUÊNCIA: o estado escondido da RNN é carregado
letra por letra ao longo da frase e recomeça em cada frase. O contexto
entre frases perde-se — limitação honesta desta primeira versão, a
notar nos resultados. As sílabas continuam a ajudar (3 heads): cada
palavra da frase é silabificada com o dicionário do silabas-pt
(palavras fora do dicionário ficam com sílaba <unk>).
"""

import csv
import html
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

from .data import BOS, EOS, PAD_SYL, UNK_CHAR, UNK_SYL, build_vocabs

__all__ = [
    "clean_text",
    "is_portuguese",
    "load_blogset",
    "load_canarim_outputs",
    "load_canarim_qa",
    "split_sentences",
    "split_texts",
    "build_text_sequences",
    "text_vocab",
]

# Letras que podem aparecer no texto (minúsculas, português).
_PT_LETTERS = set("abcdefghijklmnopqrstuvwxyzàáâãäéèêëíïóôõöúùûüçñ")
# Regra de filtro: no máximo 2% das letras fora do alfabeto português.
_MAX_FOREIGN_RATIO = 0.02
_WORD_RE = re.compile(r"[a-zàáâãéèêíïóôõöúùûüçñ]+", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_WS_RE = re.compile(r"\s+")
# Caracteres que se mantêm no texto limpo, além das letras.
_KEEP_PUNCT = set(" .,!?;:'\"()-—%0123456789")


def clean_text(text):
    """HTML/entidades/URLs fora, espaço normalizado, resto fica.

    Mantém letras (com acentos), dígitos, espaço e pontuação comum.
    Tudo em minúsculas. Devolve "" se não sobrar texto útil.
    """
    if not text:
        return ""
    text = html.unescape(text)
    text = _TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = text.lower()
    text = "".join(ch if (ch.isalpha() or ch in _KEEP_PUNCT or ch == "\n")
                   else " " for ch in text)
    text = _WS_RE.sub(" ", text).strip()
    return text


def _is_non_latin_letter(ch):
    """True se ch é uma letra de um alfabeto não latino (CJK, cirílico,
    árabe, grego, hebraico, hiragana, hangul...). Só entram letras
    (categoria Unicode L*): 'º'/'ª' são números, não letras, e são
    comuns em português ("1º lugar") — não contam aqui. O nome
    Unicode das letras latinas começa sempre por "LATIN"."""
    if not unicodedata.category(ch).startswith("L"):
        return False
    name = unicodedata.name(ch, "")
    return bool(name) and not name.startswith("LATIN")


def is_portuguese(text):
    """Filtro de escrita latina, não identificação de língua: True se
    o texto parece português o bastante para o treino.

    Rejeita o post se tiver QUALQUER letra de alfabeto não latino
    (CJK, cirílico, árabe, grego...) ou se mais de 2% das letras
    estiverem fora do alfabeto português (ß, ł, ı...). Mas texto em
    espanhol ou inglês, em alfabeto latino, passa — "filtrado por
    escrita latina" é mais exato do que "só português". Uma ou duas
    palavras estrangeiras citadas num post português passam — o
    filtro é contra posts inteiros noutra língua, não contra
    citações. Sem letras nenhumas, não é português. 'º'/'ª' são
    indicadores ordinais ("1º lugar"), comuns em português — não
    contam como letras aqui, apesar de a categoria Unicode deles
    ser Lo.
    """
    letters = [ch for ch in text
               if ch not in "ºª"
               and unicodedata.category(ch).startswith("L")]
    if not letters:
        return False
    if any(_is_non_latin_letter(ch) for ch in letters):
        return False
    foreign = sum(1 for ch in letters if ch.lower() not in _PT_LETTERS)
    return foreign / len(letters) <= _MAX_FOREIGN_RATIO


def load_blogset(csv_path):
    """Lê blogsetbr-exemplos.csv -> lista de textos limpos (posts).

    Posts fora da escrita latina / com demasiadas letras fora do
    alfabeto português (is_portuguese) ficam de fora: a fatia maior
    do BlogSet traz posts estrangeiros, e eles inchavam o vocab de
    chars (100 -> 359, com CJK) sem ajudar o modelo.
    """
    csv.field_size_limit(sys.maxsize)
    texts = []
    with open(csv_path, newline="", encoding="utf-8",
              errors="replace") as f:
        for row in csv.DictReader(f):
            content = row.get("content") or ""
            cleaned = clean_text(content)
            if cleaned and is_portuguese(cleaned):
                texts.append(cleaned)
    return texts


def load_canarim_outputs(jsonl_path):
    """Lê canarim-outputs.jsonl (um {"output": ...} por linha) ->
    lista de textos limpos (só o campo `output`).

    Fonte secundária do ponto 6 (Canarim-Instruct-PTBR, instruções em
    português): é formato instrução/resposta, não prosa natural — por
    isso nunca substitui o BlogSet-BR, só serve de comparação.
    """
    import json

    texts = []
    with open(jsonl_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            output = json.loads(line).get("output") or ""
            cleaned = clean_text(output)
            if cleaned and is_portuguese(cleaned):
                texts.append(cleaned)
    return texts


def load_canarim_qa(jsonl_path, max_len=300):
    """Lê canarim-instruct-*.jsonl (um {"instruction", "input",
    "output"} por linha) -> lista de textos pergunta-resposta.

    Formato exato de cada exemplo (depois de clean_text, que põe
    tudo em minúsculas e junta as linhas):
        "pergunta: <instruction> <input> resposta: <output>"
    O `input` só entra quando não está vazio. Exemplos sem output
    ficam de fora. Cada exemplo é UM texto (uma sequência de
    treino): a pergunta e a resposta têm de ficar juntas, com o
    estado da RNN carregado da pergunta para a resposta — é esse
    o ponto do piloto pergunta-resposta. Por isso o texto é
    truncado a `max_len` caracteres (o corte pode cair a meio de
    uma palavra, no fim de respostas longas); a transição
    pergunta -> resposta está sempre presente. O filtro de escrita
    latina (is_portuguese) aplica-se como no BlogSet.
    """
    import json

    texts = []
    with open(jsonl_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            output = (row.get("output") or "").strip()
            if not output:
                continue
            question = (row.get("instruction") or "").strip()
            extra = (row.get("input") or "").strip()
            if extra:
                question = f"{question} {extra}".strip()
            if not question:
                continue
            raw = f"Pergunta: {question}\nResposta: {output}"
            cleaned = clean_text(raw)
            if cleaned and is_portuguese(cleaned):
                texts.append(cleaned[:max_len])
    return texts


def split_sentences(text, min_len=20, max_len=200):
    """Um post -> frases (20 a 200 chars), com a pontuação final."""
    parts = re.split(r"(?<=[.!?])\s+", text)
    out = []
    for p in parts:
        p = p.strip()
        if min_len <= len(p) <= max_len:
            out.append(p)
    return out


def split_texts(texts, n_val=200, seed=42):
    """Split FIXO ao nível do post: val = primeiros n_val do shuffle.

    Como no split de palavras (issue #1, ponto 1): mudar o tamanho do
    treino nunca muda a validação. Frases de um mesmo post nunca se
    misturam entre treino e validação.
    """
    if n_val <= 0:
        raise ValueError(f"n_val ({n_val}) tem de ser > 0")
    if n_val >= len(texts):
        raise ValueError(f"n_val ({n_val}) >= nº de posts ({len(texts)})")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(texts))
    shuffled = [texts[i] for i in idx]
    return shuffled[n_val:], shuffled[:n_val]


def text_vocab(train_sentences, syl_dict, max_syl=800):
    """Vocabs só do treino (issue #3 / PR #4, sem vazamento).

    Chars: todos os chars das frases de treino + BOS + EOS + <unk>.
    Sílabas: as `max_syl` mais frequentes das palavras de treino que
    estão no dicionário de sílabas.
    """
    chars = sorted({ch for s in train_sentences for ch in s})
    char_vocab = [BOS, EOS, UNK_CHAR] + chars
    char_to_id = {c: i for i, c in enumerate(char_vocab)}
    occ = []
    for s in train_sentences:
        for w in _WORD_RE.findall(s):
            if w in syl_dict:
                occ.append((w, syl_dict[w]))
    _, _, syl_vocab, syl_to_id = build_vocabs(occ, max_syl=max_syl)
    return char_vocab, char_to_id, syl_vocab, syl_to_id


def _syllable_spans(sentence, syl_dict):
    """Para cada posição da frase: sílaba que a contém e se é início.

    Devolve (syl_of_pos, bound_of_pos, spans), onde spans é a lista
    de (início, fim, sílaba) das sílabas conhecidas da frase.
    """
    n = len(sentence)
    syl_of_pos = [None] * n
    bound_of_pos = [0] * n
    spans = []
    for m in _WORD_RE.finditer(sentence):
        word = m.group(0)
        syls = syl_dict.get(word)
        if not syls:
            continue
        pos = m.start()
        for s in syls:
            spans.append((pos, pos + len(s), s))
            for k in range(pos, min(pos + len(s), n)):
                syl_of_pos[k] = s
            bound_of_pos[pos] = 1
            pos += len(s)
    return syl_of_pos, bound_of_pos, spans


def build_text_sequences(sentences, char_to_id, syl_to_id, syl_dict):
    """Frases -> sequências de treino da RNN (mesmo formato que
    build_rnn_sequences: x_in, x_syl, y_char, y_syl, y_bound, length).

    Posição t (0..n, n = len(frase)): entrada é o char t-1 (BOS no
    passo 0), alvo é o char t (EOS no fim). x_syl é a última sílaba
    completa antes de t; y_syl é a sílaba do char t (<unk> em espaços
    e pontuação); y_bound é 1 no início de uma sílaba.
    """
    seqs = []
    unk_char_id = char_to_id.get(UNK_CHAR)
    unk_syl_id = syl_to_id[UNK_SYL]
    pad_syl_id = syl_to_id[PAD_SYL]

    def char_id(ch):
        if ch in char_to_id:
            return char_to_id[ch]
        if unk_char_id is None:
            raise ValueError(f"Caractere {ch!r} fora do vocabulário.")
        return unk_char_id

    for s in sentences:
        n = len(s)
        syl_of_pos, bound_of_pos, spans = _syllable_spans(s, syl_dict)
        x_in = np.array([char_to_id[BOS]] + [char_id(c) for c in s],
                        dtype=np.int64)
        x_syl = np.zeros(n + 1, dtype=np.int64)
        y_char = np.zeros(n + 1, dtype=np.int64)
        y_syl = np.zeros(n + 1, dtype=np.int64)
        y_bound = np.zeros(n + 1, dtype=np.float64)
        for t in range(n + 1):
            last = PAD_SYL
            for start, end, syl in spans:
                if end <= t:
                    last = syl
            x_syl[t] = syl_to_id.get(last, pad_syl_id)
            if t < n:
                y_char[t] = char_id(s[t])
                syl = syl_of_pos[t]
                y_syl[t] = syl_to_id.get(syl, unk_syl_id) if syl else unk_syl_id
                y_bound[t] = bound_of_pos[t]
            else:
                y_char[t] = char_to_id[EOS]
                y_syl[t] = syl_to_id.get(spans[-1][2], unk_syl_id) if spans else unk_syl_id
                y_bound[t] = 0
        seqs.append({"x_in": x_in, "x_syl": x_syl, "y_char": y_char,
                     "y_syl": y_syl, "y_bound": y_bound, "length": n + 1})
    return seqs
