"""Dados: texto em português, vocab de letra e de sílaba.

Fonte: silabas-pt (ver data/manifests/sources.json). O CSV cru não está
no repo; ele vive em data/raw/silabas_pt/syls.csv (gitignored).

Formato do CSV: word,category,syl,syl_positions,syl_strong.
A coluna `syl` separa as sílabas com `|` e marca a sílaba tónica com
`**...**` (e, em alguns casos, `__...__`). Exemplo:
    computador -> "com|pu|ta|**dor**"  -> ["com", "pu", "ta", "dor"]

Um exemplo de treino é UMA palavra. Para cada posição t da palavra
(incluindo o fim, que prevê EOS), o modelo recebe:
  - contexto: os últimos `ctx` caracteres antes de t (com BOS no início)
  - última sílaba completa: a sílaba que terminou antes de t, ou <pad>
e tem que prever:
  - próximo char (o char t, ou EOS no fim da palavra)
  - próxima sílaba: a sílaba que contém o char t (ou a última, no EOS)
  - boundary: 1 se o char t começa uma sílaba nova, 0 se não
    (no EOS, 0 — o fim da palavra não é uma fronteira de sílaba)

Tudo minúsculo, só português. Palavras duplicadas (mesma palavra em
várias categorias) entram uma vez só, com a primeira silabificação.
"""

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

__all__ = [
    "parse_syllables",
    "load_words",
    "build_vocabs",
    "encode_word",
    "build_examples",
    "split_words",
    "dataset_fingerprint",
    "arrays_fingerprint",
    "save_processed",
    "load_processed",
    "FALLBACK_WORDS",
]

BOS = "^"
EOS = "$"
UNK_CHAR = "<unk>"
PAD_SYL = "<pad>"
UNK_SYL = "<unk>"

# Amostra de reserva, só para o primeiro teste se o CSV não estiver
# disponível. Palavras comuns, silabificadas à mão. NÃO é o dataset.
FALLBACK_WORDS = [
    ("casa", ["ca", "sa"]), ("banana", ["ba", "na", "na"]),
    ("computador", ["com", "pu", "ta", "dor"]), ("modelo", ["mo", "de", "lo"]),
    ("aprender", ["a", "pren", "der"]), ("falar", ["fa", "lar"]),
    ("português", ["por", "tu", "guês"]), ("sílaba", ["sí", "la", "ba"]),
    ("palavra", ["pa", "la", "vra"]), ("livro", ["li", "vro"]),
    ("escola", ["es", "co", "la"]), ("amigo", ["a", "mi", "go"]),
    ("cidade", ["ci", "da", "de"]), ("tempo", ["tem", "po"]),
    ("pessoa", ["pes", "so", "a"]), ("trabalho", ["tra", "ba", "lho"]),
    ("coração", ["co", "ra", "ção"]), ("família", ["fa", "mí", "lia"]),
    ("brasil", ["bra", "sil"]), ("mundo", ["mun", "do"]),
    ("água", ["á", "gua"]), ("terra", ["ter", "ra"]),
    ("noite", ["noi", "te"]), ("dia", ["di", "a"]),
    ("sol", ["sol"]), ("lua", ["lu", "a"]),
    ("gato", ["ga", "to"]), ("cachorro", ["ca", "chor", "ro"]),
    ("flor", ["flor"]), ("mar", ["mar"]),
    ("rio", ["ri", "o"]), ("montanha", ["mon", "ta", "nha"]),
    ("estrada", ["es", "tra", "da"]), ("janela", ["ja", "ne", "la"]),
    ("porta", ["por", "ta"]), ("mesa", ["me", "sa"]),
    ("cadeira", ["ca", "dei", "ra"]), ("cabeça", ["ca", "be", "ça"]),
    ("olho", ["o", "lho"]), ("mão", ["mão"]),
    ("pé", ["pé"]), ("boca", ["bo", "ca"]),
    ("cantar", ["can", "tar"]), ("dançar", ["dan", "çar"]),
    ("correr", ["cor", "rer"]), ("andar", ["an", "dar"]),
    ("comer", ["co", "mer"]), ("beber", ["be", "ber"]),
    ("dormir", ["dor", "mir"]), ("acordar", ["a", "cor", "dar"]),
    ("estudar", ["es", "tu", "dar"]), ("ler", ["ler"]),
    ("escrever", ["es", "cre", "ver"]), ("ouvir", ["ou", "vir"]),
    ("ver", ["ver"]), ("amar", ["a", "mar"]),
    ("viver", ["vi", "ver"]), ("sonhar", ["so", "nhar"]),
    ("pensar", ["pen", "sar"]), ("saber", ["sa", "ber"]),
    ("querer", ["que", "rer"]), ("poder", ["po", "der"]),
    ("fazer", ["fa", "zer"]), ("dizer", ["di", "zer"]),
    ("ir", ["ir"]), ("vir", ["vir"]),
    ("ficar", ["fi", "car"]), ("chegar", ["che", "gar"]),
    ("sair", ["sa", "ir"]), ("entrar", ["en", "trar"]),
    ("olhar", ["o", "lhar"]), ("sentir", ["sen", "tir"]),
    ("lembrar", ["lem", "brar"]), ("esquecer", ["es", "que", "cer"]),
    ("começar", ["co", "me", "çar"]), ("terminar", ["ter", "mi", "nar"]),
    ("abrir", ["a", "brir"]), ("fechar", ["fe", "char"]),
    ("grande", ["gran", "de"]), ("pequeno", ["pe", "que", "no"]),
    ("novo", ["no", "vo"]), ("velho", ["ve", "lho"]),
    ("bom", ["bom"]), ("ruim", ["ru", "im"]),
    ("feliz", ["fe", "liz"]), ("triste", ["tris", "te"]),
    ("rápido", ["rá", "pi", "do"]), ("lento", ["len", "to"]),
    ("quente", ["quen", "te"]), ("frio", ["fri", "o"]),
    ("claro", ["cla", "ro"]), ("escuro", ["es", "cu", "ro"]),
    ("forte", ["for", "te"]), ("fraco", ["fra", "co"]),
    ("doce", ["do", "ce"]), ("salgado", ["sal", "ga", "do"]),
    ("azul", ["a", "zul"]), ("verde", ["ver", "de"]),
    ("vermelho", ["ver", "me", "lho"]), ("amarelo", ["a", "ma", "re", "lo"]),
    ("branco", ["bran", "co"]), ("preto", ["pre", "to"]),
    ("primeiro", ["pri", "mei", "ro"]), ("último", ["úl", "ti", "mo"]),
    ("sempre", ["sem", "pre"]), ("nunca", ["nun", "ca"]),
    ("agora", ["a", "go", "ra"]), ("depois", ["de", "pois"]),
    ("antes", ["an", "tes"]), ("hoje", ["ho", "je"]),
    ("ontem", ["on", "tem"]), ("amanhã", ["a", "ma", "nhã"]),
]


def parse_syllables(syl_field):
    """'com|pu|ta|**dor**' -> ['com', 'pu', 'ta', 'dor']."""
    parts = []
    for piece in syl_field.split("|"):
        clean = piece.replace("*", "").replace("_", "").strip().lower()
        if clean:
            parts.append(clean)
    return parts


def load_words(csv_path):
    """Lê o CSV e devolve [(palavra, [sílabas]), ...] sem duplicar palavras."""
    seen = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            word = row["word"].strip().lower()
            if not word or word in seen:
                continue
            syls = parse_syllables(row["syl"])
            if not syls or "".join(syls) != word.replace("-", ""):
                # A silabificação tem que reconstruir a palavra (sem hífen).
                continue
            seen[word] = syls
    return [(w, s) for w, s in seen.items()]


def build_vocabs(words, max_syl=800):
    """Vocabs de char e de sílaba.

    Char: todas as letras das palavras recebidas + BOS + EOS + <unk>.
    Quem chama tem de passar SÓ as palavras de treino (issue #3 /
    PR #4): a validação não deve influenciar as classes nem o corte
    das 800 sílabas. Chars da validação fora do vocab viram <unk>.
    Sílaba: as `max_syl` mais frequentes + <pad> (nenhuma sílaba completa
    ainda) + <unk> (sílaba fora do vocab).
    """
    chars = sorted({ch for w, _ in words for ch in w})
    char_vocab = [BOS, EOS, UNK_CHAR] + chars
    char_to_id = {c: i for i, c in enumerate(char_vocab)}

    freq = Counter(s for _, syls in words for s in syls)
    top = [s for s, _ in freq.most_common(max_syl)]
    syl_vocab = [PAD_SYL, UNK_SYL] + top
    syl_to_id = {s: i for i, s in enumerate(syl_vocab)}
    return char_vocab, char_to_id, syl_vocab, syl_to_id


def encode_word(word, syls, char_to_id, syl_to_id, ctx=4):
    """Uma palavra -> uma posição de treino por char (+ EOS).

    Devolve 5 arrays (um por posição): contexto de chars, última sílaba
    completa, char alvo, sílaba alvo, boundary alvo.
    """
    # Índices onde cada sílaba começa.
    starts = []
    pos = 0
    for s in syls:
        starts.append(pos)
        pos += len(s)
    start_set = set(starts)

    n = len(word)
    unk_char_id = char_to_id.get(UNK_CHAR)

    def char_id(ch):
        if ch in char_to_id:
            return char_to_id[ch]
        if unk_char_id is None:
            raise ValueError(
                f"Caractere {ch!r} fora do vocabulário, sem token {UNK_CHAR}.")
        return unk_char_id

    x_char, x_syl, y_char, y_syl, y_bound = [], [], [], [], []
    for t in range(n + 1):
        # Contexto: últimos `ctx` chars antes de t, com BOS à esquerda.
        context = []
        for k in range(ctx, 0, -1):
            idx = t - k
            ch = BOS if idx < 0 else word[idx]
            context.append(char_id(ch))
        x_char.append(context)
        # Última sílaba completa antes de t.
        last = PAD_SYL
        for j, s in enumerate(syls):
            if starts[j] + len(s) <= t:
                last = s
        x_syl.append(syl_to_id.get(last, syl_to_id[UNK_SYL]))
        # Alvos.
        if t < n:
            y_char.append(char_id(word[t]))
            syl_of_t = syls[[i for i, st in enumerate(starts) if st <= t][-1]]
            y_syl.append(syl_to_id.get(syl_of_t, syl_to_id[UNK_SYL]))
            y_bound.append(1 if t in start_set else 0)
        else:
            y_char.append(char_to_id[EOS])
            y_syl.append(syl_to_id.get(syls[-1], syl_to_id[UNK_SYL]))
            y_bound.append(0)
    return (
        np.array(x_char, dtype=np.int64),
        np.array(x_syl, dtype=np.int64),
        np.array(y_char, dtype=np.int64),
        np.array(y_syl, dtype=np.int64),
        np.array(y_bound, dtype=np.float64),
    )


def build_examples(words, char_to_id, syl_to_id, ctx=4):
    """Todas as palavras -> um único lote de arrays de posições."""
    xs_char, xs_syl, ys_char, ys_syl, ys_bound = [], [], [], [], []
    for word, syls in words:
        a, b, c, d, e = encode_word(word, syls, char_to_id, syl_to_id, ctx)
        xs_char.append(a)
        xs_syl.append(b)
        ys_char.append(c)
        ys_syl.append(d)
        ys_bound.append(e)
    return {
        "x_char": np.concatenate(xs_char),
        "x_syl": np.concatenate(xs_syl),
        "y_char": np.concatenate(ys_char),
        "y_syl": np.concatenate(ys_syl),
        "y_bound": np.concatenate(ys_bound),
    }


def split_words(words, n_train=1000, n_val=1000, seed=42):
    """Embaralha com seed fixa e separa treino/validação.

    A validação é FIXA: são sempre as primeiras `n_val` palavras do
    embaralhamento, qualquer que seja `n_train`. O treino vem a seguir,
    de `n_val` até `n_val + n_train`. Assim, mudar o tamanho do treino
    (1k -> 5k -> 10k) nunca muda o conjunto de validação, e os runs
    passam a ser comparáveis no mesmo val (seed e lista de palavras
    iguais). O split antigo fazia o contrário — treino primeiro e
    val a seguir — e cada `n_train` gerava um val diferente.
    """
    if n_train <= 0 or n_val <= 0:
        raise ValueError(
            f"n_train ({n_train}) e n_val ({n_val}) têm de ser > 0")
    if n_train + n_val > len(words):
        raise ValueError(
            f"n_train ({n_train}) + n_val ({n_val}) > palavras "
            f"disponíveis ({len(words)})")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(words))
    shuffled = [words[i] for i in idx]
    return shuffled[n_val:n_val + n_train], shuffled[:n_val]


def dataset_fingerprint(items):
    """SHA256 que identifica um conjunto de treino.

    Cada item pode ser uma palavra (palavra, [sílabas]) ou uma frase
    (str). A ordem conta: o mesmo conjunto noutra ordem dá outro
    fingerprint — o split é determinístico (seed fixa), por isso a
    mesma corrida reproduz sempre o mesmo valor, e mudar a seed, o
    n_train ou a fonte muda-o. Serve para o resume validar que está
    a retomar sobre exatamente os mesmos dados de treino (revisão
    PR #2: sem isto, --seed ou --n-train diferentes retomavam em
    silêncio sobre dados diferentes e o resume deixava de ser exato).
    """
    h = hashlib.sha256()
    for item in items:
        if isinstance(item, (tuple, list)):
            h.update(str(item[0]).encode("utf-8"))
            for part in item[1]:
                h.update(b"|")
                h.update(str(part).encode("utf-8"))
        else:
            h.update(str(item).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def arrays_fingerprint(arrays):
    """SHA256 que identifica um dataset processado (dict de arrays).

    Usado pelo treino feedforward (scripts/train.py), cujo dataset
    vem de data/processed/dataset.json: o fingerprint cobre os
    arrays de treino (nomes, shapes, dtypes e bytes), por isso
    retomar sobre outro dataset processado é rejeitado no resume.
    """
    h = hashlib.sha256()
    for key in sorted(arrays):
        arr = np.ascontiguousarray(arrays[key])
        h.update(str(key).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(arr.tobytes())
        h.update(b"\x00")
    return h.hexdigest()


def save_processed(path, char_vocab, syl_vocab, train, val, ctx):
    """Guarda vocabs + exemplos em JSON (arrays como listas)."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    data = {
        "ctx": ctx,
        "char_vocab": char_vocab,
        "syl_vocab": syl_vocab,
        "train": {k: v.tolist() for k, v in train.items()},
        "val": {k: v.tolist() for k, v in val.items()},
    }
    (path / "dataset.json").write_text(json.dumps(data), encoding="utf-8")


def load_processed(path):
    """Lê data/processed/dataset.json e devolve vocabs + arrays."""
    data = json.loads((Path(path) / "dataset.json").read_text(encoding="utf-8"))
    to_arr = lambda d, key, dt: np.array(d[key], dtype=dt)
    train = {k: to_arr(data["train"], k, np.int64 if "bound" not in k else np.float64)
             for k in data["train"]}
    val = {k: to_arr(data["val"], k, np.int64 if "bound" not in k else np.float64)
           for k in data["val"]}
    return data["ctx"], data["char_vocab"], data["syl_vocab"], train, val
