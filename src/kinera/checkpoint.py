"""Checkpoint em JSON versionado: salva e carrega o modelo.

Formato: {"format": "kinera.v2.checkpoint", "version": 2, "config": {...},
"params": [[...], ...], "optimizer_state": {...}, "rng_state": {...},
"training_state": {...}, "metadata": {...}}

A versão 2 guarda o estado do Adam (m/v/t) e do RNG no checkpoint,
para o resume continuar exatamente onde o treino parou. A versão 1
(sem esses campos) continua a carregar — nesse caso o Adam e o RNG
recomeçam do zero, como antes. O carregamento é fail-closed: versão
errada, config diferente ou shape de parâmetro diferente rejeitam o
arquivo, em vez de carregar um modelo silenciosamente errado. A
escrita é atómica (ficheiro temporário + os.replace). Os vocabs vão
no config, com o SHA256 deles, para o modelo carregado nunca trocar
de vocab sem avisar.
"""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

__all__ = ["save_checkpoint", "load_checkpoint", "vocab_sha256"]

FORMAT = "kinera.v2.checkpoint"
VERSION = 2
SUPPORTED_VERSIONS = (1, 2)


def vocab_sha256(vocab):
    h = hashlib.sha256()
    for token in vocab:
        h.update(token.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def save_checkpoint(model, char_vocab, syl_vocab, path, training_state=None,
                    metadata=None, optimizer_state=None, rng_state=None):
    """Guarda o modelo em JSON. `model` é um HybridModel.

    optimizer_state/rng_state (de nn.Adam.state_dict() e
    nn.rng_state_dict()) são opcionais: sem eles o checkpoint é
    como o da v1 — carrega, mas o resume recomeça o Adam e o RNG.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": FORMAT,
        "version": VERSION,
        "config": {**model.config(),
                   "char_vocab": list(char_vocab),
                   "syl_vocab": list(syl_vocab),
                   "char_vocab_sha256": vocab_sha256(char_vocab),
                   "syl_vocab_sha256": vocab_sha256(syl_vocab)},
        "params": [p.tolist() for p in model.get_params()],
        "optimizer_state": optimizer_state,
        "rng_state": rng_state,
        "training_state": training_state or {},
        "metadata": metadata or {},
    }
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def load_checkpoint(path, model_cls):
    """Lê e valida um checkpoint; devolve (modelo, char_vocab, syl_vocab,
    training_state, metadata). Levanta ValueError se for inválido."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("checkpoint inválido: o ficheiro não é um "
                         "objeto JSON")
    if data.get("format") != FORMAT:
        raise ValueError(f"formato inválido: {data.get('format')!r}")
    if data.get("version") not in SUPPORTED_VERSIONS:
        raise ValueError(f"versão inválida: {data.get('version')!r}")
    # Revisão da main (P3): a estrutura é validada antes de aceder
    # a ela — sem isto, um ficheiro malformado (config em falta, ou
    # com tipos errados) dava KeyError/TypeError com traceback em
    # vez de ValueError. JSON inválido já é ValueError
    # (JSONDecodeError), por isso não precisa de tratamento próprio.
    config = data.get("config")
    if not isinstance(config, dict):
        raise ValueError("checkpoint inválido: falta o objeto 'config'")
    char_vocab = config.get("char_vocab")
    syl_vocab = config.get("syl_vocab")
    if (not isinstance(char_vocab, list)
            or not all(isinstance(t, str) for t in char_vocab)
            or not isinstance(syl_vocab, list)
            or not all(isinstance(t, str) for t in syl_vocab)):
        raise ValueError("checkpoint inválido: 'char_vocab'/'syl_vocab' "
                         "em falta ou com tipo errado")
    for key in ("d", "hidden", "ctx"):
        value = config.get(key)
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"checkpoint inválido: 'config.{key}' em "
                             "falta ou com tipo errado")
    if not isinstance(config.get("use_syllable"), bool):
        raise ValueError("checkpoint inválido: 'config.use_syllable' em "
                         "falta ou com tipo errado")
    if vocab_sha256(char_vocab) != config.get("char_vocab_sha256"):
        raise ValueError("char_vocab não bate com o SHA256 do checkpoint")
    if vocab_sha256(syl_vocab) != config.get("syl_vocab_sha256"):
        raise ValueError("syl_vocab não bate com o SHA256 do checkpoint")
    model = model_cls(
        n_char=len(char_vocab), n_syl=len(syl_vocab),
        d=config["d"], hidden=config["hidden"], ctx=config["ctx"],
        use_syllable=config["use_syllable"])
    params = data.get("params")
    if not isinstance(params, list):
        raise ValueError("checkpoint inválido: 'params' em falta ou com "
                         "tipo errado")
    params = [np.array(p) for p in params]
    expected = model.get_params()
    if len(params) != len(expected):
        raise ValueError("número de parâmetros diferente do esperado")
    for got, want in zip(params, expected):
        if got.shape != want.shape:
            raise ValueError(f"shape de parâmetro diferente: {got.shape} != {want.shape}")
    model.set_params(params)
    # O estado do Adam/RNG (v2) volta dentro do training_state, para
    # a assinatura não mudar; checkpoints v1 não o têm (None) e o
    # chamador recomeça o Adam/RNG como antes.
    state = data.get("training_state", {})
    if not isinstance(state, dict):
        raise ValueError("checkpoint inválido: 'training_state' com tipo "
                         "errado")
    state = dict(state)
    if data.get("optimizer_state") is not None:
        state["optimizer_state"] = data["optimizer_state"]
    if data.get("rng_state") is not None:
        state["rng_state"] = data["rng_state"]
    return (model, char_vocab, syl_vocab, state, data.get("metadata", {}))
