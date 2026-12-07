"""Checkpoint em JSON versionado: salva e carrega o modelo.

Formato: {"format": "kinera.v2.checkpoint", "version": 1, "config": {...},
"params": [[...], ...], "training_state": {...}, "metadata": {...}}

O carregamento é fail-closed: versão errada, config diferente ou
shape de parâmetro diferente rejeitam o arquivo, em vez de carregar
um modelo silenciosamente errado. A escrita é atómica (ficheiro
temporário + os.replace). Os vocabs vão no config, com o SHA256 deles,
para o modelo carregado nunca trocar de vocab sem avisar.
"""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

__all__ = ["save_checkpoint", "load_checkpoint", "vocab_sha256"]

FORMAT = "kinera.v2.checkpoint"
VERSION = 1


def vocab_sha256(vocab):
    h = hashlib.sha256()
    for token in vocab:
        h.update(token.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def save_checkpoint(model, char_vocab, syl_vocab, path, training_state=None,
                    metadata=None):
    """Guarda o modelo em JSON. `model` é um HybridModel."""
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
    if data.get("format") != FORMAT:
        raise ValueError(f"formato inválido: {data.get('format')!r}")
    if data.get("version") != VERSION:
        raise ValueError(f"versão inválida: {data.get('version')!r}")
    config = data["config"]
    char_vocab = config["char_vocab"]
    syl_vocab = config["syl_vocab"]
    if vocab_sha256(char_vocab) != config["char_vocab_sha256"]:
        raise ValueError("char_vocab não bate com o SHA256 do checkpoint")
    if vocab_sha256(syl_vocab) != config["syl_vocab_sha256"]:
        raise ValueError("syl_vocab não bate com o SHA256 do checkpoint")
    model = model_cls(
        n_char=len(char_vocab), n_syl=len(syl_vocab),
        d=config["d"], hidden=config["hidden"], ctx=config["ctx"],
        use_syllable=config["use_syllable"])
    params = [np.array(p) for p in data["params"]]
    expected = model.get_params()
    if len(params) != len(expected):
        raise ValueError("número de parâmetros diferente do esperado")
    for got, want in zip(params, expected):
        if got.shape != want.shape:
            raise ValueError(f"shape de parâmetro diferente: {got.shape} != {want.shape}")
    model.set_params(params)
    return (model, char_vocab, syl_vocab,
            data.get("training_state", {}), data.get("metadata", {}))
