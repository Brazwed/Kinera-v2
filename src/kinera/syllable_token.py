"""Sílaba como token principal (experimento).

Diferente do modelo principal (letra como token, sílaba ajudando), aqui
a sílaba É o token: o modelo recebe as últimas `ctx_syl` sílabas de uma
palavra e prevê a próxima sílaba (vocab de 802 sílabas + <eos>).

Reaproveita tudo o que já existe:
  - a silabificação vem de data.py (load_words / parse_syllables) — não
    há silabificador novo aqui;
  - a matemática passa por nn.py (Embedding, Linear, cross-entropy,
    Adam), como no modelo principal;
  - o split treino/validação é o mesmo (seed 42, 10.000/1.000 palavras),
    por isso os resultados são comparáveis em termos de dados.

Limites honestos desta comparação: a loss de sílaba (vocab 803) não é
diretamente comparável à loss de char (vocab 46). O que se compara é:
  - o modelo aprende? (loss cai, acurácia sobe vs. baseline de unigrama)
  - a geração por sílaba parece mais português / mais coerente que a
    geração por letra?
  - nats por char (ver scripts/train_syllable_token.py): a NLL total em
    sílabas dividida pelo número de chars — uma ponte indicativa entre
    as duas unidades, não um teste controlado.
"""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from . import nn

__all__ = [
    "EOS_SYL",
    "SyllableTokenModel",
    "encode_syllable_words",
    "build_syllable_examples",
    "train_epoch",
    "evaluate",
    "train_model",
    "generate_syllables",
    "save_checkpoint",
    "load_checkpoint",
]

EOS_SYL = "<eos>"
FORMAT = "kinera.v2.syl-token.checkpoint"
VERSION = 2
SUPPORTED_VERSIONS = (1, 2)


def encode_syllable_words(words, syl_to_id, ctx_syl=3, eos_id=None):
    """Palavras -> uma posição de treino por sílaba (+ <eos>).

    Cada palavra ["com", "pu", "ta", "dor"] vira 5 posições: prever
    "com" a partir do contexto vazio, "pu" a partir de ["com"], ...,
    <eos> a partir de ["pu", "ta", "dor"].

    O contexto são as últimas `ctx_syl` sílabas antes da posição, com
    <pad> (id 0 do vocab de sílaba) à esquerda quando ainda não há
    sílabas suficientes. Sílabas fora do vocab viram <unk> (id 1).

    Devolve (x_syl, y_syl): x_syl (B, ctx_syl), y_syl (B,).
    """
    pad_id = syl_to_id["<pad>"]
    unk_id = syl_to_id["<unk>"]
    xs, ys = [], []
    for _, syls in words:
        ids = [syl_to_id.get(s, unk_id) for s in syls]
        if eos_id is not None:
            ids = ids + [eos_id]
        for t in range(len(ids)):
            context = []
            for k in range(ctx_syl, 0, -1):
                idx = t - k
                context.append(pad_id if idx < 0 else ids[idx])
            xs.append(context)
            ys.append(ids[t])
    return (np.array(xs, dtype=np.int64),
            np.array(ys, dtype=np.int64))


def build_syllable_examples(words, syl_to_id, ctx_syl=3, eos_id=None):
    """Todas as palavras -> um único lote de arrays de posições."""
    x, y = encode_syllable_words(words, syl_to_id, ctx_syl, eos_id)
    return {"x_syl": x, "y_syl": y}


class SyllableTokenModel:
    """Prevê a próxima sílaba a partir das últimas `ctx_syl` sílabas.

    Arquitetura mínima, espelhada no modelo principal: embedding das
    sílabas do contexto -> uma camada escondida com tanh -> um head
    Linear para o vocab de sílabas (+ <eos>). Uma única loss (CE).
    """

    def __init__(self, n_syl_token, d=32, hidden=64, ctx_syl=3, seed=0):
        self.n_syl_token = n_syl_token
        self.d = d
        self.hidden = hidden
        self.ctx_syl = ctx_syl
        rng = np.random.default_rng(seed)
        self.emb = nn.Embedding(n_syl_token, d, rng)
        self.hidden_layer = nn.Linear(ctx_syl * d, hidden, rng)
        self.head = nn.Linear(hidden, n_syl_token, rng)
        self._cache = {}

    def params(self):
        return (self.emb.params() + self.hidden_layer.params()
                + self.head.params())

    def zero_grad(self):
        for layer in (self.emb, self.hidden_layer, self.head):
            layer.zero_grad()

    @property
    def n_params(self):
        return sum(p.size for p, _ in self.params())

    def config(self):
        return {"n_syl_token": self.n_syl_token, "d": self.d,
                "hidden": self.hidden, "ctx_syl": self.ctx_syl}

    def get_params(self):
        return [p.copy() for p, _ in self.params()]

    def set_params(self, values):
        for (p, _), v in zip(self.params(), values):
            p[:] = v

    def forward(self, x_syl):
        """x_syl: (B, ctx_syl) -> logits (B, n_syl_token)."""
        emb = self.emb.forward(x_syl)                    # (B, ctx, d)
        h_in = emb.reshape(emb.shape[0], -1)
        h = nn.tanh(self.hidden_layer.forward(h_in))
        logits = self.head.forward(h)
        self._cache = {"h": h}
        return logits

    def loss_and_grad(self, logits, targets):
        loss, dlogits, probs = nn.cross_entropy(logits, targets["y_syl"])
        acc = (probs.argmax(axis=1) == targets["y_syl"]).mean()
        losses = {"syl_loss": float(loss), "syl_acc": float(acc),
                  "loss": float(loss)}
        return loss, losses, dlogits

    def backward(self, dlogits):
        dh = self.head.backward(dlogits)
        dh_in = nn.tanh_backward(dh, self._cache["h"])
        dx = self.hidden_layer.backward(dh_in)
        self.emb.backward(dx.reshape(-1, self.ctx_syl, self.d))


def _batches(examples, batch_size, rng):
    n = examples["x_syl"].shape[0]
    order = rng.permutation(n)
    for i in range(0, n, batch_size):
        idx = order[i:i + batch_size]
        yield {k: v[idx] for k, v in examples.items()}


def train_epoch(model, examples, batch_size, optimizer, rng):
    totals, n_batches = {}, 0
    for batch in _batches(examples, batch_size, rng):
        model.zero_grad()
        logits = model.forward(batch["x_syl"])
        _, losses, dlogits = model.loss_and_grad(logits, batch)
        model.backward(dlogits)
        optimizer.step()
        for k, v in losses.items():
            totals[k] = totals.get(k, 0.0) + v
        n_batches += 1
    return {k: v / n_batches for k, v in totals.items()}


def evaluate(model, examples, batch_size=256):
    totals, n_batches = {}, 0
    for i in range(0, examples["x_syl"].shape[0], batch_size):
        batch = {k: v[i:i + batch_size] for k, v in examples.items()}
        logits = model.forward(batch["x_syl"])
        _, losses, _ = model.loss_and_grad(logits, batch)
        for k, v in losses.items():
            totals[k] = totals.get(k, 0.0) + v
        n_batches += 1
    return {k: v / n_batches for k, v in totals.items()}


def train_model(model, train, val, epochs=2, batch_size=64, lr=0.01,
                seed=0, verbose=True, optimizer=None, rng=None,
                start_epoch=0):
    """optimizer/rng/start_epoch existem para o resume exato (ponto 7):
    quem retoma passa o Adam e o RNG restaurados do checkpoint e a
    época onde o treino parou; sem eles, cria-se um Adam e um RNG
    novos da seed, como antes."""
    if rng is None:
        rng = np.random.default_rng(seed)
    if optimizer is None:
        optimizer = nn.Adam(model.params(), lr=lr)
    history = []
    for epoch in range(start_epoch, start_epoch + epochs):
        tr = train_epoch(model, train, batch_size, optimizer, rng)
        va = evaluate(model, val)
        row = {"epoch": epoch + 1,
               **{f"train_{k}": v for k, v in tr.items()},
               **{f"val_{k}": v for k, v in va.items()}}
        history.append(row)
        if verbose:
            print(f"época {epoch + 1}/{start_epoch + epochs} "
                  f"train syl_loss={tr['syl_loss']:.4f} "
                  f"acc={tr['syl_acc']:.3f} | "
                  f"val syl_loss={va['syl_loss']:.4f} "
                  f"acc={va['syl_acc']:.3f}", flush=True)
    return history


def generate_syllables(model, token_vocab, prompt_syls=(), max_syl=8,
                       temperature=1.0, seed=0):
    """Amostra sílabas uma a uma e devolve a lista gerada (sem <eos>).

    prompt_syls: sílabas iniciais (ex.: ["co"]). Cada sílaba gerada
    entra no contexto da próxima. Para quando sai <eos> ou quando
    chega a `max_syl` sílabas geradas. Sílabas do prompt fora do vocab
    viram <unk>.
    """
    rng = np.random.default_rng(seed)
    tok_to_id = {s: i for i, s in enumerate(token_vocab)}
    pad_id = tok_to_id["<pad>"]
    unk_id = tok_to_id["<unk>"]
    eos_id = tok_to_id[EOS_SYL]
    ctx = model.ctx_syl
    context = [pad_id] * ctx
    for s in prompt_syls:
        context.append(tok_to_id.get(s.lower(), unk_id))
    context = context[-ctx:]
    out = []
    for _ in range(max_syl):
        x = np.array([context], dtype=np.int64)
        logits = model.forward(x)[0].copy()
        # Nunca emitir <unk> como sílaba gerada (mesma regra do PR #4
        # para o char no generate.py): <unk> é uma classe de treino
        # para itens raros, não um token para gerar.
        logits[unk_id] = -np.inf
        probs = np.exp(logits - logits.max())
        probs = probs / probs.sum()
        if temperature <= 0:
            nxt = int(probs.argmax())
        else:
            scaled = np.log(np.clip(probs, 1e-12, 1.0)) / temperature
            scaled = np.exp(scaled - scaled.max())
            scaled = scaled / scaled.sum()
            nxt = int(rng.choice(len(probs), p=scaled))
        if nxt == eos_id:
            break
        out.append(token_vocab[nxt])
        context = (context + [nxt])[-ctx:]
    return out


# -- checkpoint (mesmo padrão do checkpoint.py: JSON, atómico, fail-closed)

def _vocab_sha256(vocab):
    h = hashlib.sha256()
    for token in vocab:
        h.update(token.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def save_checkpoint(model, token_vocab, path, training_state=None,
                    metadata=None, optimizer_state=None, rng_state=None):
    """Guarda o modelo em JSON (v2: inclui o estado do Adam e do RNG
    quando passados; sem eles o checkpoint é como o da v1)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": FORMAT,
        "version": VERSION,
        "config": {**model.config(),
                   "token_vocab": list(token_vocab),
                   "token_vocab_sha256": _vocab_sha256(token_vocab)},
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


def load_checkpoint(path):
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
    token_vocab = config.get("token_vocab")
    if (not isinstance(token_vocab, list)
            or not all(isinstance(t, str) for t in token_vocab)):
        raise ValueError("checkpoint inválido: 'token_vocab' em falta ou "
                         "com tipo errado")
    for key in ("d", "hidden", "ctx_syl"):
        value = config.get(key)
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"checkpoint inválido: 'config.{key}' em "
                             "falta ou com tipo errado")
    if _vocab_sha256(token_vocab) != config.get("token_vocab_sha256"):
        raise ValueError("token_vocab não bate com o SHA256 do checkpoint")
    model = SyllableTokenModel(
        n_syl_token=len(token_vocab), d=config["d"],
        hidden=config["hidden"], ctx_syl=config["ctx_syl"])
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
            raise ValueError(
                f"shape de parâmetro diferente: {got.shape} != {want.shape}")
    model.set_params(params)
    # O estado do Adam/RNG (v2) volta dentro do training_state, para
    # a assinatura não mudar; checkpoints v1 não o têm.
    state = data.get("training_state", {})
    if not isinstance(state, dict):
        raise ValueError("checkpoint inválido: 'training_state' com tipo "
                         "errado")
    state = dict(state)
    if data.get("optimizer_state") is not None:
        state["optimizer_state"] = data["optimizer_state"]
    if data.get("rng_state") is not None:
        state["rng_state"] = data["rng_state"]
    return (model, token_vocab, state, data.get("metadata", {}))
