"""Conta isolada aqui (nn.py).

Toda a matemática pesada do Kinera v2 passa por este módulo, para dar
para trocar o motor depois (Rust / C) sem espalhar NumPy pelo projeto.

O resto do código só chama as classes/funções daqui: Linear, Embedding,
softmax, cross-entropy, sigmoid/BCE e o otimizador Adam. Nada de
torch, sklearn ou outra biblioteca de ML.

Tudo com backward manual: cada camada guarda o que precisa do forward
para calcular o gradiente no backward.
"""

import numpy as np

__all__ = [
    "Linear",
    "Embedding",
    "softmax",
    "cross_entropy",
    "sigmoid",
    "binary_cross_entropy",
    "Adam",
    "rng_state_dict",
    "restore_rng",
]


def _rng(seed):
    return np.random.default_rng(seed)


class Linear:
    """y = x @ W + b.  W tem shape (in_features, out_features)."""

    def __init__(self, in_features, out_features, rng):
        limit = (6.0 / (in_features + out_features)) ** 0.5
        self.W = rng.uniform(-limit, limit, size=(in_features, out_features))
        self.b = np.zeros(out_features)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._x = None

    def forward(self, x):
        self._x = x
        return x @ self.W + self.b

    def backward(self, dy):
        # dy: (batch, out) -> dx: (batch, in)
        self.dW += self._x.T @ dy
        self.db += dy.sum(axis=0)
        return dy @ self.W.T

    def params(self):
        return [(self.W, self.dW), (self.b, self.db)]

    def zero_grad(self):
        self.dW[:] = 0.0
        self.db[:] = 0.0


class Embedding:
    """Tabela de vetores: y[i] = table[idx[i]]."""

    def __init__(self, num_embeddings, dim, rng):
        self.table = rng.normal(0.0, 0.1, size=(num_embeddings, dim))
        self.dtable = np.zeros_like(self.table)
        self._idx = None

    def forward(self, idx):
        self._idx = idx
        return self.table[idx]

    def backward(self, dy):
        # dy: (..., dim) -> acumula o gradiente nas linhas usadas.
        # Achata para o caso de índices com mais de uma dimensão.
        idx = self._idx.reshape(-1)
        grads = dy.reshape(idx.shape[0], -1)
        np.add.at(self.dtable, idx, grads)
        return None  # índices não têm gradiente

    def params(self):
        return [(self.table, self.dtable)]

    def zero_grad(self):
        self.dtable[:] = 0.0


def softmax(logits):
    """Softmax estável por linha."""
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(logits, targets):
    """CE média + gradiente dlogits. targets: índices (batch,)."""
    probs = softmax(logits)
    n = targets.shape[0]
    # -log p do alvo, com piso para não dar log(0).
    loss = -np.log(np.clip(probs[np.arange(n), targets], 1e-12, 1.0)).mean()
    dlogits = probs.copy()
    dlogits[np.arange(n), targets] -= 1.0
    dlogits /= n
    return loss, dlogits, probs


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def binary_cross_entropy(logits, targets):
    """BCE média para 1 logit por exemplo. targets: 0/1 (batch,)."""
    p = sigmoid(logits)
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    loss = -(targets * np.log(p) + (1.0 - targets) * np.log(1.0 - p)).mean()
    dlogits = (p - targets) / targets.shape[0]
    return loss, dlogits, p


def tanh(x):
    return np.tanh(x)


def concat(arrays, axis=1):
    """Só junta arrays (remodelagem, não é conta de modelo)."""
    return np.concatenate(arrays, axis=axis)


def tanh_backward(dy, y):
    """dy: gradiente da saída; y = tanh(x) já calculado no forward."""
    return dy * (1.0 - y * y)


class Adam:
    """Adam manual. Guarda m/v por parâmetro, na ordem de params()."""

    def __init__(self, params, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params = params  # lista de (param, grad)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = [np.zeros_like(p) for p, _ in params]
        self.v = [np.zeros_like(p) for p, _ in params]
        self.t = 0

    def step(self):
        self.t += 1
        for i, (p, g) in enumerate(self.params):
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[i] / (1.0 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1.0 - self.beta2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def zero_grad(self):
        for _, g in self.params:
            g[:] = 0.0

    def state_dict(self):
        """Estado do otimizador, serializável em JSON: passo t, as
        estimativas m/v por parâmetro, na ordem de params(), e os
        hiperparâmetros (lr, betas, eps) — sem eles o resume usava o
        --lr da linha de comandos e deixava de ser uma retomada
        exata quando o lr mudava."""
        return {"t": int(self.t),
                "lr": float(self.lr),
                "beta1": float(self.beta1),
                "beta2": float(self.beta2),
                "eps": float(self.eps),
                "m": [a.tolist() for a in self.m],
                "v": [a.tolist() for a in self.v]}

    def load_state_dict(self, state):
        """Repõe o estado guardado por state_dict(), incluindo o lr
        (e betas/eps) quando o checkpoint os traz — checkpoints
        antigos, sem esses campos, mantêm o lr atual, como antes.
        Levanta ValueError se o estado não bater com estes
        parâmetros (nº de parâmetros, shapes ou lr inválido)."""
        if not isinstance(state, dict):
            raise ValueError("estado do Adam inválido: não é um dict")
        m = state.get("m")
        v = state.get("v")
        t = state.get("t")
        if (not isinstance(m, list) or not isinstance(v, list)
                or len(m) != len(self.params)
                or len(v) != len(self.params)
                or not isinstance(t, int) or t < 0):
            raise ValueError(
                "estado do Adam inválido: nº de parâmetros ou passo "
                "não batem com o otimizador")
        lr = state.get("lr")
        if lr is not None:
            if (not isinstance(lr, (int, float)) or isinstance(lr, bool)
                    or lr <= 0):
                raise ValueError(
                    f"estado do Adam inválido: lr {lr!r} não é positivo")
            self.lr = float(lr)
        for name in ("beta1", "beta2", "eps"):
            val = state.get(name)
            if val is not None:
                if (not isinstance(val, (int, float))
                        or isinstance(val, bool) or val <= 0
                        or (name != "eps" and val >= 1)):
                    raise ValueError(
                        f"estado do Adam inválido: {name} {val!r}")
                setattr(self, name, float(val))
        for i, (p, _) in enumerate(self.params):
            ma = np.array(m[i], dtype=float)
            va = np.array(v[i], dtype=float)
            if ma.shape != p.shape or va.shape != p.shape:
                raise ValueError(
                    f"estado do Adam inválido: shape de m/v do "
                    f"parâmetro {i} não bate ({ma.shape} != {p.shape})")
            self.m[i][:] = ma
            self.v[i][:] = va
        self.t = t


def _to_jsonable(obj):
    """Converte ints/arrays do estado do RNG para tipos JSON."""
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def rng_state_dict(rng):
    """Estado do gerador aleatório, serializável em JSON.

    Sem isto o resume não é exato: train_epoch embaralha os lotes
    com este RNG, e recriá-lo da seed repetiria a ordem da época 1
    em vez de continuar de onde a época anterior parou.
    """
    return _to_jsonable(rng.bit_generator.state)


def restore_rng(state):
    """Repõe um RNG a partir de rng_state_dict(). Levanta ValueError
    se o estado for inválido."""
    try:
        rng = np.random.default_rng(0)
        rng.bit_generator.state = state
    except Exception as exc:
        raise ValueError(f"estado do RNG inválido: {exc}") from exc
    return rng
