"""Modelo: letra como token principal, sílaba ajudando.

Arquitetura mínima, do zero, com NumPy só via nn.py:
  - embedding de cada char do contexto (últimos `ctx` chars)
  - embedding da última sílaba completa (só se use_syllable)
  - uma camada escondida com tanh
  - 3 heads: char (próxima letra), syllable (sílaba do próximo char)
    e boundary (o próximo char começa uma sílaba nova?)
  - loss total: 1.0 * L_char + 0.7 * L_syllable + 0.3 * L_boundary

Com use_syllable=False o modelo vira o baseline só-char: sem a
entrada de sílaba e sem os heads de sílaba/boundary. A geração usa
sempre o head de char, letra por letra.
"""

import numpy as np

from . import nn

__all__ = ["HybridModel"]


class HybridModel:
    def __init__(self, n_char, n_syl, d=32, hidden=64, ctx=4, seed=0,
                 use_syllable=True):
        self.n_char = n_char
        self.n_syl = n_syl
        self.d = d
        self.hidden = hidden
        self.ctx = ctx
        self.use_syllable = use_syllable
        rng = np.random.default_rng(seed)

        self.emb_char = nn.Embedding(n_char, d, rng)
        self.emb_syl = nn.Embedding(n_syl, d, rng)
        in_dim = ctx * d + (d if use_syllable else 0)
        self.hidden_layer = nn.Linear(in_dim, hidden, rng)
        self.head_char = nn.Linear(hidden, n_char, rng)
        # Sem sílaba, os heads de sílaba/boundary nem existem: o baseline
        # só-char não deve contar (nem treinar) parâmetros que não usa.
        self.head_syl = nn.Linear(hidden, n_syl, rng) if use_syllable else None
        self.head_bound = nn.Linear(hidden, 1, rng) if use_syllable else None
        self._cache = {}

    # -- parâmetros -------------------------------------------------
    def params(self):
        out = []
        out += self.emb_char.params()
        if self.use_syllable:
            out += self.emb_syl.params()
        out += self.hidden_layer.params()
        out += self.head_char.params()
        if self.use_syllable:
            out += self.head_syl.params()
            out += self.head_bound.params()
        return out

    def zero_grad(self):
        layers = [self.emb_char, self.hidden_layer, self.head_char]
        if self.use_syllable:
            layers += [self.emb_syl, self.head_syl, self.head_bound]
        for layer in layers:
            layer.zero_grad()

    @property
    def n_params(self):
        return sum(p.size for p, _ in self.params())

    def config(self):
        return {
            "n_char": self.n_char, "n_syl": self.n_syl, "d": self.d,
            "hidden": self.hidden, "ctx": self.ctx,
            "use_syllable": self.use_syllable,
        }

    def get_params(self):
        return [p.copy() for p, _ in self.params()]

    def set_params(self, values):
        for (p, _), v in zip(self.params(), values):
            p[:] = v

    # -- forward / backward -----------------------------------------
    def forward(self, x_char, x_syl):
        """x_char: (B, ctx) índices; x_syl: (B,) índices de sílaba."""
        emb_c = self.emb_char.forward(x_char)          # (B, ctx, d)
        parts = [emb_c.reshape(emb_c.shape[0], -1)]
        if self.use_syllable:
            emb_s = self.emb_syl.forward(x_syl)        # (B, d)
            parts.append(emb_s)
        h_in = nn.concat(parts, axis=1)
        h = nn.tanh(self.hidden_layer.forward(h_in))
        logits_char = self.head_char.forward(h)
        logits_syl = self.head_syl.forward(h) if self.use_syllable else None
        logits_bound = (self.head_bound.forward(h).reshape(-1)
                        if self.use_syllable else None)
        self._cache = {"h": h, "h_in": h_in}
        return logits_char, logits_syl, logits_bound

    def loss_and_grad(self, logits, targets, weights=(1.0, 0.7, 0.3)):
        """Calcula as losses e o gradiente de cada head.

        logits: (char, syl, bound); targets: dict com y_char, y_syl, y_bound.
        Devolve (loss_total, dict_de_losses, dlogits_por_head).
        """
        logits_char, logits_syl, logits_bound = logits
        loss_c, d_c, probs_c = nn.cross_entropy(logits_char, targets["y_char"])
        acc = (probs_c.argmax(axis=1) == targets["y_char"]).mean()
        losses = {"char_loss": float(loss_c), "char_acc": float(acc)}
        d_s, d_b = None, None
        if self.use_syllable:
            loss_s, d_s, _ = nn.cross_entropy(logits_syl, targets["y_syl"])
            loss_b, d_b, _ = nn.binary_cross_entropy(
                logits_bound, targets["y_bound"])
            losses["syl_loss"] = float(loss_s)
            losses["bound_loss"] = float(loss_b)
            total = (weights[0] * loss_c + weights[1] * loss_s
                     + weights[2] * loss_b)
        else:
            total = loss_c
        losses["loss"] = float(total)
        return total, losses, (d_c, d_s, d_b)

    def backward(self, dlogits):
        d_c, d_s, d_b = dlogits
        dh = self.head_char.backward(d_c)
        if self.use_syllable:
            dh = dh + self.head_syl.backward(d_s)
            dh = dh + self.head_bound.backward(d_b.reshape(-1, 1))
        h = self._cache["h"]
        dh_in = nn.tanh_backward(dh, h)
        dx = self.hidden_layer.backward(dh_in)
        # dx: (B, ctx*d [+ d]) -> separa char e sílaba.
        d_emb_c = dx[:, : self.ctx * self.d].reshape(-1, self.ctx, self.d)
        self.emb_char.backward(d_emb_c)
        if self.use_syllable:
            d_emb_s = dx[:, self.ctx * self.d:]
            self.emb_syl.backward(d_emb_s)
