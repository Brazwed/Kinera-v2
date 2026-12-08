"""Treino: loop de treino do modelo mínimo.

Só o essencial: embaralha as posições, faz minibatches, Adam, mede
loss e acurácia de char no treino e na validação. Sem dashboard, sem
telemetria — o relatório é um dicionário que o script imprime.
"""

import numpy as np

from . import nn

__all__ = ["train_epoch", "evaluate", "train_model"]


def _batches(examples, batch_size, rng):
    n = examples["x_char"].shape[0]
    order = rng.permutation(n)
    for i in range(0, n, batch_size):
        idx = order[i:i + batch_size]
        yield {k: v[idx] for k, v in examples.items()}


def train_epoch(model, examples, batch_size, optimizer, rng):
    """Uma época. Devolve a loss média e as losses por head."""
    totals, n_batches = {}, 0
    for batch in _batches(examples, batch_size, rng):
        model.zero_grad()
        logits = model.forward(batch["x_char"], batch["x_syl"])
        _, losses, dlogits = model.loss_and_grad(logits, batch)
        model.backward(dlogits)
        optimizer.step()
        for k, v in losses.items():
            totals[k] = totals.get(k, 0.0) + v
        n_batches += 1
    return {k: v / n_batches for k, v in totals.items()}


def evaluate(model, examples, batch_size=256):
    """Loss/acurácia sem treinar, em lotes (não guarda gradiente)."""
    totals, n_batches = {}, 0
    for i in range(0, examples["x_char"].shape[0], batch_size):
        batch = {k: v[i:i + batch_size] for k, v in examples.items()}
        logits = model.forward(batch["x_char"], batch["x_syl"])
        _, losses, _ = model.loss_and_grad(logits, batch)
        for k, v in losses.items():
            totals[k] = totals.get(k, 0.0) + v
        n_batches += 1
    return {k: v / n_batches for k, v in totals.items()}


def train_model(model, train, val, epochs=2, batch_size=64, lr=0.01,
                seed=0, verbose=True, optimizer=None, rng=None,
                start_epoch=0):
    """Treina e devolve o histórico por época (lista de dicts).

    optimizer/rng/start_epoch existem para o resume exato (ponto 7):
    quem retoma passa o Adam e o RNG restaurados do checkpoint e a
    época onde o treino parou; sem eles, cria-se um Adam e um RNG
    novos da seed, como antes. O nº da época no histórico e no
    relatório conta a partir de start_epoch.
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    if optimizer is None:
        optimizer = nn.Adam(model.params(), lr=lr)
    history = []
    for epoch in range(start_epoch, start_epoch + epochs):
        tr = train_epoch(model, train, batch_size, optimizer, rng)
        va = evaluate(model, val)
        row = {"epoch": epoch + 1, **{f"train_{k}": v for k, v in tr.items()},
               **{f"val_{k}": v for k, v in va.items()}}
        history.append(row)
        if verbose:
            print(
                f"época {epoch + 1}/{start_epoch + epochs} "
                f"train loss={tr['loss']:.4f} char={tr['char_loss']:.4f} "
                f"acc={tr['char_acc']:.3f} | "
                f"val loss={va['loss']:.4f} char={va['char_loss']:.4f} "
                f"acc={va['char_acc']:.3f}",
                flush=True,
            )
    return history
