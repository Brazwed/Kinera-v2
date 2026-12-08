"""RNN (Elman, vanilla) — o passo a seguir ao platô feedforward.

O modelo feedforward saturou: com o dataset completo, nem mais dados
(ponto 2) nem um modelo maior (ponto 3, hidden 128, ctx 8) moveram o
resultado — char loss preso nos ~1,98, acurácia ~38%. O gargalo é a
arquitetura: uma janela de contexto fixa, sem memória.

Aqui o estado escondido é CARREGADO de char em char:

    h_t = tanh( [emb(char_t); emb(sílaba_t)] @ W_xh + h_{t-1} @ W_hh + b_h )

e os 3 heads saem de h_t (char / sílaba / boundary), com a mesma loss
do modelo principal: 1.0 * L_char + 0.7 * L_syllable + 0.3 * L_boundary.

Uma palavra é uma SEQUÊNCIA, não uma janela: a entrada no passo t é
o char t-1 (BOS no passo 0) e o alvo é o char t (EOS no fim), com a
última sílaba completa como entrada auxiliar — os mesmos alvos que
`data.encode_word` já calcula. O backward é BPTT manual, passo a
passo para trás no tempo.

Porque é que o backward não reaproveita `nn.Linear`/`nn.Embedding`
diretamente: essas camadas guardam UM forward no cache, e a RNN chama
o mesmo peso em ~11 passos por palavra — o cache seria esmagado. Por
isso os pesos da RNN são arrays simples aqui, e o gradiente é
acumulado à mão; a conta que dá para reaproveitar (`softmax` /
cross-entropy / BCE / Adam) continua a passar por `nn.py`.

Limites honestos: RNN vanilla sofre de gradiente a desvanecer em
sequências longas (aqui as palavras são curtas, ~10 chars, por isso
é tolerável) e o treino é sequencial — um passo de cada vez, sem o
paralelismo da janela feedforward. O gradiente é cortado (clip, norma
5.0) para não explodir.
"""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from . import nn
from .data import BOS, EOS, PAD_SYL, UNK_CHAR, UNK_SYL, encode_word

__all__ = [
    "RNNModel",
    "build_rnn_sequences",
    "collate",
    "train_epoch",
    "evaluate",
    "train_model",
    "generate_rnn",
    "save_checkpoint",
    "load_checkpoint",
]

FORMAT = "kinera.v2.rnn.checkpoint"
VERSION = 2
SUPPORTED_VERSIONS = (1, 2)
CLIP_NORM = 5.0


def build_rnn_sequences(words, char_to_id, syl_to_id):
    """Palavras -> uma sequência de treino por palavra.

    Cada palavra vira um dict com, por posição t (0..n, n = len(palavra)):
      - x_in:   o char de entrada (BOS no passo 0, depois os chars da
                palavra) — prever y_char[t] a partir de x_in[t]
      - x_syl:  última sílaba completa antes de t (de encode_word)
      - y_char / y_syl / y_bound: alvos (de encode_word)
      - length: n + 1 posições válidas
    """
    seqs = []
    unk_char_id = char_to_id.get(UNK_CHAR)

    def char_id(ch):
        if ch in char_to_id:
            return char_to_id[ch]
        if unk_char_id is None:
            raise ValueError(
                f"Caractere {ch!r} fora do vocabulário, sem token "
                f"{UNK_CHAR}.")
        return unk_char_id

    for word, syls in words:
        _, x_syl, y_char, y_syl, y_bound = encode_word(
            word, syls, char_to_id, syl_to_id, ctx=4)
        x_in = np.array(
            [char_to_id[BOS]] + [char_id(c) for c in word],
            dtype=np.int64)
        seqs.append({
            "x_in": x_in, "x_syl": x_syl, "y_char": y_char,
            "y_syl": y_syl, "y_bound": y_bound,
            "length": len(word) + 1,
        })
    return seqs


def collate(seqs):
    """Lista de sequências -> arrays (B, T) com padding + máscara."""
    B = len(seqs)
    T = max(s["length"] for s in seqs)
    bos = int(seqs[0]["x_in"][0])
    x_in = np.full((B, T), bos, dtype=np.int64)
    x_syl = np.zeros((B, T), dtype=np.int64)
    y_char = np.zeros((B, T), dtype=np.int64)
    y_syl = np.zeros((B, T), dtype=np.int64)
    y_bound = np.zeros((B, T), dtype=np.float64)
    mask = np.zeros((B, T), dtype=bool)
    for i, s in enumerate(seqs):
        L = s["length"]
        x_in[i, :L] = s["x_in"]
        x_syl[i, :L] = s["x_syl"]
        y_char[i, :L] = s["y_char"]
        y_syl[i, :L] = s["y_syl"]
        y_bound[i, :L] = s["y_bound"]
        mask[i, :L] = True
    return {"x_in": x_in, "x_syl": x_syl, "y_char": y_char,
            "y_syl": y_syl, "y_bound": y_bound, "mask": mask}


class RNNModel:
    """Elman RNN: h_t = tanh([emb_c; emb_s] @ W_xh + h_{t-1} @ W_hh + b)."""

    def __init__(self, n_char, n_syl, d=32, hidden=64, seed=0,
                 use_syllable=True):
        self.n_char = n_char
        self.n_syl = n_syl
        self.d = d
        self.hidden = hidden
        self.use_syllable = use_syllable
        rng = np.random.default_rng(seed)
        in_dim = d + (d if use_syllable else 0)

        def xavier(fan_in, fan_out):
            limit = (6.0 / (fan_in + fan_out)) ** 0.5
            return rng.uniform(-limit, limit, size=(fan_in, fan_out))

        self.P = {
            "emb_char": rng.normal(0.0, 0.1, size=(n_char, d)),
            "emb_syl": rng.normal(0.0, 0.1, size=(n_syl, d)),
            "W_xh": xavier(in_dim, hidden),
            "W_hh": rng.normal(0.0, 1.0 / np.sqrt(hidden),
                               size=(hidden, hidden)),
            "b_h": np.zeros(hidden),
            "W_char": xavier(hidden, n_char),
            "b_char": np.zeros(n_char),
            "W_syl": xavier(hidden, n_syl),
            "b_syl": np.zeros(n_syl),
            "W_bound": xavier(hidden, 1),
            "b_bound": np.zeros(1),
        }
        self.G = {k: np.zeros_like(v) for k, v in self.P.items()}
        # Pares (param, grad) estáveis, na mesma ordem sempre — é o que
        # o Adam de nn.py precisa para alinhar m/v.
        self._pairs = [(self.P[k], self.G[k]) for k in self.P]
        self._cache = {}

    def params(self):
        return self._pairs

    def zero_grad(self):
        for g in self.G.values():
            g[:] = 0.0

    @property
    def n_params(self):
        return sum(v.size for v in self.P.values())

    def config(self):
        return {"n_char": self.n_char, "n_syl": self.n_syl, "d": self.d,
                "hidden": self.hidden, "use_syllable": self.use_syllable}

    def get_params(self):
        return [v.copy() for v in self.P.values()]

    def set_params(self, values):
        for k, v in zip(self.P, values):
            self.P[k][:] = v

    # -- forward ----------------------------------------------------
    def _step(self, h_prev, inp):
        """Um passo: inp (B, in_dim) -> h (B, hidden)."""
        return np.tanh(inp @ self.P["W_xh"] + h_prev @ self.P["W_hh"]
                       + self.P["b_h"])

    def forward(self, x_in, x_syl):
        """x_in/x_syl: (B, T). Devolve logits (char, syl, bound).

        Posições de padding (para lá do fim da palavra) mantêm o estado
        escondido parado — não há conta nem gradiente nelas.
        """
        B, T = x_in.shape
        emb_c = self.P["emb_char"][x_in]                    # (B, T, d)
        parts = [emb_c]
        if self.use_syllable:
            parts.append(self.P["emb_syl"][x_syl])          # (B, T, d)
        inp = np.concatenate(parts, axis=2)                 # (B, T, in_dim)
        h = np.zeros((B, self.hidden))
        hs = np.zeros((B, T, self.hidden))
        for t in range(T):
            h_new = self._step(h, inp[:, t, :])
            # Só as palavras que ainda não acabaram avançam o estado.
            # (A máscara de validade vem do comprimento: o chamador
            # passa-a via _cache quando usa forward+backward juntos;
            # sem ela, assume-se que todas as posições são válidas.)
            valid = self._cache.get("mask", None)
            if valid is not None:
                h = np.where(valid[:, t][:, None], h_new, h)
            else:
                h = h_new
            hs[:, t, :] = h
        logits_char = hs @ self.P["W_char"] + self.P["b_char"]
        logits_syl = hs @ self.P["W_syl"] + self.P["b_syl"]
        logits_bound = hs @ self.P["W_bound"] + self.P["b_bound"]
        self._cache = {"inp": inp, "hs": hs, "x_in": x_in, "x_syl": x_syl,
                       "mask": self._cache.get("mask")}
        return logits_char, logits_syl, logits_bound

    def step(self, h_prev, x_char_id, x_syl_id):
        """Um passo isolado (geração): devolve (h, logits_char,
        logits_syl, logits_bound)."""
        emb_c = self.P["emb_char"][x_char_id]
        parts = [emb_c]
        if self.use_syllable:
            parts.append(self.P["emb_syl"][x_syl_id])
        inp = np.concatenate(parts, axis=0)
        h = np.tanh(inp @ self.P["W_xh"] + h_prev @ self.P["W_hh"]
                    + self.P["b_h"])
        return (h,
                h @ self.P["W_char"] + self.P["b_char"],
                h @ self.P["W_syl"] + self.P["b_syl"],
                h @ self.P["W_bound"] + self.P["b_bound"])

    # -- loss -------------------------------------------------------
    def loss_and_grad(self, logits, targets, mask, weights=(1.0, 0.7, 0.3)):
        """Losses mascaradas (só posições válidas) + dlogits por head.

        A CE/BCE de nn.py já divide pelo nº de exemplos — aqui o nº é
        o nº de posições válidas, por isso achatamos só essas.
        """
        logits_char, logits_syl, logits_bound = logits
        lc, d_c_flat, probs_c = nn.cross_entropy(
            logits_char[mask], targets["y_char"][mask])
        acc = (probs_c.argmax(axis=1)
               == targets["y_char"][mask]).mean()
        losses = {"char_loss": float(lc), "char_acc": float(acc)}
        ls, d_s_flat, _ = nn.cross_entropy(
            logits_syl[mask], targets["y_syl"][mask])
        lb, d_b_flat, _ = nn.binary_cross_entropy(
            logits_bound[mask].reshape(-1), targets["y_bound"][mask])
        losses["syl_loss"] = float(ls)
        losses["bound_loss"] = float(lb)
        total = weights[0] * lc + weights[1] * ls + weights[2] * lb
        losses["loss"] = float(total)

        d_c = np.zeros_like(logits_char)
        d_c[mask] = weights[0] * d_c_flat
        d_s = np.zeros_like(logits_syl)
        d_s[mask] = weights[1] * d_s_flat
        d_b = np.zeros_like(logits_bound)
        d_b[mask] = weights[2] * d_b_flat.reshape(-1, 1)
        return total, losses, (d_c, d_s, d_b)

    # -- backward (BPTT) --------------------------------------------
    def backward(self, dlogits, mask):
        d_c, d_s, d_b = dlogits
        cache = self._cache
        inp, hs = cache["inp"], cache["hs"]
        B, T, _ = hs.shape
        P, G = self.P, self.G
        # Gradientes dos heads (acumulam ao longo do tempo).
        G["W_char"] += np.einsum("bth,btc->hc", hs, d_c)
        G["b_char"] += d_c.sum(axis=(0, 1))
        G["W_syl"] += np.einsum("bth,bts->hs", hs, d_s)
        G["b_syl"] += d_s.sum(axis=(0, 1))
        G["W_bound"] += np.einsum("bth,bt->h", hs, d_b[:, :, 0])[:, None]
        G["b_bound"] += d_b.sum(axis=(0, 1))

        dh_next = np.zeros((B, self.hidden))
        for t in range(T - 1, -1, -1):
            valid = mask[:, t]
            dh = (d_c[:, t, :] @ P["W_char"].T
                  + d_s[:, t, :] @ P["W_syl"].T
                  + d_b[:, t, :] @ P["W_bound"].T
                  + dh_next)
            if not valid.any():
                continue
            h_t = hs[:, t, :]
            dtanh = np.zeros_like(dh)
            dtanh[valid] = dh[valid] * (1.0 - h_t[valid] ** 2)
            h_prev = hs[:, t - 1, :] if t > 0 else np.zeros_like(h_t)
            G["W_xh"] += inp[:, t, :][valid].T @ dtanh[valid]
            G["W_hh"] += h_prev[valid].T @ dtanh[valid]
            G["b_h"] += dtanh[valid].sum(axis=0)
            # Gradiente para os embeddings (só nas posições válidas).
            d_inp = dtanh @ P["W_xh"].T
            np.add.at(G["emb_char"], cache["x_in"][valid, t],
                      d_inp[valid, :self.d])
            if self.use_syllable:
                np.add.at(G["emb_syl"], cache["x_syl"][valid, t],
                          d_inp[valid, self.d:])
            # O gradiente que desce no tempo: passa pelo W_hh nas
            # posições válidas, e direito nas posições de padding.
            dh_next = np.where(valid[:, None],
                               dtanh @ P["W_hh"].T, dh)


def clip_grads(model, max_norm=CLIP_NORM):
    """Corta o gradiente global (norma) para não explodir."""
    total = sum(float((g ** 2).sum()) for _, g in model.params())
    norm = total ** 0.5
    if norm > max_norm:
        scale = max_norm / norm
        for _, g in model.params():
            g *= scale
    return norm


# -- treino / avaliação ---------------------------------------------

def _batches(seqs, batch_size, rng):
    order = rng.permutation(len(seqs))
    for i in range(0, len(seqs), batch_size):
        yield [seqs[j] for j in order[i:i + batch_size]]


def train_epoch(model, seqs, batch_size, optimizer, rng,
                weights=(1.0, 0.7, 0.3), order=None, start_batch=0,
                init_totals=None, init_n_batches=0, on_batch=None,
                epoch_index=0):
    """Uma época de treino.

    `order`/`start_batch`/`init_totals`/`init_n_batches` existem para
    o checkpoint a meio da época: quem retoma passa a ordem de lotes
    da época interrompida e o lote onde parou, em vez de baralhar de
    novo (a ordem voltava a ser a da época 1 e os lotes já feitos
    repetiam-se). `on_batch` é chamado depois de cada passo do
    otimizador, com (epoch_index, lotes_feitos, total_lotes, order,
    totals, n_batches) — é o gancho onde o script guarda o
    checkpoint a meio da época. Sem estes argumentos o comportamento
    é o de antes: baralha com o rng e corre a época toda.
    """
    if order is None:
        order = rng.permutation(len(seqs)).tolist()
    else:
        order = [int(i) for i in order]
    batches = [order[i:i + batch_size]
               for i in range(0, len(order), batch_size)]
    totals = dict(init_totals) if init_totals else {}
    n_batches = init_n_batches
    for batch_index in range(start_batch, len(batches)):
        batch_seqs = [seqs[j] for j in batches[batch_index]]
        batch = collate(batch_seqs)
        model.zero_grad()
        model._cache["mask"] = batch["mask"]
        logits = model.forward(batch["x_in"], batch["x_syl"])
        _, losses, dlogits = model.loss_and_grad(logits, batch,
                                                 batch["mask"],
                                                 weights=weights)
        model.backward(dlogits, batch["mask"])
        clip_grads(model)
        optimizer.step()
        for k, v in losses.items():
            totals[k] = totals.get(k, 0.0) + v
        n_batches += 1
        if on_batch is not None:
            on_batch(epoch_index, batch_index + 1, len(batches), order,
                     totals, n_batches)
    return {k: v / n_batches for k, v in totals.items()}


def evaluate(model, seqs, batch_size=256, weights=(1.0, 0.7, 0.3)):
    """Avaliação com os MESMOS pesos da loss do treino (antes a
    validação usava sempre o default (1.0, 0.7, 0.3), mesmo quando o
    treino corria com outro --syl-weight — train loss e val loss
    deixavam de ser o mesmo objetivo). O default mantém o
    comportamento antigo para quem não passa pesos."""
    totals, n_batches = {}, 0
    for i in range(0, len(seqs), batch_size):
        batch = collate(seqs[i:i + batch_size])
        model._cache["mask"] = batch["mask"]
        logits = model.forward(batch["x_in"], batch["x_syl"])
        _, losses, _ = model.loss_and_grad(logits, batch, batch["mask"],
                                           weights=weights)
        for k, v in losses.items():
            totals[k] = totals.get(k, 0.0) + v
        n_batches += 1
    return {k: v / n_batches for k, v in totals.items()}


def _validate_mid_epoch(mid, n_seqs, batch_size):
    """Valida um checkpoint a meio da época antes de retomar.

    Revisão PR #6 (P2): train_model() confiava nos valores do
    checkpoint (ordem, lotes feitos, totais) sem verificar nada — um
    checkpoint adulterado ou incompatível podia dar treino incompleto
    ou métricas erradas em silêncio. Verifica-se: a ordem tem
    exatamente os índices do dataset, cada um uma só vez; os lotes
    feitos estão dentro do intervalo; o total de lotes bate com o
    dataset e o batch size atuais; os lotes já contados nos totais
    parciais são os lotes feitos. Erro é ValueError, como o resto
    das validações de checkpoint (o script apanha-o e sai com 1).
    """
    order = mid.get("order")
    batches_done = mid.get("batches_done")
    total_batches = mid.get("total_batches")
    if order is None or batches_done is None or total_batches is None:
        raise ValueError("checkpoint a meio da época incompleto: faltam "
                         "'order', 'batches_done' ou 'total_batches'")
    try:
        order = [int(i) for i in order]
        batches_done = int(batches_done)
        total_batches = int(total_batches)
    except (TypeError, ValueError):
        raise ValueError("checkpoint a meio da época inválido: 'order', "
                         "'batches_done' e 'total_batches' têm de ser "
                         "inteiros") from None
    expected_batches = (n_seqs + batch_size - 1) // batch_size
    if total_batches != expected_batches:
        raise ValueError(
            f"checkpoint a meio da época inválido: total_batches "
            f"{total_batches} não bate com o dataset atual "
            f"({n_seqs} sequências, batch {batch_size} -> "
            f"{expected_batches} lotes)")
    if not 0 <= batches_done <= total_batches:
        raise ValueError(
            f"checkpoint a meio da época inválido: batches_done "
            f"{batches_done} fora do intervalo [0, {total_batches}]")
    if len(order) != n_seqs or sorted(order) != list(range(n_seqs)):
        raise ValueError(
            "checkpoint a meio da época inválido: 'order' não é uma "
            "permutação dos índices do dataset "
            f"(len {len(order)} != {n_seqs} ou índices em falta/a mais)")
    n_batches = mid.get("train_n_batches", batches_done)
    try:
        n_batches = int(n_batches)
    except (TypeError, ValueError):
        raise ValueError("checkpoint a meio da época inválido: "
                         "'train_n_batches' tem de ser inteiro") from None
    if n_batches != batches_done:
        raise ValueError(
            f"checkpoint a meio da época inválido: train_n_batches "
            f"{n_batches} != batches_done {batches_done} — os totais "
            f"parciais não correspondem aos lotes feitos")


def train_model(model, train, val, epochs=2, batch_size=64, lr=0.01,
                seed=0, verbose=True, weights=(1.0, 0.7, 0.3),
                optimizer=None, rng=None, start_epoch=0,
                resume_mid_epoch=None, on_batch=None, history=None):
    """optimizer/rng/start_epoch existem para o resume exato (ponto 7):
    quem retoma passa o Adam e o RNG restaurados do checkpoint e a
    época onde o treino parou; sem eles, cria-se um Adam e um RNG
    novos da seed, como antes.

    `resume_mid_epoch` é o dict `mid_epoch` de um checkpoint guardado
    a meio de uma época (ordem de lotes, lotes feitos e totais
    parciais): a época interrompida continua do lote onde parou, com
    a mesma ordem e os mesmos totais — o treino partido dá
    exatamente o mesmo que o contínuo. `on_batch` passa para
    train_epoch (ver aí). `history` é uma lista onde as linhas de
    época são acumuladas (útil para o checkpoint a meio da época
    guardar o histórico das épocas já completas); sem ela cria-se
    uma lista nova, como antes.
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    if optimizer is None:
        optimizer = nn.Adam(model.params(), lr=lr)
    if history is None:
        history = []
    if resume_mid_epoch is not None:
        _validate_mid_epoch(resume_mid_epoch, len(train), batch_size)
    for epoch in range(start_epoch, start_epoch + epochs):
        if resume_mid_epoch is not None and epoch == start_epoch:
            tr = train_epoch(model, train, batch_size, optimizer, rng,
                             weights=weights,
                             order=resume_mid_epoch["order"],
                             start_batch=resume_mid_epoch["batches_done"],
                             init_totals=resume_mid_epoch.get("train_totals"),
                             init_n_batches=resume_mid_epoch.get(
                                 "train_n_batches", 0),
                             on_batch=on_batch, epoch_index=epoch)
        else:
            tr = train_epoch(model, train, batch_size, optimizer, rng,
                             weights=weights, on_batch=on_batch,
                             epoch_index=epoch)
        va = evaluate(model, val, weights=weights)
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


# -- geração ----------------------------------------------------------

def generate_rnn(model, char_vocab, syl_vocab, seed_text="", max_len=20,
                 temperature=1.0, top_k=None, seed=0):
    """Gera texto letra por letra, com o estado escondido a aquecer com
    a semente. A sílaba é acompanhada com o head de boundary, como em
    generate.py — o modelo decide onde a sílaba acaba.

    O primeiro char gerado sai dos logits do ÚLTIMO passo do
    aquecimento: o último char da semente é alimentado uma só vez
    (antes, o loop alimentava-o de novo e ele pesava duas vezes).

    temperature <= 0 é ganancioso (argmax). top_k limita a amostragem
    às k letras mais prováveis de cada passo (None = sem limite); com
    top_k=1 a saída é igual à gananciosa. Os defaults (1.0, None)
    mantêm o comportamento anterior.
    """
    if top_k is not None and top_k < 1:
        raise ValueError(f"top_k tem de ser >= 1, foi {top_k}")
    rng = np.random.default_rng(seed)
    char_to_id = {c: i for i, c in enumerate(char_vocab)}
    syl_to_id = {s: i for i, s in enumerate(syl_vocab)}
    h = np.zeros(model.hidden)
    last_syl = PAD_SYL
    current_syl_chars = []
    # Aquecer: alimentar BOS + chars da semente. O ÚLTIMO passo do
    # aquecimento já produz os logits que prevêem o primeiro char
    # gerado — não se alimenta o último char outra vez. Antes, o
    # loop de geração fazia model.step() de novo com feed[-1], e o
    # último char da semente pesava duas vezes no estado escondido.
    feed = [char_to_id[BOS]] + [char_to_id[c] for c in seed_text.lower()
                                if c in char_to_id]
    logits_c = logits_b = None
    for cid in feed:
        h, logits_c, _, logits_b = model.step(
            h, cid, syl_to_id.get(last_syl, syl_to_id[UNK_SYL]))
    out = []
    unk_char_id = char_to_id.get(UNK_CHAR)
    for _ in range(max_len):
        # Os logits em mãos (do aquecimento, e depois do passo com o
        # char gerado anterior) prevêem o próximo char; a boundary
        # DESSES MESMOS logits decide a fronteira depois desse char
        # — o par logits_c/logits_b nunca se separa.
        logits = logits_c.copy()
        if unk_char_id is not None:
            logits[unk_char_id] = -np.inf
        probs = np.exp(logits - logits.max())
        probs = probs / probs.sum()
        if temperature <= 0:
            nxt = int(probs.argmax())
        else:
            scaled = np.log(np.clip(probs, 1e-12, 1.0)) / temperature
            scaled = np.exp(scaled - scaled.max())
            scaled = scaled / scaled.sum()
            if top_k is not None and top_k < len(scaled):
                # Só as k letras mais prováveis ficam com massa.
                keep = np.argpartition(-scaled, top_k - 1)[:top_k]
                mask = np.zeros_like(scaled, dtype=bool)
                mask[keep] = True
                scaled = np.where(mask, scaled, 0.0)
                scaled = scaled / scaled.sum()
            nxt = int(rng.choice(len(probs), p=scaled))
        char = char_vocab[nxt]
        if char == EOS:
            break
        out.append(char)
        boundary = float(1.0 / (1.0 + np.exp(-logits_b[0]))) > 0.5
        current_syl_chars.append(char)
        if boundary:
            last_syl = "".join(current_syl_chars)
            if last_syl not in syl_to_id:
                last_syl = UNK_SYL
            current_syl_chars = []
        # Avançar o estado com o char gerado, para os logits do
        # próximo passo (com a sílaba já atualizada pela fronteira).
        if len(out) < max_len:
            h, logits_c, _, logits_b = model.step(
                h, nxt, syl_to_id.get(last_syl, syl_to_id[UNK_SYL]))
    return "".join(out)


# -- checkpoint (mesmo padrão do checkpoint.py: JSON, atómico,
# fail-closed; o formato é próprio porque o config da RNN é outro)

def _vocab_sha256(vocab):
    h = hashlib.sha256()
    for token in vocab:
        h.update(token.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def save_checkpoint(model, char_vocab, syl_vocab, path, training_state=None,
                    metadata=None, optimizer_state=None, rng_state=None):
    """Guarda o modelo em JSON (v2: inclui o estado do Adam e do RNG
    quando passados; sem eles o checkpoint é como o da v1 — carrega,
    mas o resume recomeça o Adam e o RNG)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": FORMAT,
        "version": VERSION,
        "config": {**model.config(),
                   "char_vocab": list(char_vocab),
                   "syl_vocab": list(syl_vocab),
                   "char_vocab_sha256": _vocab_sha256(char_vocab),
                   "syl_vocab_sha256": _vocab_sha256(syl_vocab)},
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
    char_vocab = config.get("char_vocab")
    syl_vocab = config.get("syl_vocab")
    if (not isinstance(char_vocab, list)
            or not all(isinstance(t, str) for t in char_vocab)
            or not isinstance(syl_vocab, list)
            or not all(isinstance(t, str) for t in syl_vocab)):
        raise ValueError("checkpoint inválido: 'char_vocab'/'syl_vocab' "
                         "em falta ou com tipo errado")
    for key in ("d", "hidden"):
        value = config.get(key)
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"checkpoint inválido: 'config.{key}' em "
                             "falta ou com tipo errado")
    if not isinstance(config.get("use_syllable"), bool):
        raise ValueError("checkpoint inválido: 'config.use_syllable' em "
                         "falta ou com tipo errado")
    if _vocab_sha256(char_vocab) != config.get("char_vocab_sha256"):
        raise ValueError("char_vocab não bate com o SHA256 do checkpoint")
    if _vocab_sha256(syl_vocab) != config.get("syl_vocab_sha256"):
        raise ValueError("syl_vocab não bate com o SHA256 do checkpoint")
    model = RNNModel(n_char=len(char_vocab), n_syl=len(syl_vocab),
                     d=config["d"], hidden=config["hidden"],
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
            raise ValueError(
                f"shape de parâmetro diferente: {got.shape} != {want.shape}")
    model.set_params(params)
    # O estado do Adam/RNG (v2) volta dentro do training_state, para
    # a assinatura não mudar; checkpoints v1 não o têm e o chamador
    # recomeça o Adam/RNG como antes.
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
