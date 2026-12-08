"""GRU experimental para a pesquisa de comparação com a Elman do Kinera.

Mantém a interface da RNNModel para reutilizar sequências, loss, Adam,
avaliação e clipping já usados pelo modelo de texto.
"""

import numpy as np

from . import nn


class GRUModel:
    """GRU com reset/update gates e os mesmos três heads da RNN Elman."""

    def __init__(self, n_char, n_syl, d=32, hidden=48, seed=0,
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
        }
        for gate in ("z", "r", "n"):
            self.P[f"W_x{gate}"] = xavier(in_dim, hidden)
            self.P[f"W_h{gate}"] = rng.normal(
                0.0, 1.0 / np.sqrt(hidden), size=(hidden, hidden))
            self.P[f"b_{gate}"] = np.zeros(hidden)
        self.P.update({
            "W_char": xavier(hidden, n_char), "b_char": np.zeros(n_char),
            "W_syl": xavier(hidden, n_syl), "b_syl": np.zeros(n_syl),
            "W_bound": xavier(hidden, 1), "b_bound": np.zeros(1),
        })
        self.G = {k: np.zeros_like(v) for k, v in self.P.items()}
        self._pairs = [(self.P[k], self.G[k]) for k in self.P]
        self._cache = {}

    def params(self):
        return self._pairs

    def zero_grad(self):
        for grad in self.G.values():
            grad[:] = 0.0

    @property
    def n_params(self):
        return sum(value.size for value in self.P.values())

    def config(self):
        return {"n_char": self.n_char, "n_syl": self.n_syl, "d": self.d,
                "hidden": self.hidden, "use_syllable": self.use_syllable}

    def get_params(self):
        return [value.copy() for value in self.P.values()]

    def set_params(self, values):
        for key, value in zip(self.P, values):
            self.P[key][:] = value

    def _cell(self, h_prev, inp):
        p = self.P
        z = nn.sigmoid(inp @ p["W_xz"] + h_prev @ p["W_hz"] + p["b_z"])
        r = nn.sigmoid(inp @ p["W_xr"] + h_prev @ p["W_hr"] + p["b_r"])
        n = np.tanh(inp @ p["W_xn"] + (r * h_prev) @ p["W_hn"]
                    + p["b_n"])
        return z * h_prev + (1.0 - z) * n, z, r, n

    def forward(self, x_in, x_syl):
        p = self.P
        emb_c = p["emb_char"][x_in]
        parts = [emb_c]
        if self.use_syllable:
            parts.append(p["emb_syl"][x_syl])
        inp = np.concatenate(parts, axis=2)
        B, T, _ = inp.shape
        h = np.zeros((B, self.hidden))
        hs = np.zeros((B, T, self.hidden))
        hp = np.zeros_like(hs)
        zs = np.zeros_like(hs)
        rs = np.zeros_like(hs)
        ns = np.zeros_like(hs)
        mask = self._cache.get("mask")
        for t in range(T):
            hp[:, t] = h
            h_new, z, r, n = self._cell(h, inp[:, t])
            if mask is not None:
                valid = mask[:, t, None]
                h = np.where(valid, h_new, h)
                zs[:, t] = np.where(valid, z, 0.0)
                rs[:, t] = np.where(valid, r, 0.0)
                ns[:, t] = np.where(valid, n, 0.0)
            else:
                h = h_new
                zs[:, t], rs[:, t], ns[:, t] = z, r, n
            hs[:, t] = h
        logits = (hs @ p["W_char"] + p["b_char"],
                  hs @ p["W_syl"] + p["b_syl"],
                  hs @ p["W_bound"] + p["b_bound"])
        self._cache = {"inp": inp, "hs": hs, "hp": hp, "z": zs, "r": rs,
                       "n": ns, "x_in": x_in, "x_syl": x_syl,
                       "mask": mask}
        return logits

    def step(self, h_prev, x_char_id, x_syl_id):
        p = self.P
        parts = [p["emb_char"][x_char_id]]
        if self.use_syllable:
            parts.append(p["emb_syl"][x_syl_id])
        h, _, _, _ = self._cell(h_prev, np.concatenate(parts, axis=0))
        return (h, h @ p["W_char"] + p["b_char"],
                h @ p["W_syl"] + p["b_syl"],
                h @ p["W_bound"] + p["b_bound"])

    def loss_and_grad(self, logits, targets, mask, weights=(1.0, 0.7, 0.3)):
        logits_char, logits_syl, logits_bound = logits
        lc, dc_flat, probs = nn.cross_entropy(
            logits_char[mask], targets["y_char"][mask])
        ls, ds_flat, _ = nn.cross_entropy(
            logits_syl[mask], targets["y_syl"][mask])
        lb, db_flat, _ = nn.binary_cross_entropy(
            logits_bound[mask].reshape(-1), targets["y_bound"][mask])
        losses = {"char_loss": float(lc),
                  "char_acc": float((probs.argmax(axis=1)
                                     == targets["y_char"][mask]).mean()),
                  "syl_loss": float(ls), "bound_loss": float(lb)}
        losses["loss"] = float(weights[0] * lc + weights[1] * ls
                                + weights[2] * lb)
        dc, ds, db = (np.zeros_like(logits_char), np.zeros_like(logits_syl),
                      np.zeros_like(logits_bound))
        dc[mask] = weights[0] * dc_flat
        ds[mask] = weights[1] * ds_flat
        db[mask] = weights[2] * db_flat.reshape(-1, 1)
        return losses["loss"], losses, (dc, ds, db)

    def backward(self, dlogits, mask):
        dc, ds, db = dlogits
        cache, p, g = self._cache, self.P, self.G
        inp, hs = cache["inp"], cache["hs"]
        hp, zs, rs, ns = cache["hp"], cache["z"], cache["r"], cache["n"]
        g["W_char"] += np.einsum("bth,btc->hc", hs, dc)
        g["b_char"] += dc.sum(axis=(0, 1))
        g["W_syl"] += np.einsum("bth,bts->hs", hs, ds)
        g["b_syl"] += ds.sum(axis=(0, 1))
        g["W_bound"] += np.einsum("bth,bt->h", hs, db[:, :, 0])[:, None]
        g["b_bound"] += db.sum(axis=(0, 1))
        dh_next = np.zeros((hs.shape[0], self.hidden))
        for t in range(hs.shape[1] - 1, -1, -1):
            valid = mask[:, t]
            dh = (dc[:, t] @ p["W_char"].T
                  + ds[:, t] @ p["W_syl"].T
                  + db[:, t] @ p["W_bound"].T + dh_next)
            active = np.flatnonzero(valid)
            if not active.size:
                dh_next = dh
                continue
            x, h0 = inp[active, t], hp[active, t]
            z, r, n = zs[active, t], rs[active, t], ns[active, t]
            d_n = dh[active] * (1.0 - z)
            d_z = dh[active] * (h0 - n)
            da_n = d_n * (1.0 - n * n)
            rh = r * h0
            g["W_xn"] += x.T @ da_n
            g["W_hn"] += rh.T @ da_n
            g["b_n"] += da_n.sum(axis=0)
            d_rh = da_n @ p["W_hn"].T
            d_r = d_rh * h0
            dh0 = dh[active] * z + d_rh * r
            da_r = d_r * r * (1.0 - r)
            g["W_xr"] += x.T @ da_r
            g["W_hr"] += h0.T @ da_r
            g["b_r"] += da_r.sum(axis=0)
            dh0 += da_r @ p["W_hr"].T
            da_z = d_z * z * (1.0 - z)
            g["W_xz"] += x.T @ da_z
            g["W_hz"] += h0.T @ da_z
            g["b_z"] += da_z.sum(axis=0)
            dh0 += da_z @ p["W_hz"].T
            d_inp = (da_n @ p["W_xn"].T + da_r @ p["W_xr"].T
                     + da_z @ p["W_xz"].T)
            np.add.at(g["emb_char"], cache["x_in"][active, t],
                      d_inp[:, :self.d])
            if self.use_syllable:
                np.add.at(g["emb_syl"], cache["x_syl"][active, t],
                          d_inp[:, self.d:])
            dh_next = dh.copy()
            dh_next[active] = dh0
