"""Testes essenciais do modelo mínimo.

- test_syllable_parsing: "computador" -> ["com", "pu", "ta", "dor"]
- test_linear_gradient: gradiente analítico vs numérico (Linear)
- test_micro_overfit: a loss tem que cair muito num conjunto minúsculo
- test_checkpoint_roundtrip: guardar/carregar devolve os mesmos pesos
  e a mesma geração; ficheiro corrompido é rejeitado
- test_deterministic_seed: mesma seed, mesmo treino -> mesmos pesos

Correr com: python -m pytest tests/ -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kinera.checkpoint import load_checkpoint, save_checkpoint
from kinera.data import (
    FALLBACK_WORDS,
    build_examples,
    build_vocabs,
    encode_word,
    parse_syllables,
)
from kinera.generate import generate
from kinera.model import HybridModel
from kinera.train import evaluate, train_model

SEED = 123


def _tiny_data(n_words=20):
    words = list(FALLBACK_WORDS[:n_words])
    cv, c2i, sv, s2i = build_vocabs(words, max_syl=200)
    ex = build_examples(words, c2i, s2i, ctx=4)
    return cv, sv, ex


def test_syllable_parsing():
    assert parse_syllables("com|pu|ta|**dor**") == ["com", "pu", "ta", "dor"]
    assert parse_syllables("**ca**|sa") == ["ca", "sa"]
    assert parse_syllables("a|__ba__|de") == ["a", "ba", "de"]


def test_encode_word_boundaries():
    cv, c2i, sv, s2i = build_vocabs([("casa", ["ca", "sa"])], max_syl=50)
    x_char, x_syl, y_char, y_syl, y_bound = encode_word(
        "casa", ["ca", "sa"], c2i, s2i, ctx=4)
    # 4 chars + EOS = 5 posições; fronteira no início de cada sílaba.
    assert len(y_char) == 5
    assert list(y_bound) == [1.0, 0.0, 1.0, 0.0, 0.0]
    # O alvo de sílaba do 's' (3.ª posição) é "sa".
    assert sv[y_syl[2]] == "sa"
    # O alvo de char da 1.ª posição é 'c'.
    assert cv[y_char[0]] == "c"


def test_linear_gradient():
    from kinera.nn import Linear
    rng = np.random.default_rng(SEED)
    layer = Linear(3, 2, rng)
    x = rng.normal(size=(4, 3))
    dy = rng.normal(size=(4, 2))
    layer.forward(x)
    layer.backward(dy)
    # Gradiente numérico de W.
    num = np.zeros_like(layer.W)
    eps = 1e-6
    for i in range(layer.W.shape[0]):
        for j in range(layer.W.shape[1]):
            orig = layer.W[i, j]
            layer.W[i, j] = orig + eps
            plus = float((layer.forward(x) * dy).sum())
            layer.W[i, j] = orig - eps
            minus = float((layer.forward(x) * dy).sum())
            layer.W[i, j] = orig
            num[i, j] = (plus - minus) / (2 * eps)
    assert np.allclose(layer.dW, num, atol=1e-5)


def test_micro_overfit():
    cv, sv, ex = _tiny_data()
    model = HybridModel(len(cv), len(sv), d=16, hidden=32, ctx=4,
                        seed=SEED, use_syllable=True)
    before = evaluate(model, ex)["loss"]
    train_model(model, ex, ex, epochs=15, batch_size=32, lr=0.02,
                seed=SEED, verbose=False)
    after = evaluate(model, ex)["loss"]
    assert after < before * 0.5, f"loss não caiu o suficiente: {before:.3f} -> {after:.3f}"


def test_checkpoint_roundtrip(tmp_path):
    cv, sv, ex = _tiny_data()
    model = HybridModel(len(cv), len(sv), d=16, hidden=32, ctx=4,
                        seed=SEED, use_syllable=True)
    train_model(model, ex, ex, epochs=2, batch_size=32, lr=0.02,
                seed=SEED, verbose=False)
    path = tmp_path / "model.json"
    save_checkpoint(model, cv, sv, path, training_state={"epochs_done": 2})
    model2, cv2, sv2, state, _ = load_checkpoint(path, HybridModel)
    assert cv2 == cv and sv2 == sv and state["epochs_done"] == 2
    for a, b in zip(model.get_params(), model2.get_params()):
        assert np.allclose(a, b)
    s1 = generate(model, cv, sv, seed_text="ca", max_len=10, temperature=0)
    s2 = generate(model2, cv2, sv2, seed_text="ca", max_len=10, temperature=0)
    assert s1 == s2
    # Ficheiro corrompido é rejeitado.
    path.write_text('{"format": "outra coisa"}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_checkpoint(path, HybridModel)


def test_deterministic_seed():
    cv, sv, ex = _tiny_data()
    models = []
    for _ in range(2):
        m = HybridModel(len(cv), len(sv), d=16, hidden=32, ctx=4,
                        seed=SEED, use_syllable=True)
        train_model(m, ex, ex, epochs=3, batch_size=32, lr=0.02,
                    seed=SEED, verbose=False)
        models.append(m)
    for a, b in zip(models[0].get_params(), models[1].get_params()):
        assert np.allclose(a, b)
