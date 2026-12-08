"""Testes essenciais do modelo mínimo.

- test_syllable_parsing: "computador" -> ["com", "pu", "ta", "dor"]
- test_linear_gradient: gradiente analítico vs numérico (Linear)
- test_micro_overfit: a loss tem que cair muito num conjunto minúsculo
- test_checkpoint_roundtrip: guardar/carregar devolve os mesmos pesos
  e a mesma geração; ficheiro corrompido é rejeitado
- test_deterministic_seed: mesma seed, mesmo treino -> mesmos pesos
- test_syllable_token_encoding / test_syllable_token_learns: o
  experimento sílaba-como-token (codificação e aprendizagem mínima)

Correr com: python -m pytest tests/ -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kinera.checkpoint import load_checkpoint, save_checkpoint
from kinera.data import (
    BOS,
    EOS,
    FALLBACK_WORDS,
    UNK_SYL,
    arrays_fingerprint,
    build_examples,
    build_vocabs,
    dataset_fingerprint,
    encode_word,
    parse_syllables,
    save_processed,
    split_words,
)
from kinera.text_data import (
    build_text_sequences,
    clean_text,
    is_portuguese,
    split_sentences,
    split_texts,
    text_vocab,
)
from kinera.generate import generate
from kinera.model import HybridModel
from kinera.rnn import build_rnn_sequences
from kinera.syllable_token import (
    EOS_SYL,
    SyllableTokenModel,
    build_syllable_examples,
    encode_syllable_words,
    generate_syllables,
)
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


def test_syllable_token_encoding():
    """Sílaba como token: 'casa' -> prever ca, sa, <eos>."""
    _, _, sv, s2i = build_vocabs([("casa", ["ca", "sa"])], max_syl=50)
    token_vocab = list(sv) + [EOS_SYL]
    eos_id = len(sv)
    x, y = encode_syllable_words([("casa", ["ca", "sa"])], s2i,
                                 ctx_syl=3, eos_id=eos_id)
    assert x.shape == (3, 3) and y.shape == (3,)
    assert token_vocab[y[0]] == "ca"
    assert token_vocab[y[1]] == "sa"
    assert token_vocab[y[2]] == EOS_SYL
    # 1.ª posição: contexto só <pad>; 3.ª: ["ca", "sa"] + <pad>.
    assert list(x[0]) == [s2i["<pad>"]] * 3
    assert list(x[2]) == [s2i["<pad>"], s2i["ca"], s2i["sa"]]


def test_syllable_token_learns():
    """O modelo de sílaba-token tem que baixar a loss num conjunto mini."""
    from kinera.syllable_token import evaluate as syl_evaluate
    from kinera.syllable_token import train_model as syl_train_model

    words = list(FALLBACK_WORDS[:20])
    _, _, sv, s2i = build_vocabs(words, max_syl=200)
    token_vocab = list(sv) + [EOS_SYL]
    ex = build_syllable_examples(words, s2i, ctx_syl=3, eos_id=len(sv))
    model = SyllableTokenModel(len(token_vocab), d=16, hidden=32,
                               ctx_syl=3, seed=SEED)
    before = syl_evaluate(model, ex)["syl_loss"]
    syl_train_model(model, ex, ex, epochs=10, batch_size=32, lr=0.02,
                    seed=SEED, verbose=False)
    after = syl_evaluate(model, ex)["syl_loss"]
    assert after < before * 0.7, f"loss não caiu: {before:.3f} -> {after:.3f}"
    # Geração greedy a partir de "ca" devolve sílabas do vocab.
    gen = generate_syllables(model, token_vocab, prompt_syls=["ca"],
                             max_syl=4, temperature=0, seed=SEED)
    assert all(s in token_vocab for s in gen)


def test_rnn_hidden_state_carries():
    """A RNN tem memória: o estado depois de 'ca' ≠ depois de 'co',
    e a mesma letra a seguir tem logits diferentes."""
    words = [("casa", ["ca", "sa"]), ("copa", ["co", "pa"])]
    cv, c2i, sv, s2i = build_vocabs(words, max_syl=50)
    seqs = build_rnn_sequences(words, c2i, s2i)
    from kinera.rnn import RNNModel, collate
    model = RNNModel(len(cv), len(sv), d=16, hidden=32, seed=SEED)
    batch = collate(seqs)
    model._cache["mask"] = batch["mask"]
    logits_c, _, _ = model.forward(batch["x_in"], batch["x_syl"])
    # Posição 2 (depois de "ca" vs "co"): os logits de char diferem.
    assert not np.allclose(logits_c[0, 2], logits_c[1, 2])
    # O estado escondido também difere.
    h = model._cache["hs"]
    assert not np.allclose(h[0, 2], h[1, 2])


def test_rnn_gradient_check():
    """BPTT: gradiente analítico vs numérico em W_hh e W_xh."""
    from kinera.rnn import RNNModel, build_rnn_sequences, collate
    words = list(FALLBACK_WORDS[:6])
    cv, c2i, sv, s2i = build_vocabs(words, max_syl=50)
    seqs = build_rnn_sequences(words, c2i, s2i)
    batch = collate(seqs[:3])
    model = RNNModel(len(cv), len(sv), d=8, hidden=6, seed=SEED)
    model._cache["mask"] = batch["mask"]
    logits = model.forward(batch["x_in"], batch["x_syl"])
    _, _, dlogits = model.loss_and_grad(logits, batch, batch["mask"])
    model.zero_grad()
    model.backward(dlogits, batch["mask"])

    def loss_of():
        model._cache["mask"] = batch["mask"]
        lg = model.forward(batch["x_in"], batch["x_syl"])
        tot, _, _ = model.loss_and_grad(lg, batch, batch["mask"])
        return tot

    for name, idx in [("W_hh", (2, 3)), ("W_xh", (1, 4))]:
        P, G = model.P[name], model.G[name]
        orig = P[idx]
        eps = 1e-6
        P[idx] = orig + eps
        plus = loss_of()
        P[idx] = orig - eps
        minus = loss_of()
        P[idx] = orig
        assert abs(G[idx] - (plus - minus) / (2 * eps)) < 1e-5


def test_rnn_micro_overfit_and_checkpoint(tmp_path):
    """A RNN aprende num conjunto mini e o checkpoint volta igual."""
    from kinera.rnn import (
        RNNModel, build_rnn_sequences, evaluate, generate_rnn,
        load_checkpoint, save_checkpoint, train_model,
    )
    words = list(FALLBACK_WORDS[:20])
    cv, c2i, sv, s2i = build_vocabs(words, max_syl=200)
    seqs = build_rnn_sequences(words, c2i, s2i)
    model = RNNModel(len(cv), len(sv), d=16, hidden=32, seed=SEED)
    before = evaluate(model, seqs)["loss"]
    train_model(model, seqs, seqs, epochs=10, batch_size=32, lr=0.02,
                seed=SEED, verbose=False)
    after = evaluate(model, seqs)["loss"]
    assert after < before * 0.7, f"loss não caiu: {before:.3f} -> {after:.3f}"
    path = tmp_path / "rnn.json"
    save_checkpoint(model, cv, sv, path, training_state={"epochs_done": 10})
    model2, cv2, sv2, state, _ = load_checkpoint(path)
    assert cv2 == cv and sv2 == sv and state["epochs_done"] == 10
    for a, b in zip(model.get_params(), model2.get_params()):
        assert np.allclose(a, b)
    s1 = generate_rnn(model, cv, sv, seed_text="ca", max_len=10,
                      temperature=0, seed=SEED)
    s2 = generate_rnn(model2, cv2, sv2, seed_text="ca", max_len=10,
                      temperature=0, seed=SEED)
    assert s1 == s2


def test_train_only_vocab():
    """Vocab só do treino (issue #3 / PR #4): uma sílaba que só
    aparece no val não entra no vocab; itens desconhecidos do val
    viram <unk> em vez de rebentar; a geração nunca emite <unk>.

    Os scripts de treino têm de fazer split_words ANTES de
    build_vocabs, e o vocab tem de ser ajustado só com train_words —
    é o que este teste trava ao nível do mecanismo.
    """
    from kinera.data import UNK_CHAR, UNK_SYL
    from kinera.rnn import RNNModel, generate_rnn

    train_words = [("casa", ["ca", "sa"]), ("banana", ["ba", "na", "na"])]
    val_words = [("computador", ["com", "pu", "ta", "dor"])]
    cv, c2i, sv, s2i = build_vocabs(train_words, max_syl=50)
    # <unk> existe nos dois vocabs, e as sílabas só do val não entram.
    assert cv[2] == UNK_CHAR and sv[1] == UNK_SYL
    for s in ("com", "pu", "ta", "dor"):
        assert s not in s2i
    # Codificar o val: chars/sílabas desconhecidos viram <unk>.
    _, _, y_char, y_syl, _ = encode_word(
        "computador", ["com", "pu", "ta", "dor"], c2i, s2i, ctx=4)
    assert cv[y_char[0]] == "c"       # 'c' está no treino
    assert cv[y_char[1]] == UNK_CHAR  # 'o' só aparece no val
    assert all(sv[i] == UNK_SYL for i in y_syl)
    # As sequências da RNN também aceitam chars desconhecidos.
    seqs = build_rnn_sequences(val_words, c2i, s2i)
    assert seqs[0]["x_in"][1] == c2i["c"]
    assert seqs[0]["x_in"][2] == c2i[UNK_CHAR]
    # A geração (RNN e sílaba-token) nunca emite <unk>.
    model = RNNModel(len(cv), len(sv), d=16, hidden=32, seed=SEED)
    out = generate_rnn(model, cv, sv, seed_text="ca", max_len=10,
                       temperature=0, seed=SEED)
    assert UNK_CHAR not in out
    token_vocab = list(sv) + [EOS_SYL]
    smodel = SyllableTokenModel(len(token_vocab), d=16, hidden=32,
                                ctx_syl=3, seed=SEED)
    gen = generate_syllables(smodel, token_vocab, prompt_syls=["ca"],
                             max_syl=4, temperature=0, seed=SEED)
    assert UNK_SYL not in gen


def test_fixed_validation_split():
    """A validação é fixa: mudar n_train não muda o val.

    Regressão da issue #1: o split antigo punha o treino primeiro e
    o val a seguir, por isso cada n_train gerava um val diferente.
    """
    words = [(f"palavra{i:03d}", (f"pa", f"lavra{i:03d}"))
             for i in range(100)]
    train10, val10 = split_words(words, n_train=10, n_val=20, seed=42)
    train30, val30 = split_words(words, n_train=30, n_val=20, seed=42)
    train50, val50 = split_words(words, n_train=50, n_val=20, seed=42)
    # Mesmo val, qualquer que seja o n_train.
    assert val10 == val30 == val50
    assert len(val10) == 20
    # O treino cresce com n_train e nunca se sobrepõe ao val.
    assert len(train10) == 10 and len(train30) == 30 and len(train50) == 50
    assert not (set(train50) & set(val50))
    # Determinístico: repetir a chamada devolve o mesmo split.
    assert split_words(words, n_train=30, n_val=20, seed=42) == (train30, val30)
    # Seed diferente muda o split (a seed continua a ter efeito).
    assert split_words(words, n_train=30, n_val=20, seed=7)[1] != val30


def test_running_text_cleaning_and_sequences():
    """Texto corrido (ponto 6): limpeza, split fixo e sequências.

    A limpeza tira HTML/entidades/URLs mas mantém espaço e pontuação
    — a estrutura da frase é o ponto. O split é fixo ao nível do post
    e as sequências têm o mesmo formato das da RNN de palavras.
    """
    raw = "<p>Oi, tudo bem?&nbsp;Hoje é um dia bom!</p> http://x.com"
    cleaned = clean_text(raw)
    assert "<" not in cleaned and "&nbsp;" not in cleaned
    assert "http" not in cleaned
    assert "oi, tudo bem?" in cleaned and "hoje é um dia bom!" in cleaned
    assert split_sentences(
        "oi, tudo bem com você hoje? hoje é um dia muito bom!") == [
        "oi, tudo bem com você hoje?", "hoje é um dia muito bom!"]
    posts = [f"Post número {i}. Frase de teste aqui!" for i in range(10)]
    tr1, va1 = split_texts(posts, n_val=2, seed=42)
    tr2, va2 = split_texts(posts, n_val=2, seed=42)
    assert va1 == va2 and len(va1) == 2
    assert not (set(tr1) & set(va1))
    syl_dict = {"casa": ["ca", "sa"], "dia": ["di", "a"]}
    sents = ["casa dia"]
    cv, c2i, sv, s2i = text_vocab(sents, syl_dict)
    assert " " in c2i and BOS in c2i and EOS in c2i
    seqs = build_text_sequences(sents, c2i, s2i, syl_dict)
    seq = seqs[0]
    assert seq["length"] == len("casa dia") + 1
    # x_in[0] é BOS; y_char prevê cada char da frase e EOS no fim.
    assert seq["x_in"][0] == c2i[BOS]
    assert seq["y_char"][-1] == c2i[EOS]
    assert seq["y_char"][4] == c2i[" "]
    # A sílaba "ca" é o alvo dos dois primeiros chars; "di" do sexto.
    assert seq["y_syl"][0] == s2i["ca"]
    assert seq["y_syl"][5] == s2i["di"]
    assert seq["y_bound"][0] == 1 and seq["y_bound"][5] == 1
    # Palavra fora do dicionário -> sílaba <unk>, sem erro.
    seqs2 = build_text_sequences(["casa zzz"], c2i, s2i, syl_dict)
    assert seqs2[0]["y_syl"][5] == s2i[UNK_SYL]


def test_text_filter_keeps_portuguese_drops_foreign(tmp_path):
    """Filtro de língua (texto corrido): posts estrangeiros ficam
    de fora do BlogSet; posts portugueses (mesmo com uma palavra
    estrangeira citada, ou com "1º") ficam."""
    import csv

    assert is_portuguese("o computador está na casa, hoje é um dia bom!")
    assert is_portuguese("1º lugar no campeonato, parabéns!")
    assert is_portuguese("a 2ª edição do livro saiu em março")
    # Uma palavra estrangeira citada não deita o post fora.
    assert is_portuguese("o show foi amazing, adorei!")
    assert not is_portuguese("你好世界这是一个测试句子今天天气很好")
    assert not is_portuguese("日本語のテキストですこれはテストです")
    assert not is_portuguese("Привет, как дела сегодня? всё хорошо")
    assert not is_portuguese("مرحبا كيف حالك اليوم أنا بخير")
    assert not is_portuguese("Γεια σου, τι κάνεις σήμερα;")
    csv_path = tmp_path / "blogset.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["content"])
        writer.writerow(["o computador está na casa hoje, é um dia bom!"])
        writer.writerow(["你好世界这是一个测试句子今天天气很好"])
        writer.writerow(["Привет, как дела сегодня? всё хорошо"])
    from kinera.text_data import load_blogset

    posts = load_blogset(csv_path)
    assert len(posts) == 1
    assert "computador" in posts[0]


def test_canarim_qa_loader_keeps_question_and_answer_together(tmp_path):
    """Piloto pergunta-resposta: cada exemplo vira UM texto com a
    pergunta e a resposta juntas, no formato
    "pergunta: ... resposta: ..."; exemplos sem output ficam de
    fora; textos longos são truncados mas mantêm a transição."""
    import json

    from kinera.text_data import load_canarim_qa

    path = tmp_path / "qa.jsonl"
    rows = [
        {"instruction": "Quais são as três cores primárias?",
         "input": "", "output": "Vermelho, azul e amarelo."},
        {"instruction": "Identifique o estranho.",
         "input": "Twitter, Instagram, Telegrama",
         "output": "Telegrama"},
        {"instruction": "Sem resposta", "input": "", "output": ""},
    ]
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    texts = load_canarim_qa(path)
    assert len(texts) == 2
    assert texts[0].startswith("pergunta: quais são as três cores")
    assert "resposta: vermelho, azul e amarelo" in texts[0]
    assert "twitter, instagram, telegrama" in texts[1]
    assert texts[1].endswith("resposta: telegrama")
    long_texts = load_canarim_qa(path, max_len=30)
    assert len(long_texts[0]) == 30
    assert long_texts[0].startswith("pergunta:")


def test_rnn_syl_weight_zeroes_syllable_grad():
    """Ponto 4: peso 0.0 da sílaba zera o gradiente do head de sílaba
    (a loss de sílaba deixa de influenciar o treino); train_model
    aceita o argumento weights."""
    from kinera.rnn import RNNModel, build_rnn_sequences, collate, train_model
    words = list(FALLBACK_WORDS[:6])
    cv, c2i, sv, s2i = build_vocabs(words, max_syl=50)
    seqs = build_rnn_sequences(words, c2i, s2i)
    batch = collate(seqs[:3])
    model = RNNModel(len(cv), len(sv), d=8, hidden=6, seed=SEED)
    model._cache["mask"] = batch["mask"]
    logits = model.forward(batch["x_in"], batch["x_syl"])
    _, _, dlogits = model.loss_and_grad(
        logits, batch, batch["mask"], weights=(1.0, 0.0, 0.3))
    assert np.allclose(dlogits[1], 0.0)
    assert not np.allclose(dlogits[0], 0.0)
    # train_model com weights=0.0 corre sem erro e a loss de char cai.
    model2 = RNNModel(len(cv), len(sv), d=8, hidden=6, seed=SEED)
    train_model(model2, seqs, seqs, epochs=2, batch_size=32, lr=0.02,
                seed=SEED, verbose=False, weights=(1.0, 0.0, 0.3))


def test_rnn_generation_temperature_top_k():
    """Ponto 5: temperatura e top-k na geração da RNN.

    - top_k=1 com temperatura > 0 dá sempre a saída gananciosa
      (só a letra mais provável fica com massa).
    - A geração com temperatura > 0 é determinística com a mesma seed.
    - <unk> nunca é emitido, em nenhuma das configurações.
    - top_k inválido (< 1) é rejeitado.
    """
    from kinera.data import UNK_CHAR
    from kinera.rnn import RNNModel, generate_rnn

    words = list(FALLBACK_WORDS[:12])
    cv, c2i, sv, s2i = build_vocabs(words, max_syl=50)
    model = RNNModel(len(cv), len(sv), d=16, hidden=32, seed=SEED)
    greedy = generate_rnn(model, cv, sv, seed_text="ca", max_len=12,
                          temperature=0, seed=SEED)
    # top_k=1 == ganancioso, qualquer que seja a seed.
    for seed in (SEED, SEED + 1, SEED + 2):
        assert generate_rnn(model, cv, sv, seed_text="ca", max_len=12,
                            temperature=1.0, top_k=1, seed=seed) == greedy
    # Determinístico com a mesma seed; muda com seed diferente
    # (ou, pelo menos, não é garantido igual — só testamos a repetição).
    a = generate_rnn(model, cv, sv, seed_text="ca", max_len=12,
                     temperature=0.8, top_k=5, seed=SEED)
    b = generate_rnn(model, cv, sv, seed_text="ca", max_len=12,
                     temperature=0.8, top_k=5, seed=SEED)
    assert a == b
    # <unk> nunca é emitido, em nenhuma configuração.
    for temp, top_k in ((0.5, None), (0.8, 5), (1.0, 20), (1.2, None)):
        for seed in range(5):
            out = generate_rnn(model, cv, sv, seed_text="co", max_len=15,
                               temperature=temp, top_k=top_k, seed=seed)
            assert UNK_CHAR not in out
    # top_k inválido é rejeitado.
    with pytest.raises(ValueError):
        generate_rnn(model, cv, sv, seed_text="ca", max_len=5,
                     temperature=0.8, top_k=0, seed=SEED)


def test_adam_state_exact_resume(tmp_path):
    """Ponto 7: o checkpoint guarda o estado do Adam (m/v/t) e do RNG.

    Um treino contínuo de 2 épocas tem de dar exatamente o mesmo que
    1 época + guardar + retomar por mais 1 época (mesmos pesos e
    mesma loss/acc no val). E um checkpoint v1 (sem estado do Adam)
    continua a carregar — nesse caso o Adam recomeça do zero.
    """
    import json

    from kinera import nn
    from kinera.rnn import (
        RNNModel,
        build_rnn_sequences,
        evaluate as rnn_evaluate,
    )
    from kinera.rnn import load_checkpoint as rnn_load_checkpoint
    from kinera.rnn import save_checkpoint as rnn_save_checkpoint
    from kinera.rnn import train_model as rnn_train_model

    words = list(FALLBACK_WORDS[:20])
    cv, c2i, sv, s2i = build_vocabs(words, max_syl=200)
    seqs = build_rnn_sequences(words, c2i, s2i)
    train, val = seqs[:15], seqs[15:]

    def _fresh():
        model = RNNModel(len(cv), len(sv), d=8, hidden=12, seed=SEED)
        return model, nn.Adam(model.params(), lr=0.02), \
            np.random.default_rng(SEED)

    # Contínuo: 2 épocas de uma vez.
    model_a, opt_a, rng_a = _fresh()
    rnn_train_model(model_a, train, val, epochs=2, batch_size=8, lr=0.02,
                    seed=SEED, verbose=False, optimizer=opt_a, rng=rng_a)
    va = rnn_evaluate(model_a, val)

    # Partido: 1 época, guardar, retomar por mais 1 época.
    model_b, opt_b, rng_b = _fresh()
    rnn_train_model(model_b, train, val, epochs=1, batch_size=8, lr=0.02,
                    seed=SEED, verbose=False, optimizer=opt_b, rng=rng_b)
    path = tmp_path / "rnn.json"
    rnn_save_checkpoint(model_b, cv, sv, path,
                        training_state={"epochs_done": 1},
                        optimizer_state=opt_b.state_dict(),
                        rng_state=nn.rng_state_dict(rng_b))
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["version"] == 2
    assert saved["optimizer_state"]["t"] == opt_b.t > 0
    model_c, cv2, sv2, state, _ = rnn_load_checkpoint(path)
    assert cv2 == cv and sv2 == sv and state["epochs_done"] == 1
    assert "optimizer_state" in state and "rng_state" in state
    opt_c = nn.Adam(model_c.params(), lr=0.02)
    opt_c.load_state_dict(state["optimizer_state"])
    assert opt_c.t == opt_b.t
    rng_c = nn.restore_rng(state["rng_state"])
    rnn_train_model(model_c, train, val, epochs=1, batch_size=8, lr=0.02,
                    seed=SEED, verbose=False, optimizer=opt_c, rng=rng_c,
                    start_epoch=1)
    vb = rnn_evaluate(model_c, val)

    # Exato: mesmos pesos e mesmas métricas no val.
    max_diff = max(float(np.abs(a - b).max())
                   for a, b in zip(model_a.get_params(),
                                   model_c.get_params()))
    assert max_diff == 0.0, f"pesos divergiram: {max_diff}"
    assert abs(va["char_loss"] - vb["char_loss"]) < 1e-12
    assert abs(va["char_acc"] - vb["char_acc"]) < 1e-12
    assert abs(va["loss"] - vb["loss"]) < 1e-12

    # Checkpoint v1 (sem estado do Adam/RNG) continua a carregar.
    v1 = dict(saved)
    v1["version"] = 1
    v1.pop("optimizer_state", None)
    v1.pop("rng_state", None)
    path_v1 = tmp_path / "rnn-v1.json"
    path_v1.write_text(json.dumps(v1), encoding="utf-8")
    _, _, _, state_v1, _ = rnn_load_checkpoint(path_v1)
    assert "optimizer_state" not in state_v1
    assert "rng_state" not in state_v1

    # Estado do Adam com shape errado é rejeitado.
    bad = opt_c.state_dict()
    bad["m"] = bad["m"][:-1]
    with pytest.raises(ValueError):
        nn.Adam(model_c.params(), lr=0.02).load_state_dict(bad)


def test_mid_epoch_checkpoint_exact_resume(tmp_path):
    """Checkpoint a meio da época: um treino partido a meio de uma
    época (pesos + Adam + RNG + ordem de lotes + lotes feitos) tem
    de dar exatamente o mesmo que o treino contínuo — pesos e
    métricas de treino/val da época. Simula-se a morte do processo
    (SIGTERM) com uma exceção dentro do on_batch, depois de guardar
    o checkpoint a meio da época."""
    import json

    from kinera import nn
    from kinera.rnn import (
        RNNModel,
        build_rnn_sequences,
        evaluate as rnn_evaluate,
    )
    from kinera.rnn import load_checkpoint as rnn_load_checkpoint
    from kinera.rnn import save_checkpoint as rnn_save_checkpoint
    from kinera.rnn import train_model as rnn_train_model

    words = list(FALLBACK_WORDS[:20])
    cv, c2i, sv, s2i = build_vocabs(words, max_syl=200)
    seqs = build_rnn_sequences(words, c2i, s2i)
    train, val = seqs[:15], seqs[15:]

    def _fresh():
        model = RNNModel(len(cv), len(sv), d=8, hidden=12, seed=SEED)
        return model, nn.Adam(model.params(), lr=0.02), \
            np.random.default_rng(SEED)

    # Contínuo: 2 épocas de uma vez (15 seqs, batch 8 -> 2 lotes/época).
    model_a, opt_a, rng_a = _fresh()
    hist_a = rnn_train_model(model_a, train, val, epochs=2, batch_size=8,
                             lr=0.02, seed=SEED, verbose=False,
                             optimizer=opt_a, rng=rng_a)
    va = rnn_evaluate(model_a, val)

    # Partido: 1 época, depois a 2ª época morre a meio (após o lote 1).
    model_b, opt_b, rng_b = _fresh()
    hist_b = rnn_train_model(model_b, train, val, epochs=1, batch_size=8,
                             lr=0.02, seed=SEED, verbose=False,
                             optimizer=opt_b, rng=rng_b)
    mid_path = tmp_path / "rnn-mid.json"

    def _on_batch(epoch_index, batches_done, total_batches, order,
                  totals, n_batches):
        assert total_batches == 2
        if epoch_index == 1 and batches_done == 1:
            rnn_save_checkpoint(
                model_b, cv, sv, mid_path,
                training_state={
                    "epochs_done": epoch_index, "history": hist_b,
                    "mid_epoch": {
                        "epoch_index": epoch_index,
                        "batches_done": batches_done,
                        "total_batches": total_batches,
                        "order": [int(i) for i in order],
                        "train_totals": {k: float(v)
                                         for k, v in totals.items()},
                        "train_n_batches": n_batches,
                    },
                },
                optimizer_state=opt_b.state_dict(),
                rng_state=nn.rng_state_dict(rng_b))
            raise RuntimeError("morte simulada a meio da época")

    with pytest.raises(RuntimeError, match="morte simulada"):
        rnn_train_model(model_b, train, val, epochs=1, batch_size=8,
                        lr=0.02, seed=SEED, verbose=False,
                        optimizer=opt_b, rng=rng_b, start_epoch=1,
                        on_batch=_on_batch)
    saved = json.loads(mid_path.read_text(encoding="utf-8"))
    assert saved["training_state"]["epochs_done"] == 1
    mid = saved["training_state"]["mid_epoch"]
    assert mid["batches_done"] == 1 and mid["total_batches"] == 2
    assert len(mid["order"]) == len(train)

    # Retomar do checkpoint a meio da época e acabar a época 2.
    model_c, _, _, state, _ = rnn_load_checkpoint(mid_path)
    assert state["mid_epoch"]["batches_done"] == 1
    opt_c = nn.Adam(model_c.params(), lr=0.02)
    opt_c.load_state_dict(state["optimizer_state"])
    rng_c = nn.restore_rng(state["rng_state"])
    hist_c = rnn_train_model(model_c, train, val, epochs=1, batch_size=8,
                             lr=0.02, seed=SEED, verbose=False,
                             optimizer=opt_c, rng=rng_c, start_epoch=1,
                             resume_mid_epoch=state["mid_epoch"],
                             history=hist_b)
    assert hist_c is hist_b and len(hist_c) == 2
    vb = rnn_evaluate(model_c, val)

    # Exato: mesmos pesos, mesma loss de treino da época 2 (totais
    # parciais preservados) e mesmas métricas no val.
    max_diff = max(float(np.abs(a - b).max())
                   for a, b in zip(model_a.get_params(),
                                   model_c.get_params()))
    assert max_diff == 0.0, f"pesos divergiram: {max_diff}"
    assert abs(hist_a[1]["train_loss"] - hist_c[1]["train_loss"]) < 1e-12
    assert abs(va["char_loss"] - vb["char_loss"]) < 1e-12
    assert abs(va["char_acc"] - vb["char_acc"]) < 1e-12
    assert abs(va["loss"] - vb["loss"]) < 1e-12


def test_rnn_generation_uses_last_warmup_logits():
    """Revisão PR #2 (P1): a geração não alimenta o último char da
    semente duas vezes. O primeiro char gerado (ganancioso) tem de
    ser o argmax dos logits do ÚLTIMO passo do aquecimento, e o nº
    de model.step() tem de ser len(feed) + chars gerados (menos 1
    quando a saída chega a max_len sem <eos>)."""
    from kinera.data import BOS, EOS, PAD_SYL, UNK_CHAR, UNK_SYL
    from kinera.rnn import RNNModel, generate_rnn

    words = list(FALLBACK_WORDS[:12])
    cv, c2i, sv, s2i = build_vocabs(words, max_syl=50)
    for model_seed, prompt in ((SEED, "ca"), (SEED + 1, "co"),
                               (SEED + 2, "por"), (SEED + 3, "")):
        model = RNNModel(len(cv), len(sv), d=16, hidden=32,
                         seed=model_seed)
        # Aquecimento manual: BOS + chars da semente.
        h = np.zeros(model.hidden)
        feed = [c2i[BOS]] + [c2i[c] for c in prompt.lower() if c in c2i]
        logits_c = None
        for cid in feed:
            h, logits_c, _, _ = model.step(
                h, cid, s2i.get(PAD_SYL, s2i[UNK_SYL]))
        masked = logits_c.copy()
        if UNK_CHAR in c2i:
            masked[c2i[UNK_CHAR]] = -np.inf
        expected_first = cv[int(masked.argmax())]
        out = generate_rnn(model, cv, sv, seed_text=prompt, max_len=12,
                           temperature=0, seed=SEED)
        if expected_first == EOS:
            assert out == ""
        else:
            assert out, f"geração vazia para prompt {prompt!r}"
            assert out[0] == expected_first, (
                f"primeiro char {out[0]!r} != argmax do aquecimento "
                f"{expected_first!r} (prompt {prompt!r})")
        # Contagem de passos: o último char só é alimentado uma vez.
        calls = {"n": 0}
        orig_step = model.step

        def counting_step(*a, **kw):
            calls["n"] += 1
            return orig_step(*a, **kw)

        model.step = counting_step
        try:
            out2 = generate_rnn(model, cv, sv, seed_text=prompt,
                                max_len=12, temperature=0, seed=SEED)
        finally:
            model.step = orig_step
        assert out2 == out
        if len(out) < 12:  # parou em <eos>: um passo por char gerado
            assert calls["n"] == len(feed) + len(out)
        else:  # chegou a max_len: o último char não precisa de passo
            assert calls["n"] == len(feed) + len(out) - 1


def test_adam_state_restores_lr():
    """Revisão PR #2 (P2): o estado do Adam guarda e repõe o lr.
    Um estado antigo, sem lr, mantém o lr atual; lr inválido é
    rejeitado."""
    from kinera import nn
    from kinera.rnn import RNNModel

    words = list(FALLBACK_WORDS[:6])
    cv, c2i, sv, s2i = build_vocabs(words, max_syl=50)
    model = RNNModel(len(cv), len(sv), d=8, hidden=6, seed=SEED)
    opt = nn.Adam(model.params(), lr=0.02)
    opt.step()
    state = opt.state_dict()
    assert state["lr"] == 0.02
    assert state["t"] == 1
    opt2 = nn.Adam(model.params(), lr=0.05)
    opt2.load_state_dict(state)
    assert opt2.lr == 0.02
    assert opt2.t == 1
    # Estado antigo, sem lr: mantém o lr atual.
    old = {k: v for k, v in state.items() if k != "lr"}
    opt3 = nn.Adam(model.params(), lr=0.05)
    opt3.load_state_dict(old)
    assert opt3.lr == 0.05
    # lr inválido é rejeitado.
    bad = dict(state, lr=0.0)
    with pytest.raises(ValueError):
        nn.Adam(model.params(), lr=0.05).load_state_dict(bad)


def test_rnn_evaluate_uses_given_weights():
    """Revisão PR #2 (P2): evaluate() mede a loss total com os pesos
    passados — o mesmo objetivo do treino. char_loss/char_acc não
    mudam com os pesos."""
    from kinera.rnn import RNNModel, build_rnn_sequences, evaluate

    words = list(FALLBACK_WORDS[:12])
    cv, c2i, sv, s2i = build_vocabs(words, max_syl=50)
    seqs = build_rnn_sequences(words, c2i, s2i)
    model = RNNModel(len(cv), len(sv), d=16, hidden=32, seed=SEED)
    a = evaluate(model, seqs, weights=(1.0, 0.7, 0.3))
    b = evaluate(model, seqs, weights=(1.0, 0.3, 0.3))
    assert a["char_loss"] == b["char_loss"]
    assert a["char_acc"] == b["char_acc"]
    for res, w in ((a, (1.0, 0.7, 0.3)), (b, (1.0, 0.3, 0.3))):
        expect = (w[0] * res["char_loss"] + w[1] * res["syl_loss"]
                  + w[2] * res["bound_loss"])
        assert abs(res["loss"] - expect) < 1e-9
    assert a["loss"] != b["loss"]  # os pesos mudam mesmo a loss total


def test_split_words_rejects_nonpositive():
    """Revisão PR #2: split_words rejeita n_train/n_val <= 0, em vez
    de produzir splits inesperados."""
    words = list(FALLBACK_WORDS[:20])
    for n_train, n_val in ((0, 10), (10, 0), (-1, 10), (10, -1)):
        with pytest.raises(ValueError):
            split_words(words, n_train=n_train, n_val=n_val, seed=42)


def _load_script(name):
    """Carrega um script de treino como módulo, sem correr o main."""
    import importlib.util

    path = Path(__file__).resolve().parent.parent / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synthetic_syls_csv(tmp_path, n_words=2200):
    """CSV sintético no formato do silabas-pt, para os testes não
    dependerem de data/raw/ (gitignored, fora do repo — num clone
    limpo o CSV real não existe). Todas as sílabas têm 2 letras,
    por isso a junção é inequívoca e a silabificação reconstrói
    sempre a palavra, como load_words() exige."""
    import csv
    import itertools

    syls = ["ba", "be", "bi", "bo", "bu", "ca", "ce", "ci", "co", "cu",
            "da", "de", "di", "do", "du", "fa", "fe", "fi", "fo", "fu",
            "ga", "ge", "gi", "go", "gu", "ja", "je", "ji", "jo", "ju",
            "la", "le", "li", "lo", "lu", "ma", "me", "mi", "mo", "mu",
            "na", "ne", "ni", "no", "nu", "pa", "pe", "pi", "po", "pu",
            "ra", "re", "ri", "ro", "ru", "sa", "se", "si", "so", "su",
            "ta", "te", "ti", "to", "tu", "va", "ve", "vi", "vo", "vu",
            "za", "ze", "zi", "zo", "zu"]
    combos = []
    for size in (2, 3):
        for combo in itertools.product(syls, repeat=size):
            combos.append(combo)
            if len(combos) >= n_words:
                break
        if len(combos) >= n_words:
            break
    path = tmp_path / "syls.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["word", "category", "syl", "syl_positions",
                         "syl_strong"])
        for combo in combos:
            writer.writerow(["".join(combo), "nome", "|".join(combo),
                             "[]", "0"])
    return path


def _load_train_rnn_with_synthetic_csv(tmp_path, n_words=2200):
    """Carrega train_rnn.py com RAW_CSV apontado para um CSV
    sintético em tmp_path — o teste nunca lê data/raw/."""
    train_rnn = _load_script("train_rnn.py")
    csv_path = _synthetic_syls_csv(tmp_path, n_words)
    train_rnn.RAW_CSV = csv_path
    return train_rnn


def test_dataset_fingerprint():
    """Revisão PR #2: o fingerprint identifica o conjunto de treino
    — mesmo input dá o mesmo valor, mudar o conjunto ou a ordem muda-o."""
    words = list(FALLBACK_WORDS[:20])
    fp = dataset_fingerprint(words)
    assert len(fp) == 64
    assert dataset_fingerprint(words) == fp
    assert dataset_fingerprint(words[:10]) != fp
    assert dataset_fingerprint(list(reversed(words))) != fp
    assert dataset_fingerprint(["o computador está na casa"]) != fp
    arrs = {"a": np.array([1, 2, 3]), "b": np.array([0.5])}
    assert arrays_fingerprint(arrs) == arrays_fingerprint(arrs)
    assert arrays_fingerprint({"a": np.array([1, 2, 4]),
                               "b": np.array([0.5])}) != \
        arrays_fingerprint(arrs)


def test_train_rnn_n_train_zero_reaches_split_words(tmp_path):
    """Revisão PR #2 (follow-up): --n-train 0 não pode ser ignorado
    silenciosamente. Antes, `args.n_train or default` trocava o 0
    pelo dataset completo; agora o 0 chega ao split_words e é
    rejeitado com ValueError. Corre sobre um CSV sintético em
    tmp_path — não lê data/raw/ e passa num clone limpo."""
    train_rnn = _load_train_rnn_with_synthetic_csv(tmp_path, 30)
    assert str(train_rnn.RAW_CSV).startswith(str(tmp_path))
    with pytest.raises(ValueError):
        train_rnn.main(["--n-train", "0", "--epochs", "1"])


def test_train_rnn_main_without_csv_returns_error(tmp_path):
    """Prova da premissa da revisão: sem CSV, main() devolve 1 antes
    de chegar ao split — por isso o teste anterior precisa do CSV
    sintético para o ValueError ser significativo."""
    train_rnn = _load_script("train_rnn.py")
    train_rnn.RAW_CSV = tmp_path / "inexistente.csv"
    assert train_rnn.main(["--n-train", "0", "--epochs", "1"]) == 1


def test_resume_compat_rejects_mismatch():
    """Revisão PR #2 (follow-up): o resume REJEITA batch_size ou
    pesos da loss diferentes dos do checkpoint, em vez de só avisar.
    Checkpoints v1 (sem esses campos) e configurações iguais passam."""
    for name in ("train_rnn.py", "train_text_rnn.py", "train.py"):
        mod = _load_script(name)
        check = mod._resume_compat_error
        assert check({}, 64, (1.0, 0.7, 0.3)) is None
        # v1: sem batch_size/pesos guardados, nada a rejeitar.
        assert check({"epochs_done": 1}, 32, (1.0, 0.3, 0.3)) is None
        # Iguais: passa.
        state = {"batch_size": 64, "weights": [1.0, 0.7, 0.3]}
        assert check(state, 64, (1.0, 0.7, 0.3)) is None
        # batch_size diferente: rejeita.
        err = check(state, 32, (1.0, 0.7, 0.3))
        assert err is not None and "batch_size" in err
        # Pesos diferentes: rejeita.
        err = check(state, 64, (1.0, 0.3, 0.3))
        assert err is not None and "pesos" in err
        # Split: sem campo guardado (v1) passa; igual passa.
        split = {"seed": 42, "n_train": 1000, "n_val": 1000,
                 "train_fingerprint": "abc"}
        state_split = dict(state, split=split)
        assert check(state_split, 64, (1.0, 0.7, 0.3),
                     split=split) is None
        assert check(state, 64, (1.0, 0.7, 0.3), split=split) is None
        # Split diferente: rejeita (seed, n_train, fingerprint).
        err = check(state_split, 64, (1.0, 0.7, 0.3),
                    split={**split, "seed": 43})
        assert err is not None and "seed" in err
        err = check(state_split, 64, (1.0, 0.7, 0.3),
                    split={**split, "n_train": 500})
        assert err is not None and "n_train" in err
        err = check(state_split, 64, (1.0, 0.7, 0.3),
                    split={**split, "train_fingerprint": "xyz"})
        assert err is not None and "fingerprint" in err


def test_train_rnn_resume_rejects_mismatch_end_to_end(tmp_path):
    """O resume pelo script recusa mesmo: treina 1 época com 1k
    palavras sintéticas, guarda o checkpoint e tenta retomar com
    batch_size, peso de sílaba, seed e n_train diferentes — todas
    têm de sair com erro. Retomar com as mesmas configurações tem
    de funcionar. Corre sobre um CSV sintético em tmp_path — não lê
    data/raw/ e passa num clone limpo."""
    train_rnn = _load_train_rnn_with_synthetic_csv(tmp_path)
    ckpt = tmp_path / "rnn.json"
    rc = train_rnn.main(["--n-train", "1000", "--epochs", "1",
                         "--save", str(ckpt)])
    assert rc == 0
    assert ckpt.exists()
    assert train_rnn.main(["--n-train", "1000", "--epochs", "1",
                           "--resume", str(ckpt),
                           "--batch-size", "32"]) == 1
    assert train_rnn.main(["--n-train", "1000", "--epochs", "1",
                           "--resume", str(ckpt),
                           "--syl-weight", "0.3"]) == 1
    assert train_rnn.main(["--n-train", "1000", "--epochs", "1",
                           "--resume", str(ckpt),
                           "--seed", "43"]) == 1
    assert train_rnn.main(["--n-train", "500", "--epochs", "1",
                           "--resume", str(ckpt)]) == 1
    # Mesmas configurações: o resume funciona.
    assert train_rnn.main(["--n-train", "1000", "--epochs", "1",
                           "--resume", str(ckpt),
                           "--save", str(tmp_path / "rnn2.json")]) == 0


def test_split_texts_rejects_nonpositive_n_val():
    """Revisão PR #2: split_texts() só rejeitava n_val >= nº de posts.
    n_val=0 dava uma validação vazia e n_val=-1 uma divisão com
    semântica invertida — agora ambos são rejeitados, como no
    split_words()."""
    posts = [f"Post número {i}. Frase de teste aqui!" for i in range(10)]
    with pytest.raises(ValueError):
        split_texts(posts, n_val=0, seed=42)
    with pytest.raises(ValueError):
        split_texts(posts, n_val=-1, seed=42)
    tr, va = split_texts(posts, n_val=2, seed=42)
    assert len(va) == 2 and len(tr) == 8


def test_train_text_rnn_n_train_zero_or_negative_rejected(capsys):
    """Revisão PR #2: em train_text_rnn.py, `if args.n_train:` ignorava
    o 0 em silêncio e aceitava negativos (slicing [:-5] cortava as
    últimas 5 frases). A validação corre logo após o parse, antes de
    qualquer leitura de ficheiro — por isso o teste não precisa do
    dataset local e a mensagem de erro prova que foi o --n-train, e
    não a falta do CSV, a rejeitar a corrida."""
    mod = _load_script("train_text_rnn.py")
    assert mod.main(["--n-train", "0", "--epochs", "1"]) == 1
    assert "--n-train" in capsys.readouterr().err
    assert mod.main(["--n-train", "-5", "--epochs", "1"]) == 1
    assert "--n-train" in capsys.readouterr().err


def test_epochs_zero_or_negative_rejected_all_train_scripts(capsys):
    """Revisão PR #6 (P2): nenhum dos três scripts de treino validava
    --epochs — 0 corria zero épocas em silêncio e guardava um
    checkpoint sem treinar nada. No train_text_rnn.py era pior: num
    resume a meio da época, o checkpoint guardado perdia o mid_epoch
    e um resume posterior recomeçava a época do início com
    pesos/Adam já atualizados. A validação corre logo após o parse,
    antes de qualquer leitura de ficheiro — por isso o teste não
    precisa do dataset local."""
    for name in ("train_text_rnn.py", "train_rnn.py", "train.py"):
        mod = _load_script(name)
        assert mod.main(["--epochs", "0"]) == 1, name
        assert "--epochs" in capsys.readouterr().err, name
        assert mod.main(["--epochs", "-1"]) == 1, name
        assert "--epochs" in capsys.readouterr().err, name


def test_mid_epoch_resume_rejects_tampered_checkpoint():
    """Revisão PR #6 (P2): train_model() confiava nos valores do
    checkpoint a meio da época (ordem, lotes feitos, totais) sem
    verificar nada — um checkpoint adulterado ou incompatível podia
    dar treino incompleto ou métricas erradas em silêncio. Cada
    adulteração abaixo tem de ser rejeitada com ValueError, e o
    caminho válido continua coberto pelo teste de resume exato."""
    from kinera import nn
    from kinera.rnn import RNNModel, build_rnn_sequences
    from kinera.rnn import train_model as rnn_train_model

    words = list(FALLBACK_WORDS[:20])
    cv, c2i, sv, s2i = build_vocabs(words, max_syl=200)
    seqs = build_rnn_sequences(words, c2i, s2i)
    train, val = seqs[:15], seqs[15:]

    def _valid_mid():
        return {"epoch_index": 1, "batches_done": 1, "total_batches": 2,
                "order": list(range(len(train))),
                "train_totals": {"loss": 1.0, "char_loss": 1.0,
                                 "syl_loss": 1.0, "bound_loss": 0.1,
                                 "char_acc": 0.5},
                "train_n_batches": 1}

    def _attempt(mid):
        model = RNNModel(len(cv), len(sv), d=8, hidden=12, seed=SEED)
        opt = nn.Adam(model.params(), lr=0.02)
        rng = np.random.default_rng(SEED)
        return rnn_train_model(model, train, val, epochs=1, batch_size=8,
                               lr=0.02, seed=SEED, verbose=False,
                               optimizer=opt, rng=rng, start_epoch=1,
                               resume_mid_epoch=mid)

    # Ordem a faltar um índice (outro duplicado no lugar).
    mid = _valid_mid()
    mid["order"] = mid["order"][:-1] + [mid["order"][0]]
    with pytest.raises(ValueError, match="permutação"):
        _attempt(mid)
    # Ordem com índice fora do dataset.
    mid = _valid_mid()
    mid["order"][0] = len(train) + 5
    with pytest.raises(ValueError, match="permutação"):
        _attempt(mid)
    # Ordem curta (len != nº de sequências).
    mid = _valid_mid()
    mid["order"] = mid["order"][:-1]
    with pytest.raises(ValueError, match="permutação"):
        _attempt(mid)
    # Lotes feitos fora do intervalo.
    mid = _valid_mid()
    mid["batches_done"] = 3
    with pytest.raises(ValueError, match="batches_done"):
        _attempt(mid)
    mid = _valid_mid()
    mid["batches_done"] = -1
    with pytest.raises(ValueError, match="batches_done"):
        _attempt(mid)
    # Total de lotes incompatível com dataset/batch size atuais.
    mid = _valid_mid()
    mid["total_batches"] = 3
    with pytest.raises(ValueError, match="total_batches"):
        _attempt(mid)
    # Totais parciais que não correspondem aos lotes feitos.
    mid = _valid_mid()
    mid["train_n_batches"] = 0
    with pytest.raises(ValueError, match="train_n_batches"):
        _attempt(mid)
    # Checkpoint incompleto (sem ordem).
    mid = _valid_mid()
    del mid["order"]
    with pytest.raises(ValueError, match="incompleto"):
        _attempt(mid)


def test_arch_compat_rejects_mismatch():
    """Revisão PR #2: no resume, --hidden/--d diferentes dos do
    checkpoint não mudam o modelo carregado — só o relatório mentia.
    O helper rejeita nos três scripts; valores iguais passam."""
    from kinera.rnn import RNNModel

    for name, make_model in (
            ("train_rnn.py",
             lambda: RNNModel(10, 10, d=32, hidden=64)),
            ("train_text_rnn.py",
             lambda: RNNModel(10, 10, d=32, hidden=64)),
            ("train.py",
             lambda: HybridModel(10, 10, d=32, hidden=64, ctx=4))):
        mod = _load_script(name)
        model = make_model()
        assert mod._arch_compat_error(model, 64, 32) is None
        err = mod._arch_compat_error(model, 128, 32)
        assert err is not None and "hidden" in err
        err = mod._arch_compat_error(model, 64, 16)
        assert err is not None and "d=" in err


def test_train_rnn_resume_rejects_arch_mismatch_end_to_end(tmp_path):
    """O resume pelo script recusa mesmo: treina 1 época com hidden 64
    num CSV sintético, guarda o checkpoint e tenta retomar com
    --hidden 128 e com --d 16 — os dois têm de sair com erro.
    Retomar com os mesmos valores tem de funcionar."""
    train_rnn = _load_train_rnn_with_synthetic_csv(tmp_path)
    ckpt = tmp_path / "rnn.json"
    rc = train_rnn.main(["--n-train", "1000", "--epochs", "1",
                         "--save", str(ckpt)])
    assert rc == 0
    assert ckpt.exists()
    assert train_rnn.main(["--n-train", "1000", "--epochs", "1",
                           "--resume", str(ckpt),
                           "--hidden", "128"]) == 1
    assert train_rnn.main(["--n-train", "1000", "--epochs", "1",
                           "--resume", str(ckpt),
                           "--d", "16"]) == 1
    assert train_rnn.main(["--n-train", "1000", "--epochs", "1",
                           "--resume", str(ckpt),
                           "--save", str(tmp_path / "rnn2.json")]) == 0


def _synthetic_processed_dir(tmp_path):
    """Dataset processado sintético em tmp_path, para testar o script
    feedforward sem depender de data/processed/ (gitignored, fora do
    repo — num clone limpo o dataset real não existe)."""
    words = list(FALLBACK_WORDS[:50])
    cv, c2i, sv, s2i = build_vocabs(words, max_syl=200)
    train = build_examples(words[:40], c2i, s2i, ctx=4)
    val = build_examples(words[40:], c2i, s2i, ctx=4)
    data_dir = tmp_path / "processed"
    save_processed(data_dir, cv, sv, train, val, ctx=4)
    return data_dir


def test_arch_compat_rejects_char_only_mismatch():
    """Revisão PR #2: no resume, --char-only tem de bater com o
    use_syllable do checkpoint. O helper rejeita nos dois sentidos;
    valores iguais passam; char_only=None (chamadas antigas) não
    verifica a sílaba."""
    mod = _load_script("train.py")
    syl_model = HybridModel(10, 10, d=32, hidden=64, ctx=4,
                            use_syllable=True)
    char_model = HybridModel(10, 10, d=32, hidden=64, ctx=4,
                             use_syllable=False)
    assert mod._arch_compat_error(syl_model, 64, 32, False) is None
    assert mod._arch_compat_error(char_model, 64, 32, True) is None
    assert mod._arch_compat_error(syl_model, 64, 32) is None
    err = mod._arch_compat_error(syl_model, 64, 32, True)
    assert err is not None and "char-only" in err
    err = mod._arch_compat_error(char_model, 64, 32, False)
    assert err is not None and "char-only" in err


def test_train_resume_rejects_char_only_mismatch_end_to_end(tmp_path):
    """O resume pelo script feedforward recusa mesmo, nos dois
    sentidos: checkpoint com heads de sílaba retomado com --char-only
    e checkpoint só-char retomado sem --char-only dão erro. Retomar
    com a flag certa funciona e o metadata guardado reflete a
    configuração efetiva do modelo, não o argumento pedido."""
    train = _load_script("train.py")
    data_dir = _synthetic_processed_dir(tmp_path)

    # Checkpoint com heads de sílaba (default).
    ckpt = tmp_path / "model.json"
    rc = train.main(["--data", str(data_dir), "--epochs", "1",
                     "--save", str(ckpt)])
    assert rc == 0
    assert ckpt.exists()
    assert train.main(["--data", str(data_dir), "--epochs", "1",
                       "--resume", str(ckpt), "--char-only"]) == 1

    # Checkpoint só-char.
    ckpt_char = tmp_path / "model-char.json"
    rc = train.main(["--data", str(data_dir), "--epochs", "1",
                     "--char-only", "--save", str(ckpt_char)])
    assert rc == 0
    assert ckpt_char.exists()
    assert train.main(["--data", str(data_dir), "--epochs", "1",
                       "--resume", str(ckpt_char)]) == 1

    # Retomar com a flag certa funciona e o metadata é o efetivo.
    ckpt2 = tmp_path / "model2.json"
    rc = train.main(["--data", str(data_dir), "--epochs", "1",
                     "--resume", str(ckpt),
                     "--save", str(ckpt2)])
    assert rc == 0
    _, _, _, _, meta = load_checkpoint(ckpt2, HybridModel)
    assert meta["char_only"] is False
    ckpt2_char = tmp_path / "model2-char.json"
    rc = train.main(["--data", str(data_dir), "--epochs", "1",
                     "--resume", str(ckpt_char), "--char-only",
                     "--save", str(ckpt2_char)])
    assert rc == 0
    _, _, _, _, meta_char = load_checkpoint(ckpt2_char, HybridModel)
    assert meta_char["char_only"] is True


def test_train_resume_rejects_vocab_mismatch_end_to_end(tmp_path):
    """Revisão PR #6 (P2): o resume feedforward tem de recusar um
    checkpoint cujos vocabulários/contexto não batem com o dataset
    atual (check do PR #4, que um push anterior tinha removido por
    acidente). O fingerprint dos arrays não basta: dois datasets
    podem ter os mesmos arrays codificados com vocabulários
    diferentes — o índice passa a significar outro caractere — e o
    treino continuaria a interpretar os dados errado em silêncio."""
    from kinera.data import load_processed

    train = _load_script("train.py")
    data_dir = _synthetic_processed_dir(tmp_path)

    # Checkpoint treinado no dataset A.
    ckpt = tmp_path / "model.json"
    rc = train.main(["--data", str(data_dir), "--epochs", "1",
                     "--save", str(ckpt)])
    assert rc == 0
    assert ckpt.exists()

    # Retomar no mesmo dataset funciona.
    ckpt2 = tmp_path / "model2.json"
    assert train.main(["--data", str(data_dir), "--epochs", "1",
                       "--resume", str(ckpt),
                       "--save", str(ckpt2)]) == 0

    # Dataset B: os MESMOS arrays codificados, mas char_vocab com
    # dois caracteres trocados. O fingerprint dos arrays é igual —
    # só o mapeamento índice -> token muda — por isso só a validação
    # de vocabulário pode apanhar isto.
    words = list(FALLBACK_WORDS[:50])
    cv, c2i, sv, s2i = build_vocabs(words, max_syl=200)
    train_ex = build_examples(words[:40], c2i, s2i, ctx=4)
    val_ex = build_examples(words[40:], c2i, s2i, ctx=4)
    _, _, _, train_a, _ = load_processed(data_dir)
    assert arrays_fingerprint(train_ex) == arrays_fingerprint(train_a)
    swapped = list(cv)
    swapped[3], swapped[4] = swapped[4], swapped[3]
    data_dir_b = tmp_path / "processed-swapped"
    save_processed(data_dir_b, swapped, sv, train_ex, val_ex, ctx=4)
    assert train.main(["--data", str(data_dir_b), "--epochs", "1",
                       "--resume", str(ckpt)]) == 1

    # Dataset C: mesmos vocabulários, mas contexto diferente (8 em
    # vez de 4) — o check de ctx também tem de recusar.
    train_ex8 = build_examples(words[:40], c2i, s2i, ctx=8)
    val_ex8 = build_examples(words[40:], c2i, s2i, ctx=8)
    data_dir_c = tmp_path / "processed-ctx8"
    save_processed(data_dir_c, cv, sv, train_ex8, val_ex8, ctx=8)
    assert train.main(["--data", str(data_dir_c), "--epochs", "1",
                       "--resume", str(ckpt)]) == 1


def test_syl_weight_negative_rejected(capsys):
    """Revisão da main (P2): --syl-weight negativo maximiza a loss
    da sílaba em silêncio enquanto a loss total cai — treino errado
    sem erro nenhum. A validação corre logo após o parse, antes de
    qualquer leitura de ficheiro, por isso o teste não precisa do
    dataset local. Pesos positivos grandes não são rejeitados: são
    hiperparâmetros legítimos (a pesquisa usou 1,0).
    Revisão do PR #8 (P2): nan/inf/-inf também têm de ser
    rejeitados — NaN < 0 é falso, por isso o NaN passava pela
    validação antiga e contaminava a loss."""
    train_rnn = _load_script("train_rnn.py")
    assert train_rnn.main(["--syl-weight", "-1"]) == 1
    assert "--syl-weight" in capsys.readouterr().err
    assert train_rnn.main(["--syl-weight", "-0.5"]) == 1
    assert "--syl-weight" in capsys.readouterr().err
    # Forma --syl-weight=<valor>: com espaço, o "-inf" é comido
    # pelo argparse (exit 2) antes de chegar à validação — também
    # rejeitado, mas não é o caminho que este teste cobre.
    for bad in ("nan", "inf", "-inf"):
        assert train_rnn.main([f"--syl-weight={bad}"]) == 1
        assert "--syl-weight" in capsys.readouterr().err


def test_syllable_token_epochs_zero_rejected(capsys):
    """Revisão da main (P2): train_syllable_token.py era o único
    script de treino sem o guard de --epochs — 0 corria zero épocas
    em silêncio e guardava um checkpoint sem treinar nada. O guard
    corre logo após o parse, antes da leitura do CSV, por isso o
    teste não precisa do dataset local."""
    mod = _load_script("train_syllable_token.py")
    assert mod.main(["--epochs", "0"]) == 1
    assert "--epochs" in capsys.readouterr().err
    assert mod.main(["--epochs", "-1"]) == 1
    assert "--epochs" in capsys.readouterr().err


def test_build_dataset_train_only_vocab(tmp_path):
    """Caminho feedforward do vocab só do treino (issue #3 / PR #4):
    scripts/build_dataset.py tem de fazer split_words ANTES de
    build_vocabs, e o vocab tem de ser ajustado só com train_words.

    Até aqui só os caminhos RNN e sílaba-como-token tinham teste
    (test_train_only_vocab) — o ficheiro do feedforward ficou sem
    cobertura, e foi por isso que o workspace local ficou
    desatualizado (vocab antes do split) sem ninguém notar.

    O CSV sintético tem 300 palavras comuns mais 3 palavras com a
    sílaba rara "zx"; com seed 42 as 3 caem na validação, por isso
    "zx" é uma sílaba só do val e nunca pode entrar no vocab.
    Corre sobre um CSV sintético em tmp_path — não lê data/raw/ e
    passa num clone limpo."""
    import csv
    import json

    from kinera.data import load_processed, load_words

    csv_path = _synthetic_syls_csv(tmp_path, 300)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for word, syls in (("zxba", "zx|ba"), ("zxca", "zx|ca"),
                           ("zxda", "zx|da")):
            writer.writerow([word, "nome", syls, "[]", "0"])

    mod = _load_script("build_dataset.py")
    out_dir = tmp_path / "processed"
    mod.RAW_CSV = csv_path
    mod.OUT_DIR = out_dir
    assert mod.main(["--n-train", "100", "--n-val", "100",
                     "--seed", "42"]) == 0

    _, char_vocab, syl_vocab, _, _ = load_processed(out_dir)
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))

    # O split que o script usou, reproduzido para conferir.
    words = load_words(csv_path)
    train_words, val_words = split_words(words, 100, 100, 42)
    train_syls = {s for _, ss in train_words for s in ss}
    val_syls = {s for _, ss in val_words for s in ss}
    val_only_syls = val_syls - train_syls
    assert "zx" in val_only_syls  # premissa do teste: "zx" só no val
    # Nenhuma sílaba só do val entra no vocab.
    for s in val_only_syls:
        assert s not in syl_vocab
    # E o vocab só tem sílabas do treino (fora <pad>/<unk>).
    for s in syl_vocab:
        assert s in train_syls or s in ("<pad>", "<unk>")

    # O meta.json regista os desconhecidos do val, com os valores
    # certos — e há de facto desconhecidos para registar.
    syl_to_id = {s: i for i, s in enumerate(syl_vocab)}
    char_to_id = {c: i for i, c in enumerate(char_vocab)}
    exp_syl_unk = sum(1 for _, ss in val_words for s in ss
                      if s not in syl_to_id)
    exp_syl_total = sum(len(ss) for _, ss in val_words)
    exp_char_unk = sum(1 for w, _ in val_words for c in w
                       if c not in char_to_id)
    exp_char_total = sum(len(w) for w, _ in val_words)
    assert meta["val_syl_unknown"] == exp_syl_unk
    assert meta["val_syl_total"] == exp_syl_total
    assert meta["val_syl_unknown_rate"] == (
        exp_syl_unk / exp_syl_total if exp_syl_total else 0.0)
    assert meta["val_char_unknown"] == exp_char_unk
    assert meta["val_char_total"] == exp_char_total
    assert meta["val_char_unknown_rate"] == (
        exp_char_unk / exp_char_total if exp_char_total else 0.0)
    assert exp_syl_unk > 0  # "zx" aparece no val e não está no vocab
    assert exp_char_unk > 0  # o 'x' de "zx" também não está no vocab


def _report_json(out):
    """Extrai o relatório JSON do stdout de um script de treino (o
    JSON é o último bloco impresso, a começar em "{")."""
    import json

    return json.loads(out[out.index("{\n"): ])


def _load_train_text_rnn_with_synthetic_data(tmp_path, n_posts=12):
    """train_text_rnn.py com CSV do BlogSet e CSV de sílabas
    sintéticos em tmp_path — nunca lê data/raw/."""
    import csv

    mod = _load_script("train_text_rnn.py")
    mod.SYL_CSV = _synthetic_syls_csv(tmp_path, 300)
    blog_path = tmp_path / "blogset.csv"
    sentences = [
        "o computador está na casa hoje, é um dia bom.",
        "a casa nova fica perto do rio e da escola.",
        "o menino corre para a escola todos os dias.",
        "a professora lê um livro novo para a turma.",
        "o cão late quando o carteiro chega de manhã.",
        "a chuva cai sobre o telhado da casa velha.",
    ]
    with open(blog_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["content"])
        for i in range(n_posts):
            post = sentences[i % len(sentences)] + " " + \
                sentences[(i + 1) % len(sentences)]
            writer.writerow([post])
    mod.BLOGSET_CSV = blog_path
    return mod


def test_text_rnn_syl_weight_flag(tmp_path, capsys):
    """Revisão da main (P3): train_text_rnn.py não tinha --syl-weight
    — o texto estava preso no peso 0.7, mesmo com o modelo de
    palavras a achar 0.3 melhor. A flag é igual à do train_rnn.py
    (default 0.7, negativo rejeitado) e o peso vai para o treino e
    para a validação, por isso a loss total do relatório usa o peso
    pedido. Corre sobre CSVs sintéticos em tmp_path — não lê
    data/raw/ e passa num clone limpo."""
    mod = _load_train_text_rnn_with_synthetic_data(tmp_path)
    # Negativo: rejeitado logo após o parse, antes de qualquer
    # leitura de ficheiro.
    assert mod.main(["--syl-weight", "-1"]) == 1
    assert "--syl-weight" in capsys.readouterr().err
    assert mod.main(["--syl-weight", "-0.5"]) == 1
    assert "--syl-weight" in capsys.readouterr().err
    # Revisão do PR #8 (P2): nan/inf/-inf também — NaN < 0 é falso,
    # por isso o NaN passava pela validação antiga e contaminava
    # a loss.
    # Forma --syl-weight=<valor>: com espaço, o "-inf" é comido
    # pelo argparse (exit 2) antes de chegar à validação — também
    # rejeitado, mas não é o caminho que este teste cobre.
    for bad in ("nan", "inf", "-inf"):
        assert mod.main([f"--syl-weight={bad}"]) == 1
        assert "--syl-weight" in capsys.readouterr().err
    # 0.3: corre, e o relatório regista o peso e a loss total com ele.
    ckpt = tmp_path / "text.json"
    assert mod.main(["--n-train", "10", "--n-val-posts", "2",
                     "--epochs", "1", "--syl-weight", "0.3",
                     "--save", str(ckpt)]) == 0
    assert ckpt.exists()
    report = _report_json(capsys.readouterr().out)
    assert report["syl_weight"] == 0.3
    after = report["after"]
    expect = (after["char_loss"] + 0.3 * after["syl_loss"]
              + 0.3 * after["bound_loss"])
    assert abs(after["loss"] - expect) < 1e-9


def test_resume_restores_syl_weight_when_omitted(tmp_path, capsys):
    """Revisão do PR #8 (P2): treino com --syl-weight 0.3 guarda
    (1.0, 0.3, 0.3) no checkpoint; retomar sem repetir a flag caía
    no default 0.7 e era rejeitado por incompatibilidade — agora o
    peso guardado é restaurado e o resume funciona. Um valor
    explícito diferente do guardado continua a ser rejeitado.
    Cobre train_rnn.py e train_text_rnn.py, que tinham o mesmo
    bug. Corre sobre dados sintéticos em tmp_path."""
    # train_rnn.py
    train_rnn = _load_train_rnn_with_synthetic_csv(tmp_path)
    ckpt = tmp_path / "rnn.json"
    assert train_rnn.main(["--n-train", "1000", "--epochs", "1",
                           "--syl-weight", "0.3",
                           "--save", str(ckpt)]) == 0
    capsys.readouterr()
    # Sem flag: retoma, e o relatório regista o peso restaurado.
    assert train_rnn.main(["--n-train", "1000", "--epochs", "1",
                           "--resume", str(ckpt),
                           "--save", str(tmp_path / "rnn2.json")]) == 0
    assert _report_json(capsys.readouterr().out)["syl_weight"] == 0.3
    # Explícito diferente do guardado: continua a ser rejeitado.
    assert train_rnn.main(["--n-train", "1000", "--epochs", "1",
                           "--resume", str(ckpt),
                           "--syl-weight", "0.7"]) == 1
    # Explícito igual ao guardado: retoma.
    assert train_rnn.main(["--n-train", "1000", "--epochs", "1",
                           "--resume", str(ckpt),
                           "--syl-weight", "0.3"]) == 0
    # train_text_rnn.py
    text_rnn = _load_train_text_rnn_with_synthetic_data(tmp_path)
    ckpt_tx = tmp_path / "text.json"
    assert text_rnn.main(["--n-train", "10", "--n-val-posts", "2",
                          "--epochs", "1", "--syl-weight", "0.3",
                          "--save", str(ckpt_tx)]) == 0
    capsys.readouterr()
    assert text_rnn.main(["--n-train", "10", "--n-val-posts", "2",
                          "--epochs", "1", "--resume", str(ckpt_tx),
                          "--save", str(tmp_path / "text2.json")]) == 0
    assert _report_json(capsys.readouterr().out)["syl_weight"] == 0.3
    assert text_rnn.main(["--n-train", "10", "--n-val-posts", "2",
                          "--epochs", "1", "--resume", str(ckpt_tx),
                          "--syl-weight", "0.7"]) == 1
    assert text_rnn.main(["--n-train", "10", "--n-val-posts", "2",
                          "--epochs", "1", "--resume", str(ckpt_tx),
                          "--syl-weight", "0.3"]) == 0


def test_resume_rejects_tampered_saved_weights(tmp_path, capsys):
    """Revisão do PR #8 (P2, residual): o restore fazia
    float(saved_weights[1]) sem validar — weights: [] dava
    IndexError, valor não numérico dava ValueError, e com a flag
    explícita o tuple() do _resume_compat_error() rebentava com
    um valor não iterável. Tudo com traceback em vez de erro
    limpo. Agora os pesos guardados são validados logo após o
    load (lista de exatamente 3 números finitos, sílaba >= 0) e
    qualquer adulteração sai com ERRO + saída 1, nos dois
    caminhos (flag omitida e explícita) e nos dois scripts.
    O caso negativo é o mais grave: antes, [1.0, -0.5, 0.3]
    passava no compat check (igual a si próprio) e o treino
    corria com peso de sílaba negativo em silêncio."""
    import math

    bad_weights = [[], [1.0, 0.3], "abc", [1.0, "x", 0.3],
                   [1.0, math.nan, 0.3], 123, [1.0, -0.5, 0.3]]

    def _set_weights(bad):
        def mutate(data):
            data["training_state"]["weights"] = bad
        return mutate

    # train_rnn.py
    train_rnn = _load_train_rnn_with_synthetic_csv(tmp_path)
    ckpt = tmp_path / "rnn.json"
    assert train_rnn.main(["--n-train", "1000", "--epochs", "1",
                           "--syl-weight", "0.3",
                           "--save", str(ckpt)]) == 0
    for bad in bad_weights:
        _mutated_checkpoint(ckpt, ckpt, _set_weights(bad))
        # Flag omitida (caminho do restore).
        assert train_rnn.main(["--n-train", "1000", "--epochs", "1",
                               "--resume", str(ckpt)]) == 1
        err = capsys.readouterr().err
        assert "ERRO" in err and "checkpoint" in err and "weights" in err
        assert "Traceback" not in err
        # Flag explícita (caminho do _resume_compat_error).
        assert train_rnn.main(["--n-train", "1000", "--epochs", "1",
                               "--resume", str(ckpt),
                               "--syl-weight", "0.3"]) == 1
        err = capsys.readouterr().err
        assert "ERRO" in err and "checkpoint" in err and "weights" in err
        assert "Traceback" not in err
    # train_text_rnn.py
    text_rnn = _load_train_text_rnn_with_synthetic_data(tmp_path)
    ckpt_tx = tmp_path / "text.json"
    assert text_rnn.main(["--n-train", "10", "--n-val-posts", "2",
                          "--epochs", "1", "--syl-weight", "0.3",
                          "--save", str(ckpt_tx)]) == 0
    for bad in bad_weights:
        _mutated_checkpoint(ckpt_tx, ckpt_tx, _set_weights(bad))
        assert text_rnn.main(["--n-train", "10", "--n-val-posts", "2",
                              "--epochs", "1",
                              "--resume", str(ckpt_tx)]) == 1
        err = capsys.readouterr().err
        assert "ERRO" in err and "checkpoint" in err and "weights" in err
        assert "Traceback" not in err
        assert text_rnn.main(["--n-train", "10", "--n-val-posts", "2",
                              "--epochs", "1", "--resume", str(ckpt_tx),
                              "--syl-weight", "0.3"]) == 1
        err = capsys.readouterr().err
        assert "ERRO" in err and "checkpoint" in err and "weights" in err
        assert "Traceback" not in err


def test_report_records_restored_lr_on_resume(tmp_path, capsys):
    """Revisão da main (P3): o relatório JSON registava "lr":
    args.lr, mas num resume o lr efetivo é o lr restaurado do Adam
    — o --lr é ignorado e avisado. O relatório tem de mostrar o lr
    que treinou de facto. Cobre os três scripts de treino: treina 1
    época com lr 0.02, retoma com --lr 0.01 e o relatório da
    retomada tem de dizer lr 0.02. Corre sobre dados sintéticos em
    tmp_path — não lê data/raw/ nem data/processed/."""
    # train_rnn.py
    train_rnn = _load_train_rnn_with_synthetic_csv(tmp_path)
    ckpt = tmp_path / "rnn.json"
    assert train_rnn.main(["--n-train", "1000", "--epochs", "1",
                           "--lr", "0.02", "--save", str(ckpt)]) == 0
    capsys.readouterr()
    assert train_rnn.main(["--n-train", "1000", "--epochs", "1",
                           "--lr", "0.01", "--resume", str(ckpt)]) == 0
    assert _report_json(capsys.readouterr().out)["lr"] == 0.02
    # train.py (feedforward)
    train = _load_script("train.py")
    data_dir = _synthetic_processed_dir(tmp_path)
    ckpt_ff = tmp_path / "model.json"
    assert train.main(["--data", str(data_dir), "--epochs", "1",
                       "--lr", "0.02", "--save", str(ckpt_ff)]) == 0
    capsys.readouterr()
    assert train.main(["--data", str(data_dir), "--epochs", "1",
                       "--lr", "0.01", "--resume", str(ckpt_ff)]) == 0
    assert _report_json(capsys.readouterr().out)["lr"] == 0.02
    # train_text_rnn.py
    text_rnn = _load_train_text_rnn_with_synthetic_data(tmp_path)
    ckpt_tx = tmp_path / "text.json"
    assert text_rnn.main(["--n-train", "10", "--n-val-posts", "2",
                          "--epochs", "1", "--lr", "0.02",
                          "--save", str(ckpt_tx)]) == 0
    capsys.readouterr()
    assert text_rnn.main(["--n-train", "10", "--n-val-posts", "2",
                          "--epochs", "1", "--lr", "0.01",
                          "--resume", str(ckpt_tx)]) == 0
    assert _report_json(capsys.readouterr().out)["lr"] == 0.02


def _mutated_checkpoint(src, dst, mutate):
    """Copia um checkpoint válido e aplica-lhe `mutate` (recebe o
    dict carregado e devolve None para o escrever de volta, ou um
    payload novo para substituir o ficheiro inteiro)."""
    import json

    data = json.loads(src.read_text(encoding="utf-8"))
    replacement = mutate(data)
    payload = data if replacement is None else replacement
    dst.write_text(json.dumps(payload), encoding="utf-8")
    return dst


def test_load_checkpoint_rejects_malformed(tmp_path):
    """Revisão da main (P3): load_checkpoint acedia a
    data["config"] / config["char_vocab"] sem validar — um ficheiro
    malformado dava KeyError/TypeError (traceback) em vez de
    ValueError. Agora a estrutura é validada e qualquer ficheiro
    malformado levanta ValueError com mensagem clara. Cobre os três
    loaders; cada adulteração corre sobre uma cópia de um checkpoint
    válido, que continua a carregar (controlo)."""
    from kinera.rnn import RNNModel
    from kinera.rnn import load_checkpoint as rnn_load
    from kinera.rnn import save_checkpoint as rnn_save
    from kinera.syllable_token import SyllableTokenModel
    from kinera.syllable_token import load_checkpoint as syl_load
    from kinera.syllable_token import save_checkpoint as syl_save

    # Checkpoints válidos de base.
    cv, sv, _ = _tiny_data()
    model = HybridModel(len(cv), len(sv), d=16, hidden=32, ctx=4,
                        seed=SEED, use_syllable=True)
    ff_path = tmp_path / "ff.json"
    save_checkpoint(model, cv, sv, ff_path)
    words = list(FALLBACK_WORDS[:6])
    cv2, _, sv2, _ = build_vocabs(words, max_syl=50)
    rnn_model = RNNModel(len(cv2), len(sv2), d=8, hidden=6, seed=SEED)
    rnn_path = tmp_path / "rnn.json"
    rnn_save(rnn_model, cv2, sv2, rnn_path)
    syl_model = SyllableTokenModel(len(sv2), d=8, hidden=6, seed=SEED)
    syl_path = tmp_path / "syl.json"
    syl_save(syl_model, sv2, syl_path)
    # Controlo: os ficheiros válidos carregam.
    load_checkpoint(ff_path, HybridModel)
    rnn_load(rnn_path)
    syl_load(syl_path)

    def pop_config(data):
        data.pop("config")

    def config_is_string(data):
        data["config"] = "não-é-um-dict"

    def pop_vocab(data):
        data["config"].pop("char_vocab", None)
        data["config"].pop("token_vocab", None)

    def vocab_is_string(data):
        if "char_vocab" in data["config"]:
            data["config"]["char_vocab"] = "abc"
        if "token_vocab" in data["config"]:
            data["config"]["token_vocab"] = "abc"

    def params_is_string(data):
        data["params"] = "não-é-uma-lista"

    def training_state_is_list(data):
        data["training_state"] = [1, 2]

    def d_is_string(data):
        data["config"]["d"] = "oito"

    def top_level_is_list(data):
        return [1, 2, 3]

    mutations = [pop_config, config_is_string, pop_vocab,
                 vocab_is_string, params_is_string,
                 training_state_is_list, d_is_string, top_level_is_list]
    loaders = [(ff_path, load_checkpoint, (HybridModel,)),
               (rnn_path, rnn_load, ()),
               (syl_path, syl_load, ())]
    for src, load, extra in loaders:
        for i, mutate in enumerate(mutations):
            bad = tmp_path / f"bad-{src.stem}-{i}.json"
            _mutated_checkpoint(src, bad, mutate)
            with pytest.raises(ValueError):
                load(bad, *extra)


def test_train_scripts_reject_malformed_checkpoint(tmp_path, capsys):
    """Revisão da main (P3): os scripts transformam o ValueError do
    load_checkpoint num ERRO limpo + saída 1, no mesmo estilo das
    outras rejeições de resume — em vez do traceback de antes.
    Cobre os três scripts de treino: treina 1 época, adultera o
    checkpoint (config removida) e tenta retomar. Corre sobre dados
    sintéticos em tmp_path."""
    # train_rnn.py
    train_rnn = _load_train_rnn_with_synthetic_csv(tmp_path)
    ckpt = tmp_path / "rnn.json"
    assert train_rnn.main(["--n-train", "1000", "--epochs", "1",
                           "--save", str(ckpt)]) == 0
    _mutated_checkpoint(ckpt, ckpt, lambda d: d.pop("config"))
    assert train_rnn.main(["--n-train", "1000", "--epochs", "1",
                           "--resume", str(ckpt)]) == 1
    err = capsys.readouterr().err
    assert "ERRO" in err and "checkpoint" in err
    # train.py (feedforward)
    train = _load_script("train.py")
    data_dir = _synthetic_processed_dir(tmp_path)
    ckpt_ff = tmp_path / "model.json"
    assert train.main(["--data", str(data_dir), "--epochs", "1",
                       "--save", str(ckpt_ff)]) == 0
    _mutated_checkpoint(ckpt_ff, ckpt_ff, lambda d: d.pop("config"))
    assert train.main(["--data", str(data_dir), "--epochs", "1",
                       "--resume", str(ckpt_ff)]) == 1
    err = capsys.readouterr().err
    assert "ERRO" in err and "checkpoint" in err
    # train_text_rnn.py
    text_rnn = _load_train_text_rnn_with_synthetic_data(tmp_path)
    ckpt_tx = tmp_path / "text.json"
    assert text_rnn.main(["--n-train", "10", "--n-val-posts", "2",
                          "--epochs", "1",
                          "--save", str(ckpt_tx)]) == 0
    _mutated_checkpoint(ckpt_tx, ckpt_tx, lambda d: d.pop("config"))
    assert text_rnn.main(["--n-train", "10", "--n-val-posts", "2",
                          "--epochs", "1",
                          "--resume", str(ckpt_tx)]) == 1
    err = capsys.readouterr().err
    assert "ERRO" in err and "checkpoint" in err
