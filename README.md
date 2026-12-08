# Kinera v2

Recomeço do zero do Kinera: um modelo pequeno de aprendizado, para ver como é uma criação e como funciona uma IA.

Não é para competir com IAs grandes do mercado. É para aprender e ter uma prova de que funciona.

## Objetivo

Aprender e ter um modelo pequeno, silábico, só em português.

## Modelo

- Token principal: letra. A sílaba ajuda, não é o token principal.
- Sílaba como token fica como experimento depois, se o primeiro funcionar.
- Começar do zero mesmo. Nada do código do legado.

## Prova de que funciona

Treinar e ver o modelo sair de "não faz nada" para "aprende alguma coisa": loss caindo e texto gerado deixando de ser aleatório, parecendo português.

## O que fica do legado

Só ideia e resultado, não código: a ideia da sílaba como nível maior, os 3 heads (char / syllable / boundary) e o resultado das variantes C e D como alvo (139 mil parâmetros, loss em torno de 2,35 a 2,39). O resto fica no Legado, no repositório antigo e no Notion.

## O que não volta

Métricas, backend, telemetria e infra antes de um teste de verdade do modelo. O projeto anterior afundou fazendo milhares de coisas sem nunca testar o modelo de verdade.

## Base e Stack

- Linguagem inicial: Python.
- NumPy: sim, para a conta pesada. A conta fica isolada em `src/kinera/nn.py`, para dar para trocar depois sem prender o modelo à biblioteca.
- Rust / C: só depois, na hora que precisar, arquivo a arquivo. Nada fixo antes disso.

## Dataset

O mesmo do anterior: **silabas-pt** (repo `polvoazul/silabas-pt`, fonte Portal da Língua Portuguesa), 181.560 palavras com sílaba.

O arquivo cru **não** está neste repo: licença desconhecida, redistribuição restrita. Ver `data/manifests/sources.json` e `scripts/import_silabas_pt.py`.

## Como treinar

```bash
pip install -r requirements.txt
python scripts/build_dataset.py
python scripts/train.py --save checkpoints/model.json
```

O vocabulário é construído somente com as palavras de treino. Caracteres e
sílabas da validação que não aparecem nesse vocabulário são mapeados para
`<unk>`; as contagens e taxas ficam em `data/processed/meta.json`.

## Estrutura

```
src/kinera/
  nn.py         # Linear, softmax, loss — a conta isolada aqui
  model.py      # modelo char + sílaba ajudando, 3 heads
  data.py       # texto em PT, vocab de letra e sílaba
  train.py      # treino
  checkpoint.py # salva e carrega em JSON
  generate.py   # gera texto
scripts/
  train.py            # --save / --resume
  build_dataset.py    # gera treino/validação
  import_silabas_pt.py
tests/                # só o essencial: gradiente, micro-overfit, checkpoint
data/
  manifests/sources.json
  raw/        # ignorado, syls.csv
  processed/  # ignorado, exemplos gerados
```
