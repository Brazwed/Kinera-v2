# Piloto Q&A Canarim — pesquisa

**Status:** pesquisa, só leitura. Não mergear como código de produção.
**Data:** 08/12/2026. **Base:** main pós-PR #11 (`c7418fb`).

## Pergunta

Treinar a RNN em formato pergunta-resposta ajuda o modelo a gerar
palavras reais, em vez de inventar palavras?

## Método

- Fonte: `dominguesm/Canarim-Instruct-PTBR-Dataset` (HuggingFace),
  primeiros 5.000 pares. Dataset completo tem 316 mil linhas e não
  foi baixado. Dados crus não vão para o Git (gitignored).
- Formato: cada exemplo é UMA sequência,
  `"pergunta: <instruction> <input> resposta: <output>"`,
  truncada a 300 caracteres. Pergunta e resposta ficam juntas, com o
  estado da RNN carregado da pergunta para a resposta.
- Split por post/exemplo, seed 42: treino 4.799, validação 200.
- Modelo: RNN Elman, hidden 64, d 32, 92.323 parâmetros, 2 épocas,
  ~8 min (479 s). Mesmo treino de texto corrido, só muda a fonte
  (`--source canarim-qa`).

## Resultados

| Métrica | Antes | Época 2 (val) |
|---|---:|---:|
| char loss | 4,203 | **1,871** |
| char acc | 1,4% | **47,3%** |

- Vocab: 64 chars, 802 sílabas; 0 desconhecidos na validação.
- Geração **não melhorou**: taxa lexical das respostas geradas
  **20,6%**, contra **80%** nas respostas reais e ~18,5% na
  geração livre do BlogSet.
- O modelo ignora a pergunta e inventa palavras do mesmo jeito.
  Exemplo gerado: "regarnoraçãadas solha nos éstis
  asemassalanditanas codedes am anes um ounão méte".

## Conclusão

Formato pergunta-resposta sozinho **não é a alavanca**. Falta sinal
de palavra; o próximo passo com mais potencial é o head lexical
(PR #10), não mais formato.

## Limites

- Amostra pequena (5.000 de 316 mil), 2 épocas, 1 seed.
- Taxa lexical medida nas respostas geradas vs. reais; avaliação
  de geração é qualitativa, sem avaliador humano cego.
- O dataset é traduzido do Alpaca e outros, com possíveis erros
  de tradução; não é prosa natural.

## Arquivos

- `src/kinera/text_data.py`: `load_canarim_qa()`
- `scripts/train_text_rnn.py`: `--source canarim-qa`
- `tests/test_smoke.py`: `test_canarim_qa_loader_keeps_question_and_answer_together`
- Log do treino (local, não commitado):
  `logs/kinera-text-rnn-canarim-qa-pilot.log`
