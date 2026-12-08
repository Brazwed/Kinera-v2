# Resultados: limiar calibrado em texto gerado

## Pergunta

Quando os limiares vêm da confiança do head em continuações livres, em vez de
alvos de validação, o híbrido realmente intervém? Qual é a troca entre palavras
do léxico, repetição e término?

## Protocolo

- Mesmo split por post (seed 42), 5.000 frases de treino, vocabulário lexical
  com 512 palavras, peso do head 1,0, cinco épocas e seeds 11, 22, 33, 44 e
  55. O modelo foi retreinado porque a rodada anterior não guardou checkpoints.
- Para cada seed, gerei continuações livres de 20 prompts de calibração e
  medi a confiança top-1 do head no início de cada palavra. Três limiares
  foram definidos pelos quantis dessa distribuição: seleção-alvo dos 50%,
  25% e 10% maiores escores. Isso calibra a **frequência de intervenção** ao
  domínio gerado; não afirma uma precisão semântica nem usa rótulos da
  validação.
- Os limiares foram congelados antes de avaliar 20 prompts diferentes por
  seed. Comparei geração livre e os três níveis híbridos nos mesmos prompts,
  temperatura 0,8 e top-k 20. Total: 100 saídas por condição.
- Os limiares variam por seed. A taxa observada de seleção do head é menor que
  a cobertura-alvo, pois estados mudam após uma palavra ser inserida.

Runner: [`scripts/research_generated_threshold.py`](../scripts/research_generated_threshold.py).
Resultados por seed e amostras: [`lexical_generated_thresholds.json`](results/lexical_generated_thresholds.json).
Avaliação cega opcional de coerência: [human-evaluation-generated-thresholds-blind.md](human-evaluation-generated-thresholds-blind.md).

## Resultados

Média ± desvio-padrão amostral das cinco seeds:

| Decoder | Palavras no léxico ↑ | Repetição de palavras ↓ | Bigramas repetidos ↓ | EOS / 100 | Head escolheu palavras |
|---|---:|---:|---:|---:|---:|
| Livre | 25,9% ± 5,3 pp | 2,9% ± 1,9 pp | 0,1% ± 0,2 pp | 60 | 0 |
| Híbrido, seleção-alvo 10% | 32,5% ± 5,9 pp | 7,4% ± 3,0 pp | 0,1% ± 0,2 pp | 57 | 138 |
| Híbrido, seleção-alvo 25% | 41,4% ± 5,4 pp | 13,8% ± 4,6 pp | 0,4% ± 0,6 pp | 57 | 315 |
| Híbrido, seleção-alvo 50% | **50,2% ± 2,9 pp** | 22,9% ± 2,4 pp | 1,6% ± 1,6 pp | 52 | 576 |

Os valores agrupados de palavras válidas foram 349/1.330 na geração livre,
468/1.436 no híbrido de 10%, 639/1.522 no de 25% e 875/1.737 no de 50%.
As escolhas do head foram, em média, 9,7%, 20,6% e 33,2% das decisões entre
inserir palavra pelo head e continuar por caracteres. O head, portanto,
interveio nos três níveis e a seleção observada acompanhou aproximadamente
os alvos de cobertura.

EOS ocorreu em 60/100 saídas livres e em 57, 57 e 52 saídas híbridas de 10%,
25% e 50%. O restante atingiu o limite de 120 caracteres. O limiar mais
agressivo trouxe o maior ganho lexical, mas aumentou bastante a repetição de
palavras. No nível 10%, o ganho lexical foi menor e a repetição subiu menos.

## Interpretação

O problema anterior era mesmo o limiar fora de distribuição: ele zerava as
intervenções. Medir os escores em continuações livres e definir níveis por
quantis fez o head escolher palavras em texto gerado. Nesta rodada, o híbrido
melhorou claramente a **validade lexical** em relação à saída livre do mesmo
checkpoint.

## Avaliação humana às cegas

O usuário avaliou cinco amostras pareadas por condição, todas com o prompt
`hoje `, sem ver o método. As notas foram de 1 (sem coerência) a 5 (coerente):

| Decoder | Seeds 11, 22, 33, 44, 55 | Média / 5 |
|---|---|---:|
| Livre | 1, 1, 1, 1, 2 | 1,2 |
| Híbrido, seleção-alvo 10% | 1, 1, 1, 1, 2 | 1,2 |
| Híbrido, seleção-alvo 25% | 1, 1, 1, 1, 1 | 1,0 |

Todas as notas ficaram entre 1 e 2. O híbrido de 10% empatou com a geração
livre; o de 25% não mostrou melhora. Portanto, o aumento da validade lexical
não se converteu em coerência percebida nesta avaliação. É um resultado
exploratório de uma pessoa, cinco prompts pareados e uma escala ordinal curta.

## Limitações

- Um modelo por seed e 20 prompts por seed dão uma comparação descritiva; não
  foi calculada significância estatística.
- Quantis definem uma dose de intervenção, não uma precisão-alvo. A calibração
  não consegue saber qual seria a próxima palavra correta após o próprio
  modelo gerar um contexto; a taxa no léxico é uma proxy incompleta.
- O vocabulário do head é fechado em 512 palavras, apesar do fallback
  caractere. O ganho pode refletir palavras frequentes e não relações
  semânticas entre elas.
- A avaliação humana tem uma pessoa avaliadora, cinco prompts pareados e uma
  escala curta; as diferenças pequenas não estabelecem significância.

## Próximo passo

Não vale aumentar a taxa de intervenção sem mudar a seleção: isso elevou
repetição sem melhorar as notas humanas. O próximo experimento deve condicionar
a escolha lexical ao contexto e penalizar repetições; os limiares de 10% e 25%
servem como pontos de comparação.
