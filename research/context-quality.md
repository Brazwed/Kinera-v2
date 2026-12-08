# Pesquisa: qualidade de palavras geradas e janela de contexto

## Pergunta

Uma janela maior que os 4 caracteres melhora a qualidade das palavras geradas pelo modelo feedforward atual?

## Método

- Dataset `silabas-pt`, importado pelo script do repositório e conferido contra o SHA256 do [manifesto de fontes](../data/manifests/sources.json). O importador reteve 149.340 palavras válidas. A licença está desconhecida e a redistribuição restrita; o corpus e exemplos de palavras não são incluídos neste relatório ou nos resultados publicados.
- Split aleatório fixo (`seed=42`): validação com 1.000 palavras e treino com 5.000 ou 10.000 palavras. O vocabulário é construído somente com o treino.
- Contextos comparados: 4, 8 e 12 caracteres. Mesmo modelo (embedding 32, hidden 64, heads char/sílaba/fronteira), inicialização (seed 17), oito épocas, batch 64, Adam `lr=0.01`.
- Métricas de previsão: cross-entropy e acurácia do próximo caractere na validação.
- Métricas de geração: conclusão greedy dos dois primeiros caracteres de 500 palavras de validação; taxa de saída presente no léxico e taxa de palavra alvo reproduzida exatamente. A taxa lexical indica apenas que a forma está no dicionário; não mede se é adequada ao alvo ou a uma frase.

Script reproduzível: [`scripts/research_context_quality.py`](../scripts/research_context_quality.py). Resultados agregados: [`results/context_sweep.json`](results/context_sweep.json) (5k) e [`results/context_sweep_10k.json`](results/context_sweep_10k.json) (10k).

## Resultados

| Palavras de treino | Contexto | Parâmetros | CE char (val) | Acurácia char | Saída no léxico | Alvo exato |
|---:|---:|---:|---:|---:|---:|---:|
| 5.000 | 4 | 92.043 | 2,0822 | 36,16% | 9,6% | 0% |
| 5.000 | 8 | 100.235 | 2,0761 | 36,03% | 3,6% | 0% |
| 5.000 | 12 | 108.427 | 2,0719 | 36,34% | 0,8% | 0% |
| 10.000 | 4 | 92.043 | 2,0201 | 37,63% | 1,4% | 0% |
| 10.000 | 8 | 100.235 | 1,9977 | 37,87% | 0,4% | 0% |
| 10.000 | 12 | 108.427 | 1,9985 | 37,98% | 0,0% | 0% |

Os 500 casos de cada rodada vieram dos primeiros 500 itens da validação e reutilizam 135 prefixos diferentes de dois caracteres. As métricas por caso, portanto, não representam 500 prompts independentes. A diversidade de saídas foi omitida porque fica confundida pela repetição dos prompts.

## Leitura

Contexto maior reduz um pouco a cross-entropy, mas não cria ganho estável na acurácia e piora a taxa de formas lexicais geradas neste teste. Com 10k palavras, contexto 8 tem a menor cross-entropy (1,9977); contexto 12 ganha só 0,35 ponto percentual de acurácia sobre contexto 4, mas nenhuma das 500 completações caiu no léxico. A acurácia melhor, portanto, não está virando palavras plausíveis.

Os resultados de geração também variam bastante com o tamanho do treino: a taxa lexical do contexto 4 cai de 9,6% para 1,4% ao passar de 5k para 10k, apesar da acurácia subir. Isso aponta para instabilidade/autorrepetição durante a decodificação, além da limitação de contexto. Todas as taxas exatas foram zero.

## Conclusão e próximos passos

Não há evidência nesta varredura para aumentar o padrão de contexto acima de 4. Se a prioridade for a loss de caractere, 8 ou 12 oferecem uma redução pequena; se a prioridade for palavra plausível, não resolvem o problema e podem piorar a saída.

Essa investigação foi continuada nas análises de [decodificação e estado silábico](decoding-quality.md) e [estimativa lexical da sílaba e normalização do score](decoder-followup.md). A primeira varredura, registrada nesta página, usa uma seed e deve ser tratada como exploratória.

## Limitações

- Uma seed de treino por configuração; diferenças pequenas podem ser ruído.
- O modelo manteve hidden=64, então contextos maiores também adicionam parâmetros (até 18% a mais).
- O teste é de palavra isolada, não plausibilidade de texto corrido.
- A taxa lexical não atribui plausibilidade contextual e penaliza saídas truncadas/derivadas que não constem literalmente no léxico.
- A geração usa a função existente do projeto; prefixos fornecem caracteres, mas começam com estado de sílaba `<pad>`, uma diferença em relação ao estado interno que o treino observa.

Pesquisa seguinte, com mais dados e seeds, medição de EOS/truncamento e variantes de decodificação: [`decoding-quality.md`](decoding-quality.md).
