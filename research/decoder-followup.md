# Pesquisa: estimativa de sílaba e score lexical

## Pergunta

O estado silábico inicial pode ser estimado pelo prefixo e pelo léxico? E normalizar o score lexical pelo comprimento evita saídas curtas sem perder acerto?

## Método

- Mesmos 20.000 itens de treino, validação fixa de 2.000 palavras, contexto 4 e seis épocas do estudo anterior.
- Três seeds de treino: 17, 29 e 41. Um checkpoint recém-treinado por seed, avaliado com as mesmas variantes de decodificação.
- 500 palavras de validação com **500 prefixos distintos de três caracteres**. Palavras com caracteres ausentes do vocabulário do treino foram excluídas da seleção.
- Sílaba inicial estimada por votação entre as silabificações do léxico que começam com o prefixo. O oráculo usa a silabificação do alvo de validação e serve como limite superior.
- Na busca lexical, comparei score bruto (soma de log-probabilidades dos caracteres e EOS) com comprimento normalizado por `n^0,5` e `n^1`, onde `n` é o tamanho da continuação incluindo EOS. Cada método foi avaliado nos mesmos candidatos.
- Os resultados abaixo são média e desvio-padrão entre três seeds, sem teste de significância.

Script: [`scripts/research_decoder_followup.py`](../scripts/research_decoder_followup.py). Resultados agregados por seed: [`results/decoder_followup.json`](results/decoder_followup.json).

## Estado silábico inicial

| Decodificador (contexto 4) | No léxico | EOS | Truncada | Alvo exato |
|---|---:|---:|---:|---:|
| Atual, estado `<pad>` | 1,07% ± 0,61 pp | 6,27% ± 7,22 pp | 93,73% ± 7,22 pp | 0,27% ± 0,12 pp |
| Fronteira alinhada, estado `<pad>` | 0,73% ± 0,42 pp | 3,73% ± 3,23 pp | 96,27% ± 3,23 pp | 0,27% ± 0,12 pp |
| Fronteira alinhada, sílaba do alvo (oráculo) | 3,20% ± 0,60 pp | 58,47% ± 1,55 pp | 41,53% ± 1,55 pp | 0,20% ± 0,20 pp |
| Fronteira alinhada, votação do léxico | 2,80% ± 0,40 pp | 59,13% ± 2,86 pp | 40,87% ± 2,86 pp | 0,20% ± 0,20 pp |

As palavras do léxico que compartilhavam cada prefixo tinham, em média, 180 silabificações candidatas; o estado escolhido pela votação coincidiu com 84,9% das candidatas em média. A estimativa prática quase igualou o oráculo em EOS e truncamento, mas ainda gerou poucas palavras válidas e quase nunca acertou o alvo. O estado silábico ajuda o modelo a parar, mas não corrige a trajetória de caracteres.

## Score do decodificador lexical

Todas as opções abaixo retornam uma palavra do léxico por construção. O resultado mede se escolheram a palavra alvo entre as candidatas com o mesmo prefixo.

| Seleção lexical | Alvo exato | Comprimento médio da continuação |
|---|---:|---:|
| Score bruto (MAP) | **5,07% ± 0,61 pp** | 2,11 caracteres |
| Score / `n^0,5` | 4,40% ± 1,06 pp | 2,92 caracteres |
| Score / `n^1` | 4,27% ± 0,81 pp | 4,61 caracteres |

A normalização tornou as completações mais longas, mas reduziu o acerto do alvo. O score bruto continua favorecendo palavras curtas, porém essa preferência melhora a seleção neste conjunto. Portanto, não vou adotar normalização por comprimento como correção.

O prefixo de três caracteres melhora a seleção em comparação com o prefixo de dois caracteres do relatório anterior; os percentuais entre os dois relatórios não são diretamente comparáveis.

## Conclusão

- A votação silábica do léxico é uma estimativa prática razoável do estado inicial e reproduz a taxa de EOS do oráculo, mas não resolve a repetição ou a plausibilidade das letras geradas.
- Restringir a decodificação ao léxico com prefixos de três caracteres produz palavras válidas e acerta a palavra alvo em cerca de 5% dos casos.
- A normalização simples por comprimento alonga a saída e piora o acerto. A melhor opção testada para seleção lexical é o score bruto.
- O gerador livre ainda falha principalmente por repetição/truncamento. O avanço de acerto vem da restrição ao léxico e do prefixo maior, não de mais contexto nem do estado silábico por si só.

## Limitações

- Três seeds são evidência exploratória; os resultados não demonstram significância estatística.
- A busca lexical examina em média 180 palavras candidatas por prefixo e usa a silabificação do dicionário em cada hipótese. Esse custo e essa informação extra não existem no gerador livre.
- O léxico contém tipos de palavra, sem frequências de uso. Score bruto pode preferir formas curtas por sua probabilidade, mas não mede qual palavra é mais provável numa frase.
- O teste continua sendo de palavra isolada, não de prosa ou adequação semântica.
