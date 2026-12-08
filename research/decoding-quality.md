# Pesquisa: decodificação e estado de sílaba

## Pergunta

Separar três fatores que afetam as palavras geradas: o decodificador atual, a sílaba fornecida no começo do prompt e a restrição das saídas ao léxico. Medir também término por EOS e truncamento e repetir treino em várias seeds.

## Método

- Dataset silabas-pt: 149.340 palavras aceitas pelo leitor do projeto.
- Split fixo, seed 42: 20.000 palavras de treino e 2.000 de validação.
- Contextos 4 e 8; embedding 32, hidden 64, seis épocas, batch 64, Adam `lr=0.01`.
- Três seeds de treino (17, 29, 41) por contexto; mesma validação e mesmos hiperparâmetros.
- Para cada modelo treinado, foram completadas 500 palavras de validação a partir dos dois primeiros caracteres, com limite de 24 caracteres. Como os itens são as primeiras 500 palavras da validação, eles contêm apenas 135 prefixos distintos; os 500 casos não são 500 prompts independentes.
- Quatro decodificadores, com os mesmos pesos: (1) gerador existente; (2) fronteira alinhada ao caractere que ela rotula, estado inicial `<pad>`; (3) fronteira alinhada e estado inicial silábico conhecido pela anotação da palavra alvo (oráculo); (4) MAP restrito a palavras do léxico, pontuando a continuação e o EOS com as sílabas anotadas pelo dicionário.
- As taxas `média ± DP` abaixo são médias e desvio-padrão entre as três seeds de treino, não intervalos de confiança.

Script: [`scripts/research_decoding_quality.py`](../scripts/research_decoding_quality.py). Resultados agregados por seed: [`results/decoding_quality.json`](results/decoding_quality.json).

## Previsão do próximo caractere

| Contexto | Acurácia média na validação | DP entre seeds | Valores por seed |
|---:|---:|---:|---|
| 4 | 38,27% | 0,60 pp | 37,67%; 38,86%; 38,28% |
| 8 | 37,93% | 0,71 pp | 37,47%; 37,58%; 38,75% |

Contexto 8 não melhorou a acurácia média; a diferença entre contextos é menor que a variação observada entre seeds.

## Geração livre

Cada célula traz taxa de saída no léxico, taxa de EOS e taxa de truncamento. Cada taxa foi calculada em 500 completações por seed.

| Contexto | Variante | No léxico | EOS | Truncada |
|---:|---|---:|---:|---:|
| 4 | Atual: `<pad>` + fronteira atual | 1,67% ± 2,72 pp | 9,53% ± 14,63 pp | 90,47% ± 14,63 pp |
| 4 | Fronteira alinhada + `<pad>` | 1,07% ± 1,68 pp | 4,67% ± 6,40 pp | 95,33% ± 6,40 pp |
| 4 | Fronteira alinhada + sílaba oráculo | 3,47% ± 3,42 pp | 41,47% ± 5,19 pp | 58,53% ± 5,19 pp |
| 8 | Atual: `<pad>` + fronteira atual | 0,07% ± 0,12 pp | 83,40% ± 10,22 pp | 16,60% ± 10,22 pp |
| 8 | Fronteira alinhada + `<pad>` | 0,00% | 85,20% ± 15,76 pp | 14,80% ± 15,76 pp |
| 8 | Fronteira alinhada + sílaba oráculo | 0,00% | 75,40% ± 7,99 pp | 24,60% ± 7,99 pp |

Nenhuma variante livre reproduziu exatamente a palavra alvo. Corrigir o alinhamento da fronteira, por si só, não melhorou os resultados de forma consistente. O estado inicial oráculo ajudou EOS e taxa lexical no contexto 4, mas não no contexto 8. Como esse estado usa a divisão silábica da própria palavra alvo, ele é um limite superior para o valor potencial do estado inicial, não uma solução diretamente disponível na inferência.

O EOS revela um problema claro de geração para contexto 4: nove em cada dez saídas atingiram o limite de 24 caracteres. Em contexto 8, o EOS é muito mais frequente, mas quase nenhuma saída é uma palavra do léxico. Parar em EOS, portanto, não basta para gerar uma palavra plausível.

## Decodificação restrita ao léxico

O MAP lexical produziu uma palavra do dicionário em 100% dos casos por construção. O acerto da palavra alvo foi apenas **0,40% ± 0,20 pp** com contexto 4 e **0,20% ± 0,20 pp** com contexto 8. A continuação média escolhida tinha 2,74 caracteres (contexto 4) ou 3,27 (contexto 8).

Assim, a restrição lexical elimina palavras inventadas e truncamentos, mas o score do modelo favorece opções curtas entre muitas palavras com o mesmo prefixo. O léxico contém tipos sem frequências de uso, então não medimos se essas opções são comuns. A taxa lexical de 100% não deve ser lida como qualidade contextual.

## Conclusão

1. O tamanho de contexto 8 não trouxe ganho médio de acurácia sobre 4 no treino ampliado.
2. O contexto 4 tem problema severo de truncamento/autorrepetição; o contexto 8 encerra mais, mas ainda quase nunca produz palavras lexicais.
3. O estado silábico inicial influencia a trajetória. A condição oráculo melhora alguns indicadores no contexto 4, mas não se generaliza ao contexto 8 e não é utilizável diretamente sem informação silábica externa.
4. Alinhar a fronteira ao próximo caractere foi semanticamente correto — o alvo é 1 quando o caractere previsto inicia uma sílaba —, mas não resolveu a qualidade.
5. A busca restrita dá formas de dicionário, porém escolhe o alvo correto em menos de meio por cento dos casos.

O problema remanescente não parece ser falta de caracteres de contexto. As métricas apontam para decodificação e condicionamento silábico, além de ambiguidade lexical: prefixos curtos deixam muitas conclusões possíveis. A avaliação segue descritiva: três seeds e 135 prefixos efetivamente distintos não bastam para afirmar significância estatística.

## Limitações

- Os 500 exemplos reutilizam prefixos: são 135 inícios distintos de dois caracteres. Os erros por exemplo são, portanto, correlacionados.
- O split de validação e as palavras de treino são fixos em todas as seeds; só a inicialização e a ordem de treino variam.
- O MAP lexical conhece a silabificação do dicionário para pontuar candidatos e sempre termina em EOS. É um decodificador experimental, não uma comparação de custo/latência em produção.
- A condição oráculo usa a silabificação do alvo de validação e serve somente para medir sensibilidade ao estado inicial.
- O teste continua sendo de palavra isolada; não avalia plausibilidade em frases.
