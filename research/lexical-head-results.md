# Resultados: sinal explícito de próxima palavra

## Pergunta

Um head auxiliar que prevê a próxima palavra ajuda o Kinera a gerar mais
palavras portuguesas reconhecíveis, mantendo a geração principal por
caracteres?

## Protocolo

- BlogSet-BR: 2.749 posts úteis após a limpeza. Split por post, seed 42, com
  200 posts fixos para validação; as frases de treino e validação não se
  misturam entre posts. SHA-256 do CSV local: `e58a75d77cf89da3a1ff6a9b475d2917b3f4cde89631c17e4e63136bbe56d779`.
- Treino: primeiras 5.000 frases de treino (75.925 palavras); validação:
  1.991 frases. O head classifica as 512 palavras mais frequentes do treino,
  que cobrem 60,46% dos tokens de treino e 58,93% dos tokens de validação.
  Palavras fora dessas classes não entram na loss lexical.
- Backbones Elman RNN, embeddings de 32, hidden de 64, heads existentes de
  caractere/sílaba/fronteira, batch 64, Adam `lr=0.01`, duas épocas. Seeds
  11, 22 e 33. Dentro de cada seed, a inicialização do backbone e a ordem dos
  lotes são iguais para controle e variante lexical.
- Controle: peso da loss de palavra 0. Auxiliar leve: peso 0,1. Auxiliar
  forte: peso 1,0. Controle e variantes mantêm o mesmo head adicional
  inicializado; no controle ele não recebe gradiente lexical. Assim, o número
  de parâmetros é igual dentro de cada par. O head acrescenta 33.280
  parâmetros (cerca de 36% sobre o backbone original de 93.293 parâmetros).
- Métricas: loss/acurácia de caractere; loss/top-1 lexical nos 17.190 tokens
  de validação cujo alvo está entre as 512 classes; percentagem de palavras
  geradas que aparecem no silabas-pt. Para geração, foram usados cinco prompts
  fixos, temperatura 0,8, top-k 20 e limite de 120 caracteres. Lexical rate é
  agregada sobre as palavras efetivamente emitidas.

Runner: [`scripts/research_lexical_head.py`](../scripts/research_lexical_head.py).
Resultados detalhados e amostras: [`lexical_head.json`](results/lexical_head.json),
[`lexical_head_weight_1.json`](results/lexical_head_weight_1.json). O piloto
de uma época está em [`lexical_head_pilot.json`](results/lexical_head_pilot.json).

## Próxima palavra na validação

| Sinal lexical | CE de palavra (↓) | Top-1 de palavra (↑) | CE de caractere (↓) | Top-1 de caractere (↑) |
|---|---:|---:|---:|---:|
| Controle (sem loss lexical) | 6,297 ± 0,052 | não treinado | 2,209 ± 0,056 | 36,50% ± 1,53 pp |
| Peso 0,1 | 4,950 ± 0,066 | 6,10% ± 0,92 pp | 2,206 ± 0,047 | 36,44% ± 1,42 pp |
| Peso 1,0 | 4,710 ± 0,028 | 8,84% ± 0,62 pp | 2,247 ± 0,006 | 35,61% ± 0,29 pp |

Média ± desvio-padrão amostral entre três seeds. No conjunto de validação
lexical, prever sempre a palavra mais comum (`de`) acerta 6,25%; o baseline
unigram tem cross-entropy 4,986. O peso 0,1 reduz bem a loss em relação a um
head não treinado, mas não supera o baseline majoritário em top-1. O peso 1,0
supera o majoritário em 2,59 pontos percentuais e melhora a CE unigram em
0,276 nats, com uma queda média de 0,89 pp na acurácia de caractere e aumento
de 0,038 na CE de caractere em relação ao controle.

## Palavras nas amostras livres

| Variante | Palavras no léxico | Total de palavras emitidas | Taxa lexical |
|---|---:|---:|---:|
| Controle | 38 | 205 | 18,54% |
| Head, peso 0,1 | 20 | 98 | 20,41% |
| Head, peso 1,0 | 87 | 286 | 30,42% |

Resultados por seed:

| Seed | Controle | Peso 0,1 | Peso 1,0 |
|---:|---:|---:|---:|
| 11 | 20,27% (15/74) | 19,23% (5/26) | 17,65% (15/85) |
| 22 | 22,86% (16/70) | 19,44% (7/36) | 33,00% (33/100) |
| 33 | 11,48% (7/61) | 22,22% (8/36) | 38,61% (39/101) |

O peso 0,1 não dá sinal consistente na geração livre: duas seeds caíram e uma
subiu. O peso 1,0 elevou a taxa lexical agregada em 11,88 pp; duas seeds
melhoraram bastante e uma caiu. As amostras fortes ainda contêm muitas formas
inventadas, repetições e frases sem sentido. Portanto, a taxa lexical melhorou,
mas não significa que o texto já esteja coerente.

## Conclusão

O head auxiliar funciona como sinal de reconhecimento: com peso 1,0, a
classificação da próxima palavra supera o baseline de frequência e a proporção
de palavras do léxico aumenta nas amostras livres. A loss de peso 0,1 é fraca
demais para alterar o comportamento de forma confiável. O custo do sinal mais
forte é uma pequena perda na previsão de caracteres.

Isso é evidência exploratória, não uma decisão de arquitetura: são três seeds,
duas épocas, 5.000 frases e um vocabulário lexical fechado nas 512 palavras
mais frequentes. A taxa lexical depende do silabas-pt e não mede adequação ao
contexto; as próprias saídas mostram que palavras válidas ainda aparecem em
sequências incoerentes. A licença do silabas-pt continua marcada como não
verificada; os dados brutos foram mantidos apenas localmente e não foram
incluídos nos artefatos.

## Continuação

O experimento de cinco épocas, cinco seeds, pesos 0,5/1,0, geração híbrida,
trie e avaliação humana está concluído. Veja
[`lexical-head-inference-results.md`](lexical-head-inference-results.md).
O head melhorou a previsão lexical, mas o decoder híbrido calibrado não
selecionou palavras em geração; o próximo avanço precisa calibrar essa
distribuição autorregressiva ou acrescentar uma classe de escape para palavras
raras/fora do vocabulário.
