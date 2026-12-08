# Pesquisa: palavras portuguesas mais coerentes no Kinera

**Experimentos concluídos:** a ablação do head de próxima palavra está em
[`research/lexical-head-results.md`](../research/lexical-head-results.md), com
resultados reproduzíveis, seeds, métricas e artefatos JSON.
O seguimento com cinco épocas e três decodificadores está em
[`research/lexical-head-inference-results.md`](../research/lexical-head-inference-results.md),
incluindo a avaliação humana cega de 15 amostras.
O teste seguinte calibra níveis de intervenção em continuações livres e mede
o híbrido em prompts separados, em
[`research/generated-threshold-results.md`](../research/generated-threshold-results.md).

## Objetivo

Reduzir palavras sem forma lexical reconhecível sem transformar o Kinera num
corretor que só aceita palavras de dicionário. Aqui há três resultados
diferentes que convém medir separadamente:

1. **Forma ortográfica:** sequências de letras que parecem possíveis em
   português.
2. **Validade lexical:** palavras que aparecem no léxico de referência.
3. **Uso contextual:** palavras reais escolhidas em contextos plausíveis.

Um modelo pode melhorar no primeiro critério e continuar a inventar palavras;
um filtro lexical pode melhorar no segundo à custa de palavras novas; nenhum
deles, por si só, garante o terceiro.

## O que o repositório já faz

- `data.py` converte cada palavra do silabas-pt em alvos de próximo caractere,
  próxima sílaba e fronteira. O dataset lexical isolado ensina grafia, mas não
  ensina quais palavras tendem a ocorrer juntas numa frase.
- `text_data.py` e `scripts/train_text_rnn.py` já oferecem treino em frases do
  BlogSet-BR, com espaços e pontuação. Esse é o caminho adequado para aprender
  sequências de palavras. A fonte e o dicionário bruto não estão no checkout;
  o próprio manifesto marca a redistribuição do silabas-pt como restrita até a
  licença ser verificada.
- `RNNModel` é uma RNN Elman pequena. O head principal prevê caracteres; os
  heads auxiliares predizem sílabas e fronteiras. Não há um objetivo que peça
  ao modelo para prever a identidade da próxima palavra.
- A geração RNN em `generate_rnn` amostra caractere por caractere. Temperatura
  e top-k controlam a distribuição, mas não impõem validade de palavras.

## Leitura da pesquisa

Não existe um tokenizador universalmente melhor. Um estudo ACL de 2026 compara
segmentação por palavra com SentencePiece em quatro línguas e encontra
resultados competitivos para palavra quando a cobertura de fora de vocabulário
é tratada explicitamente; SentencePiece continua mais eficiente em quantidade
de tokens. Um trabalho anterior em 50 línguas mostra ganhos ao combinar
predição em nível de palavra com informação de caracteres, especialmente para
palavras raras. Para o Kinera, a conclusão útil é comparar representações
hierárquicas, em vez de trocar cegamente caracteres por palavras.

Links:

- Shimizu et al., 2026, [Revisiting the Effectiveness of Word-level
  Tokenization in Language Model Pretraining](https://aclanthology.org/2026.mrl-1.44/).
- Gerz et al., 2018, [Language Modeling for Morphologically Rich Languages:
  Character-Aware Modeling for Word-Level Prediction](https://aclanthology.org/Q18-1032/).
- Chen et al., 2022, [Relation-Constrained Decoding for Text
  Generation](https://papers.nips.cc/paper_files/paper/2022/hash/ab63a1a325670278ba9b87fbc3e95e33-Abstract-Conference.html), que discute restrições lexicais na
  geração e seus limites para manter relações gramaticais e semânticas.
- Xue et al., 2022, [ByT5: Towards a Token-Free Future with Pre-trained
  Byte-to-Byte Models](https://aclanthology.org/2022.tacl-1.17/), como referência
  de que geração em caracteres/bytes continua viável, mas com sequências mais
  longas e custo computacional maior.

## Recomendações para este projeto

### 1. Estabelecer uma medida lexical antes de trocar arquitetura

Fixar um conjunto de validação textual e prompts. Além da loss de caracteres,
medir:

- taxa de palavras geradas que existem no léxico de referência;
- cobertura por frequência: palavras comuns e raras separadas;
- taxa de `<unk>`/caracteres inválidos e proporção de repetições longas;
- amostras legíveis com a mesma seed, prompt, temperatura e limite de tokens.

Relatar também a métrica sem filtro e com filtro. Caso contrário, um decoder
restrito pode parecer que ensinou o modelo, quando só removeu as saídas
inválidas.

### 2. Usar o treino em frases como baseline lexical

Treinar o modelo de texto em frases naturais e comparar com o baseline de
palavras isoladas. A supervisão atual marca as fronteiras de cada sílaba
conhecida nas frases. Preservar split por post para evitar que frases do mesmo
post vazem entre treino e validação. A qualidade e a licença da fonte de texto
precisam ser conferidas; sem os dados locais, ainda não dá para avaliar o
checkpoint nem afirmar que o problema é apenas arquitetura.

### 3. Acrescentar sinal de palavra sem abandonar caracteres

Experimento recomendado para a arquitetura atual: adicionar um head auxiliar
de próxima palavra para o vocabulário frequente do treino, mantendo o head de
caracteres como saída principal e caminho para palavras fora do vocabulário.
Na entrada de uma palavra, o head lexical dá um sinal direto de identidade e
frequência; o head de caracteres conserva a capacidade de grafar formas raras
e novas. O alvo lexical deve ter `<unk>` e ser definido exclusivamente pelo
treino. Comparar pesos do head lexical em ablação, para não deixar a loss
auxiliar dominar a geração.

Uma segunda linha, se o objetivo principal for reduzir comprimento da
sequência, é comparar um vocabulário subword pequeno (BPE/Unigram treinado
somente no texto de treino) com o baseline de caracteres. Deve-se normalizar a
comparação por caractere ou por palavra, pois loss por token não é comparável
entre tokenizadores.

### 4. Tratar restrição por léxico como modo de geração, não como aprendizagem

Um trie de palavras portuguesas pode mascarar os próximos caracteres
impossíveis enquanto o modelo está dentro de uma palavra. Isso dá um modo
“palavras conhecidas” útil para demonstração. Manter também geração aberta,
porque o trie exclui flexões ausentes, nomes próprios e neologismos; além
disso, validade de cada palavra não assegura frase gramatical ou coerente.
Como a licença do silabas-pt ainda está não verificada, usar o arquivo bruto
apenas localmente até confirmar os termos ou obter um léxico redistribuível.

## Sequência de experimentos

| Etapa | Variante | O que responde |
| --- | --- | --- |
| A | RNN atual, texto natural, sem filtro | Qual é a taxa lexical de referência? |
| B | A + head de palavra frequente | Sinal lexical explícito reduz invenções? |
| C | B com ablação de pesos do head lexical | Qual intensidade ajuda sem colapsar a diversidade? |
| D | Decodificação trie opcional | Quanto vem da restrição de saída, separado do treino? |
| E | Subword pequeno vs. caractere | O ganho compensa a mudança de representação? |

Manter fixos corpus, split, seed, prompts e parâmetros de amostragem; avaliar
no mínimo loss/caracteres, taxa de palavras existentes, cobertura de raras e
amostras humanas. Não avançar para uma conclusão a partir de uma única seed.

## Recomendação resumida

Para o objetivo descrito, a ordem de maior valor é: (1) verificar os dados e
treinar em frases naturais, (2) adicionar um objetivo lexical de próxima palavra
mantendo a geração em caracteres e (3) oferecer trie como modo opcional. Trocar
apenas a temperatura ou aumentar o contexto não ensina a identidade de palavras
que não receberam sinal lexical direto.
