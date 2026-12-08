# Resultados: treino de cinco épocas e decodificação lexical

## Pergunta

Com mais treino e cinco seeds, um head de próxima palavra consegue melhorar a
formação de palavras? O ganho de validação se converte em geração híbrida com
vocabulário aberto, e como ele se compara à geração livre e à busca trie?

## Protocolo

- BlogSet-BR: 2.749 posts úteis. Split fixo por post, seed 42, com 200 posts
  para validação. Treino: as primeiras 5.000 frases dos posts de treino
  (75.925 palavras); validação: 1.991 frases.
- Head lexical: 512 palavras mais frequentes do treino, cobrindo 60,46% dos
  tokens de treino e 58,93% dos tokens de validação. A loss e top-1 lexicais
  são calculados apenas nos 17.190 alvos de validação cobertos por esse
  vocabulário. Baseline majoritário nessa faixa: 6,25% (`de`).
- Backbone Elman RNN, embeddings 32, hidden 64, heads de caractere/sílaba/
  fronteira, batch 64, Adam `lr=0.01`, cinco épocas. Seeds 11, 22, 33, 44, 55.
  Controle e variantes usam a mesma inicialização, ordem de lotes e tamanho de
  modelo por seed. O head lexical adiciona 33.280 parâmetros (36% sobre o
  backbone original).
- Variantes: controle com peso lexical 0; head com peso 0,5; head com peso
  1,0. O limiar híbrido é calibrado na validação para aceitar somente
  previsões top-1 com precisão de pelo menos 60%; abaixo disso, a geração
  continua por caracteres.
- Decodificadores: livre por caracteres; híbrido com head e fallback aberto;
  trie que restringe cada palavra ao silabas-pt. Cinco prompts fixos por
  checkpoint, temperatura 0,8, top-k 20, limite de 120 caracteres. São 25
  saídas por variante. As taxas lexicais contam formas completas e fragmentos
  finais; o término é registrado separadamente por EOS ou limite atingido.

Runner: [`scripts/research_lexical_head.py`](../scripts/research_lexical_head.py).
Resultados por seed e amostras: [`lexical_head_5epoch.json`](results/lexical_head_5epoch.json).

## Previsão lexical e custo em caracteres

Média ± desvio-padrão amostral entre as cinco seeds:

| Variante | CE da próxima palavra ↓ | Top-1 da palavra ↑ | CE de caractere ↓ | Top-1 de caractere ↑ |
|---|---:|---:|---:|---:|
| Controle, peso 0 | — | — | 2,044 ± 0,026 | 41,00% ± 0,77 pp |
| Peso lexical 0,5 | 4,538 ± 0,029 | 10,58% ± 0,29 pp | 2,057 ± 0,017 | 40,61% ± 0,45 pp |
| Peso lexical 1,0 | 4,499 ± 0,018 | 10,74% ± 0,41 pp | 2,098 ± 0,017 | 39,52% ± 0,44 pp |

O baseline de frequência acerta 6,25%. Os dois pesos superam esse baseline em
top-1, por cerca de 4,3–4,5 pontos percentuais. O peso 1,0 melhora um pouco
a CE lexical em relação a 0,5, mas reduz a acurácia de caracteres em 1,48 pp
frente ao controle; com 0,5, a queda é 0,39 pp. O head aprendeu um sinal
lexical, com um custo mensurável no head principal.

## Geração

| Variante | Decoder | Palavras no léxico | Repetição de palavras | EOS | Limite de 120 chars | Escolhas do head |
|---|---|---:|---:|---:|---:|---:|
| Controle | Livre | 21,93% (75/342) | 4,39% | 13/25 | 12/25 | — |
| Peso 0,5 | Livre | 21,09% (66/313) | 1,28% | 14/25 | 11/25 | — |
| Peso 1,0 | Livre | **29,43% (103/350)** | 5,43% | 13/25 | 12/25 | — |
| Peso 0,5 | Híbrido | 21,09% (66/313) | 1,28% | 14/25 | 11/25 | **0** |
| Peso 1,0 | Híbrido | **29,43% (103/350)** | 5,43% | 13/25 | 12/25 | **0** |
| Controle | Trie | 96,75% (447/462) | 7,79% | 0/25 | 25/25 | — |
| Peso 0,5 | Trie | 96,87% (433/447) | 6,71% | 0/25 | 25/25 | — |
| Peso 1,0 | Trie | 96,79% (453/468) | 7,69% | 0/25 | 25/25 | — |

O head treinado com peso 1,0 elevou a taxa lexical livre em 7,50 pp sobre o
controle. O peso 0,5 não elevou essa taxa. As saídas do modo híbrido ficaram
**idênticas caractere por caractere às saídas livres**: o limiar de 60% cobriu
entre 0,42% e 0,88% dos alvos na validação e nenhuma previsão cruzou o limiar
durante os 25 prompts de cada peso. Portanto, nesta configuração o head ainda
não interfere na geração híbrida; o ganho do peso 1,0 aparece no modelo
compartilhado que gera caracteres.

O trie garante palavras válidas quando a palavra é completada, mas terminou
0/25 saídas por EOS: todas atingiram o limite de 120 caracteres. Cerca de 3%
das formas contadas como palavras eram fragmentos incompletos no corte final.
Ele resolve validade lexical das palavras completas e deixa o problema de
término e coerência entre palavras para o modelo.

## Avaliação humana às cegas

O conjunto [human-evaluation-blind.md](human-evaluation-blind.md) contém 15
amostras com o mesmo prompt (`hoje `): controle livre, peso 1,0 com fallback
híbrido e trie. O modo híbrido usa a mesma saída que o modo livre porque o
head não fez escolhas confiantes; uma quarta cópia seria duplicada. Os IDs
estavam embaralhados e não revelavam o método. O usuário avaliou as amostras
sem ver o método, com notas de 1 a 5:

| Saída avaliada | Notas por seed 11, 22, 33, 44, 55 | Média / 5 |
|---|---|---:|
| Controle livre | 1, 1, 1, 1, 1 | 1,0 |
| Modelo com head 1,0, decoder híbrido | 1, 1, 1, 1, 3 | 1,4 |
| Trie lexical | 3, 1, 3, 1, 3 | **2,2** |

O trie recebeu as maiores notas em três dos cinco pares; nos outros dois,
empatou com as demais saídas. Todas as notas foram baixas. Isso reforça que
formas lexicais válidas ajudam a leitura, mas a seleção e a combinação das
palavras ainda não produzem uma sequência coerente. A nota média 1,4 do modelo
com head não deve ser atribuída a intervenções do head na inferência: foram
zero, e o texto híbrido ficou idêntico ao texto livre do mesmo checkpoint.
Esta avaliação é exploratória: um avaliador, cinco prompts pareados (um por
seed) e escala ordinal curta.

## Conclusão

O head lexical melhora top-1 de próxima palavra em validação e, com peso 1,0,
eleva também a taxa de palavras do léxico na geração livre. A troca é uma
pequena queda na acurácia de caracteres. O peso 0,5 mantém melhor a métrica de
caracteres, mas não aumenta a taxa lexical livre.

O híbrido com limiar calibrado ainda não converteu o head em escolhas de
palavra: os estados autorregressivos não alcançam a confiança que o modelo
mostra em contextos verdadeiros de validação. O trie mostra o limite de
validade por restrição, porém não encerra texto nem melhora coerência por si
só. As amostras seguem curtas, cheias de palavras inventadas ou sem relação
semântica. Na avaliação cega, o trie recebeu nota média um pouco maior (2,2/5),
mas continuou longe de uma sequência considerada coerente.

## Limitações e próximo ajuste

- Cinco seeds e cinco prompts por modelo permitem uma comparação descritiva,
  mas não estabelecem significância estatística.
- A validação lexical cobre 58,93% dos tokens, por causa do vocabulário de 512
  palavras. O silabas-pt é léxico de referência incompleto e sua licença
  permanece não verificada; os dados crus são locais e ignorados pelo Git.
- O limiar de precisão de 60% é conservador e produziu zero escolhas de head
  nos prompts. Próximo teste recomendado: comparar limiares mais permissivos e
  um modo de escape para `<unk>`/palavras raras, calibrando a cobertura de
  palavras selecionadas contra a precisão lexical, antes de mudar o decoder
  padrão.

## Seguimento: calibração no texto gerado

Esse teste foi realizado em cinco seeds, com 20 prompts livres para estimar a
distribuição de confiança e outros 20 prompts para avaliar limiares de
intervenção aproximados de 10%, 25% e 50%. O head passou a escolher palavras,
e a taxa do léxico subiu de 25,9% na geração livre para 32,5%, 41,4% e 50,2%.
A repetição também subiu, especialmente no limiar de 50%. Os resultados e as
limitações estão em
[`generated-threshold-results.md`](generated-threshold-results.md); a folha
cega preenchida está em
[`human-evaluation-generated-thresholds-blind.md`](human-evaluation-generated-thresholds-blind.md).
As médias humanas foram 1,2/5 para livre, 1,2/5 para o híbrido de 10% e
1,0/5 para o de 25%; o aumento lexical não melhorou a coerência percebida.
