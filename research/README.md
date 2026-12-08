# GRU vs. RNN Elman no Kinera

## Pergunta

Com um orçamento de parâmetros semelhante, a GRU melhora a previsão do
próximo caractere em texto corrido do BlogSet-BR em relação à RNN Elman
usada pelo Kinera?

## Como a GRU difere

Uma Elman atualiza seu estado oculto em todo caractere. A GRU acrescenta
duas portas aprendidas: a porta de atualização escolhe quanto do estado
anterior preservar, e a porta de reset controla quanto do histórico usar
para criar o novo estado. Isso pode ajudar a carregar informação por
sequências longas. É uma hipótese, não uma garantia de melhora.

## Protocolo

Os resultados de 1, 2 e 5 épocas abaixo são a exploração inicial. A
comparação final, com busca de hiperparâmetros e teste independente, está
na seção “Conclusão final”.

- Fonte: [amostra BlogSet-BR no Hugging Face](https://huggingface.co/datasets/tallesl/blogsetbr), arquivo `blogsetbr-exemplos.csv`.
- Foram carregados 2.749 posts com texto útil após a limpeza existente no Kinera. O split fixo por postagem usa seed 42 e reserva 200 posts para validação; as frases de um post não atravessam o split.
- O vocabulário foi criado apenas das 5.000 primeiras frases de treino: 74 caracteres e 802 sílabas. A validação resultou em 1.991 frases. O treino contém 444.547 caracteres e a validação, 166.751.
- Os dois modelos usam a mesma entrada por caractere, embeddings, sílabas auxiliares, três heads e loss `char + 0,7 × sílaba + 0,3 × fronteira`.
- Batch 64, Adam, taxa de aprendizado 0,01; seeds 11, 22 e 33 controlam inicialização e ordem dos lotes. Dentro de cada seed, os dois modelos recebem a mesma ordem de lotes.
- Elman: hidden 64, 93.293 parâmetros. GRU: hidden 52, 92.765 parâmetros (0,57% a menos). A largura GRU foi escolhida para minimizar a diferença total de parâmetros.
- As rodadas iniciais de 1 e 2 épocas usaram o avaliador anterior, que fazia média simples entre minibatches. A continuação de 5 épocas usa métricas globais ponderadas pelo número de posições de caractere válidas.

## Resultados

Média ± desvio-padrão amostral entre as três seeds:

| Épocas | Modelo | Loss de caractere (↓) | Acurácia (↑) |
|---:|---|---:|---:|
| 1 | Elman | 2,393 ± 0,043 | 31,85% ± 0,46 p.p. |
| 1 | GRU | 2,516 ± 0,070 | 29,28% ± 1,55 p.p. |
| 2 | Elman | 2,212 ± 0,056 | 36,47% ± 1,52 p.p. |
| 2 | GRU | 2,321 ± 0,071 | 33,60% ± 1,87 p.p. |

Nas três seeds, a Elman teve loss menor e acurácia maior em ambas as durações.
Após duas épocas, a diferença média pareada (GRU − Elman) foi +0,1094 na
loss de caractere e −2,87 pontos percentuais na acurácia.

## Continuação: cinco épocas e métrica global

Esta rodada manteve os mesmos dados, split, loss, parâmetros e seeds, mas
calculou cada métrica de validação ponderando os minibatches pelo número de
posições válidas. Assim, cada caractere contribui igualmente e o minibatch
final menor não recebe peso igual aos demais.

| Modelo | Loss de caractere (↓) | Acurácia (↑) |
|---|---:|---:|
| Elman | 2,048 ± 0,035 | 40,97% ± 1,03 p.p. |
| GRU | 2,094 ± 0,072 | 39,58% ± 1,93 p.p. |

Média ± desvio-padrão amostral entre seeds 11, 22 e 33. A diferença pareada
média (GRU − Elman) é +0,0461 na loss e −1,39 pontos percentuais na
acurácia. A Elman venceu nas três seeds, mas na seed 11 a diferença foi
pequena: +0,0021 de loss e −0,15 p.p. de acurácia para a GRU. A GRU continuou
melhorando até a quinta época; portanto, o resultado sugere convergência
mais lenta neste protocolo, não incapacidade de alcançar a Elman com mais
treino.

Os valores desta seção são os mais comparáveis dentro da continuação. Os
números de 1 e 2 épocas acima vieram da agregação anterior e não devem ser
comparados como se fossem exatamente a mesma métrica.

## Conclusão final: busca pareada e teste independente

### Verificação da GRU

Comparei os gradientes analíticos com diferenças finitas em todos os 130
parâmetros de uma GRU pequena, incluindo sequências com padding. O maior
erro absoluto foi `4,45e-11`; todos os erros relativos ficaram abaixo de
`1e-4`. Isso dá suporte à implementação manual de BPTT no caso verificado.

### Busca de hiperparâmetros

Separei por postagem, usando a seed 42, 200 posts de validação e outros 200
posts de teste. A busca usou 2.000 frases de treino, duas seeds (11 e 22),
três taxas de aprendizado (`0,003`, `0,01`, `0,03`) e dois limites de
clipping (`1`, `5`), em todas as combinações para ambas as arquiteturas.
Escolhi a combinação de menor loss média de validação na segunda época.
Os dois modelos escolheram a mesma configuração: lr `0,03`, clipping `1`.

### Comparação no teste

Com os hiperparâmetros fixos, treinei 5.000 frases por cinco épocas e medi
uma vez no teste independente de 200 posts (2.141 frases, 188.145
caracteres). A validação e o teste usam métricas globais ponderadas por
caractere válido. Os modelos têm orçamentos próximos: Elman 93.099 e GRU
92.595 parâmetros (GRU 0,54% menor).

| Modelo | Loss no teste (↓) | Acurácia no teste (↑) |
|---|---:|---:|
| Elman | 1,980 ± 0,029 | 42,24% ± 0,84 p.p. |
| GRU | 1,965 ± 0,031 | 42,90% ± 0,93 p.p. |

Médias ± desvio-padrão amostral em dez seeds pareadas (11, 22, 33, 44, 55,
66, 77, 88, 99, 110). A diferença pareada média (GRU − Elman) foi −0,0152
na loss e +0,66 pontos percentuais na acurácia. A GRU teve loss menor em 6
de 10 pares e acurácia maior em 8 de 10.

| Seed | Δ loss (GRU − Elman) | Δ acurácia (GRU − Elman) |
|---:|---:|---:|
| 11 | −0,0016 | +0,20 p.p. |
| 22 | +0,0219 | −0,87 p.p. |
| 33 | −0,0279 | +1,25 p.p. |
| 44 | +0,0100 | +0,04 p.p. |
| 55 | +0,0434 | −0,56 p.p. |
| 66 | −0,0593 | +2,15 p.p. |
| 77 | −0,0442 | +1,21 p.p. |
| 88 | −0,0868 | +2,32 p.p. |
| 99 | +0,0026 | +0,32 p.p. |
| 110 | −0,0101 | +0,50 p.p. |

Intervalos t pareados aproximados de 95% para a diferença entre seeds:
loss `[-0,0435; +0,0131]` e acurácia `[-0,11; +1,42]` pontos percentuais.
Ambos incluem zero. São intervalos exploratórios: após as cinco primeiras
seeds, acrescentei outras cinco porque a estimativa inicial era inconclusiva.
O teste e os hiperparâmetros ficaram fixos durante essa replicação, mas o
stopping sequencial impede tratar esse intervalo como uma confirmação
estatística pré-registrada.

### Decisão

Neste protocolo, **não há evidência clara de que a GRU seja melhor**. A
média favorece a GRU modestamente e ela vence mais pares em acurácia, mas a
variação entre seeds é maior que o efeito médio e os intervalos incluem
empate ou vantagem da Elman. Portanto, não recomendo substituir a Elman no
modelo principal com base nesta pesquisa. A GRU permanece uma alternativa
promissora para uma confirmação em outro split ou com mais dados.

## Leitura e limites

Os dados cobrem 5.000 frases de uma amostra BlogSet-BR de 2.749 posts úteis;
o projeto tem mais frases nessa amostra, mas elas não entraram nesta busca.
Não medimos qualidade linguística de texto gerado, generalização para
outros corpora, nem custo em mais hardware. A loss total inclui os heads
auxiliares; a decisão principal usa loss e acurácia de caracteres.

### Evidência adicional, se necessária

Uma confirmação mais forte exigiria fixar previamente um segundo split por
postagem e um número de seeds, repetir a comparação sem parar com base nos
resultados, e incluir uma fração maior das frases disponíveis. Também
faltaria comparar amostras de texto gerado e tempo de treino/inferência.

## Artefatos

- Implementação experimental: `src/kinera/gru.py`.
- Runner: `scripts/research_gru.py`.
- Protocolo final: `scripts/research_gru_protocol.py`.
- Verificação dos gradientes: `scripts/gradient_check_gru.py` e
  `results/gru_gradient_check.json`.
- Resultados JSON: `results/gru_elman_1epoch.json` e
  `results/gru_elman_2epochs.json` (agregação anterior), e
  `results/gru_elman_5epochs_global.json` (métrica ponderada global).
- Busca e teste independente: `results/gru_tuning.json` e
  `results/gru_final_test_all10.json`.
