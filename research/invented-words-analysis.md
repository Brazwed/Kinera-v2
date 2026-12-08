# Análise das palavras inventadas — Kinera v2

**Data:** 08/12/2026. **Tipo:** diagnóstico, sem treino, sem mudança de código.
**Checkpoint:** `checkpoints/model-text-rnn-10x-filtered-2ep.json` — melhor RNN de
texto corrido (BlogSet 10x filtrada, 2 épocas, val char loss 1,786 / 48,1%).
**Geração:** 200 amostras, `scripts/generate_rnn.py`, temperatura 0,8, sem top-k,
max-len 120, prompts "o ", "a ", "hoje ", "eu ", "o computador " (40 por prompt),
seed 0. **Números brutos:** `kinera-invented-words-analysis.json` (mesma pasta).

## Resumo — os números principais

| Medida | Valor |
|---|---:|
| Tokens gerados (sem o prompt) | 2.460 |
| Taxa lexical, léxico silabas-pt (método antigo) | **13,1%** (323/2.460) |
| Taxa lexical, léxico BlogSet freq≥5 | 38,8% |
| Taxa lexical, **união silabas-pt + BlogSet freq≥5** | **39,9%** (982/2.460) |
| Taxa lexical por prompt (união) | 38,8–41,5% (plana, sem efeito de prompt) |
| Palavras inventadas (união), distância 1 da palavra real mais próxima | 54,9% |
| Palavras inventadas (união), distância ≤ 2 | **82,0%** |
| Palavras inventadas (união), distância ≥ 3 | 18,0% |
| Inventadas que compartilham os 3 primeiros caracteres com palavra real | 94,9% |
| Inventadas segmentáveis em sílabas do checkpoint | 76,7% (controle: reais 98,2% — discrimina pouco) |
| Amostras terminadas por EOS (< 120 chars) | 53,5% |
| Amostras truncadas em 120 chars | 46,5% |
| Amostras com palavra/bigrama repetido | 2,5% (amostragem resolve o loop do greedy) |

## Achado 1 — o léxico silabas-pt subestima muito o português real

**Isto muda a leitura de todas as taxas lexicais anteriores.** O silabas-pt não
contém palavras comuns: `as, os, da, das, dos, na, nas, sua, suas, seus, ela,
aos, está, estão, tem, têm, queria, quero, uns, umas`. Ex.: `as` aparece 53
vezes na geração e `está` 22 vezes — ambas contadas como "inventadas" pelo
método antigo, e ambas aparecem dezenas de milhares de vezes no BlogSet
(`as`: 41.971x, `da`: 76.532x, `é`: 77.539x).

- 30,8% dos tokens classificados como inventados pelo silabas-pt estão no
  BlogSet com freq≥5 (659/2.137). Em palavras únicas: 13,4% (217/1.622).
- O BlogSet 10x (dados de treino do checkpoint) tem 55.189 palavras com
  freq≥5; 37.075 delas **não estão** no silabas-pt.
- Correção: taxa lexical real ≈ **40%** (união), não 13%. O número antigo
  de ~18,5% da geração livre do BlogSet usava o mesmo léxico furado, então
  é comparável como medida relativa, mas também subestima. **Medidas
  futuras de taxa lexical devem usar a união (ou um dicionário de verdade),
  não o silabas-pt sozinho.**
- Ressalva no outro sentido: o BlogSet≥5 inclui ruído (erros de digitação,
  fragmentos como `des`, `d`), então ~40% é um teto aproximado, não exato.
  E a união ainda perde palavras reais raras (ex.: `emas`, 11x na geração,
  plural de ema, fora da união).

## Achado 2 — o modelo acerta palavras curtas e desaba nas longas

Taxa lexical por tamanho da palavra (união):

| Tamanho | Tokens | Taxa lexical |
|---:|---:|---:|
| 1–2 | 333 | 100% |
| 3 | 327 | 93,3% |
| 4 | 249 | 60,6% |
| 5 | 327 | 35,8% |
| 6 | 318 | 16,4% |
| 7 | 274 | 2,9% |
| 8 | 240 | 5,0% |
| 9+ | 392 | ~1% |

Palavras reais geradas: média 3,25 letras, mediana 3. Palavras inventadas
(união): média 7,36 letras, mediana 7. **O modelo forma palavras de até
3–4 letras; a partir de 6–7 letras, praticamente nenhuma palavra gerada é
real.** Não é que ele erre um pouco no fim da palavra — ele não sustenta
uma palavra longa inteira.

## Achado 3 — as inventadas são quase-palavras

Amostra de 250 inventadas (definição silabas-pt), distância de Levenshtein
até a palavra real mais próxima:

| | vs silabas-pt | vs união |
|---|---:|---:|
| distância 1 | 46,8% | 45,2% (+17,6% já são reais na união, dist 0) |
| distância ≤ 2 | 78,8% | 82,0% das que continuam fora da união |
| distância ≥ 3 | 21,2% | 18,0% das que continuam fora da união |

Exemplos de distância 1: `alas`→`ala`, `aliga`→`alaga`, `algume`→`albume`,
`amos`→`ambos`, `arra`→`abra`. E 94,9% das inventadas compartilham os 3
primeiros caracteres com alguma palavra real; 16,6% são prefixo de uma
palavra real (palavra truncada, ex. `alasa`).

## Achado 4 — sílabas não explicam nada sozinhas

76,7% das inventadas se decompõem inteiramente em sílabas do vocabulário
do checkpoint — mas 98,2% das reais também, porque o vocabulário inclui
peças de 1–2 letras. Segmentabilidade silábica **não distingue** real de
inventada. Só 8,1% das inventadas se dividem em duas palavras reais
(ex.: `aca+banga`, `cobre+gando`) — falta de espaço não é a causa principal.

## Achado 5 — EOS e repetições

- 53,5% das amostras terminam por EOS antes de 120 chars; 46,5% são
  truncadas no limite. O modelo até termina, mas quase metade das amostras
  precisaria de mais de 120 chars — ou não aprendeu a terminar no ponto
  certo.
- Só 2,5% das amostras têm palavra ou bigrama repetido: a amostragem
  (temp 0,8) resolve o loop do greedy, como já se sabia do ponto 5.
- 19 amostras (9,5%) têm ≤ 2 palavras — EOS muito cedo.

## Exemplos — inventadas verdadeiras (fora da união), com contexto

| Palavra | x | Contexto |
|---|---|---|
| emas | 11 | "…está podes emas, fesens os outras pergantum…" |
| deras | 5 | "…não conseguindo deras esticada da port…" |
| querá | 4 | "…pôste feris querá pensando emalia seu querica…" |
| estram | 3 | "…enta empores ser estram é de todagua" |
| ques | 3 | "o tura diver ques concamblas doutudei…" |
| querica | 3 | "…pensando emalia seu querica: não huahas" |
| umos | 3 | "o umos 5 au psonha dantimença outra intinha…" |
| destão | 3 | "…sorá destão: os vezes está estua…" |
| perga | 3 | "o maris perga portonas liemas des belhou…" |
| destando | 3 | "…estaldar estende as preciami destando…" |
| timas | 3 | "…os aimartes timas." |
| fordos | 3 | "a lanhos es fordos des firem aporte estitas…" |
| umais | 3 | "hoje aos brandes, estava embarando umais no seu…" |
| demas | 3 | "…umas navi demas sintai au aquida comes ganh…" |
| querios | 2 | "cluane amas flertidas suas pades querios, quemi…" |
| esteres | 2 | "o lizeras as vis) ser antico esteres." |
| empores | 2 | "…os pratal comperdos enta empores ser estram…" |
| estua | 2 | "…estua au destaria indessoana dergunfia agres." |
| pardes | 2 | "…de paisei pardes, eu mas emos paiseu…" |
| ausenta | 2 | "…esur terracu ausenta deres, enclandas…" |

(Os 20 exemplos completos com 2 contextos cada estão no JSON, em
`invented_examples_with_context` — atenção: essa lista usa a definição
silabas-pt, então inclui palavras reais como `as`/`sua`. A lista acima é a
filtrada pela união. Exemplos de reais com contexto estão em
`real_examples_with_context`.)

Palavras reais mais frequentes na geração: `de` (38x), `a` (30x), `não`
(18x), `que`/`mais`/`deus` (14x), `em` (12x). Quase só palavras curtas
e funcionais — coerente com o Achado 2.

## Conclusão prática

O padrão é de **quase-palavra, não de palavra aleatória**: 82% das
inventadas verdadeiras estão a 1–2 edições de uma palavra real, 95%
começam como uma palavra real, e o modelo acerta palavras curtas
(≤3 letras: 93–100%) mas erra quase todas as longas (≥7 letras: ~3%).

- **Um decodificador restrito ao léxico (trie) resolveria muito** — é o
  que o PR #10 já mostrou (96,8% de palavras válidas com trie), mas ao
  custo de nunca emitir EOS. O problema da trie não é a validade, é a
  terminação.
- **Mas decodificação sozinha não basta**: 18% das inventadas estão a
  distância ≥3, e palavras longas praticamente nunca saem certas nem
  por perto. Falta sinal de palavra no treino — é o que o head lexical
  tenta dar, e o follow-up do híbrido (em andamento) é o lugar certo
  para isso. Esta análise não duplica esse trabalho; só o justifica.
- **Ajuste de métrica**: a taxa lexical histórica (~13–18%) subestima
  o modelo por culpa do léxico, não do modelo. Daqui para a frente,
  medir contra a união silabas-pt + BlogSet freq≥5 (~40% neste
  checkpoint), e citar o léxico usado junto com o número.

## Limitações

- 200 amostras, 1 checkpoint, 1 configuração (temp 0,8). Taxa lexical
  varia com temperatura/prompts.
- O léxico de referência é aproximado nos dois sentidos: o silabas-pt
  perde palavras comuns; o BlogSet≥5 inclui ruído e fragmentos.
- Levenshtein calculado numa amostra aleatória de 250 inventadas
  únicas (definição silabas-pt), não em todas as 1.622.
- EOS medido por comprimento < 120 chars (o gerador para no EOS `$`);
  amostras de 120 chars são truncamento, não necessariamente sem EOS.
