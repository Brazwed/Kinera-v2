# Re-medição das taxas lexicais com o VERO — Kinera v2

**Data:** 08/12/2026. **Tipo:** só medição, sem retreino, sem mudança de código, sem PR.
**Léxico:** VERO / Hunspell pt-BR via `spylls` (`data/raw/lexicon/vero-pt-br/pt_BR.dic` + `pt_BR.aff`, LGPL-2.1, uso local).
**Sonda de verificação:** 32/32 (as, os, da, está, têm, queria, é, de, que, não, mais, em, com, por, para, ser, foi, são e outras).
**Tokenização:** regex `[a-zà-ú]+` sobre o texto em minúsculas, prompt excluído, números e pontuação descartados.
**Método validado:** a mesma tokenização reproduz exatamente os agregados silabas-pt guardados no PR #10 (75/342, 66/313, 103/350), então a comparação VERO vs silabas-pt é sobre os mesmos textos e a mesma contagem.
**Números brutos:** `kinera-lexical-remeasure-vero.json` (mesma pasta). Amostras geradas: `/tmp/gen-blogset-10x.json`, `/tmp/gen-corpusptbr.json`, `/tmp/gen-canarim.json` (efêmeras — os números estão no JSON).

## Antes vs depois

| Item | Antes (silabas-pt) | Depois (VERO) | Amostra | Ganho relativo se manteve? |
|---|---:|---:|---|---|
| 1. BlogSet 10x filtrada 2ep (baseline) | 13,1% no mesmo texto (nº antigo citado: ~18,5%, outra amostra) | **43,7%** (1.074/2.458) | 200 amostras, temp 0,8 | — (baseline) |
| 2. Corpus PT-BR | 10,7% no mesmo texto (nº antigo: 11,6%) | **33,6%** (767/2.282) | 200 amostras, mesmo protocolo | Sim — continua abaixo do BlogSet: 43,7% vs 33,6% (10,1 pp; antes 18,5% vs 11,6%, 6,9 pp). A diferença até aumentou. |
| 3. Canarim Q&A, respostas geradas | 19,0% no mesmo texto (nº antigo: 20,6%) | **37,5%** (361/963) | 50 perguntas | Sim — continua muito abaixo das respostas reais: geradas 37,5% vs reais **97,7%** (2.415/2.473). Antes: 20,6% vs 80%. O formato Q&A continua não resolvendo. |
| 3b. Canarim, respostas reais (mesmas 50) | 68,1% no mesmo texto (nº antigo: 80%, outra amostra) | **97,7%** | 50 respostas | Controle: o VERO cobre texto real limpo quase todo. O teto prático não é 100%: no BlogSet real é 76,3% (erros de digitação, nomes próprios). |
| 4. PR #10, controle (5 épocas) | 21,93% (75/342) | **44,4%** (152/342) | 25 amostras guardadas | Parcialmente — ver abaixo. |
| 4. PR #10, peso 0,5 | 21,09% (66/313) | **39,6%** (124/313) | 25 amostras guardadas | Não — fica abaixo do controle nos dois léxicos. |
| 4. PR #10, peso 1,0 | 29,43% (103/350) | **48,3%** (169/350) | 25 amostras guardadas | Enfraquecido — ver abaixo. |
| 5. PR #5 | 1,4% / 0,4% / 0% (ctx 4/8/12, 10k) | **não recalculável** | — | Não verificável (ver Limitações). |

## Conclusão: os ganhos relativos se mantiveram?

**Em parte. Os dois resultados negativos se mantêm firmes; o único ganho positivo enfraquece.**

- **Corpus PT-BR:** mantido. Continua pior que o BlogSet na geração (33,6% vs 43,7%), com a diferença até maior que antes. Fonte alternativa viável, não resolve palavras inventadas.
- **Canarim Q&A:** mantido. As respostas geradas continuam muito longe das reais (37,5% vs 97,7%). Formato sozinho não é a alavanca.
- **PR #10, head lexical peso 1,0:** **enfraquecido.** O ganho cai de +7,5 pp (21,9% → 29,4%) para +3,9 pp (44,4% → 48,3%) e, com apenas ~340 palavras por condição nas amostras guardadas, fica dentro do ruído (erro-padrão da diferença ≈ 3,8 pp). Ou seja: com o VERO, o ganho da geração livre deixa de ser conclusivo. Isso **não** derruba o head lexical como ideia — o top-1 de próxima palavra (10,7% vs 6,25% baseline) é outra métrica, com amostra bem maior — mas a afirmação "peso 1,0 eleva a taxa lexical livre" passa a ser fraca e precisa de uma medição maior, com mais amostras geradas, para confirmar ou não.
- **Baseline corrigido:** a taxa lexical do melhor checkpoint de texto (BlogSet 10x filtrada, 2 épocas) é **43,7% com o VERO**, não 13–18%. O modelo estava melhor do que se pensava nas palavras curtas — e o colapso nas longas continua real (ver abaixo).

## Achado extra: o colapso nas palavras longas persiste com o VERO

Taxa lexical VERO por tamanho (BlogSet 10x, 2.458 tokens):

| Tamanho | Taxa VERO |
|---|---:|
| 1–3 letras | 82,4% (542/658) |
| 4–5 letras | 62,0% (357/576) |
| 6 letras | 33,0% (105/318) |
| 7+ letras | **7,7%** (70/906) |

Corpus: 1–3 letras 76,2%, 4–5 49,7%, 6 26,7%, 7+ **4,6%**. O padrão da análise de 08/12/2026 se confirma com o léxico correto: palavras curtas saem, palavras longas quase nunca.

## Limitações — o que não deu para recalcular e por quê

- **PR #5 (item 5): não recalculável.** Os JSONs (`research/results/context_sweep*.json`, `decoding_quality.json`, `decoder_followup.json`) guardam só agregados (`lexicon_hit_rate` por contexto/decodificador), não as palavras geradas. Sem os textos, não há como trocar o léxico. Além disso a métrica dele é outra: taxa de acerto de completamento ganancioso de palavras retidas a partir dos 2 primeiros caracteres, não taxa lexical de geração livre. A conclusão relativa (contexto 4→8→12 não ajuda) usava o mesmo léxico furado em todos os contextos, então a ordenação provavelmente se mantém — mas isso é inferência, não verificação. Para verificar seria preciso rerodar os treinos daquele branch, o que está fora do escopo desta medição.
- **PR #10:** recalculável só porque as amostras foram guardadas — mas são só 5 amostras por run (25 por condição, ~340 palavras). O intervalo de confiança é largo; qualquer comparação entre condições nesse n é frágil.
- **Itens 1–3:** amostras regeneradas com o mesmo protocolo da análise de 08/12/2026 (temp 0,8, sem top-k, max-len 120, mesmos prompts, seed 0). Os números antigos citados (18,5%, 11,6%, 20,6% vs 80%) eram de outras amostras; a comparação direta e válida é a coluna "mesmo texto" da tabela.
- **VERO não é perfeito:** as regras de afixo supergeram algumas formas (ex.: aceita `deras`, `estram` entre as inventadas amostradas) e o teto em texto real não é 100%. A taxa VERO é o melhor oráculo disponível, não a verdade absoluta.
