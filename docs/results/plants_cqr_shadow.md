# A variante `plants_cqr` na sombra prospectiva das usinas eólicas

Registrado em 2026-10-17, **antes de qualquer código da variante** (o commit deste
arquivo e da linha H49 do ledger precede o do código: a infraestrutura de sombra das
usinas e a variante `plants_cqr` entram em commits posteriores). Protocolo de medição:
`config/eval_protocol.toml` v3 (sha256
`9431a5420fa3352e12d03b2a8202bd4417281d2b85fc6d649fce6f5b75ef896c`), que **não** é
editado por este registro.

## Pré-registro

### Origem: H48, sem reinterpretá-la

O estudo `docs/results/plant_conformal_width.md` (H48, período de desenvolvimento
2025-01-01 a 2026-10-12, **já visto**) testou três calibradores contra o de produção das
usinas. A variante (b), o CQR por hora (`MondrianCQR` de `src/models/d1.py`, janela de 60
por hora-alvo, miscoverage 0,2), deu interval score (α = 0,2) de −2,33 % em Cacimbas e
−2,82 % em Malhadinha, com limite superior do IC de blocos de 7 dias abaixo de 0 nas
duas, p de Holm (m = 6) de 0,003 e 0,010, cobertura geral de 0,805 e 0,807 e pior desvio
de cobertura por quintil de nível de 0,025 e 0,043 contra 0,077 e 0,079 da base. O H48
saiu **inconclusivo** pela regra que ele mesmo fixou, só porque o critério 2 exigia CRPS
pontual ≤ 0 (+0,00 % em Cacimbas, +0,17 % em Malhadinha, ICs em torno de 0). Esse CRPS foi
medido com a forma de grade da produção (quantis dos resíduos medianos da janela,
deformados para ancorar em `lo`, q50 e `hi` da variante), herdada da base, o que pode
penalizar a variante de forma artificial; o CRPS com uma forma própria não foi medido.

**O veredito do H48 permanece o que está no ledger.** Este registro não o reabre nem
relaxa seu critério. Ele abre uma hipótese nova, H49, a ser decidida só com dados
prospectivos, em que a forma da grade do CRPS passa a ser a da própria variante.

### Hipótese (H49)

Na sombra prospectiva, o CQR por hora das usinas eólicas entrega um intervalo de 80 %
com interval score (α = 0,2) menor que o do calibrador de produção
(`mondrian_median_aci`), com a cobertura em 0,80 ± 0,03 e sem piora significativa do CRPS
completo medido na grade alinhada aos quantis próprios da variante.

### A variante

Nome `plants_cqr` (`config/shadow.toml`, `scope = "plants"`, `techs = ["eol"]`, `start =
"2026-10-18"`). Séries: as duas usinas eólicas de `config/plants.toml`, Cacimbas e
Malhadinha.

* **Igual à produção:** o mesmo snapshot de insumos, o mesmo modelo cru, o mesmo viés
  recente de 14 dias (β = 0,5, por hora), a mesma mistura com o ensemble, o mesmo desconto
  das paradas programadas (`config/outages.toml`) e o mesmo `q50` entregue. O que a
  variante recebe do pipeline é exatamente o que a produção entrega ao calibrador.
* **Só muda o calibrador:** `MondrianCQR(60, miscoverage=0,2)` (o CQR por hora do H48,
  mesmos parâmetros, **sem ajuste**), com a regra comum do H48: `lo = min(lo, q50)`,
  `hi = max(hi, q50)`, `lo ≥ 0`; depois o recorte em [0, capacidade] e o desconto das
  paradas, como na produção. Sem ACI.
* **Histórico de calibração equivalente ao da produção:** a semente do backtest mais os
  logs de produção já emitidos (q10 e q90 brutos, q50 sem desconto; horas de parada
  programada fora), recalibrados com o CQR. Nos dias em que a sombra tem log próprio, o log
  da sombra manda.
* **Falha da sombra nunca afeta a produção.** Um dia sem emissão fica fora do placar, sem
  ser inventado. Uma usina acrescentada ao config depois da emissão do dia não tem sombra
  naquele dia.

### Métrica primária (placar prospectivo)

**Interval score (Winkler) de α = 0,2** do intervalo entregue (q10 e q90 gravados, que é
o 80 % central), `evaluation.probabilistic.interval_score`, por hora, em fração da
capacidade da usina, médio por dia de emissão. Teste: Diebold-Mariano com variância HAC
(lag de 6 dias) e correção HLN (h = 1) sobre a diferença diária
(variante − produção), `evaluation.significance.dm_test_by_day`, como o protocolo
`[metric]`. Pontuam só os dias de emissão que produção e variante têm, gravados antes da
primeira hora-alvo, com as 24 horas-alvo publicadas, e só as horas sem parada programada
(as mesmas que a calibração deixa de fora).

Esta variante tem o interval score como métrica primária, e não o CRPS completo que o
`promotion.primary_metric` do protocolo v3 fixa para as demais. É um desvio declarado aqui,
a favor de uma hipótese que é sobre largura do intervalo (H48); o protocolo não é editado
e as variantes do NE continuam sendo decididas pelo CRPS completo.

### Métricas secundárias

* **CRPS completo (99 níveis) com a grade alinhada aos quantis próprios da variante.** Para
  cada linha, a janela dos últimos 60 resíduos já observados da hora-alvo, cada um dividido
  pela meia-largura **entregue pela variante naquela linha** (`hi − q50` se o resíduo é
  positivo, `q50 − lo` se negativo, com piso de 2 % da capacidade, a constante do H48 (c)),
  com os 99 quantis desse resíduo padronizado deformados por
  `evaluation.probabilistic.aligned_quantiles` para que os níveis 0,1, 0,5 e 0,9 caiam em
  `lo`, q50 e `hi` entregues da variante. A produção segue com a grade do protocolo (a dos
  resíduos medianos em MW). Cada lado é medido na grade que é a sua; o DM-HLN diário e a
  diferença seguem a métrica primária acima.
* Descritivas, sem critério: o CRPS da variante com a grade da produção (a forma do H48),
  a cobertura geral, a largura média.

### Família de Holm

A de **promoção** do protocolo (`holm.promotion`): m = variantes ativas × séries
declaradas de cada uma, declarado, não observado. Com esta variante entram 2 comparações
(`plants_cqr` em Cacimbas e em Malhadinha) e m passa de 5 para **7** (`ne_bias` 2,
`ne_level` 2, `ne_aifs` 1, `plants_cqr` 2). Cada comparação contribui com o p da métrica
primária da sua variante: o CRPS completo nas do NE e o interval score nas de
`plants_cqr`. Sem comparação com dados, p = 1. As comparações do NE não mudam de definição;
só o m delas cresce, e o placar passa a mostrar o novo m.

### Critérios de aceitação

`plants_cqr` é "aceita" se, em **cada uma das duas usinas**:

1. n ≥ 90 dias pontuados (`promotion.min_days`);
2. interval score: diferença média diária variante − produção < 0 e p de Holm
   (m = 7, DM-HLN) < 0,05;
3. cobertura geral da variante, no que foi pontuado, em 0,80 ± 0,03;
4. CRPS completo na grade própria da variante **não pior com significância**: reprova se a
   diferença média variante − produção é > 0 com p de Holm < 0,05, em Holm sobre as 2
   comparações de CRPS de `plants_cqr` (m = 2, DM-HLN diário).

### Veredito (regra fixada agora)

* **candidata à promoção:** aceita pelos quatro critérios nas duas usinas. Significa só
  isto: o placar nunca promove sozinho; a decisão de servir o CQR é de quem responde pelo
  serviço, depois de ler o placar.
* **rejeitada:** em alguma usina o interval score é pior com p de Holm < 0,05, ou o
  CRPS na grade própria é pior com p de Holm < 0,05.
* **ainda não significativa:** n < 90 em alguma usina (o placar o diz enquanto isso).
* **inconclusiva:** qualquer outro caso, incluindo a cobertura fora da faixa.

Este documento só tem o pré-registro. O resultado, quando n ≥ 90, é lido do placar
(`docs/results/shadow_scoreboard.md`) e registrado aqui numa seção própria, sem alterar o
que está acima.

### O que este registro não faz

Não muda a produção servida (bit a bit), não toca o protocolo v3 nem o veredito do H48 e
não promove nada. Uma única variante, duas usinas, uma única definição de cada métrica:
nenhum valor acima é ajustado com dados da sombra.
