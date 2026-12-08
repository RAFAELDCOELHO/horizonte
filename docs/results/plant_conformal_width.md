# O conformal das usinas eólicas alarga mais do que precisa?

Registrado em 2026-10-17, **antes de qualquer execução** das variantes (o commit deste
arquivo e da linha H48 do ledger precede o do script e o do resultado). Protocolo de
medição: `config/eval_protocol.toml` v3 (sha256
`9431a5420fa3352e12d03b2a8202bd4417281d2b85fc6d649fce6f5b75ef896c`).

## Pré-registro

### Motivação (medições já feitas, em período já visto)

Em `docs/results/probabilistic_eval.md` (desenvolvimento, 2025-01-01 a 2026-10-12), o
interval score (Winkler, α = 0,2, como fração da capacidade) do intervalo ENTREGUE é
PIOR que o do q10–q90 bruto nas duas usinas: Cacimbas 0,6862 contra 0,6706 e Malhadinha
0,7000 contra 0,6814. No NE ocorre o contrário (solar 0,391 contra 0,427; eólica 0,234
contra 0,262). A cobertura do bruto nas usinas é ~0,77 e a do entregue ~0,80.

**Hipótese.** O calibrador de produção das usinas alarga o intervalo mais do que o
necessário (nas horas em que o q10–q90 do modelo já é suficiente), de modo que uma
alternativa simples, com o mesmo alvo de cobertura de 0,80, tem interval score menor.

**Calibrador de produção das usinas** (lido, não alterado): `CALIBRATOR["eol"]` em
`scripts/operational_d1.py` = `mondrian_median_aci` = `MondrianMedian(60, miscoverage=0.2,
gamma=0.005)`: um resíduo mediano (y − q50) por hora-alvo, janela de 60, postos de amostra
finita, ACI por hora; o intervalo é `q50 + [r_inf, r_sup]`, sem usar o q10/q90 do modelo.
`plants_d1.py`, `forecast_plants.py` e `plants_morning.py` usam
`make_calibrator(CALIBRATOR[plant.tech])`. É o MESMO calibrador do NE eólico. Por isso a
variante "o mesmo calibrador do NE" é idêntica à base e **não** entra no estudo.

Nada das variantes foi rodado antes deste registro. O que já se sabe, de quem escreve:
as duas linhas da tabela acima, e que a escala por nível (`conformal_level.md`, variante
(a)) deu Winkler −0,74 % em Cacimbas e −1,20 % em Malhadinha (inconclusiva). Esta
hipótese é outra: ela troca a FORMA do calibrador (usar o q10/q90 do modelo, ou tirar o
ACI), não a escala do resíduo.

### Variantes (3, fixadas a priori)

Todas com janela de 60 por hora-alvo, α = 0,2, `obs_cutoff` de `conformalize` (só alvos
observados na emissão). Nenhuma altera `src/` nem a produção.

* **(base)** o calibrador de produção, `MondrianMedian(60, miscoverage=0.2, gamma=0.005)`.
* **(a) sem ACI.** `MondrianMedian(60, miscoverage=0.2, gamma=0)`: a mesma regra de
  resíduo e de postos, só a cobertura marginal de conformal, sem a correção online. Testa
  se o ACI infla o intervalo.
* **(b) CQR por hora.** `MondrianCQR(60, miscoverage=0.2)` (já existe em `src/models/d1.py`):
  escore `max(q10 − y, y − q90)` por hora, intervalo `[q10 − Q, q90 + Q]` com Q o posto
  `⌈(n+1)·0,8⌉` da janela. Usa a largura que o próprio modelo diz ser a da linha
  (hora fácil, banda estreita), em vez de um deslocamento em MW igual para todas.
* **(c) CQR multiplicativo (mapeamento do q10–q90 para 0,80).** Classe nova só no script:
  escore `s = max((q50 − y)/e_lo, (y − q50)/e_hi)` com `e_lo = max(q50 − q10, δ)`,
  `e_hi = max(q90 − q50, δ)`, `δ = 0,02 × capacidade` (MW de `config/plants.toml`); `k` = o
  posto `⌈(n+1)·0,8⌉` da janela da hora (piso 0); intervalo `[q50 − k·e_lo, q50 + k·e_hi]`.
  Estica o q10–q90 bruto por um fator por hora até o alvo de 0,80, sem acrescentar
  largura onde a banda do modelo é nula.

Regra comum às quatro (já é a da base): `lo = min(lo, q50)`, `hi = max(hi, q50)`,
`lo ≥ 0`. Constantes fixadas a priori, sem ajuste no teste: janela 60, α = 0,2,
γ = 0,005 (base), δ = 0,02 × capacidade, piso de k em 0.

A distribuição densa do CRPS completo é, em todas as variantes, a da produção: os 99
quantis (τ = i/100) dos resíduos medianos da janela de 60 da hora, deformados por
`aligned_quantiles` para que os níveis 0,1, 0,5 e 0,9 caiam em `lo`, q50 e `hi` DA
VARIANTE. Assim as variantes só diferem no intervalo, e a base reproduz o relatório.

### Dados e medição

* Período: emissões de 2025-01-01 a 2026-10-12 (desenvolvimento, **já visto**), com o
  aquecimento do calibrador de `eval_report.py` (`calib_seed_*.parquet`). O holdout
  prospectivo não é tocado.
* Séries: Cacimbas e Malhadinha. Linhas pontuadas: as de `eval_report.eligible`, na
  interseção da base e das três variantes (mesmas linhas nas quatro).
* **Métrica primária**: interval score de α = 0,2 (`evaluation.probabilistic.interval_score`)
  do intervalo entregue, em MW. Secundária de não-regressão: CRPS completo alinhado
  (`crps_dense_per_obs` sobre a grade acima).
* Mudança relatada como % da média da base (negativo = melhor). IC 95 %: bootstrap de
  blocos móveis de 7 dias sobre a diferença média diária (variante − base), 2000
  reamostragens, semente 0. Teste: DM-HLN diário (`dm_test_by_day`, lag 6, h = 1).
* **Holm** sobre a família de 6 testes do interval score (2 usinas × 3 variantes); o CRPS
  tem a sua família de 6, secundária.
* Descritivo, sem critério: o q10–q90 bruto (interval score e cobertura), largura média,
  largura e cobertura por quintil de nível, pior mês.
* Controle: a base do script reproduz o relatório `probabilistic_eval.md` (interval
  score/capacidade 0,6862 e 0,7000; CRPS completo/capacidade 0,1126 e 0,1153; cobertura
  0,803 e 0,807, tolerância de 5e-4 nas razões); o script aborta se não reproduzir.

### Critérios de aceitação

Uma variante é "aceita" se, em **ambas** as usinas:

1. interval score: mudança ≤ −1 %, limite superior do IC de blocos de 7 dias < 0 e p de
   Holm < 0,05;
2. CRPS completo alinhado: mudança pontual ≤ 0;
3. cobertura geral de 80 % dentro de 0,80 ± 0,02;
4. cobertura condicional por quintil de nível (quintis do q50 entregue entre as linhas
   pontuadas): o pior desvio `max |cobertura_q − 0,80|` da variante não é maior que o da
   base (sem tolerância).

### Veredito e recomendação (regra fixada agora)

* **candidata a sombra**: aceita pelos quatro critérios nas duas usinas. Se mais de uma,
  a de menor média das duas mudanças de interval score. Significa só entrar na sombra
  prospectiva.
* **rejeitada**: em alguma usina o interval score ou o CRPS piora com o IC todo acima
  de 0.
* **inconclusiva**: qualquer outro caso.
* **Hipótese ("alarga demais")**: *confirmada* se alguma variante tem ganho de interval
  score com limite superior do IC < 0 nas duas usinas; *refutada* se nenhuma tem, em
  nenhuma usina; *parcial* nos demais casos.

O período é de desenvolvimento: nenhum resultado aqui promove nada. A promoção segue
`config/eval_protocol.toml` (`promotion`: ≥ 90 dias prospectivos, DM-HLN + Holm sobre o
CRPS completo), e cada variante que entrar na sombra aumenta a família de Holm do placar.

## Resultado

Gerado por `scripts/experiments/plant_conformal_width.py` em 2026-10-17. Período de desenvolvimento (2025-01-01 a 2026-10-12), **já visto**: evidência, não promoção. Variação = variante − base, em % da média da base (negativo = melhor). IC 95 %: blocos de 7 dias, 2000 reamostragens. p de Holm: família de 6 (2 usinas × 3 variantes).

### Interval score (α = 0,2) e CRPS completo alinhado

| usina | variante | dias | IS base (MW) | IS Δ % [IC 95 %] | p Holm | CRPS base (MW) | CRPS Δ % [IC 95 %] | p Holm (CRPS) |
|---|---|---|---|---|---|---|---|---|
| Cacimbas | (a) sem ACI | 647 | 59.081 | -0.11 [-0.27; +0.10] | 0.519 | 9.693 | -0.05 [-0.10; +0.01] | 0.341 |
| Cacimbas | (b) CQR por hora | 647 | 59.081 | -2.33 [-3.61; -0.98] | 0.003 | 9.693 | +0.00 [-0.48; +0.50] | 1.000 |
| Cacimbas | (c) CQR multiplicativo | 647 | 59.081 | -2.28 [-3.55; -0.97] | 0.003 | 9.693 | +0.04 [-0.42; +0.54] | 1.000 |
| Malhadinha | (a) sem ACI | 647 | 16.170 | -0.01 [-0.35; +0.37] | 0.939 | 2.663 | -0.03 [-0.13; +0.07] | 1.000 |
| Malhadinha | (b) CQR por hora | 647 | 16.170 | -2.82 [-4.60; -1.05] | 0.010 | 2.663 | +0.17 [-0.46; +0.88] | 1.000 |
| Malhadinha | (c) CQR multiplicativo | 647 | 16.170 | -2.63 [-4.39; -0.84] | 0.015 | 2.663 | +0.26 [-0.38; +0.98] | 1.000 |

### Cobertura do intervalo de 80 % e largura

| usina | calibrador | IS (MW) | geral | Q1 | Q2 | Q3 | Q4 | Q5 | pior desvio | pior mês | largura (MW) | largura Q1 / Q5 (MW) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Cacimbas | base (produção) | 59.081 | 0.803 | 0.877 | 0.800 | 0.753 | 0.755 | 0.831 | 0.077 | 0.686 | 43.96 | 29.96 / 51.07 |
| Cacimbas | (a) sem ACI | 59.018 | 0.803 | 0.882 | 0.794 | 0.752 | 0.750 | 0.837 | 0.082 | 0.679 | 43.69 | 29.84 / 51.34 |
| Cacimbas | (b) CQR por hora | 57.625 | 0.805 | 0.825 | 0.803 | 0.781 | 0.798 | 0.818 | 0.025 | 0.631 | 46.68 | 30.56 / 54.07 |
| Cacimbas | (c) CQR multiplicativo | 57.659 | 0.807 | 0.831 | 0.797 | 0.785 | 0.806 | 0.816 | 0.031 | 0.628 | 46.96 | 30.66 / 54.74 |
| Cacimbas | q10–q90 bruto (referência, não é variante) | 57.735 | 0.786 | | | | | | | | 45.62 | |
| Malhadinha | base (produção) | 16.170 | 0.807 | 0.879 | 0.816 | 0.745 | 0.752 | 0.843 | 0.079 | 0.642 | 11.71 | 6.83 / 12.51 |
| Malhadinha | (a) sem ACI | 16.170 | 0.802 | 0.882 | 0.810 | 0.735 | 0.740 | 0.844 | 0.082 | 0.633 | 11.58 | 6.85 / 12.44 |
| Malhadinha | (b) CQR por hora | 15.696 | 0.807 | 0.810 | 0.824 | 0.781 | 0.776 | 0.843 | 0.043 | 0.689 | 12.78 | 8.79 / 12.83 |
| Malhadinha | (c) CQR multiplicativo | 15.727 | 0.810 | 0.812 | 0.823 | 0.787 | 0.782 | 0.848 | 0.048 | 0.683 | 12.87 | 8.79 / 12.92 |
| Malhadinha | q10–q90 bruto (referência, não é variante) | 15.740 | 0.784 | | | | | | | | 12.32 | |

### Veredito contra o pré-registro

* **(a) sem ACI: inconclusiva.**
  * não atende: Cacimbas: interval score -0.11 % [-0.27; +0.10], p Holm 0.519
  * não atende: Cacimbas: pior desvio por quintil 0.082 > 0.077 da base
  * não atende: Malhadinha: interval score -0.01 % [-0.35; +0.37], p Holm 0.939
  * não atende: Malhadinha: pior desvio por quintil 0.082 > 0.079 da base
* **(b) CQR por hora: inconclusiva.**
  * não atende: Cacimbas: CRPS +0.00 % (> 0)
  * não atende: Malhadinha: CRPS +0.17 % (> 0)
* **(c) CQR multiplicativo: inconclusiva.**
  * não atende: Cacimbas: CRPS +0.04 % (> 0)
  * não atende: Malhadinha: CRPS +0.26 % (> 0)

**Hipótese (o calibrador alarga demais): confirmada.**

**Recomendação.** Manter o calibrador de produção das usinas. Nenhuma variante cumpre o pré-registro; nada entra na sombra por este estudo.

Controle: a base do script reproduz `probabilistic_eval.md` (IS/capacidade, CRPS/capacidade, cobertura): Cacimbas 0.6862, 0.1126, 0.803; Malhadinha 0.7000, 0.1153, 0.807. Linhas pontuadas: Cacimbas 15438, Malhadinha 15438 (descartadas pela interseção das quatro: 0, 0).

## Leitura

Escrita à mão depois do resultado (o script a preserva ao reescrever "Resultado").

* **Veredito pela regra: inconclusiva nas três variantes; recomendação: manter a
  produção.** (b) e (c) ganham interval score de −2,3 % a −2,8 % nas duas usinas, com
  limite superior do IC de blocos de 7 dias entre −0,84 % e −1,05 %, p de Holm (m = 6) entre
  0,003 e 0,015, cobertura geral em 0,805–0,810 e pior desvio por quintil de 0,025–0,048
  contra 0,077–0,079 da base. Falham só o critério 2, escrito como "mudança pontual do CRPS
  ≤ 0": +0,00 % e +0,04 % em Cacimbas, +0,17 % e +0,26 % em Malhadinha, todos com IC
  amplamente em torno de 0 (por exemplo [−0,48; +0,50]). A regra é a registrada e não foi
  relaxada aqui.
* **A hipótese, como escrita, está confirmada pela regra, mas o mecanismo não é "largura
  demais".** (b) e (c) são MAIS largas que a base em média (+6 % a +7 % em Cacimbas, +9 %
  a +10 % em Malhadinha) e ainda assim pontuam melhor. A base cobre 0,88 no quintil de menor nível e
  0,75 nos quintis 3 e 4: o defeito parece ser de ALOCAÇÃO da largura (um deslocamento
  em MW igual para toda linha da hora, que ignora a banda que o próprio modelo emite),
  não de excesso; é uma leitura dos números acima, não um teste do mecanismo. O ACI não é a causa: (a) fica em −0,1 % e 0,0 %, com IC que inclui 0.
* **O bruto q10–q90 tem interval score próximo das variantes** (57,74 MW contra 57,63 e
  57,66 em Cacimbas; 15,74 contra 15,70 e 15,73 em Malhadinha) com cobertura 0,786 e 0,784:
  conformalizar à la CQR recupera quase todo o ganho do bruto e leva a cobertura a 0,80.
* **Limites.** (i) O CRPS completo usa para (b) e (c) a forma da produção (quantis dos
  resíduos medianos da janela, deformados para ancorar em `lo`, q50 e `hi` da variante); é
  uma construção herdada da base, e o CRPS que (b) e (c) teriam com uma forma própria não
  foi medido. O CRPS empatado, com IC em ±0,5 %, não contradiz o ganho de interval score,
  que olha só as caudas 0,1 e 0,9. (ii) O pior mês de cobertura cai em Cacimbas com (b)
  e (c) (0,631 e 0,628 contra 0,686; em Malhadinha sobe), sem critério pré-registrado. (iii) Duas usinas, um
  período já visto e três variantes testadas: é evidência de desenvolvimento, não
  promoção, e as 6 comparações entram no ledger (H48).
* **Decisão que não é deste estudo.** Levar (b) ou (c) à sombra prospectiva exige decidir,
  fora da regra registrada, que o critério do CRPS pontual é estrito demais; cada variante
  na sombra aumenta a família de Holm do placar. Se a decisão for entrar, convém um novo
  pré-registro com o CRPS por IC (ou o CRPS com a forma própria da variante).

Commits: pré-registro e linha H48 do ledger `751c987`; script e teste `e3fc301`; ambos
anteriores ao resultado.
