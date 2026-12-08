# Conformal escalado pela sensibilidade da curva de potência (horas de rampa)

Registrado em 2026-10-17, **antes de qualquer execução** das variantes (o commit deste
arquivo precede o do código e o do resultado). Hipótese H51 do
`docs/results/hypothesis_ledger.md`. Protocolo de medição: `config/eval_protocol.toml` v2
(sha256 `54ee566745ae87751573f52fc7798f6f3b58395a0923c50f89719a94ef736697`).

## Pré-registro

### Motivação (medições já feitas, em período já visto)

Em 2025-01-01 a 2026-10-12 a cobertura do intervalo de 80 % entregue (`MondrianMedian`,
60 resíduos por hora-alvo, ACI γ = 0,005) cai nas horas de rampa (decil superior de
|Δy em 3 h|): NE eólica 0,768, Cacimbas 0,682, Malhadinha 0,707 (contra ~0,80 geral).
Dois ataques já testados em `conformal_level.md` não resolveram: um grupo Mondrian pelo
|Δ| previsto do q50 não recupera a rampa e piora o Winkler; a escala por nível
√(l(1−l)) + 0,15 foi inconclusiva (rampa 0,768 / 0,682 / 0,707).

Hipótese física nova: o erro de potência ≈ (dP/dv) × erro do vento. Entre a velocidade de
entrada e a nominal a curva é íngreme, e um erro pequeno de vento vira um erro grande de
potência; as rampas de geração acontecem justamente aí. Um divisor de score proporcional a
essa sensibilidade deveria alargar a banda onde o erro é grande e estreitá-la onde a curva é
plana.

**O que já foi visto antes de escrever isto.** As coberturas de rampa acima e a motivação
(ponto anterior). Para fixar o piso abaixo, olhei a ordem de grandeza dos insumos
(inclinação, σ do vento e o produto), nunca cobertura nem Winkler da variante: o produto
(inclinação × σ entre modelos) tem mediana de 0,03 a 0,07 da capacidade nas três séries e
percentil 5 de 0,007 a 0,012; a inclinação vai de ~0,01 a ~0,13 da capacidade por m/s.

### Variantes

Ambas usam o `HeteroscedasticMedian` de `src/models/d1.py` com um `score_scale` novo e
opt-in (`column_scale` sobre uma coluna calculada só com o que se sabe na emissão); a
produção (`CALIBRATOR`, `make_calibrator`) não muda. O resíduo é dividido por `s` e o
offset é multiplicado de volta pelo `s` da linha emitida (como em `level_scale`).

* **(base)** o calibrador de produção da série, inalterado (`mondrian_median_aci`).
* **(a) `s_a = max(m × σ_mod, 0,02)`.** `m` é a inclinação normalizada da curva de
  potência na velocidade prevista; `σ_mod` é o desvio entre modelos de NWP no vento da hora.
* **(b) `s_b = max(m × σ_b, 0,02)`**, com `σ_b = √(σ_mod² + σ_fase²)`: combinação fixa
  (soma em quadratura) de (i) o desvio entre modelos e (ii) a incerteza de fase.

Definições (todas fixas a priori, sem ajuste no teste):

* **Vento.** Para cada modelo (GFS, IFS, ICON; colunas `nwp_`, `nwp_ifs_`, `nwp_icon_`
  `wind_speed_100m_<sítio>`, sem as `_next_`), `v_k` é a média sobre os sítios, em m/s
  (as colunas vêm em km/h: ÷ 3,6). `v̄` é a média dos três `v_k` (idêntica à
  `evaluation.baselines.nwp_feature` ÷ 3,6). O AIFS fica de fora: só cobre parte do
  período (as bases `aifs_d1` têm ~12,6 mil linhas contra ~17,6 mil), e uma escala que
  muda de definição no meio do período misturaria resíduos de escalas diferentes na mesma
  janela.
* **σ_mod** (i): desvio padrão populacional (ddof = 0) dos três `v_k` da hora.
* **σ_fase** (ii): `τ × |v̄(h₊) − v̄(h₋)| / (h₊ − h₋)`, com `τ = 1 h` (erro de tempo
  típico), `h₋ = max(h − 3, 0)`, `h₊ = min(h + 3, 23)`, os `v̄` da MESMA emissão
  (previstos, conhecidos na emissão). É a taxa de variação do vento previsto em ±3 h
  vezes um deslocamento de 1 h.
* **Inclinação `m`** (`power_curve_slope`): para o mês de cada emissão, uma regressão
  isotônica de `y / cap` em `v̄` (monótona não decrescente, sem ajuste), `cap` = a
  capacidade na emissão (coluna `scale` do cache nas séries NE, `capacity_mw` nas
  usinas, como em `conformal_level.md`), ajustada nas linhas com `target_time` anterior ao
  início do mês (expansiva por mês: o mês nunca vê a própria verdade, nem a das emissões
  cujos alvos D+1 caem nele). A curva é avaliada numa grade fixa de 0 a 25 m/s com passo
  de 0,5; a derivada é a diferença finita centrada de ±2 passos (±1 m/s; unilateral nas
  pontas) e interpolada linearmente em `v̄` da linha (vento ausente = mediana do
  treino). Unidade: fração da capacidade por m/s. Meses com menos de 24 linhas de treino
  ficam sem escala (NaN): são só o primeiro mês do aquecimento (2024-10).
* **Piso 0,02** (2 % da capacidade): com a inclinação típica da parte íngreme (~0,1 por
  m/s), equivale a não confiar numa incerteza de vento menor que ~0,2 m/s; abaixo disso o
  erro de potência é dominado por ruído que não vem do vento (medição, corte).
* Constantes fixas: grade 0–25 m/s passo 0,5; meia-largura 2 passos; piso 0,02; τ = 1 h;
  janela 60, γ = 0,005, α = 0,2 (as da produção).

### Dados e medição

* Período: emissões de 2025-01-01 a 2026-10-12 (desenvolvimento, **já visto**), com o
  aquecimento do calibrador de `eval_report.py`. O holdout prospectivo não é tocado.
* Séries: NE eólica, Cacimbas e Malhadinha (as eólicas de `eval_protocol.toml`,
  `series.ids`). A solar fica de fora: a hipótese é sobre a curva de potência eólica.
* Vento: `data/processed/operational_d1_preds_mnx_ne_eol_multi.parquet` (NE eólica) e
  `operational_d1_preds_plant_<usina>_week_d1.parquet` (usinas), casados pelas chaves
  (`issue_date`, `hour`) das linhas de `conformal_level.load_rows`. Os preditos
  walk-forward e a calibração dia a dia (`conformalize`, só alvos observados na emissão)
  são os de `conformal_level.py`.
* Linhas pontuadas: fase de desenvolvimento, `y` observado e intervalo finito na base e nas
  duas variantes, para comparar os três nas mesmas linhas. A base roda o aquecimento
  inteiro; as variantes só a partir de 2024-11 (sem curva em 2024-10), uma pequena
  desvantagem para elas no início de 2025, que será relatada.
* **Métricas primárias**: (i) cobertura do intervalo de 80 % nas horas de rampa
  (`ramp_mask`, decil superior de |Δy em 3 h|, como o protocolo, sobre as linhas que têm
  mudança em 3 h no dia); (ii) interval score geral = Winkler α = 0,2,
  `(hi−lo) + (2/α)(lo−y)⁺ + (2/α)(y−hi)⁺`, média sobre todas as linhas pontuadas.
* Mudança do Winkler relatada como % da média da base (variante − base; negativo =
  melhor). IC 95 %: bootstrap de blocos móveis de 7 dias sobre a diferença média diária,
  2000 reamostragens, semente 0. A mudança de cobertura (variante − base, em pontos) tem IC
  pelo mesmo bootstrap de blocos de 7 dias sobre os dias (cobertura recalculada em cada
  reamostra).
* **Teste e Holm.** DM-HLN diário (lag 6, h = 1, como o protocolo; bilateral) sobre a
  diferença diária de Winkler. **Holm sobre a família de 6 testes** (3 séries × 2
  variantes), `holm_adjust` com m = 6.
* Diagnósticos descritivos, sem critério: cobertura geral e fora de rampa, largura média,
  pior mês, CRPS não é calculado.

### Critérios de aceitação

Aplicam-se a **cada** uma das três séries. Uma variante é "aceita" se, em todas elas:

1. cobertura nas horas de rampa ≥ 0,77 (estimativa pontual);
2. interval score geral não pior: o limite superior do IC 95 % (blocos de 7 dias) da
   mudança do Winkler é ≤ +0,5 %;
3. cobertura geral de 80 % dentro de 0,80 ± 0,02 (estimativa pontual em [0,78; 0,82]).

### Veredito e recomendação (regra fixada agora)

* **candidata a sombra**: aceita nas três séries.
* **rejeitada**: em qualquer série, o Winkler piora (mudança > 0) com p de Holm < 0,05; ou
  a NE eólica não ganha cobertura de rampa sobre a base (mudança pontual ≤ 0).
* **inconclusiva**: qualquer outro caso (por exemplo, cobertura de rampa melhor mas ainda
  abaixo de 0,77 numa série, ou IC do Winkler passando de +0,5 %).
* Se as duas variantes forem aceitas, a recomendação é (a), a mais simples, salvo se (b)
  tiver a cobertura de rampa mínima das três séries maior em mais de 0,01.

O período é de desenvolvimento: nenhum resultado aqui promove nada. "Candidata a sombra"
significa só entrar na sombra prospectiva; a promoção segue `config/eval_protocol.toml`
(`promotion`: ≥ 90 dias prospectivos, DM-HLN + Holm sobre o CRPS completo).

## Resultado

Gerado por `scripts/experiments/ramp_power_curve.py` em 2026-10-17. Período de desenvolvimento (2025-01-01 a 2026-10-12), **já visto**: evidência, não promoção. Variação = variante − base, em % da média da base (negativo = melhor). IC 95 %: blocos de 7 dias, 2000 reamostragens. p de Holm: família de 6 (3 séries × 2 variantes).

### Interval score (Winkler α = 0,2)

| série | variante | dias | Winkler base | Winkler Δ % [IC 95 %] | p Holm | piso ativo |
|---|---|---|---|---|---|---|
| NE eólica | (a) | 646 | 7020.61 MW | +20.05 [+17.62; +22.51] | 0.000 | 13 % |
| NE eólica | (b) | 646 | 7020.61 MW | +16.99 [+14.73; +19.23] | 0.000 | 7 % |
| Cacimbas | (a) | 647 | 59.08 MW | +22.87 [+19.48; +26.48] | 0.000 | 14 % |
| Cacimbas | (b) | 647 | 59.08 MW | +21.38 [+18.07; +24.79] | 0.000 | 10 % |
| Malhadinha | (a) | 647 | 16.17 MW | +21.42 [+18.47; +24.20] | 0.000 | 15 % |
| Malhadinha | (b) | 647 | 16.17 MW | +20.73 [+17.94; +23.44] | 0.000 | 12 % |

### Cobertura do intervalo de 80 %

| série | calibrador | geral | rampa [IC 95 %] | Δ rampa vs base (pp) [IC 95 %] | fora de rampa | pior mês | largura (MW) | horas de rampa |
|---|---|---|---|---|---|---|---|---|
| NE eólica | base | 0.803 | 0.766 |  | 0.806 | 0.642 | 5032.3 | 1348 |
| NE eólica | (a) | 0.798 | 0.777 [0.746; 0.809] | +1.2 [-1.6; +4.1] | 0.802 | 0.639 | 6291.4 | 1348 |
| NE eólica | (b) | 0.798 | 0.783 [0.750; 0.816] | +1.8 [-0.9; +4.5] | 0.799 | 0.635 | 6091.6 | 1348 |
| Cacimbas | base | 0.803 | 0.679 |  | 0.817 | 0.686 | 44.0 | 1350 |
| Cacimbas | (a) | 0.801 | 0.727 [0.690; 0.762] | +4.8 [+2.2; +7.7] | 0.809 | 0.690 | 54.8 | 1350 |
| Cacimbas | (b) | 0.802 | 0.727 [0.691; 0.760] | +4.9 [+2.2; +7.8] | 0.810 | 0.671 | 54.1 | 1350 |
| Malhadinha | base | 0.807 | 0.702 |  | 0.818 | 0.642 | 11.7 | 1350 |
| Malhadinha | (a) | 0.797 | 0.726 [0.693; 0.756] | +2.4 [-2.0; +6.3] | 0.805 | 0.704 | 14.5 | 1350 |
| Malhadinha | (b) | 0.798 | 0.730 [0.696; 0.759] | +2.7 [-1.6; +6.5] | 0.805 | 0.706 | 14.4 | 1350 |

### Diagnóstico descritivo (acrescentado depois do veredito, sem critério)

Correlação de Spearman entre o erro absoluto da mediana (|y − q50| / capacidade) e cada componente da escala, em todas as linhas pontuadas / só nas horas de rampa. Se a hipótese física valesse, `pc_a` e `pc_b` teriam correlação positiva clara.

| série | inclinação | σ modelos | σ fase | pc_a | pc_b |
|---|---|---|---|---|---|
| NE eólica | +0.10 / +0.00 | +0.02 / -0.15 | -0.06 / -0.24 | +0.04 / -0.15 | +0.03 / -0.18 |
| Cacimbas | +0.06 / -0.13 | +0.14 / +0.14 | -0.03 / -0.28 | +0.16 / +0.02 | +0.15 / -0.04 |
| Malhadinha | +0.08 / +0.10 | +0.20 / +0.08 | -0.12 / -0.26 | +0.20 / +0.12 | +0.19 / +0.10 |

### Veredito contra o pré-registro

* **(a): rejeitada.**
  * não atende: NE eólica: IC do Winkler passa de +0,5 % ([+17.62; +22.51])
  * não atende: NE eólica: Winkler piora +20.05 % com p Holm 0.000
  * não atende: Cacimbas: cobertura em rampa 0.727 < 0,77
  * não atende: Cacimbas: IC do Winkler passa de +0,5 % ([+19.48; +26.48])
  * não atende: Cacimbas: Winkler piora +22.87 % com p Holm 0.000
  * não atende: Malhadinha: cobertura em rampa 0.726 < 0,77
  * não atende: Malhadinha: IC do Winkler passa de +0,5 % ([+18.47; +24.20])
  * não atende: Malhadinha: Winkler piora +21.42 % com p Holm 0.000
* **(b): rejeitada.**
  * não atende: NE eólica: IC do Winkler passa de +0,5 % ([+14.73; +19.23])
  * não atende: NE eólica: Winkler piora +16.99 % com p Holm 0.000
  * não atende: Cacimbas: cobertura em rampa 0.727 < 0,77
  * não atende: Cacimbas: IC do Winkler passa de +0,5 % ([+18.07; +24.79])
  * não atende: Cacimbas: Winkler piora +21.38 % com p Holm 0.000
  * não atende: Malhadinha: cobertura em rampa 0.730 < 0,77
  * não atende: Malhadinha: IC do Winkler passa de +0,5 % ([+17.94; +23.44])
  * não atende: Malhadinha: Winkler piora +20.73 % com p Holm 0.000

Controle: o `HeteroscedasticMedian` sem opção e com escala constante 1 reproduz o calibrador de produção bit a bit: NE eólica (padrão sim, constante sim), Cacimbas (padrão sim, constante sim), Malhadinha (padrão sim, constante sim).

### Leitura e recomendação

**Veredito: as duas variantes são rejeitadas** (pré-registro `28e04cf`, código e testes
`58bdcc7`, antes de rodar). Em todas as séries o interval score piora entre 17 % e 23 %,
com IC 95 % inteiro acima de +14 % e p de Holm < 0,001; a regra de rejeição dispara em
(a) e (b) nas três séries. A NE eólica ganha cobertura de rampa sobre a base (+1,2 pp em
(a), +1,8 pp em (b), IC incluindo 0) e passa de 0,77; Cacimbas (0,727) e Malhadinha
(0,726 e 0,730) continuam abaixo.

* **O ganho de cobertura de rampa é pequeno e caro.** Só Cacimbas tem Δ com IC acima de 0
  (+4,8 pp); NE eólica e Malhadinha têm IC que inclui 0. A banda média fica 21 % a 25 %
  mais larga com a mesma cobertura geral (0,80), ou seja, a escala redistribui largura
  mal: alarga onde o erro não é maior.
* **A hipótese física não encontra sinal nos dados.** No diagnóstico descritivo
  (acrescentado depois de ver o veredito, sem critério), a correlação de Spearman entre o
  erro absoluto da mediana e a escala (`pc_a`, `pc_b`) é de +0,03 a +0,20 no geral e de
  −0,18 a +0,12 nas horas de rampa. Na rampa, o σ de fase (variação do vento previsto em
  ±3 h) tem correlação **negativa** com o erro (−0,24 a −0,28). A inclinação, sozinha,
  quase não varia na NE eólica (vento médio regional alisa a curva: percentis 5 a 95 de
  0,078 a 0,126 por m/s) e tem |ρ| ≤ 0,13. O desacordo entre GFS, IFS e ICON diz
  pouco sobre o erro da mediana já corrigida pelo modelo; um divisor ruidoso com pouco
  sinal só infla a dispersão dos scores e, com ela, a largura do quantil.
* **O que isto não mostra.** Só testa as duas formas pré-registradas (σ entre modelos,
  σ de fase com τ = 1 h, piso 0,02 ativo em 7 % a 15 % das linhas), no período já visto,
  sem o CRPS (não pré-registrado nesta rodada). O piso e τ não foram ajustados e não há
  motivo para ajustá-los: com correlação tão baixa, mexer neles é busca de sorte no
  teste. As variantes começam a calibrar em 2024-11 (sem curva em 2024-10) contra o
  aquecimento inteiro da base, uma pequena desvantagem que não explica +20 %.

**Recomendação.** Não levar para a sombra e fechar H51 como rejeitada. Não iterar sobre
piso, τ ou grade. A cobertura baixa nas rampas (0,68 a 0,77) parece ser erro de fase que o
NWP não antecipa (o σ de fase não ajuda), melhor reportado como risco condicional
conhecido do que corrigido por escala. Controle: o `HeteroscedasticMedian` sem opção e com
escala constante 1 reproduz o calibrador de produção bit a bit nas três séries (acima).
