# Rampas da eólica: o erro está na fase (hora), não no tamanho?

Registrado em 2026-10-18, **antes de qualquer execução** da parte (a): o código do
experimento e o resultado não existiam quando este texto foi escrito. Hipótese H52 do
`docs/results/hypothesis_ledger.md`. Protocolo de medição: `config/eval_protocol.toml` v3.

## Pré-registro

### Motivação (o que já foi visto antes de escrever isto)

Em 2025-01-01 a 2026-10-12 a cobertura do intervalo de 80 % cai nas horas de rampa (decil
superior de |Δy em 3 h|): NE eólica 0,766, Cacimbas 0,679, Malhadinha ~0,70
(`ramp_power_curve.md`, `conformal_level.md`). Dois ataques ao tamanho do erro (escala do
conformal por nível de geração; escala pela sensibilidade da curva de potência) falharam. O
`wind_events.md` mostra que, quando o alerta de rampa acerta o dia, o horário cai dentro de
±3 h em 73 % a 100 % dos casos, o que sugere erro de fase. **Nenhum deslocamento, nenhuma
métrica com tolerância de fase e nenhum resultado de ensemble foi calculado** antes deste
registro.

### Hipótese H52

* **(a)** O erro da mediana nas horas de rampa vem em boa parte de um deslocamento de fase:
  deslocar a previsão no tempo em ±1..3 h, com o deslocamento escolhido só em dados de
  treino (alvos já realizados), reduz o erro nas horas de rampa sem piorar o resto.
* **(b)** A dispersão dos ensembles arquivados (GEFS, IFS ENS, AIFS ENS) indica quando a
  rampa é incerta. Só pré-registrada aqui; sem resultado.

### Parte (a): operacionalização

**Desvio declarado em relação ao enunciado.** A hipótese fala em deslocar as entradas de NWP.
Retreinar o modelo com as 7 versões deslocadas, mês a mês, nas 3 séries, é um custo que este
estudo não assume. Aqui o deslocamento é aplicado à **saída**: a mediana do modelo de
produção (walk-forward), `q0.5` das linhas de `conformal_level.load_rows`, é deslocada no
tempo. Se o modelo for aproximadamente equivariante no tempo, é o mesmo efeito; se não for,
uma rejeição aqui **não** rejeita o deslocamento das entradas. O resultado vale só para a
saída.

**Deslocamento.** Para `s ∈ S = {−3, −2, −1, 0, +1, +2, +3}` (horas), a previsão deslocada
da hora-alvo `h` é `ŷ_s(h) = q0.5(h − s)` da **mesma emissão** (s > 0 atrasa a previsão:
usa a hora anterior; s < 0 a adianta: usa a seguinte). Só se avaliam as horas-alvo
`h ∈ [3, 20]`, para as quais os 7 deslocamentos existem na mesma emissão; as horas 0–2 e
21–23 ficam fora de **todos** os braços (ficam fora também as rampas dessas horas; é um
limite declarado). Nada de dado de outra emissão ou de hora futura ao momento de emissão é
usado: a previsão é um vetor de 24 horas já emitido.

**Escolha do deslocamento (só treino).** Para cada mês-alvo `m` de 2025-01 a 2026-10, o
deslocamento `s*(m)` é o `s ∈ S` que minimiza o erro quadrático médio, normalizado pela
capacidade (`(y − ŷ_s)/cap`), nas **horas de rampa do treino**: linhas (aquecimento 2024-10
em diante, mais os meses anteriores) com `target_time` estritamente anterior ao início de
`m`, `h ∈ [3, 20]`. A rampa do treino usa `evaluation.probabilistic.ramp_mask` (decil
superior de |Δy em 3 h|) calculada **só sobre as linhas de treino**, para o limiar não ver o
futuro. Empate: menor |s|, depois menor s. Com menos de 100 linhas de rampa no treino,
`s* = 0`. A escolha usa a rampa porque a hipótese é sobre as horas de rampa.

**Medição.**

* Período de avaliação: emissões 2025-01-01 a 2026-10-12 (`holdout.development`, **já visto**
  por muitos estudos). Fora da amostra no sentido do deslocamento: `s*(m)` nunca vê alvos
  do próprio mês nem posteriores. O holdout prospectivo (a partir de 2026-10-13) tem
  poucos dias (n < 90) e não é tocado: **este resultado é descritivo e não promove nada**.
* Séries: NE eólica, Cacimbas, Malhadinha. A solar não entra (a hipótese é sobre rampas
  de vento).
* Horas de rampa na avaliação: `ramp_mask` do protocolo (`ramp_quantile` 0,9, `ramp_horizon_hours` 3)
  sobre todas as linhas da fase de desenvolvimento, depois restrita a `h ∈ [3, 20]`. Horas
  de não rampa: as demais de `h ∈ [3, 20]`.
* Perda: `((y − ŷ)/cap)²`, `cap` = capacidade da linha (a de `load_rows`). Braços: `ŷ_0`
  (produção) e `ŷ_{s*(m)}`.
* **Métrica primária.** Mudança do RMSE nas horas de rampa, deslocado contra `s = 0`, em %
  do RMSE de `s = 0` (negativo = melhor). IC 95 %: bootstrap de blocos móveis de 7 dias
  sobre os dias de emissão (raiz da razão das somas, recalculada em cada reamostra), 2000
  reamostragens, semente 0 (`BLOCK`, `N_BOOT`, `SEED` de `conformal_level.py`).
* **Teste e correção.** DM-HLN diário (lag 6, h = 1, bilateral; `dm_test_by_day`) sobre a
  diferença de perda quadrática nas horas de rampa, uma por série. **Holm com m = 3** (3 séries
  × 1 teste), na **família descritiva** do protocolo (`holm.descriptive`): em
  desenvolvimento isto nunca promove.
* **Condição de não piora.** Mudança do RMSE nas horas de não rampa, mesmo IC.
* Secundárias, descritivas e sem critério: mudança por metade do período (2025; 2026), a
  distribuição de `s*(m)` e a fração de meses com `s* = 0`, e a métrica com tolerância de
  fase abaixo.
* **Métrica com tolerância de fase (secundária, descritiva).** Para `k ∈ {1, 2, 3}`, o
  erro quadrático mínimo por linha sobre `|s| ≤ k`, e a parcela do erro que some,
  `1 − MSE_tol(k)/MSE_0`, nas horas de rampa e nas de não rampa. Atenção: o mínimo é
  escolhido com o `y` da própria hora (oráculo), nunca é maior que `MSE_0` e cai mecanicamente
  mais onde `y` varia muito; por isso não entra no veredito. Leitura pré-fixada: o erro de
  rampa é "majoritariamente de fase" só se a parcela em `k = 2` nas horas de rampa for ≥ 0,40
  **e** superar a das horas de não rampa em ≥ 0,15.
* Não calculado: erro de timing do evento de rampa (instante do máximo da variação); fica
  para outro estudo.

### Critérios de aceitação da parte (a)

Aplicam-se a **cada** uma das três séries. A parte (a) **passa** se, em todas:

1. mudança do RMSE de rampa ≤ −3,0 % (estimativa pontual) e limite superior do IC 95 % < 0;
2. mudança do RMSE de não rampa com limite superior do IC 95 % ≤ +0,5 %;
3. p de Holm (m = 3) do DM-HLN de rampa < 0,05.

Caso contrário a parte (a) é **rejeitada**. Só há esses dois veredictos. Exigir as três
séries é uma escolha a priori: um deslocamento que funciona só numa série não é uma
característica do vento do NE. Um "passou" aqui significa só "digno de testar com as
entradas de NWP deslocadas e depois na sombra prospectiva", nunca promoção.

### Parte (b): ensembles (só pré-registro, sem resultado)

* **Dados.** `data/nwp_ensembles/<D>.parquet`, só `kind == "forecast"` (as emissões ao vivo; as
  linhas `stitched_history` não são a previsão que existia em D e ficam fora). Em
  2026-10-18 há **1** dia ao vivo (2026-10-17); os demais arquivos são históricos costurados.
* **Indicador.** Para cada emissão D, hora-alvo `h` de D+1 e série (Cacimbas e Malhadinha: os
  sítios `cacimbas` e `malhadinha`; NE eólica: média sobre `fortaleza`, `mossoro`, `caetite`),
  `u(D, h)` = desvio padrão, entre todos os membros de GEFS, IFS ENS e AIFS ENS (cada modelo
  pesa igual: média dos três desvios por modelo), da variação do vento a 100 m em 3 h,
  `v(h) − v(h−3)`, da mesma emissão, com `h ∈ [3, 23]`.
* **Critério.** Nas horas de rampa realizadas (mesma definição do protocolo, limiar do período
  de desenvolvimento), a correlação de Spearman entre `u` e o erro absoluto da mediana
  normalizado pela capacidade, `ρ_ens`, deve ser > 0 com o limite inferior do IC 95 % (blocos
  de 7 dias, 2000 reamostragens, semente 0) > 0 **e** superar o `ρ_det` do controle, em ≥ 2
  das 3 séries, por pelo menos 0,05 pontos de correlação com o limite inferior do IC da
  diferença > 0. O controle `ρ_det` usa a dispersão entre os modelos determinísticos
  (`σ_mod`, GFS, IFS, ICON: desvio padrão da variação de 3 h entre eles), que já está
  disponível sem ensembles; o ensemble só interessa se acrescenta a ela.
* **Teste e família.** Spearman bilateral por série contra 0, e a diferença `ρ_ens − ρ_det`
  por série: 6 testes na **família descritiva**, Holm com m = 6, α = 0,05. A promoção de
  qualquer uso do indicador (por exemplo, alargar o intervalo quando `u` é alta) é outra
  hipótese, na família de promoção, e só existe depois desta.
* **Data de avaliação.** **2027-01-20**, ou, se nessa data houver menos de **90** dias de
  emissão ao vivo (`kind == "forecast"`) com as 24 horas-alvo de D+1 publicadas, o primeiro dia
  em que houver, sem avaliação intermediária. Com a emissão diária sem falhas desde
  2026-10-17, o 90.º dia é 2027-01-14; a folga até 2027-01-20 cobre a defasagem de publicação.
  Antes disso, nenhum resultado é calculado nem olhado.
* **Número declarado.** 6 testes; 0 comparações de veredito contadas até a avaliação.

### Hipóteses vizinhas já contadas

H51 (escala do conformal pela curva de potência, `ramp_power_curve.md`) e H40 (grupo
Mondrian de rampa, `conformal_level.md`) atacaram o tamanho do erro e foram rejeitadas.
H52 ataca a fase e conta como família nova.

## Reprodução

```
PYTHONPATH=src:scripts:scripts/experiments python scripts/experiments/ramp_phase.py
```

## Resultado

Gerado por `scripts/experiments/ramp_phase.py` em 2026-10-18. Período de desenvolvimento (2025-01-01 a 2026-10-12), **já visto**: descritivo, não promove. Deslocamento aplicado à saída (`q0.5`), escolhido por mês com os alvos anteriores ao mês. Mudança = deslocado − sem deslocamento, em % do RMSE (negativo = melhor), RMSE normalizado pela capacidade. IC 95 %: blocos de 7 dias, 2000 reamostragens. p de Holm: m = 3, família descritiva.

### Veredito da parte (a): **rejeitada**

* NE eólica: RMSE fora da rampa +14.59 % com limite superior +17.77 > 0.5
* Cacimbas: RMSE fora da rampa +30.57 % com limite superior +36.38 > 0.5
* Malhadinha: RMSE fora da rampa +39.97 % com limite superior +48.39 > 0.5

### RMSE do q0,5 deslocado contra o sem deslocamento

| série | dias | horas de rampa | RMSE rampa (sem desloc.) | RMSE rampa (desloc.) | Δ rampa % [IC 95 %] | p DM-HLN | p Holm | horas fora da rampa | Δ fora % [IC 95 %] | 2025 / 2026 (rampa) |
|---|---|---|---|---|---|---|---|---|---|---|
| NE eólica | 646 | 1344 | 0.1161 | 0.0995 | -14.32 [-17.07; -11.18] | 0.0000 | 0.0000 | 10191 | +14.59 [+11.42; +17.77] | -15.38 / -12.79 |
| Cacimbas | 647 | 1045 | 0.3073 | 0.2522 | -17.91 [-22.71; -12.72] | 0.0000 | 0.0000 | 10508 | +30.57 [+24.56; +36.38] | -20.33 / -12.22 |
| Malhadinha | 647 | 1114 | 0.2941 | 0.2111 | -28.22 [-33.24; -22.91] | 0.0000 | 0.0000 | 10439 | +39.97 [+31.52; +48.39] | -29.62 / -25.32 |

### Deslocamento escolhido por mês (só treino)

| série | meses com s* = 0 | s* por mês (2025-01 em diante) |
|---|---|---|
| NE eólica | 0 % | -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 |
| Cacimbas | 0 % | -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 |
| Malhadinha | 0 % | -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 -3 |

### Métrica com tolerância de fase (descritiva, oráculo, não entra no veredito)

Parcela do erro quadrático que some quando cada hora pode escolher o melhor deslocamento com |s| ≤ k.

| série | k | rampa | fora da rampa | diferença | leitura pré-fixada (k = 2: rampa ≥ 0,40 e diferença ≥ 0,15) |
|---|---|---|---|---|---|
| NE eólica | 1 | 0.518 | 0.427 | +0.091 |  |
| NE eólica | 2 | 0.676 | 0.589 | +0.086 | não |
| NE eólica | 3 | 0.726 | 0.662 | +0.064 |  |
| Cacimbas | 1 | 0.268 | 0.300 | -0.032 |  |
| Cacimbas | 2 | 0.442 | 0.473 | -0.031 | não |
| Cacimbas | 3 | 0.559 | 0.574 | -0.015 |  |
| Malhadinha | 1 | 0.365 | 0.310 | +0.056 |  |
| Malhadinha | 2 | 0.551 | 0.487 | +0.064 | não |
| Malhadinha | 3 | 0.662 | 0.593 | +0.069 |  |

### Pós-hoc (adicionado depois do veredito; sem critério)

A máscara de rampa do protocolo usa o `y` realizado: seleciona as horas em que o `y` já mudou, e uma previsão adiantada se aproxima delas por construção. Os mesmos deslocamentos, em todas as horas e numa máscara conhecida na emissão (decil superior de |q(h) − q(h−3)| da própria previsão):

| série | recorte | linhas | Δ RMSE % [IC 95 %] |
|---|---|---|---|
| NE eólica | todas as horas | 11535 | +10.12 [+7.60; +12.73] |
| NE eólica | rampa prevista (emissão) | 1338 | +10.45 [+6.41; +15.96] |
| NE eólica | fora da rampa prevista | 10197 | +10.08 [+7.38; +12.73] |
| Cacimbas | todas as horas | 11553 | +21.69 [+16.63; +26.88] |
| Cacimbas | rampa prevista (emissão) | 1002 | +24.94 [+15.25; +34.59] |
| Cacimbas | fora da rampa prevista | 10551 | +21.25 [+16.32; +26.49] |
| Malhadinha | todas as horas | 11553 | +29.33 [+22.96; +35.63] |
| Malhadinha | rampa prevista (emissão) | 1081 | +15.48 [+8.71; +22.31] |
| Malhadinha | fora da rampa prevista | 10472 | +31.17 [+23.79; +39.00] |
