# Por que o refit mensal não absorve o viés da mediana da eólica do NE

Diagnóstico (2026-10-18), sem mudança de produção. Reproduzir:
`PYTHONPATH=src:scripts python scripts/experiments/wind_bias_drift.py [--recompute]` (teste:
`tests/experiments/test_wind_bias_drift.py`; só lê caches locais, sem Open-Meteo; o `--recompute`
refaz 7 walk-forwards só da mediana, ~12 min). Continua `median_reliability.md`.

> **Correção de 2026-10-24:** a linha `capacidade do arquivo SIGA por linha` (e o trecho do arquivo ANEEL "14,6 GW") abaixo vêm de um erro de código e estão superados; ver a seção "Correção de 2026-10-24" antes da saída do script. O resto não muda.

## Veredito

**A causa principal é a normalização por `scale`, não a janela, o corte nem o NWP.** O modelo
aprende `y / scale` e devolve `árvore(x / scale) × scale` com `scale` = máximo móvel de 365 dias da
geração ONS (`src/data/operational.py:163-165`; alvo em `src/models/d1.py:180`, features em `:133`,
saída em `:316`). Essa escala cresce (21,2 → 22,9 GW, +8 % no período de teste) enquanto a energia
realizada por unidade de vento NWP **não** cresce (o corte absorve a expansão). Na hora do teste a saída
é multiplicada por uma escala em média **7,5 % acima** da média das linhas de treino (2025 em diante),
e o refit mensal não corrige isso: ele reaprende com a mesma normalização. É um defeito de
projeto (suposição "saída proporcional à escala" falsa sob corte), não um erro de código.

Contrafactual (mesmo walk-forward mensal, só a mediana, só `scale` muda; 2025 em diante):

| `scale` | crescimento da escala | P(y ≤ q50) 2025 / 2026 | viés | RMSE |
|---|---|---|---|---|
| produção (máx. móvel 365 d) | ~+8 % | 0,585 / 0,649 | −4,6 % | 2113 MW |
| capacidade do arquivo SIGA por linha | +26 % | 0,639 / 0,751 | −7,4 % | 2270 MW |
| capacidade linear 30,3 → 32,3 GW | +6,6 % | 0,481 / 0,595 | −1,7 % | 2070 MW |
| **constante (= sem normalização)** | 0 | **0,449 / 0,529** | **+0,1 %** | **2054 MW (−2,8 %)** |

Dose-resposta monotônica: quanto mais rápido a escala cresce, maior o viés. As árvores com `scale`
constante são invariantes à constante, então esse braço é o modelo em MW bruto.

## O que cada hipótese deu

* **Escala / capacidade (H1): confirmada**, acima. A capacidade real (30,3 → 32,3 GW, +6,6 %) também
  não serve de escala: bias −1,7 %. O arquivo ANEEL local (`aneel_siga_ne.parquet`) soma só 14,6 GW
  (kW) e cresce 26 %, não é a série da referência; o braço dele é só um limite superior da dose.
* **Corte crescente no alvo (H2): é a razão de a escala não valer, mas sozinho explica pouco do nível.**
  O corte médio sobe de 1159 MW (out–dez/2024) para 2939 (2025) e 2978 MW (2026): sobe uma vez, depois
  fica. A regressão mensal do viés sobre a deriva do corte (corte do mês − corte médio do treino) dá
  inclinação 0,11 e r = 0,34 (n = 25): fraca. O corte explica o **resíduo diurno** que sobra sem
  escala: P(y ≤ q50) 0,597 de dia (06–17 h) contra 0,370 à noite (corte de 31–36 % do potencial de dia
  contra 7–9 % à noite, `median_reliability.md`).
* **Janela de treino (H3): pouca coisa por si só.** 365 dias: 0,580 / 0,633 (≈ expansiva, RMSE −2,3 %).
  Janelas curtas (180 e 90 dias) zeram o viés (P 0,45–0,51) mas custam RMSE (+3 % e +8 %): elas
  aproximam a escala média do treino da escala do teste, o mesmo mecanismo. Dentro da amostra o modelo
  é calibrado (P = 0,511 nos últimos 30 dias de treino) e fora é 0,600: não é overfitting, é mudança
  de regime entre o treino e a semana seguinte.
* **NWP em 2024-03 (H4): não testável e sem sinal.** O treino só começa em 2024-03-01 (início do
  arquivo de vento 100 m, `NWP_TRAIN_START`), então nenhuma linha anterior à mudança entra. A energia
  por quartil de vento NWP (dia, tabela abaixo) cai 7 a 9 % de 2025H1 para 2026H1 nos quartis Q3 e Q4 e
  2026H2 fica igual a 2025H2: coerente com corte e sazonalidade, não com degrau de NWP.

## O que a correção mudaria (NÃO aplicada: mudar o modelo servido exige o gate e a política)

Trocar a normalização por uma constante por ajuste (MW bruto, ou a referência fixa do NE) em
`D1QuantileModel._design`, `fit` e `predict`. No backtest descritivo acima: viés −4,6 % → +0,1 %,
RMSE da mediana −2,8 %, P(y ≤ q50) 0,585/0,649 → 0,449/0,529 (média 0,49). Custos e dúvidas: (1) a
motivação original da escala ("as árvores nunca extrapolam além da capacidade vista") volta: em MW
a árvore não passa do máximo de treino (~22 GW); (2) a noite passa a subprever (P 0,370); (3) o
efeito é do q0.1 e q0.9 também (não medidos aqui) e o conformal teria de ser recalibrado; (4) uma só
janela de 22 meses. Precisa de sombra prospectiva (como a `ne_bias`) antes de qualquer promoção.

## Correção de 2026-10-24

**Bug.** `aneel_siga_ne.parquet` já é **cumulativo** (MW em operação a partir de cada data; a última linha, 2026-08-28, tem EOL = 32 604,653 MW = o total do NE). `install_capacity` fazia `.sum()` das linhas com `date <= dia` e `row_capacity` (braço `scale_cap`) fazia `groupby(...).sum().cumsum()`: somavam um cumulativo e inflavam a capacidade (soma de 14,6 GW em 2026-10 contra os 32,6 GW reais, e crescimento de +26 % contra +9,3 %). O veredito acima leu isso como "o arquivo ANEEL local soma só 14,6 GW (kW)": era a soma dupla, não a unidade nem o arquivo. Os outros braços (`base`, `scale_lin`, `scale_flat`, janelas) não usam o arquivo e não mudam.

**Correção.** Commit `577d975` (branch `worktree-agent-a1292eb46a7be155a`, ainda sem push): o valor da última linha com `date <= dia` (degrau, `ffill`), a mesma regra de `standard_metrics.siga_capacity`. Teste novo contra um oráculo à mão (tabela cumulativa de 3 datas, 100/150/180 MW, capacidade esperada em 4 dias): vermelho antes (`250.0 != 150.0`; `[100, 100, 250, 430] != [100, 100, 150, 180]`), verde depois. Os testes antigos do arquivo afirmavam a soma errada e foram trocados.

**Re-execução** (2026-10-24, `--recompute`, `NEML_NWP_OFFLINE=1`, sockets recusados, `nice -n 15`, LightGBM com 1 thread). Todo o resto da saída é idêntico ao registro antigo (diff linha a linha: só mudam a linha de capacidade da H1 e o braço `scale_cap`), o que também confirma o determinismo contra a execução anterior.

Capacidade EOL em operação (MW): 2024-10-01 **29 820**, 2025-10-01 **32 070**, 2026-10-01 **32 600** (antes: 11,55 / 13,60 / 14,57 GW).

| braço (2025 em diante) | crescimento da escala | P(y ≤ q50) 2025 / 2026 | P dia / noite | viés | RMSE |
|---|---|---|---|---|---|
| produção (máx. móvel 365 d) | ~+8 % | 0,585 / 0,649 | 0,699 / 0,527 | −4,6 % | 2113 MW |
| `scale_cap` ANTES (soma dupla) | +26 % | 0,639 / 0,751 | 0,740 / 0,635 | −7,4 % | 2270 MW |
| **`scale_cap` DEPOIS (degrau SIGA)** | **+9,3 %** | **0,523 / 0,633** | **0,671 / 0,470** | **−3,2 %** | **2056 MW** |
| capacidade linear 30,3 → 32,3 GW | +6,6 % | 0,481 / 0,595 | 0,637 / 0,423 | −1,7 % | 2070 MW |
| constante (= sem normalização) | 0 | 0,449 / 0,529 | 0,597 / 0,370 | +0,1 % | 2054 MW |

**A conclusão mudou?** O veredito central **não muda**: a normalização por escala que cresce é o que gera o viés, e só a escala constante o zera (+0,1 %, RMSE 2054 MW, o menor). O que muda:

1. **Retirada:** a frase "o braço dele é só um limite superior da dose" e o "+26 %" do arquivo. O arquivo é a série da referência (32,6 GW), não um proxy defeituoso.
2. **A dose-resposta deixa de ser monotônica.** Ordenando por crescimento da escala: 0 → +0,1 %; +6,6 % → −1,7 %; +8 % → −4,6 %; +9,3 % → −3,2 %. A capacidade real cresce mais que a escala de produção e dá menos viés (−3,2 % contra −4,6 %). Fica a afirmação mais fraca: toda escala que cresce dá viés negativo (−1,7 % a −4,6 %) e só a constante dá zero; a ordem entre as três escalas crescentes não segue só o crescimento (com 22 meses e um walk-forward por braço, não há como separar o nível da escala do seu crescimento).
3. **A capacidade real não é pior que a escala de produção:** RMSE 2056 contra 2113 MW (−2,7 %), quase igual ao da constante (2054). O viés dela (−3,2 %) ainda é o de uma escala que cresce; a frase "a capacidade real também não serve de escala" vale pelo viés, não pelo RMSE.
4. A correção proposta (escala constante por ajuste) segue a mesma, e nenhum outro documento ou script cita o braço `scale_cap` (`rg`).

Reproduzir: `NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments python scripts/experiments/wind_bias_drift.py --recompute`. A saída completa abaixo é a antiga, mantida como registro; as duas linhas que mudam estão na tabela acima.

# Saída do script

## Reprodução: braço base x q0.5 em cache

17622 linhas, |base - cache|: média 11.2 MW, mediana 0.0 MW, máx 1884 MW (o cache é de uma versão anterior dos dados; P e viés abaixo batem com ele)

## H1 escala / capacidade

soma acumulada do arquivo ANEEL SIGA (kW; o total de 14,6 GW não bate com a referência de ~32 GW): 2024-10-01: 11.55 GW, 2025-10-01: 13.60 GW, 2026-10-01: 14.57 GW
scale servido (máx. móvel 365 d da geração ONS, MW): 2024-12 22145, 2025-10 22912, 2026-09 22873

## H1 + H3 braços (P(y<=q50), ideal 0,5)

|            |   P 2025 |   P 2026 |   P dia 06-17 (2025+) |   P noite (2025+) |   viés % (2025+) |   RMSE MW (2025+) |
|:-----------|---------:|---------:|----------------------:|------------------:|-----------------:|------------------:|
| base       |    0.585 |    0.649 |                 0.699 |             0.527 |           -4.631 |           2112.64 |
| scale_cap  |    0.639 |    0.751 |                 0.74  |             0.635 |           -7.401 |           2270.43 |
| scale_flat |    0.449 |    0.529 |                 0.597 |             0.37  |            0.084 |           2053.67 |
| scale_lin  |    0.481 |    0.595 |                 0.637 |             0.423 |           -1.747 |           2070.12 |
| win180     |    0.509 |    0.448 |                 0.538 |             0.427 |           -0.452 |           2173.11 |
| win365     |    0.58  |    0.633 |                 0.672 |             0.533 |           -4.143 |           2063.28 |
| win90      |    0.474 |    0.447 |                 0.517 |             0.408 |            0.447 |           2274.82 | 

## H2 corte crescente

| m       |     cut |     err |    P |   cut_train |   cut_drift |
|:--------|--------:|--------:|-----:|------------:|------------:|
| 2024-10 | 1344.35 |  417.69 | 0.56 |     1276.9  |       67.46 |
| 2024-11 | 1130.9  |  838.66 | 0.6  |     1297.87 |     -166.98 |
| 2024-12 | 1000.8  | -375.17 | 0.43 |     1279.66 |     -278.86 |
| 2025-01 |  714.01 | 1335.58 | 0.7  |     1251.41 |     -537.4  |
| 2025-02 | 3701.89 |  926.31 | 0.62 |     1201.97 |     2499.92 |
| 2025-03 | 1199.4  | -134.22 | 0.48 |     1393.75 |     -194.34 |
| 2025-04 |  846.3  | -389.28 | 0.44 |     1378.53 |     -532.24 |
| 2025-05 | 2289.46 |  875.14 | 0.68 |     1341.05 |      948.41 |
| 2025-06 | 2265.45 |  456.89 | 0.55 |     1405.39 |      860.06 |
| 2025-07 | 3149.23 |  808.59 | 0.65 |     1458.37 |     1690.86 |
| 2025-08 | 4139.97 |  767.73 | 0.64 |     1559.56 |     2580.42 |
| 2025-09 | 5048.97 |   41.56 | 0.46 |     1705.26 |     3343.71 |
| 2025-10 | 6378.9  | 1015.74 | 0.71 |     1878.51 |     4500.39 |
| 2025-11 | 3426.24 |   -3.09 | 0.53 |     2107.22 |     1319.02 |
| 2025-12 | 2112.43 |  334.61 | 0.56 |     2169.05 |      -56.62 |
| 2026-01 | 3262.69 |  188.68 | 0.58 |     2166.43 |     1096.26 |
| 2026-02 |  728.93 |  392.58 | 0.62 |     2214.84 |    -1485.91 |
| 2026-03 | 1116.18 |  156.19 | 0.55 |     2157.85 |    -1041.67 |
| 2026-04 | 2065.91 |  408.49 | 0.64 |     2115.42 |      -49.51 |
| 2026-05 | 2741.86 | 1112.09 | 0.76 |     2108.27 |      633.59 |
| 2026-06 | 2408.38 |  851.55 | 0.66 |     2132.17 |      276.21 |
| 2026-07 | 3984.58 | 1300.32 | 0.75 |     2141.89 |     1842.69 |
| 2026-08 | 4902.56 | 1036.11 | 0.74 |     2206.58 |     2695.98 |
| 2026-09 | 4310.68 |  690.73 | 0.6  |     2298.02 |     2012.66 |
| 2026-10 | 4256.67 |  378.15 | 0.48 |     2361.99 |     1894.69 | 

bias(q50-y, MW) = 428 + 0.11 x deriva do corte (MW); r = 0.34, n = 25 meses

corte médio (MW) 2024-10..12: 1159; 2025: 2939; 2026: 2978

## H3 dentro da amostra x fora da amostra

|                       |   2024-10 |   2024-11 |   2024-12 |   2025-01 |   2025-02 |   2025-03 |   2025-04 |   2025-05 |   2025-06 |   2025-07 |   2025-08 |   2025-09 |   2025-10 |   2025-11 |   2025-12 |   2026-01 |   2026-02 |   2026-03 |   2026-04 |   2026-05 |   2026-06 |   2026-07 |   2026-08 |   2026-09 |   2026-10 |
|:----------------------|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|
| p_in                  |     0.497 |     0.494 |     0.501 |     0.481 |     0.525 |     0.503 |     0.489 |     0.492 |     0.506 |     0.508 |     0.518 |     0.524 |     0.483 |     0.511 |     0.488 |     0.533 |     0.5   |     0.536 |     0.517 |     0.522 |     0.528 |     0.526 |     0.579 |     0.517 |     0.51  |
| P fora (mês seguinte) |     0.561 |     0.601 |     0.427 |     0.702 |     0.624 |     0.483 |     0.444 |     0.681 |     0.554 |     0.651 |     0.641 |     0.458 |     0.71  |     0.529 |     0.558 |     0.582 |     0.624 |     0.546 |     0.64  |     0.761 |     0.657 |     0.751 |     0.741 |     0.6   |     0.479 | 

média: dentro 0.511 (últimos 30 d do treino), fora 0.600

## H2b a escala (máx. móvel 365 d da geração ONS) multiplica a saída na hora do teste

|                                  |   2024-10 |   2024-11 |   2024-12 |   2025-01 |   2025-02 |   2025-03 |   2025-04 |   2025-05 |   2025-06 |   2025-07 |   2025-08 |   2025-09 |   2025-10 |   2025-11 |   2025-12 |   2026-01 |   2026-02 |   2026-03 |   2026-04 |   2026-05 |   2026-06 |   2026-07 |   2026-08 |   2026-09 |   2026-10 |
|:---------------------------------|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|
| scale_teste/scale_treino - 1 (%) |     10.79 |     13.78 |     12.55 |     11.14 |     10.01 |      9.17 |      8.39 |      7.76 |      7.19 |      6.72 |      6.31 |      7.91 |      9.13 |      8.62 |      8.19 |      7.78 |      7.41 |      7.1  |      6.8  |      6.52 |      6.26 |      6.03 |      5.8  |      5.42 |      4.17 |
| viés q50-y (% de y)              |      3.11 |      6.52 |     -3.18 |     18.82 |      8.94 |     -1.25 |     -4    |      6.51 |      3.29 |      5.65 |      5.28 |      0.26 |      6.93 |     -0.03 |      3.09 |      1.76 |      5.38 |      2.08 |      4.01 |      9.37 |      6.8  |      9.91 |      7.08 |      4.83 |      2.62 | 

viés % = 4.82 + -0.03 x razão-1 %; r = -0.02; razão média 2025+ = 7.45 %, viés médio 2025+ = 4.88 %

## H4 mapeamento NWP -> potência (y/escala por quartil do vento NWP de 100 m, média dos sítios; km/h na API)

y (MW) médio por quartil de vento NWP (quartis globais) e semestre, só as horas do dia 06-17

| wbin     |   2024H2 |   2025H1 |   2025H2 |   2026H1 |   2026H2 |
|:---------|---------:|---------:|---------:|---------:|---------:|
| Q1 fraco |     7025 |     6437 |     6389 |     5844 |     7289 |
| Q2       |     9108 |     9621 |     8344 |     8575 |     8655 |
| Q3       |    11149 |    10857 |    10190 |    10085 |    10611 |
| Q4 forte |    12322 |    12031 |    11045 |    10968 |    11219 | 

|                 |   2024H2 |   2025H1 |   2025H2 |   2026H1 |   2026H2 |
|:----------------|---------:|---------:|---------:|---------:|---------:|
| vento NWP médio |    26.78 |    23.38 |    29.48 |    22.16 |    29.51 |
