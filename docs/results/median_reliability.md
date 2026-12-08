# Por que a mediana servida da eólica do NE tem P(y ≤ q50) = 0,614

Diagnóstico (2026-10-18), sem mudança de produção. Reproduzir:
`PYTHONPATH=src:scripts python scripts/experiments/median_reliability.py` (teste:
`tests/experiments/test_median_reliability.py`). Só lê caches locais, nenhuma chamada à Open-Meteo.

## Veredito

**É viés real do modelo, não artefato da medida nem bug do calibrador.**

1. **A mediana servida é a mediana crua do modelo.** `scripts/forecast_daily.py:347` publica
   `"q50": raw["q0.5"].clip(**clip)` (clip em [0, capacidade]); só `q10` e `q90` vêm do conformal
   (`interval["conf_lo"]`, `interval["conf_hi"]`, linhas 346 e 348). O calibrador de produção
   (`MondrianMedian`, `src/models/d1.py:609`) nunca escreve no q50: ele só calcula
   `[q50 + r_(kl), q50 + r_(kh)]` a partir dos resíduos `y − q0.5` (`update`, linha 666; `interval`, linhas 688 a 698) e estica a faixa
   para incluir o q50. Resultado medido: o q50 servido, o q0.5 cru e a mediana da grade alinhada
   coincidem nas 15.414 horas da dev (colunas iguais abaixo; o clip é inócuo: q50 máximo da semente 22.036 MW contra 32.605 MW de capacidade SIGA, mínimo 1.938 MW; a semente
   `calib_seed_eol.parquet` bate com as predições processadas, diferença máxima 0,0000 MW).
2. **O warp não cria o desvio, ele o expõe.** `aligned_quantiles` (`src/evaluation/probabilistic.py:180`,
   âncora do 0,5 na linha 242) crava o nível 0,5 no q50 entregue, por construção. A reliability em
   τ = 0,5 da grade alinhada é, então, exatamente P(y ≤ q50 servido): 0,614 nas duas.
3. **Por que o PIT da grade bruta parece uniforme.** A grade bruta da janela (`window`, `_DenseRecorder.interval`,
   `src/evaluation/probabilistic.py:250-290`, quantis das linhas 280 e 283) é `q50 + Q_τ(W)`: ela é recentrada na mediana dos últimos 60
   resíduos da hora. Isso remove o viés por construção, em média 513 MW (a janela está 513 MW abaixo
   do q50), e o P(y ≤ nível 0,5) dela cai a 0,504. Ela mede a forma da dispersão, não o viés da
   mediana. Nada de errado ali: o relatório já avisa isso em `probabilistic_eval.md`
   ("Ancorar o nível 0,5 no q50 entregue expõe o viés do q50").
4. **O intervalo entregue está calibrado, e absorve o viés de forma assimétrica.** Dev: P(y < conf_lo) = 0,098,
   P(y > conf_hi) = 0,100, cobertura 0,803. Mas a faixa é `q50 − 3098 MW` / `q50 + 1935 MW` em média:
   o conformal empurra o intervalo para baixo do q50, que está alto.

## Números pedidos, por ano (dev = emissões 2025-01-01 a 2026-10-12)

| ano do alvo | n | (a) q50 servido | (b) q0.5 cru | semente × ons_hourly | (c) grade alinhada τ=0,5 | grade bruta τ=0,5 | viés Σ(y−q50)/Σq50 |
|---|---|---|---|---|---|---|---|
| 2024 (aquecimento, out–dez) | 1944 | 0,494 | 0,494 | 0,529 (2184 h: sem o corte de elegibilidade da janela) | 0,494 | 0,407 | −1,2 % |
| 2025 | 8736 | 0,587 | 0,587 | 0,587 | 0,587 | 0,504 | −3,9 % |
| 2026 (até 12/10) | 6678 | 0,649 | 0,649 | 0,649 | 0,649 | 0,504 | −5,6 % |
| **dev total** | 15414 | **0,614** | 0,614 | | **0,614** | 0,504 | −4,6 % |
| prospectivo (logs travados, 4 dias completos) | 96 | 0,771 | | | 0,771 | 0,677 | −9,1 % |

(a) e (b) são idênticos porque o servido é o cru com clip, e o clip não morde (acima). Os 96 pontos do prospectivo são só 4 dias completos: ruído, não evidência.
O desvio **cresce** com o tempo (0,49 em 2024, 0,59 em 2025, 0,65 em 2026).

## Onde está o viés

* **Por mês** (tabela abaixo): P(y ≤ q50) vai de 0,44 (abr/2025) a 0,76 (mai/2026). Meses com viés forte
  (mai a ago/2026: 0,66 a 0,76; −6 % a −9 %) e meses sem (mar a abr e set/2025, 0,44 a 0,48).
* **Por hora do alvo** (dev): madrugada (00 a 05 h) 0,511 e noite (18 a 23 h) 0,545, quase calibradas;
  **06 a 11 h: 0,717 (viés −10,1 %) e 12 a 17 h: 0,682 (−9,8 %)**. O viés é de dia.
* **Por nível previsto**: Q1 (vento fraco) 0,666 (−10,7 %), Q5 (forte) 0,557 (−1,3 %).
* **Associação com o corte do ONS** (não causa provada): nas mesmas horas diurnas o corte é ~31 a 36 %
  do potencial (`ons_curtailment_hourly_eol.parquet`), contra 7 a 9 % à noite/madrugada. Mas a fração de
  corte é estável de 2025 para 2026 (35,7 % → 35,8 % às 06–11 h), então o corte sozinho não explica o
  agravamento ano a ano (a noite de 2026 também subiu: 0,49 → 0,62 às 18–23 h). Hipótese aberta; o
  torneio de corte (`curtailment_tournament.md`) é o lugar de testá-la. (Os totais do arquivo de corte
  diferem do `ne_eol` de ONS em até 1355 MW por hora, então ele só serve de indício.)

## `ne_bias` (config/shadow.toml) corrige?

Parcialmente. Receita das usinas aplicada ao q50 do NE (`recent_bias_correct`, k = 14, β = 0,5, por
hora, `WIND_BIAS`), sobre os mesmos dados:

| | P(y ≤ q50) cru | P(y ≤ q50) com viés | ganho de RMSE do q50 |
|---|---|---|---|
| 2025 | 0,587 | 0,543 | +6,6 % |
| 2026 | 0,651 | 0,581 | +6,5 % |
| total | 0,615 | 0,560 | +6,6 % (bate com a H56: +6,58 %) |

Reduz o viés a quase metade mas não zera (β = 0,5 e defasagem de 2 dias em 14 de janela). Por mês o
ganho é muito desigual: **perde** em mar e abr/2025, dez/2025 a fev/2026 e abr/2026 (−0,5 % a −3,3 %, os meses
em que o viés é pequeno ou muda de sinal) e **ganha** forte de mai a out (+7 % a +20 %). A sombra
`ne_bias` começou em 2026-10-17; com o piso de 90 dias do protocolo só dá veredito prospectivo em
~2027-01-15. Obs.: a sombra também recalibra o conformal com os resíduos corrigidos, o que aqui não
foi simulado (só a mediana).

## Recomendação (nada foi mudado em produção)

1. Não há bug a corrigir em `forecast_daily.py`, `operational_d1.py` ou `d1.py`: a mediana servida é a
   do modelo e o calibrador a respeita. Nenhuma correção de arquivo:linha.
2. O 0,614 deve ser lido como **viés real e crescente do q50 do modelo**, concentrado de dia
   (−10 % de 06 a 17 h). O PIT bruto uniforme é um artefato de leitura (recentra na janela), não
   evidência de mediana boa.
3. Deixar a `ne_bias` completar os 90 dias antes de qualquer decisão. Se virar candidata, avaliar
   também uma variante que condiciona o viés à hora e ao nível (o viés é diurno e de nível baixo), já que
   o fator único β = 0,5 piora os meses de viés pequeno.
4. Investigar o crescimento 2024 → 2026 (corte, mudança de regime, capacidade) antes de atribuir; o
   reajuste mensal do modelo (`trained_through`) deveria absorver parte, e não absorve.

## Saída do script

### (a)(b)(c) P(y <= q50) por fase e ano de alvo (ideal 0,5)

#### warmup
|      |    n |   raw q0.5 |   served q50 |   aligned 0.5 |   window 0.5 |   bias_% |   PIT<=0.5 (grade alinhada) |
|-----:|-----:|-----------:|-------------:|--------------:|-------------:|---------:|----------------------------:|
| 2024 | 1944 |      0.494 |        0.494 |         0.494 |        0.407 |   -1.244 |                       0.494 |
| 2025 |   24 |      0.583 |        0.583 |         0.583 |        0.625 |  -12.363 |                       0.583 |

#### dev
|      |    n |   raw q0.5 |   served q50 |   aligned 0.5 |   window 0.5 |   bias_% |   PIT<=0.5 (grade alinhada) |
|-----:|-----:|-----------:|-------------:|--------------:|-------------:|---------:|----------------------------:|
| 2025 | 8736 |      0.587 |        0.587 |         0.587 |        0.504 |   -3.929 |                       0.587 |
| 2026 | 6678 |      0.649 |        0.649 |         0.649 |        0.504 |   -5.553 |                       0.649 |

#### prospective
|      |   n |   raw q0.5 |   served q50 |   aligned 0.5 |   window 0.5 |   bias_% |   PIT<=0.5 (grade alinhada) |
|-----:|----:|-----------:|-------------:|--------------:|-------------:|---------:|----------------------------:|
| 2026 |  96 |      0.771 |        0.771 |         0.771 |        0.677 |    -9.09 |                       0.771 |

#### dev total
|     |     n |   raw q0.5 |   served q50 |   aligned 0.5 |   window 0.5 |   bias_% |   PIT<=0.5 (grade alinhada) |
|:----|------:|-----------:|-------------:|--------------:|-------------:|---------:|----------------------------:|
| dev | 15414 |      0.614 |        0.614 |         0.614 |        0.504 |   -4.615 |                       0.614 |

### por mês (dev + prospectivo)

|         |   n |   raw q0.5 |   served q50 |   aligned 0.5 |   window 0.5 |   bias_% |
|:--------|----:|-----------:|-------------:|--------------:|-------------:|---------:|
| 2025-01 | 720 |      0.706 |        0.706 |         0.706 |        0.682 |  -16.018 |
| 2025-02 | 672 |      0.624 |        0.624 |         0.624 |        0.493 |   -8.203 |
| 2025-03 | 744 |      0.483 |        0.483 |         0.483 |        0.366 |    1.27  |
| 2025-04 | 720 |      0.444 |        0.444 |         0.444 |        0.456 |    4.168 |
| 2025-05 | 744 |      0.681 |        0.681 |         0.681 |        0.702 |   -6.115 |
| 2025-06 | 720 |      0.554 |        0.554 |         0.554 |        0.471 |   -3.184 |
| 2025-07 | 744 |      0.651 |        0.651 |         0.651 |        0.531 |   -5.35  |
| 2025-08 | 744 |      0.641 |        0.641 |         0.641 |        0.508 |   -5.016 |
| 2025-09 | 720 |      0.458 |        0.458 |         0.458 |        0.349 |   -0.258 |
| 2025-10 | 744 |      0.71  |        0.71  |         0.71  |        0.633 |   -6.479 |
| 2025-11 | 720 |      0.529 |        0.529 |         0.529 |        0.375 |    0.027 |
| 2025-12 | 744 |      0.558 |        0.558 |         0.558 |        0.48  |   -2.993 |
| 2026-01 | 744 |      0.582 |        0.582 |         0.582 |        0.504 |   -1.73  |
| 2026-02 | 672 |      0.624 |        0.624 |         0.624 |        0.576 |   -5.103 |
| 2026-03 | 744 |      0.546 |        0.546 |         0.546 |        0.483 |   -2.04  |
| 2026-04 | 558 |      0.64  |        0.64  |         0.64  |        0.498 |   -3.856 |
| 2026-05 | 744 |      0.761 |        0.761 |         0.761 |        0.636 |   -8.57  |
| 2026-06 | 720 |      0.657 |        0.657 |         0.657 |        0.471 |   -6.366 |
| 2026-07 | 744 |      0.751 |        0.751 |         0.751 |        0.534 |   -9.013 |
| 2026-08 | 744 |      0.741 |        0.741 |         0.741 |        0.474 |   -6.61  |
| 2026-09 | 720 |      0.6   |        0.6   |         0.6   |        0.403 |   -4.605 |
| 2026-10 | 384 |      0.552 |        0.552 |         0.552 |        0.469 |   -3.874 | 

### caudas do intervalo entregue (dev): P(y<lo), P(y>hi)

P(y<conf_lo)=0.098  P(y>conf_hi)=0.100  cobertura=0.803

largura media abaixo/acima do q50 (MW): 3098 / 1935

#### dev por quintil do nivel previsto (q50 / capacidade)

|    |    n |   raw q0.5 |   bias_% |
|:---|-----:|-----------:|---------:|
| Q1 | 3083 |      0.666 |  -10.745 |
| Q2 | 3083 |      0.645 |   -8.779 |
| Q3 | 3082 |      0.618 |   -5.743 |
| Q4 | 3083 |      0.584 |   -3.015 |
| Q5 | 3083 |      0.557 |   -1.265 | 

#### dev por bloco de hora-alvo

|       |    n |   raw q0.5 |   bias_% |
|:------|-----:|-----------:|---------:|
| 00-05 | 3873 |      0.511 |   -0.678 |
| 06-11 | 3861 |      0.717 |  -10.082 |
| 12-17 | 3840 |      0.682 |   -9.797 |
| 18-23 | 3840 |      0.545 |   -1.752 | 

deslocamento medio aligned50 - window50 (MW): 513.2 (= q50 - (q50 + mediana da janela))

### semente calib_seed_eol x ons_hourly

|      |    n |   seed q0.5 |   bias_% |
|-----:|-----:|------------:|---------:|
| 2024 | 2184 |       0.529 |   -2.209 |
| 2025 | 8760 |       0.587 |   -3.952 |
| 2026 | 6678 |       0.649 |   -5.551 | 

semente vs preds processadas: 17622 linhas casadas, max|dq0.5| = 0.0000 MW

### corte do ONS (data/processed/ons_curtailment_hourly_eol.parquet)

max|y - gen_mw do arquivo de corte| = 1354.551 MW

|            |    n |   P(y<=q50) |   corte % do potencial |
|:-----------|-----:|------------:|-----------------------:|
| 2025 00-05 | 2184 |       0.476 |                  6.518 |
| 2025 06-11 | 2184 |       0.734 |                 35.715 |
| 2025 12-17 | 2184 |       0.648 |                 30.968 |
| 2025 18-23 | 2184 |       0.49  |                  8.749 |
| 2026 00-05 | 1689 |       0.558 |                  7.257 |
| 2026 06-11 | 1677 |       0.696 |                 35.816 |
| 2026 12-17 | 1656 |       0.726 |                 33.952 |
| 2026 18-23 | 1656 |       0.617 |                  9.413 | 

### ne_bias (k=14, beta=0,5, por hora): P(y <= q50) e RMSE do q50, por ano e mês

#### por ano
|      |    n |   P raw |   P ne_bias |   RMSE raw (MW) |   RMSE ne_bias (MW) |   ganho RMSE % |
|-----:|-----:|--------:|------------:|----------------:|--------------------:|---------------:|
| 2025 | 8736 |   0.587 |       0.543 |         2149.41 |             2006.64 |          6.642 |
| 2026 | 6774 |   0.651 |       0.581 |         2047.31 |             1913.92 |          6.515 |

#### por mes
|         |   n |   P raw |   P ne_bias |   RMSE raw (MW) |   RMSE ne_bias (MW) |   ganho RMSE % |
|:--------|----:|--------:|------------:|----------------:|--------------------:|---------------:|
| 2025-01 | 720 |   0.706 |       0.633 |         2579.53 |             2372.6  |          8.022 |
| 2025-02 | 672 |   0.624 |       0.512 |         2516.34 |             2295.29 |          8.785 |
| 2025-03 | 744 |   0.483 |       0.487 |         1958.45 |             1980.31 |         -1.116 |
| 2025-04 | 720 |   0.444 |       0.476 |         2361.03 |             2438.93 |         -3.299 |
| 2025-05 | 744 |   0.681 |       0.601 |         1993.65 |             1799.17 |          9.755 |
| 2025-06 | 720 |   0.554 |       0.492 |         1932.44 |             1788.26 |          7.461 |
| 2025-07 | 744 |   0.651 |       0.606 |         1993.83 |             1672.91 |         16.095 |
| 2025-08 | 744 |   0.641 |       0.597 |         2047.18 |             1641.91 |         19.797 |
| 2025-09 | 720 |   0.458 |       0.449 |         1616.84 |             1415.69 |         12.441 |
| 2025-10 | 744 |   0.71  |       0.622 |         2054.98 |             1825.53 |         11.165 |
| 2025-11 | 720 |   0.529 |       0.458 |         2536.13 |             2505.82 |          1.195 |
| 2025-12 | 744 |   0.558 |       0.575 |         2031.37 |             2054.53 |         -1.14  |
| 2026-01 | 744 |   0.582 |       0.507 |         1937.47 |             1947.15 |         -0.5   |
| 2026-02 | 672 |   0.624 |       0.649 |         2409.74 |             2430.26 |         -0.852 |
| 2026-03 | 744 |   0.546 |       0.516 |         2014.66 |             1986.04 |          1.421 |
| 2026-04 | 558 |   0.64  |       0.584 |         1969.03 |             2003.23 |         -1.737 |
| 2026-05 | 744 |   0.761 |       0.681 |         1975.55 |             1777.88 |         10.006 |
| 2026-06 | 720 |   0.657 |       0.564 |         1858.88 |             1703.42 |          8.364 |
| 2026-07 | 744 |   0.751 |       0.638 |         2330.34 |             1951.65 |         16.251 |
| 2026-08 | 744 |   0.741 |       0.614 |         1967.85 |             1682.88 |         14.482 |
| 2026-09 | 720 |   0.6   |       0.497 |         1933.13 |             1745.53 |          9.705 |
| 2026-10 | 384 |   0.552 |       0.539 |         1983.84 |             1822.05 |          8.155 |

total dev+prosp: P raw=0.615  P ne_bias=0.560

ultimos 90 dias: bias raw = -5.35 %, P raw=0.648

